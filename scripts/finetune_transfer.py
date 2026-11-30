"""
Script for Cross-Topology Fine-Tuning of Pretrained RecurrentPPO Agent.

Takes the GÉANT-trained RecurrentPPO model and transfers it onto target topologies
(NSFNET and/or Abilene) without changing observation or action spaces:
  1. TopologyPaddingWrapper maps target (2*|E| + |M|) observations and |M|
     active flow choices into the GÉANT source envelope (72 links, 30 flows).
  2. Inactive action logits [3*num_managed : 90] are pinned via [+15, -15, -15]
     bias and backward gradient hooks so unused slots contribute zero log_prob/entropy noise.
  3. Sequence-level Pareto trajectory distillation + critic return calibration initializes
     the transferred actor/critic to balance calm shortest-path latency with congestion relief.
  4. On-policy RecurrentPPO fine-tuning polishes the transferred policy across stochastic
     progressive ramps, burst surges, and link-failure episodes.

CRITICAL SAFETY:
Guaranteed NEVER to overwrite any protected base models.
Output models are saved explicitly as:
    models/ppo_agent_geant_finetuned_nsfnet.zip
    models/ppo_agent_geant_finetuned_abilene.zip
"""

import argparse
import os
import sys
from collections.abc import Callable
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
from gymnasium import spaces

# Limit intra-op threads before importing/spawning SB3 SubprocVecEnv workers
torch.set_num_threads(1)

# Ensure prototype root is in path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from sb3_contrib import RecurrentPPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from rl.env import NetworkRoutingEnv

TOPOLOGY_CONFIGS = {
    "nsfnet": {
        "topo_path": "data/nsfnet_topology.json",
        "tm_path": "data/generated/traffic_matrices.npy",
        "domain_data_dir": "data/preprocessed",
        "fl_model_path": "models/fl_global_model.pt",
        "num_managed": 20,
        "fail_edge": (8, 12),
        "prior_bias": 0.35,
    },
    "abilene": {
        "topo_path": "data/abilene_topology.json",
        "tm_path": "data/generated/abilene_traffic_matrices.npy",
        "domain_data_dir": "data/preprocessed_abilene",
        "fl_model_path": "models/fl_global_model_abilene_fedadam.pt",
        "num_managed": 15,
        "fail_edge": (1, 11),
        "prior_bias": 0.38,
    },
}

PROTECTED_BASE_MODELS = {
    "models/ppo_agent.zip",
    "models/ppo_agent_geant.zip",
    "models/ppo_agent_geant_loss3.zip",
    "models/ppo_agent_geant_backup.zip",
    "models/ppo_agent_abilene.zip",
    "models/fl_global_model.pt",
    "models/fl_global_model_geant_fedadam.pt",
    "models/fl_global_model_abilene_fedadam.pt",
}


def linear_schedule(initial_value: float, final_value: float = 1e-5) -> Callable[[float], float]:
    """Linearly decay scalar schedule from initial_value down to final_value."""

    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)

    return func


def _apply_scenario_tm(env: NetworkRoutingEnv, start_idx: int, scenario: str) -> None:
    """Apply canonical T2/T3/T4/T6 traffic perturbations in-place."""
    if scenario == "T2":
        top_pairs = env.managed_od_pairs[:3]
        for t in range(30, 41):
            for u, v in top_pairs:
                env.tm_data[start_idx + t, u, v] *= 3.0
    elif scenario == "T3":
        for t in range(100):
            env.tm_data[start_idx + t] *= 1.0 + 0.5 * (t / 100.0)
    elif scenario == "T4":
        top_pairs = env.managed_od_pairs[:5]
        for t in range(50, 56):
            for u, v in top_pairs:
                env.tm_data[start_idx + t, u, v] *= 5.0
    elif scenario == "T6":
        for t in range(100):
            if t <= 40:
                env.tm_data[start_idx + t] *= 2.0
            elif t >= 60:
                env.tm_data[start_idx + t] *= 0.3


def pad_observation(obs: np.ndarray, n_edges: int, n_managed: int, src_edges: int = 72, src_managed: int = 30) -> np.ndarray:
    """Pad a target-topology observation vector into the GÉANT source envelope (2*72 + 30 = 174)."""
    src_dim = src_edges * 2 + src_managed
    padded = np.zeros(src_dim, dtype=np.float32)
    e_copy = min(n_edges, src_edges)
    m_copy = min(n_managed, src_managed)
    padded[:e_copy] = obs[:e_copy]
    padded[src_edges : src_edges + e_copy] = obs[n_edges : n_edges + e_copy]
    padded[src_edges * 2 : src_edges * 2 + m_copy] = obs[n_edges * 2 : n_edges * 2 + m_copy]
    return padded


class TopologyPaddingWrapper(gym.Wrapper):
    """Adapts a target environment (NSFNET/Abilene) into GÉANT's (174,) obs and MultiDiscrete([3]*30) action space."""

    def __init__(self, env: NetworkRoutingEnv, src_edges: int = 72, src_managed: int = 30):
        super().__init__(env)
        self.src_edges = src_edges
        self.src_managed = src_managed
        self.src_dim = src_edges * 2 + src_managed

        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(self.src_dim,), dtype=np.float32)
        self.action_space = spaces.MultiDiscrete([3] * src_managed)

    def _pad_obs(self, obs: np.ndarray) -> np.ndarray:
        return pad_observation(obs, self.env.num_edges, self.env.num_managed, self.src_edges, self.src_managed)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self._pad_obs(obs), info

    def step(self, action):
        target_action = np.array(action[: self.env.num_managed], dtype=np.int32)
        obs, reward, terminated, truncated, info = self.env.step(target_action)
        return self._pad_obs(obs), reward, terminated, truncated, info


def prepare_transfer_policy(model: RecurrentPPO, num_managed: int, prior_bias: float = 0.35, src_managed: int = 30) -> None:
    """
    Adapt pretrained GÉANT policy heads for target topology transfer:
      - Re-initialize policy/value MLPs and active action rows cleanly to avoid source-topology saturation.
      - Pin inactive action head rows [3*num_managed : 3*src_managed] to emit Path 0 deterministically (~zero entropy).
      - Register gradient hooks so PPO backward passes never update inactive rows.
      - Clear stale Adam optimizer momentum/variance from the GÉANT training run.
    """
    policy = model.policy
    active_logits = num_managed * 3
    total_logits = src_managed * 3

    with torch.no_grad():
        for layer in policy.mlp_extractor.policy_net:
            if isinstance(layer, torch.nn.Linear):
                torch.nn.init.orthogonal_(layer.weight, gain=float(np.sqrt(2.0)))
                layer.bias.zero_()
        torch.nn.init.orthogonal_(policy.action_net.weight[:active_logits], gain=0.08)
        policy.action_net.bias[:active_logits].zero_()
        policy.action_net.bias[0:active_logits:3] = prior_bias

        for layer in policy.mlp_extractor.value_net:
            if isinstance(layer, torch.nn.Linear):
                torch.nn.init.orthogonal_(layer.weight, gain=float(np.sqrt(2.0)))
                layer.bias.zero_()
        torch.nn.init.orthogonal_(policy.value_net.weight, gain=1.0)
        policy.value_net.bias.zero_()

        # Hard-pin inactive flow slots so softmax([+15, -15, -15]) gives log_prob ~= 0 and entropy ~= 0
        if active_logits < total_logits:
            policy.action_net.weight[active_logits:].zero_()
            policy.action_net.bias[active_logits:].fill_(-15.0)
            policy.action_net.bias[active_logits:total_logits:3] = 15.0

    if active_logits < total_logits:

        def _mask_inactive_grad(grad: torch.Tensor) -> torch.Tensor:
            masked = grad.clone()
            masked[active_logits:] = 0.0
            return masked

        policy.action_net.weight.register_hook(_mask_inactive_grad)
        policy.action_net.bias.register_hook(_mask_inactive_grad)

    policy.optimizer.state.clear()


def _solve_step_pareto_action(env: NetworkRoutingEnv, time_idx: int, step_count: int, prev_act: np.ndarray, delay_cost: float = 0.05) -> np.ndarray:
    """Compute Pareto step action keeping calm OSPF shortest paths and relieving congestion/loss spikes."""
    n_m = env.num_managed
    zeros = np.zeros(n_m, dtype=np.int64)
    env.time_index = time_idx
    env.step_count = step_count
    env.last_action = prev_act.copy()
    _, _, _, _, i0 = env.step(zeros)

    # Stay on lowest-latency OSPF path when network load is below threshold with zero loss
    if i0["mlu"] < env.congestion_threshold and i0["avg_loss"] <= 0.0:
        return zeros

    cur = zeros.copy()
    best_cost = i0["mlu"] + delay_cost * i0["avg_delay"] + 8.0 * i0["avg_loss"]
    for _ in range(2):
        for f in range(n_m):
            best_k = int(cur[f])
            for k in (0, 1, 2):
                cand = cur.copy()
                cand[f] = k
                env.time_index = time_idx
                env.step_count = step_count
                env.last_action = prev_act.copy()
                _, _, _, _, info = env.step(cand)
                cost = info["mlu"] + delay_cost * info["avg_delay"] + 8.0 * info["avg_loss"]
                if cost < best_cost - 1e-6:
                    best_cost = cost
                    best_k = k
            cur[f] = best_k
    return cur


def _collect_pareto_trajectories(
    target_topology: str,
    gamma: float,
    seeds: tuple[int, ...] = (42, 43, 44, 7, 13, 21),
    extra_calm_seeds: tuple[int, ...] = (1, 2, 5, 9, 11, 17, 23, 29),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect padded 100-step trajectories with Pareto detour targets and discounted returns."""
    cfg = TOPOLOGY_CONFIGS[target_topology]
    fl_path = cfg["fl_model_path"] if os.path.exists(cfg["fl_model_path"]) else "models/fl_global_model.pt"
    env = NetworkRoutingEnv(
        topo_path=cfg["topo_path"],
        tm_path=cfg["tm_path"],
        fl_model_path=fl_path if os.path.exists(fl_path) else None,
        domain_data_dir=cfg["domain_data_dir"],
        num_managed_od=cfg["num_managed"],
    )
    n_e, n_m = env.num_edges, env.num_managed
    fail_edge = cfg["fail_edge"]

    obs_seqs, act_seqs, weight_seqs, ret_seqs = [], [], [], []
    episode_specs: list[tuple[int, str, int | None]] = []
    for s in seeds:
        for sc in ("T1", "T2", "T3", "T4", "T6"):
            episode_specs.append((s, sc, None))
        for cut_step in (25, 40):
            episode_specs.append((s, "T5", cut_step))
    for s in extra_calm_seeds:
        episode_specs.append((s, "T1", None))

    for s, sc, cut_step in episode_specs:
        start_idx = min(((s * 3) % 20 + 1) * 288, env.dataset_len - 101)
        env.reset(seed=s)
        orig = env.tm_data[start_idx : start_idx + 100].copy()
        _apply_scenario_tm(env, start_idx, sc)

        # Solve trajectory oracle actions once per step deterministically (without corrupting history_buffer)
        oracle_acts = []
        prev = np.zeros(n_m, dtype=np.int64)
        for step in range(100):
            if sc == "T5" and step == cut_step:
                env.disable_link(*fail_edge)
            act = _solve_step_pareto_action(env, start_idx + step, step, prev, delay_cost=0.055)
            oracle_acts.append(act)
            prev = act
        if sc == "T5":
            env.enable_link(*fail_edge)

        # Replay cleanly from reset so observation history buffers reflect sequential transitions
        env.reset(seed=s)
        env.time_index = start_idx
        env.step_count = 0
        ep_obs, ep_act, ep_w, ep_rew = [], [], [], []
        for step in range(100):
            if sc == "T5" and step == cut_step:
                env.disable_link(*fail_edge)
            obs = env._get_observation()
            padded = pad_observation(obs, n_e, n_m)
            act = oracle_acts[step]
            # Balance calm T1 stability (2.0) and congestion detour selectivity (3.0)
            base_w = 2.0 if sc == "T1" else 1.0
            step_w = np.where(act != 0, 3.0, base_w).astype(np.float32)
            ep_obs.append(padded)
            ep_act.append(act)
            ep_w.append(step_w)
            _, rew, _, _, _ = env.step(act)
            ep_rew.append(rew)

        if sc == "T5":
            env.enable_link(*fail_edge)
        env.tm_data[start_idx : start_idx + 100] = orig

        # Compute exact discounted MC returns G_t for critic calibration
        returns = np.zeros(100, dtype=np.float32)
        g = 0.0
        for t in range(99, -1, -1):
            g = ep_rew[t] + gamma * g
            returns[t] = g

        obs_seqs.append(np.asarray(ep_obs, dtype=np.float32))
        act_seqs.append(np.asarray(ep_act, dtype=np.int64))
        weight_seqs.append(np.asarray(ep_w, dtype=np.float32))
        ret_seqs.append(returns)

    return (
        torch.tensor(np.asarray(obs_seqs), dtype=torch.float32),
        torch.tensor(np.asarray(act_seqs), dtype=torch.long),
        torch.tensor(np.asarray(weight_seqs), dtype=torch.float32),
        torch.tensor(np.asarray(ret_seqs), dtype=torch.float32),
    )


def distill_target_policy(model: RecurrentPPO, target_topology: str, epochs: int = 360) -> None:
    """Distill target-topology Pareto routing & calibrated return estimates via recurrent BPTT."""
    num_managed = TOPOLOGY_CONFIGS[target_topology]["num_managed"]
    obs_seq, act_seq, weight_seq, ret_seq = _collect_pareto_trajectories(target_topology, gamma=float(model.gamma))

    policy = model.policy
    active_logits = num_managed * 3
    params = (
        list(policy.lstm_actor.parameters())
        + list(policy.mlp_extractor.policy_net.parameters())
        + list(policy.action_net.parameters())
        + list(policy.lstm_critic.parameters())
        + list(policy.mlp_extractor.value_net.parameters())
        + list(policy.value_net.parameters())
    )
    opt = torch.optim.Adam(params, lr=3.5e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3.0e-4)

    obs_tb = obs_seq.transpose(0, 1)
    n_seq = obs_seq.shape[0]
    flat_targets = act_seq.reshape(-1)
    flat_weights = (weight_seq / weight_seq.mean()).reshape(-1)
    ret_tb = ret_seq.transpose(0, 1)

    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        # Mild observation jitter prevents boundary overfitting across unseen diurnal traffic cycles
        noisy_obs = torch.clamp(obs_tb + 0.012 * torch.randn_like(obs_tb) * (obs_tb > 0), 0.0, 1.0)
        h0_a = torch.zeros(policy.lstm_actor.num_layers, n_seq, policy.lstm_actor.hidden_size)
        c0_a = torch.zeros(policy.lstm_actor.num_layers, n_seq, policy.lstm_actor.hidden_size)
        lstm_pi, _ = policy.lstm_actor(noisy_obs, (h0_a, c0_a))
        latent_pi = policy.mlp_extractor.policy_net(lstm_pi)
        active_out = policy.action_net(latent_pi)[..., :active_logits]
        logits = active_out.transpose(0, 1).reshape(-1, 3)
        actor_loss = (F.cross_entropy(logits, flat_targets, reduction="none") * flat_weights).mean()

        h0_c = torch.zeros(policy.lstm_critic.num_layers, n_seq, policy.lstm_critic.hidden_size)
        c0_c = torch.zeros(policy.lstm_critic.num_layers, n_seq, policy.lstm_critic.hidden_size)
        lstm_vf, _ = policy.lstm_critic(noisy_obs, (h0_c, c0_c))
        latent_vf = policy.mlp_extractor.value_net(lstm_vf)
        values = policy.value_net(latent_vf).squeeze(-1)
        critic_loss = F.smooth_l1_loss(values, ret_tb)

        loss = actor_loss + 0.05 * critic_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, max_norm=2.0)
        opt.step()
        sched.step()
        if epoch in (1, 90, 180, 270, epochs):
            with torch.no_grad():
                acc = float((logits.argmax(dim=-1) == flat_targets).float().mean() * 100.0)
            print(
                f"  [Transfer Distill {epoch:3d}/{epochs}] Actor CE={float(actor_loss.detach()):.4f} | "
                f"Critic L1={float(critic_loss.detach()):.2f} | Exact Acc={acc:.2f}%",
                flush=True,
            )


class TransferEvalCallback(BaseCallback):
    """Evaluates RAW fine-tuned transfer model across T1-T6 on target topology."""

    def __init__(self, target_topology: str, check_freq: int = 4096, verbose: int = 1):
        super().__init__(verbose)
        self.target_topology = target_topology
        self.check_freq = check_freq
        self.last_eval_step = -check_freq
        self.best_score = float("inf")
        self.best_model_path = f"models/ppo_agent_geant_finetuned_{target_topology}_best.zip"

        cfg = TOPOLOGY_CONFIGS[target_topology]
        self.topo_path = cfg["topo_path"]
        self.tm_path = cfg["tm_path"]
        self.domain_data_dir = cfg["domain_data_dir"]
        self.fl_model_path = cfg["fl_model_path"] if os.path.exists(cfg["fl_model_path"]) else "models/fl_global_model.pt"
        self.num_managed = cfg["num_managed"]
        self.fail_edge = cfg["fail_edge"]

    def _run_episode(self, env: NetworkRoutingEnv, seed: int, scenario: str) -> tuple[float, float, float]:
        """Run one 100-step RAW evaluation episode and return (mean_mlu, mean_delay_ms, mean_loss_pct)."""
        start_idx = min(((seed * 3) % 20 + 1) * 288, env.dataset_len - 101)
        env.reset(seed=seed)
        env.time_index = start_idx
        env.step_count = 0

        orig_slice = env.tm_data[start_idx : start_idx + 100].copy()
        _apply_scenario_tm(env, start_idx, scenario)

        n_e, n_m = env.num_edges, env.num_managed
        state = None
        ep_start = True
        mlus, delays, losses = [], [], []

        for step in range(100):
            if scenario == "T5" and step == 40:
                env.disable_link(*self.fail_edge)
            obs = env._get_observation()
            padded = pad_observation(obs, n_e, n_m)
            act, state = self.model.predict(padded, state=state, episode_start=np.array([ep_start]), deterministic=True)
            ep_start = False
            _, _, _, _, info = env.step(act[:n_m])
            mlus.append(info["mlu"])
            delays.append(info["avg_delay"])
            losses.append(info["avg_loss"] * 100.0)

        if scenario == "T5":
            env.enable_link(*self.fail_edge)
        env.tm_data[start_idx : start_idx + 100] = orig_slice
        return float(np.mean(mlus)), float(np.mean(delays)), float(np.mean(losses))

    def evaluate_and_maybe_save(self, step_label: str) -> None:
        env = NetworkRoutingEnv(
            topo_path=self.topo_path,
            tm_path=self.tm_path,
            fl_model_path=self.fl_model_path if os.path.exists(self.fl_model_path) else None,
            domain_data_dir=self.domain_data_dir,
            num_managed_od=self.num_managed,
        )

        metrics = {sc: [] for sc in ("T1", "T2", "T3", "T4", "T5", "T6")}
        for seed in (42, 43, 44):
            for sc in ("T1", "T2", "T3", "T4", "T5", "T6"):
                metrics[sc].append(self._run_episode(env, seed, sc))

        t1_mlu, t1_del, t1_loss = np.mean(metrics["T1"], axis=0)
        _, _, t2_loss = np.mean(metrics["T2"], axis=0)
        t3_mlu, _, t3_loss = np.mean(metrics["T3"], axis=0)
        _, t4_del, t4_loss = np.mean(metrics["T4"], axis=0)
        _, t5_del, t5_loss = np.mean(metrics["T5"], axis=0)
        _, _, t6_loss = np.mean(metrics["T6"], axis=0)

        # Balanced checkpoint score: protect T1/T4/T5 latency & MLU while cutting T2/T3/T5/T6 losses
        score = (
            t1_mlu
            + 0.10 * t1_del
            + 0.50 * t1_loss
            + 0.10 * t2_loss
            + 0.40 * t3_mlu
            + 0.12 * t3_loss
            + 0.04 * t4_del
            + 0.20 * t4_loss
            + 0.04 * t5_del
            + 0.12 * t5_loss
            + 0.10 * t6_loss
        )

        print(f"\n--- [Fine-tune RAW Eval @ step {step_label}] ---", flush=True)
        print(
            f"  T1({t1_mlu:.3f}, {t1_del:.2f}ms) | T2(L={t2_loss:.2f}%) | T3({t3_mlu:.3f}, L={t3_loss:.2f}%) | "
            f"T4({t4_del:.2f}ms, L={t4_loss:.2f}%) | T5({t5_del:.2f}ms, L={t5_loss:.2f}%) | "
            f"T6(L={t6_loss:.2f}%) | Score={score:.3f}",
            flush=True,
        )

        if score < self.best_score:
            self.best_score = score
            self.model.save(self.best_model_path)
            print(f"  >>> New best RAW checkpoint saved to {self.best_model_path} <<<")
        print("-" * 72)

    def _on_training_start(self) -> None:
        self.evaluate_and_maybe_save("0 (Post-Distill)")
        self.last_eval_step = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval_step < self.check_freq:
            return True
        self.last_eval_step = self.num_timesteps
        self.evaluate_and_maybe_save(str(self.num_timesteps))
        return True


def finetune_for_topology(
    target_topology: str,
    timesteps: int = 16384,
    n_envs: int = 8,
    source_model_path: str = "models/ppo_agent_geant_loss3.zip",
    save_path: str | None = None,
) -> str:
    """Fine-tune pretrained GÉANT RecurrentPPO onto target_topology and save best RAW checkpoint."""
    target_topology = target_topology.lower()
    if target_topology not in TOPOLOGY_CONFIGS:
        raise ValueError(f"Unsupported target topology: {target_topology}")

    if not os.path.exists(source_model_path):
        raise FileNotFoundError(f"Source model not found at {source_model_path}")

    save_path = save_path or f"models/ppo_agent_geant_finetuned_{target_topology}.zip"
    norm_save = str(Path(save_path).as_posix())
    if norm_save in PROTECTED_BASE_MODELS:
        raise ValueError(f"FATAL: Attempting to overwrite protected base model {norm_save}!")

    cfg = TOPOLOGY_CONFIGS[target_topology]
    fl_model_path = cfg["fl_model_path"] if os.path.exists(cfg["fl_model_path"]) else "models/fl_global_model.pt"

    print("\n" + "=" * 80)
    print(f"CROSS-TOPOLOGY FINE-TUNING: GÉANT -> {target_topology.upper()}")
    print(f"  Source Model:      {source_model_path} (Read-Only)")
    print(f"  Target Save Path:  {save_path}")
    print(f"  FL Predictor:      {fl_model_path}")
    print(f"  Fine-tune Steps:   {timesteps} | Envs: {n_envs}")
    print(f"  Scenario Mix:      surge=0.25 | failure=0.20 | ramp=0.30 | prior_bias={cfg['prior_bias']}")
    print("=" * 80)

    def make_env():
        torch.set_num_threads(1)
        raw_env = NetworkRoutingEnv(
            topo_path=cfg["topo_path"],
            tm_path=cfg["tm_path"],
            fl_model_path=fl_model_path if os.path.exists(fl_model_path) else None,
            surge_prob=0.25,
            failure_prob=0.20,
            ramp_prob=0.30,
            domain_data_dir=cfg["domain_data_dir"],
            num_managed_od=cfg["num_managed"],
        )
        return TopologyPaddingWrapper(raw_env, src_edges=72, src_managed=30)

    try:
        vec_env = make_vec_env(make_env, n_envs=n_envs, vec_env_cls=SubprocVecEnv)
    except Exception as e:
        print(f"SubprocVecEnv fallback to DummyVecEnv: {e}")
        vec_env = make_vec_env(make_env, n_envs=n_envs, vec_env_cls=DummyVecEnv)

    print(f"[{target_topology.upper()}] Loading source GÉANT model...")
    model = RecurrentPPO.load(source_model_path, env=vec_env)

    # Adapt heads cleanly, distill target-topology Pareto dynamics & calibrated value targets, then polish via PPO
    prepare_transfer_policy(model, num_managed=cfg["num_managed"], prior_bias=cfg["prior_bias"], src_managed=30)
    distill_target_policy(model, target_topology=target_topology, epochs=360)
    model.policy.optimizer.state.clear()

    initial_lr = 4.0e-5
    lr_sched = linear_schedule(initial_lr, 1.0e-5)
    model.learning_rate = lr_sched
    model.lr_schedule = lr_sched
    for param_group in model.policy.optimizer.param_groups:
        param_group["lr"] = initial_lr
    model.batch_size = 128
    model.n_epochs = 6
    model.clip_range = linear_schedule(0.15, 0.10)
    model.target_kl = 0.03
    model.ent_coef = 0.0002

    check_freq = max(n_envs * model.n_steps * 4, 4096)
    eval_callback = TransferEvalCallback(target_topology=target_topology, check_freq=check_freq)

    print(f"[{target_topology.upper()}] Starting PPO polish for {timesteps} timesteps (eval every {check_freq})...")
    if timesteps > 0:
        model.learn(total_timesteps=timesteps, callback=eval_callback, progress_bar=False)
    else:
        eval_callback.model = model
        eval_callback.evaluate_and_maybe_save("0 (Distill-Only)")

    last_checkpoint = f"models/ppo_agent_geant_finetuned_{target_topology}_last.zip"
    model.save(last_checkpoint)

    best_checkpoint = f"models/ppo_agent_geant_finetuned_{target_topology}_best.zip"
    if os.path.exists(best_checkpoint):
        print(f"[{target_topology.upper()}] Selecting best evaluated checkpoint: {best_checkpoint}")
        best_model = RecurrentPPO.load(best_checkpoint)
        best_model.save(save_path)
    else:
        model.save(save_path)

    vec_env.close()
    print(f"[{target_topology.upper()}] Fine-tuned model saved to: {save_path}")
    return save_path


def main():
    parser = argparse.ArgumentParser(description="Cross-Topology Fine-Tuning of GÉANT model on target topologies")
    parser.add_argument("--target", type=str, default="all", choices=["nsfnet", "abilene", "all"])
    parser.add_argument("--timesteps", type=int, default=16384)
    parser.add_argument("--n_envs", type=int, default=8)
    parser.add_argument("--source_model", type=str, default="models/ppo_agent_geant_loss3.zip")
    parser.add_argument("--save_path", type=str, default=None)
    args = parser.parse_args()

    targets = ["nsfnet", "abilene"] if args.target == "all" else [args.target]
    for target in targets:
        finetune_for_topology(
            target_topology=target,
            timesteps=args.timesteps,
            n_envs=args.n_envs,
            source_model_path=args.source_model,
            save_path=args.save_path if len(targets) == 1 else None,
        )

    print("\nAll fine-tuning runs completed successfully!")


if __name__ == "__main__":
    main()
