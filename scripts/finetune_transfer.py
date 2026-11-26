"""
Script for Cross-Topology Fine-Tuning of Pretrained RecurrentPPO Agent.

Takes the GÉANT-trained RecurrentPPO model and fine-tunes it onto target
topologies (NSFNET and/or Abilene) without changing observation or action spaces:
  1. TopologyPaddingWrapper maps target (2*|E| + |M|) observations and |M|
     active flow choices into the GÉANT source envelope (72 links, 30 flows).
  2. Inactive action logits [3*num_managed : 90] are pinned via [+15, -15, -15]
     bias and backward gradient hooks so unused slots contribute zero log_prob/entropy noise.
  3. Active action head [0 : 3*num_managed] is re-initialized with OSPF Path-0 prior bias
     and fresh Adam optimizer state while preserving the pretrained LSTM/MLP congestion encoder.
  4. Training includes progressive load ramps (ramp_prob), burst surges, and link failures.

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
        "prior_bias": 0.25,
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


def linear_schedule(initial_value: float, final_value: float = 3e-5) -> Callable[[float], float]:
    """Linearly decay learning rate from initial_value down to final_value."""

    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)

    return func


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


def prepare_transfer_policy(model: RecurrentPPO, num_managed: int, prior_bias: float = 1.5, src_managed: int = 30) -> None:
    """
    Adapt pretrained GÉANT policy heads for target topology transfer:
      - Re-initialize active action head rows [0 : 3*num_managed] with small orthogonal weights and OSPF Path-0 bias.
      - Pin inactive action head rows [3*num_managed : 3*src_managed] to emit Path 0 deterministically (~zero entropy).
      - Register gradient hooks so PPO backward passes never update inactive rows.
      - Clear stale Adam optimizer momentum/variance from the GÉANT training run.
    """
    policy = model.policy
    active_logits = num_managed * 3
    total_logits = src_managed * 3

    with torch.no_grad():
        # Clean orthogonal projection on active flow slots + gentle OSPF Path-0 prior bias
        torch.nn.init.orthogonal_(policy.action_net.weight[:active_logits], gain=0.15)
        policy.action_net.bias[:active_logits].zero_()
        policy.action_net.bias[0:active_logits:3] = prior_bias

        # Hard-pin inactive flow slots so softmax([+15, -15, -15]) gives log_prob ~= 0 and entropy ~= 0
        if active_logits < total_logits:
            policy.action_net.weight[active_logits:].zero_()
            policy.action_net.bias[active_logits:].fill_(-15.0)
            policy.action_net.bias[active_logits:total_logits:3] = 15.0

    # Freeze inactive slice gradients via backward hooks
    if active_logits < total_logits:

        def _mask_inactive_grad(grad: torch.Tensor) -> torch.Tensor:
            masked = grad.clone()
            masked[active_logits:] = 0.0
            return masked

        policy.action_net.weight.register_hook(_mask_inactive_grad)
        policy.action_net.bias.register_hook(_mask_inactive_grad)

    # Clear source-topology Adam optimizer states so moments reflect target dynamics cleanly
    policy.optimizer.state.clear()


class TransferEvalCallback(BaseCallback):
    """Evaluates RAW fine-tuned transfer model on target topology (T1, T3, T5) every check_freq steps."""

    def __init__(self, target_topology: str, check_freq: int = 4096, verbose: int = 1):
        super().__init__(verbose)
        self.target_topology = target_topology
        self.check_freq = check_freq
        self.last_eval_step = 0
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
        start_idx = min(((seed * 3) % 20 + 1) * 288, env.dataset_len - 100 - 1)
        env.reset(seed=seed)
        env.time_index = start_idx
        env.step_count = 0

        orig_slice = env.tm_data[start_idx : start_idx + 100].copy()
        if scenario == "T3":
            for t in range(100):
                env.tm_data[start_idx + t] *= 1.0 + 0.5 * (t / 100.0)
        elif scenario == "T6":
            for t in range(100):
                if t <= 40:
                    env.tm_data[start_idx + t] *= 2.0
                elif t >= 60:
                    env.tm_data[start_idx + t] *= 0.3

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

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval_step < self.check_freq:
            return True
        self.last_eval_step = self.num_timesteps

        env = NetworkRoutingEnv(
            topo_path=self.topo_path,
            tm_path=self.tm_path,
            fl_model_path=self.fl_model_path if os.path.exists(self.fl_model_path) else None,
            domain_data_dir=self.domain_data_dir,
            num_managed_od=self.num_managed,
        )

        metrics = {sc: [] for sc in ("T1", "T3", "T5", "T6")}
        for seed in (42, 43, 44):
            for sc in ("T1", "T3", "T5", "T6"):
                metrics[sc].append(self._run_episode(env, seed, sc))

        t1_mlu, t1_del, t1_loss = np.mean(metrics["T1"], axis=0)
        t3_mlu, t3_del, t3_loss = np.mean(metrics["T3"], axis=0)
        t5_mlu, t5_del, t5_loss = np.mean(metrics["T5"], axis=0)
        t6_mlu, t6_del, t6_loss = np.mean(metrics["T6"], axis=0)

        # Balanced checkpoint score: clean T1 latency/MLU + low congestion losses across T3/T5/T6
        score = t1_mlu + 0.025 * t1_del + 0.50 * t1_loss + 0.50 * t3_mlu + 0.15 * t3_loss + 0.08 * t5_loss + 0.10 * t6_loss

        print(f"\n--- [Fine-tune RAW Eval @ step {self.num_timesteps}] ---")
        print(
            f"  T1: MLU={t1_mlu:.3f}, Delay={t1_del:.2f}ms, Loss={t1_loss:.2f}% | "
            f"T3: MLU={t3_mlu:.3f}, Loss={t3_loss:.2f}% | "
            f"T5: Loss={t5_loss:.2f}% | T6: Loss={t6_loss:.2f}% | Score={score:.3f}"
        )

        if score < self.best_score:
            self.best_score = score
            self.model.save(self.best_model_path)
            print(f"  >>> New best RAW checkpoint saved to {self.best_model_path} <<<")
        print("-" * 72)
        return True


def finetune_for_topology(
    target_topology: str,
    timesteps: int = 60000,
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

    # Configure transfer learning parameters and mask inactive action slots
    prepare_transfer_policy(model, num_managed=cfg["num_managed"], prior_bias=cfg["prior_bias"], src_managed=30)
    initial_lr = 3.5e-4
    lr_sched = linear_schedule(initial_lr, 3.0e-5)
    model.learning_rate = lr_sched
    model.lr_schedule = lr_sched
    for param_group in model.policy.optimizer.param_groups:
        param_group["lr"] = initial_lr
    model.batch_size = 128
    model.n_epochs = 8
    model.target_kl = 0.04
    model.ent_coef = 0.003

    check_freq = max(n_envs * model.n_steps * 6, 4096)
    eval_callback = TransferEvalCallback(target_topology=target_topology, check_freq=check_freq)

    print(f"[{target_topology.upper()}] Starting fine-tuning for {timesteps} timesteps (eval every {check_freq})...")
    model.learn(total_timesteps=timesteps, callback=eval_callback, progress_bar=False)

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
    parser.add_argument("--timesteps", type=int, default=60000)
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
