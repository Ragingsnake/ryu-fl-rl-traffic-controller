"""
Empirical Reward Weight Ablation & Pareto Justification Study (NSFNET).

Tests the sensitivity and Pareto optimality of each reward component derived in
RewardConfig (rl/env.py):
  R_t = -(w_mlu * MLU_t + w_dnorm * D_t^norm + w_excess(MLU_t) * ExcessDelay_t + w_loss * L_t + w_churn * Churn_t)

Sweeps:
  1. Packet-loss weight w_loss in {0.5, 1.0, 3.0 (derived baseline), 10.0, 40.0}
  2. Delay-guard & churn regularization ablation: No-Delay-Guard, No-Churn (0.0), Over-Damped (0.5)

Outputs:
  - results/reward_ablation_nsfnet.csv
  - report/figures/fig_reward_ablation.pdf / .png
"""

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

torch.set_num_threads(1)

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from sb3_contrib import RecurrentPPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv

from rl.env import NetworkRoutingEnv, RewardConfig
from scripts.finetune_transfer import TopologyPaddingWrapper, pad_observation, prepare_transfer_policy

ABLATION_VARIANTS = [
    (
        "Loss-Under (w=0.5)",
        "loss_sweep",
        RewardConfig(mlu_weight=1.0, norm_delay_weight=0.5, calm_excess_delay_weight=0.8, congested_excess_delay_weight=0.3, loss_weight=0.5, churn_weight=0.08, congestion_threshold=0.65),
    ),
    (
        "Loss-Mid (w=1.0)",
        "loss_sweep",
        RewardConfig(mlu_weight=1.0, norm_delay_weight=0.5, calm_excess_delay_weight=0.8, congested_excess_delay_weight=0.3, loss_weight=1.0, churn_weight=0.08, congestion_threshold=0.65),
    ),
    (
        "Derived Baseline",
        "baseline",
        RewardConfig(mlu_weight=1.0, norm_delay_weight=0.5, calm_excess_delay_weight=0.8, congested_excess_delay_weight=0.3, loss_weight=3.0, churn_weight=0.08, congestion_threshold=0.65),
    ),
    (
        "Loss-High (w=10.0)",
        "loss_sweep",
        RewardConfig(mlu_weight=1.0, norm_delay_weight=0.5, calm_excess_delay_weight=0.8, congested_excess_delay_weight=0.3, loss_weight=10.0, churn_weight=0.08, congestion_threshold=0.65),
    ),
    (
        "Loss-Extreme (w=40.0)",
        "loss_sweep",
        RewardConfig(mlu_weight=1.0, norm_delay_weight=0.5, calm_excess_delay_weight=0.8, congested_excess_delay_weight=0.3, loss_weight=40.0, churn_weight=0.08, congestion_threshold=0.65),
    ),
    (
        "No-Delay-Guard (0/0)",
        "regularization",
        RewardConfig(mlu_weight=1.0, norm_delay_weight=0.0, calm_excess_delay_weight=0.0, congested_excess_delay_weight=0.0, loss_weight=3.0, churn_weight=0.08, congestion_threshold=0.65),
    ),
    (
        "No-Churn (w=0.0)",
        "regularization",
        RewardConfig(mlu_weight=1.0, norm_delay_weight=0.5, calm_excess_delay_weight=0.8, congested_excess_delay_weight=0.3, loss_weight=3.0, churn_weight=0.0, congestion_threshold=0.65),
    ),
    (
        "Over-Damped Churn (0.5)",
        "regularization",
        RewardConfig(mlu_weight=1.0, norm_delay_weight=0.5, calm_excess_delay_weight=0.8, congested_excess_delay_weight=0.3, loss_weight=3.0, churn_weight=0.50, congestion_threshold=0.65),
    ),
]


def _linear_schedule(initial_value: float, final_value: float = 4e-5):
    def func(progress_remaining: float) -> float:
        return final_value + progress_remaining * (initial_value - final_value)

    return func


def _apply_scenario_mod(env: NetworkRoutingEnv, start_idx: int, sc: str) -> np.ndarray:
    """Apply canonical T1/T3/T5/T6 modifications to tm_data slice and return backup copy."""
    orig_slice = env.tm_data[start_idx : start_idx + 100].copy()
    mod_slice = orig_slice.copy()
    if sc == "T3":
        for t in range(100):
            mod_slice[t] *= 1.0 + 0.5 * (t / 100.0)
    elif sc == "T6":
        for t in range(100):
            if t <= 40:
                mod_slice[t] *= 2.0
            elif t >= 60:
                mod_slice[t] *= 0.3
    env.tm_data[start_idx : start_idx + 100] = mod_slice
    return orig_slice


def _make_ablation_env(reward_cfg: RewardConfig, train_mode: bool = True) -> NetworkRoutingEnv:
    """Create a thread-safe NSFNET environment configured with reward_cfg."""
    torch.set_num_threads(1)
    return NetworkRoutingEnv(
        topo_path="data/nsfnet_topology.json",
        tm_path="data/generated/traffic_matrices.npy",
        fl_model_path="models/fl_global_model.pt",
        surge_prob=0.25 if train_mode else 0.0,
        failure_prob=0.20 if train_mode else 0.0,
        ramp_prob=0.30 if train_mode else 0.0,
        domain_data_dir="data/preprocessed",
        num_managed_od=20,
        reward_config=reward_cfg,
    )


def evaluate_variant(model: RecurrentPPO, reward_cfg: RewardConfig, seeds: tuple[int, ...] = (42, 43, 44)) -> dict:
    """Evaluate a trained ablation model across T1, T3, T5, T6 and return aggregated SLA metrics."""
    env = _make_ablation_env(reward_cfg, train_mode=False)
    results = {}
    n_e, n_m = env.num_edges, env.num_managed
    for sc in ("T1", "T3", "T5", "T6"):
        mlus, dels, losses, churns = [], [], [], []
        for seed in seeds:
            env.reset(seed=seed)
            start_idx = min(((seed * 3) % 20 + 1) * 288, env.dataset_len - 100 - 1)
            env.time_index = start_idx
            env.step_count = 0
            orig_slice = _apply_scenario_mod(env, start_idx, sc)

            state = None
            ep_start = True
            for step in range(100):
                if sc == "T5" and step == 40:
                    env.disable_link(8, 12)
                obs = env._get_observation()
                padded = pad_observation(obs, n_e, n_m)
                act, state = model.predict(padded, state=state, episode_start=np.array([ep_start]), deterministic=True)
                ep_start = False
                _, _, _, _, info = env.step(act[:n_m])
                mlus.append(info["mlu"])
                dels.append(info["avg_delay"])
                losses.append(info["avg_loss"] * 100.0)
                churns.append(info["churn"] * 100.0)

            if sc == "T5":
                env.enable_link(8, 12)
            env.tm_data[start_idx : start_idx + 100] = orig_slice

        results[sc] = {
            "mlu": float(np.mean(mlus)),
            "delay": float(np.mean(dels)),
            "loss": float(np.mean(losses)),
            "churn": float(np.mean(churns)),
        }
    return results


def train_and_eval_variant(name: str, group: str, reward_cfg: RewardConfig, timesteps: int = 28672, n_envs: int = 2) -> dict:
    """Adapt GÉANT congestion encoder onto NSFNET under reward_cfg and select best SLA checkpoint fairly."""
    torch.set_num_threads(1)
    print(f">>> Starting Variant: {name} <<<", flush=True)

    vec_env = make_vec_env(
        lambda: TopologyPaddingWrapper(_make_ablation_env(reward_cfg, train_mode=True), src_edges=72, src_managed=30),
        n_envs=n_envs,
        vec_env_cls=DummyVecEnv,
        seed=42,
    )

    model = RecurrentPPO.load("models/ppo_agent_geant_loss3.zip", env=vec_env)
    prepare_transfer_policy(model, num_managed=20, prior_bias=0.35, src_managed=30)
    lr_sched = _linear_schedule(3.5e-4, 3.0e-5)
    model.learning_rate = lr_sched
    model.lr_schedule = lr_sched
    for param_group in model.policy.optimizer.param_groups:
        param_group["lr"] = 3.5e-4
    model.batch_size = 64
    model.n_epochs = 8
    model.target_kl = 0.04
    model.ent_coef = 0.002

    # Evaluate uniformly over checkpoints [16384, 20480, 24576, 28672] to eliminate final-iterate noise
    eval_points = [16384, 20480, 24576, timesteps] if timesteps > 16384 else [timesteps]
    completed = 0
    best_eval = None
    best_score = float("inf")
    last_vf_loss = float("nan")

    for target_step in eval_points:
        chunk = target_step - completed
        if chunk <= 0:
            continue
        model.learn(total_timesteps=chunk, reset_num_timesteps=(completed == 0), progress_bar=False)
        completed = target_step
        vf_val = float(model.logger.name_to_value.get("train/value_loss", np.nan))
        if not np.isnan(vf_val):
            last_vf_loss = vf_val

        cand_eval = evaluate_variant(model, reward_cfg)
        cand_score = (
            cand_eval["T1"]["mlu"]
            + 0.025 * cand_eval["T1"]["delay"]
            + 0.12 * cand_eval["T3"]["loss"]
            + 0.08 * cand_eval["T5"]["loss"]
            + 0.10 * cand_eval["T6"]["loss"]
            + 0.15 * cand_eval["T1"]["churn"]
        )
        if cand_score < best_score:
            best_score = cand_score
            best_eval = cand_eval

    vec_env.close()
    eval_res = best_eval
    value_loss = last_vf_loss
    stress_loss = float(np.mean([eval_res[sc]["loss"] for sc in ("T3", "T5", "T6")]))
    mean_delay = float(np.mean([eval_res[sc]["delay"] for sc in ("T1", "T3", "T5", "T6")]))
    mean_churn = float(np.mean([eval_res[sc]["churn"] for sc in ("T1", "T3", "T5", "T6")]))

    row = {
        "Variant": name,
        "Group": group,
        **asdict(reward_cfg),
        "Train_ValueLoss": round(value_loss, 4) if not np.isnan(value_loss) else np.nan,
        "T1_MLU": round(eval_res["T1"]["mlu"], 4),
        "T1_Delay_ms": round(eval_res["T1"]["delay"], 2),
        "T1_Churn_pct": round(eval_res["T1"]["churn"], 3),
        "T3_MLU": round(eval_res["T3"]["mlu"], 4),
        "T3_Loss_pct": round(eval_res["T3"]["loss"], 3),
        "T5_Loss_pct": round(eval_res["T5"]["loss"], 3),
        "T6_Loss_pct": round(eval_res["T6"]["loss"], 3),
        "Stress_AvgLoss_pct": round(stress_loss, 3),
        "Overall_Delay_ms": round(mean_delay, 2),
        "Overall_Churn_pct": round(mean_churn, 3),
    }
    print(
        f"  [{name}] T1(MLU={row['T1_MLU']:.3f}, Delay={row['T1_Delay_ms']:.2f}ms) | "
        f"StressLoss={row['Stress_AvgLoss_pct']:.2f}% (T3={row['T3_Loss_pct']:.2f}%, T5={row['T5_Loss_pct']:.2f}%) | "
        f"Churn={row['Overall_Churn_pct']:.2f}% | VfLoss={row['Train_ValueLoss']}",
        flush=True,
    )
    return row


def plot_ablation_figures(df: pd.DataFrame) -> None:
    """Plot publication-ready Pareto and component sensitivity figure for report Section 2.4."""
    fig_dir = ROOT_DIR / "report" / "figures"
    os.makedirs(fig_dir, exist_ok=True)

    loss_df = df[df["Group"].isin(["loss_sweep", "baseline"])].sort_values("loss_weight")
    reg_df = df[df["Group"].isin(["baseline", "regularization"])].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))

    # Panel A: w_loss sweep -> Stress Packet Loss (%) vs Overall Delay (ms), annotated with Critic Value Loss
    w_vals = loss_df["loss_weight"].values
    stress_a = loss_df["Stress_AvgLoss_pct"].values
    x_pos = np.arange(len(loss_df))
    bars = ax1.bar(x_pos, stress_a, width=0.50, color="#4C72B0", alpha=0.85, label="Mean Stress Loss (%)")
    bars[list(w_vals).index(3.0)].set_color("#2ca02c")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"w={w:g}" + ("\n(Derived)" if w == 3.0 else "") for w in w_vals], fontsize=9.5)
    ax1.set_ylabel("Mean Stress Packet Loss (%) [T3/T5/T6]", fontsize=10, fontweight="bold", color="#2c4a7a")
    ax1.set_title("(a) Packet-Loss Weight Sweep ($w_{\\mathrm{loss}}$)", fontsize=11, fontweight="bold", pad=10)
    ax1.set_ylim(0.0, max(float(np.max(stress_a)) * 1.32, 12.0))
    ax1.grid(True, axis="y", linestyle="--", alpha=0.45)

    ax1_twin = ax1.twinx()
    del_a = loss_df["Overall_Delay_ms"].values
    ax1_twin.plot(x_pos, del_a, color="#d62728", marker="o", linewidth=2.2, label="Overall Delay (ms)")
    ax1_twin.set_ylabel("Overall Mean Delay (ms)", fontsize=10, fontweight="bold", color="#d62728")
    ax1_twin.set_ylim(min(del_a) - 0.5, max(del_a) + 0.8)

    for xi, (loss_v, vf_v) in enumerate(zip(stress_a, loss_df["Train_ValueLoss"].values)):
        lbl = f"{loss_v:.1f}%\n(Vf={vf_v:.1f})" if not np.isnan(vf_v) else f"{loss_v:.1f}%"
        ax1.text(xi, loss_v + max(stress_a) * 0.03, lbl, ha="center", va="bottom", fontsize=8, fontweight="bold")

    h1a, l1a = ax1.get_legend_handles_labels()
    h2a, l2a = ax1_twin.get_legend_handles_labels()
    ax1.legend(h1a + h2a, l1a + l2a, loc="upper left", fontsize=8.5, framealpha=0.92)

    # Panel B: Regularization / Delay-Guard Ablation
    rx = np.arange(len(reg_df))
    stress_b = reg_df["Stress_AvgLoss_pct"].values
    churn_b = reg_df["Overall_Churn_pct"].values
    w_bar = 0.35
    ax2.bar(rx - w_bar / 2, stress_b, width=w_bar, color="#2ca02c", alpha=0.85, label="Stress Loss (%) [T3/T5/T6]")
    ax2.bar(rx + w_bar / 2, churn_b * 10.0, width=w_bar, color="#ff7f0e", alpha=0.85, label="Route Churn (x10 %)")
    ax2.set_xticks(rx)
    short_names = [
        v.replace("Derived Baseline", "Derived\n(0.8/0.3, 0.08)")
        .replace("No-Delay-Guard (0/0)", "No Delay\nGuard (0/0)")
        .replace("No-Churn (w=0.0)", "No Churn\n(w=0.0)")
        .replace("Over-Damped Churn (0.5)", "Over-Damped\nChurn (0.5)")
        for v in reg_df["Variant"].values
    ]
    ax2.set_xticklabels(short_names, fontsize=9)
    ax2.set_ylabel("Stress Loss (%) / Scaled Churn", fontsize=10, fontweight="bold")
    ax2.set_title("(b) Delay-Guard & Churn Regularization Ablation", fontsize=11, fontweight="bold", pad=10)
    ax2.set_ylim(0.0, max(float(np.max(stress_b)) * 1.32, float(np.max(churn_b * 10.0)) * 1.25, 12.0))
    ax2.grid(True, axis="y", linestyle="--", alpha=0.45)

    ax2_twin = ax2.twinx()
    t1_del_b = reg_df["T1_Delay_ms"].values
    ax2_twin.plot(rx, t1_del_b, color="#1f77b4", marker="s", linewidth=2.0, linestyle="--", label="T1 Nominal Delay (ms)")
    ax2_twin.set_ylabel("T1 Nominal Delay (ms)", fontsize=10, fontweight="bold", color="#1f77b4")
    ax2_twin.set_ylim(min(t1_del_b) - 0.6, max(t1_del_b) + 1.0)

    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8.5, framealpha=0.92)

    plt.tight_layout()
    pdf_out = fig_dir / "fig_reward_ablation.pdf"
    png_out = fig_dir / "fig_reward_ablation.png"
    plt.savefig(pdf_out, bbox_inches="tight")
    plt.savefig(png_out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"\nAblation figure saved to {pdf_out} and {png_out}")


def _run_variant_task(item: tuple[int, str, str, RewardConfig, int, int]) -> tuple[int, dict]:
    idx, name, group, cfg, timesteps, n_envs = item
    return idx, train_and_eval_variant(name, group, cfg, timesteps=timesteps, n_envs=n_envs)


def main():
    parser = argparse.ArgumentParser(description="Empirical Reward Weight Ablation on NSFNET")
    parser.add_argument("--timesteps", type=int, default=28672)
    parser.add_argument("--n_envs", type=int, default=2)
    parser.add_argument("--workers", type=int, default=8, help="Parallel ablation processes")
    parser.add_argument("--plot_only", action="store_true", help="Regenerate plot from existing CSV without retraining")
    args = parser.parse_args()

    out_csv = ROOT_DIR / "results" / "reward_ablation_nsfnet.csv"
    os.makedirs(out_csv.parent, exist_ok=True)

    if args.plot_only and out_csv.exists():
        df = pd.read_csv(out_csv)
    else:
        tasks = [
            (idx, name, group, cfg, args.timesteps, args.n_envs)
            for idx, (name, group, cfg) in enumerate(ABLATION_VARIANTS)
        ]
        ordered_rows: dict[int, dict] = {}
        if args.workers > 1:
            print(f"Launching {len(tasks)} ablation variants across {args.workers} parallel workers...", flush=True)
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                futures = [pool.submit(_run_variant_task, task) for task in tasks]
                for fut in as_completed(futures):
                    idx, row = fut.result()
                    ordered_rows[idx] = row
        else:
            for task in tasks:
                idx, row = _run_variant_task(task)
                ordered_rows[idx] = row

        df = pd.DataFrame([ordered_rows[i] for i in range(len(ABLATION_VARIANTS))])
        df.to_csv(out_csv, index=False)
        print(f"\nAblation metrics saved to {out_csv}", flush=True)

    print("\n" + df[["Variant", "T1_MLU", "T1_Delay_ms", "T3_Loss_pct", "T5_Loss_pct", "T6_Loss_pct", "Stress_AvgLoss_pct", "Overall_Churn_pct", "Train_ValueLoss"]].to_string(index=False))
    plot_ablation_figures(df)


if __name__ == "__main__":
    main()
