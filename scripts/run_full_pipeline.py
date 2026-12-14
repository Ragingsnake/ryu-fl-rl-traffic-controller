from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def run_step(command: list[str], step_name: str) -> None:
    print(f"\n{'=' * 60}")
    print(f"Starting {step_name}...")
    print(f"Command: {' '.join(command)}")
    print(f"{'=' * 60}\n", flush=True)

    start_time = time.time()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    try:
        subprocess.run(command, check=True, env=env, cwd=str(PROJECT_ROOT))
    except subprocess.CalledProcessError as e:
        print(f"\nError: {step_name} failed with exit code {e.returncode}.", flush=True)
        sys.exit(e.returncode)

    duration = time.time() - start_time
    print(f"\n{step_name} completed in {duration:.2f} seconds.\n", flush=True)


def run_topology_pipeline(
    topology: str,
    strategy: str,
    fl_rounds: int,
    rl_timesteps: int,
    n_envs: int,
    capacity_mbps: float,
    force_prepare: bool = False,
    skip_fl_eval: bool = False,
    managed_only: bool = False,
    fl_model_path_override: Path | None = None,
    rl_model_path_override: Path | None = None,
) -> None:
    topo_lower = topology.lower()
    topo_upper = topology.upper()

    fl_model_path = fl_model_path_override or (PROJECT_ROOT / "models" / f"fl_global_model_{topo_lower}_{strategy}.pt")
    rl_model_path = rl_model_path_override or (PROJECT_ROOT / "models" / f"ppo_agent_{topo_lower}.zip")
    pred_csv_path = PROJECT_ROOT / "results" / "predictions" / topo_upper / "predicted_link_metrics.csv"
    topo_json_path = PROJECT_ROOT / "data" / f"{topo_lower}_topology.json"
    tm_npy_path = PROJECT_ROOT / "data" / "generated" / f"{topo_lower}_traffic_matrices.npy"

    # Step 1: FL Clients local training + FL Server aggregation
    cmd_fl = [
        sys.executable,
        "fl/train_fl.py",
        "--topology",
        topo_lower,
        "--strategy",
        strategy,
        "--rounds",
        str(fl_rounds),
        "--model_save_path",
        str(fl_model_path),
    ]
    run_step(cmd_fl, f"[{topo_upper}] Step 1: FL Client Training & Server Aggregation ({strategy.upper()})")

    # Step 2: Evaluate Global FL Model
    if not skip_fl_eval:
        cmd_eval_fl = [
            sys.executable,
            "fl/evaluate_fl.py",
            "--topology",
            "GEANT" if topo_lower == "geant" else "Abilene",
            "--model_path",
            str(fl_model_path),
        ]
        run_step(cmd_eval_fl, f"[{topo_upper}] Step 2: Evaluate Global FL Model")

    # Step 3: Export link-level FL predictions (10 columns)
    cmd_export_links = [
        sys.executable,
        "fl/export_link_predictions.py",
        "--topology",
        topo_lower,
        "--model_path",
        str(fl_model_path),
        "--capacity_mbps",
        str(capacity_mbps),
        "--output_csv",
        str(pred_csv_path),
    ]
    run_step(cmd_export_links, f"[{topo_upper}] Step 3: Export FL Link Predictions")

    # Step 4: Prepare RL topology JSON + Traffic Matrix .npy from *_od_state.csv (if missing or forced)
    if force_prepare or not topo_json_path.exists() or not tm_npy_path.exists():
        cmd_prepare_rl = [
            sys.executable,
            "rl/prepare_rl_data.py",
            "--topology",
            topo_lower,
            "--capacity_mbps",
            str(capacity_mbps),
        ]
        run_step(cmd_prepare_rl, f"[{topo_upper}] Step 4: Prepare RL Topology & Traffic Matrix")
    else:
        print(
            f"\n[{topo_upper}] Step 4: Skipping RL data prep "
            f"(found {topo_json_path.name} and {tm_npy_path.name}; pass --force_prepare to rebuild)."
        )

    # Step 5: Train RL PPO agent using prepared TM + FL link predictions
    cmd_rl = [
        sys.executable,
        "rl/train_rl.py",
        "--topology",
        topo_lower,
        "--timesteps",
        str(rl_timesteps),
        "--n_envs",
        str(n_envs),
        "--fl_model_path",
        str(fl_model_path),
        "--predicted_metrics",
        str(pred_csv_path),
        "--model_save_path",
        str(rl_model_path),
    ]
    run_step(cmd_rl, f"[{topo_upper}] Step 5: Train RL Agent (PPO)")

    # Step 6: Run RL inference and export host-to-host routing decisions
    cmd_routes = [
        sys.executable,
        "rl/predict_routes.py",
        "--topology",
        topo_lower,
        "--rl_model_path",
        str(rl_model_path),
        "--pred_csv",
        str(pred_csv_path),
    ]
    if not managed_only:
        cmd_routes.append("--include_all_pairs")
    run_step(cmd_routes, f"[{topo_upper}] Step 6: Export RL Routing Decisions")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="End-to-End FL Client/Server -> Link Prediction -> RL Training -> Routing Prediction Pipeline"
    )
    parser.add_argument(
        "--topology",
        type=str,
        default="geant",
        choices=["geant", "abilene", "all"],
        help="Target topology (default: geant)",
    )
    parser.add_argument(
        "--strategy",
        type=str,
        default="fedadam",
        choices=["fedadam", "fedavg"],
        help="FL aggregation strategy (default: fedadam)",
    )
    parser.add_argument("--fl_rounds", type=int, default=20, help="Number of FL rounds (default: 20)")
    parser.add_argument("--rl_timesteps", type=int, default=25000, help="PPO training timesteps (default: 25000)")
    parser.add_argument("--n_envs", type=int, default=4, help="Parallel RL environments (default: 4)")
    parser.add_argument("--capacity_mbps", type=float, default=100.0, help="Link capacity in Mbps (default: 100.0)")
    parser.add_argument("--force_prepare", action="store_true", help="Rebuild RL topology JSON and TM .npy from CSV")
    parser.add_argument("--skip_fl_eval", action="store_true", help="Skip per-OD FL evaluation CSV export")
    parser.add_argument("--managed_only", action="store_true", help="Export only top managed OD pairs in routing CSV")
    parser.add_argument("--fl_model_path", type=str, default=None, help="Optional override path for FL checkpoint")
    parser.add_argument("--rl_model_path", type=str, default=None, help="Optional override path for RL checkpoint")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Quick verification mode (2 FL rounds, 2048 RL timesteps)",
    )
    args = parser.parse_args()

    if not (PROJECT_ROOT / "fl").exists() or not (PROJECT_ROOT / "rl").exists():
        print("Error: Cannot locate fl/ and rl/ directories in project root.")
        sys.exit(1)

    fl_rounds = 2 if args.quick else args.fl_rounds
    rl_timesteps = 2048 if args.quick else args.rl_timesteps

    targets = ["geant", "abilene"] if args.topology == "all" else [args.topology]

    print("=" * 60)
    print("END-TO-END FL -> RL ROUTING PIPELINE")
    print("=" * 60)
    print(f"Topologies    : {', '.join(t.upper() for t in targets)}")
    print(f"FL Strategy   : {args.strategy.upper()} ({fl_rounds} rounds)")
    print(f"RL Timesteps  : {rl_timesteps} ({args.n_envs} envs)")
    print(f"Link Capacity : {args.capacity_mbps} Mbps")
    print(f"Quick Mode    : {args.quick}")
    print("=" * 60, flush=True)

    total_start = time.time()
    for topo in targets:
        run_topology_pipeline(
            topology=topo,
            strategy=args.strategy,
            fl_rounds=fl_rounds,
            rl_timesteps=rl_timesteps,
            n_envs=args.n_envs,
            capacity_mbps=args.capacity_mbps,
            force_prepare=args.force_prepare,
            skip_fl_eval=args.skip_fl_eval,
            managed_only=args.managed_only,
            fl_model_path_override=Path(args.fl_model_path) if args.fl_model_path else None,
            rl_model_path_override=Path(args.rl_model_path) if args.rl_model_path else None,
        )

    total_duration = time.time() - total_start
    print("\n" + "=" * 60)
    print(f"FULL PIPELINE COMPLETED in {total_duration:.2f} seconds.")
    print("=" * 60)


if __name__ == "__main__":
    main()
