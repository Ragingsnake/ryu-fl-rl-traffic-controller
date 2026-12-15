from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from rl.env import NetworkRoutingEnv

DEFAULTS = {
    "geant": {
        "topo_path": PROJECT_ROOT / "data" / "geant_topology.json",
        "tm_path": PROJECT_ROOT / "data" / "generated" / "geant_traffic_matrices.npy",
        "timestamps_path": PROJECT_ROOT / "data" / "generated" / "geant_timestamps.json",
        "pred_csv": PROJECT_ROOT / "results" / "predictions" / "GEANT" / "predicted_link_metrics.csv",
        "rl_model": PROJECT_ROOT / "models" / "ppo_agent_geant.zip",
        "num_managed": 30,
    },
    "abilene": {
        "topo_path": PROJECT_ROOT / "data" / "abilene_topology.json",
        "tm_path": PROJECT_ROOT / "data" / "generated" / "abilene_traffic_matrices.npy",
        "timestamps_path": PROJECT_ROOT / "data" / "generated" / "abilene_timestamps.json",
        "pred_csv": PROJECT_ROOT / "results" / "predictions" / "ABILENE" / "predicted_link_metrics.csv",
        "rl_model": PROJECT_ROOT / "models" / "ppo_agent_abilene.zip",
        "num_managed": 15,
    },
    "nsfnet": {
        "topo_path": PROJECT_ROOT / "data" / "nsfnet_topology.json",
        "tm_path": PROJECT_ROOT / "data" / "generated" / "nsfnet_traffic_matrices.npy",
        "timestamps_path": PROJECT_ROOT / "data" / "generated" / "nsfnet_timestamps.json",
        "pred_csv": PROJECT_ROOT / "results" / "predictions" / "NSFNET" / "predicted_link_metrics.csv",
        "rl_model": PROJECT_ROOT / "models" / "ppo_agent_nsfnet.zip",
        "num_managed": 20,
    },
}


def compute_link_loads_for_paths(
    env: NetworkRoutingEnv,
    tm_row: np.ndarray,
    managed_actions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute link loads (Mbps) and link utilizations for a given routing assignment."""
    link_loads = np.zeros(env.num_edges, dtype=np.float64)

    for i, (u, v) in enumerate(env.managed_od_pairs):
        path = env.path_table[(u, v)][int(managed_actions[i])]
        demand = float(tm_row[u, v])
        for k in range(len(path) - 1):
            e = (path[k], path[k + 1])
            link_loads[env.edge_to_idx[e]] += demand

    for u, v in env.unmanaged_od_pairs:
        path = env.unmanaged_path_table[(u, v)]
        demand = float(tm_row[u, v])
        for k in range(len(path) - 1):
            e = (path[k], path[k + 1])
            link_loads[env.edge_to_idx[e]] += demand

    capacities = np.array(
        [env.topology[e[0]][e[1]]["capacity"] for e in env.edges],
        dtype=np.float64,
    )
    utils = link_loads / np.maximum(capacities, 1e-8)
    return link_loads, utils


def resolve_time_index(env: NetworkRoutingEnv, target_time: str | None) -> tuple[int, str]:
    """Find the TM index matching predicted_link_metrics.csv timestamp (or use latest)."""
    if env.timestamps:
        if target_time and target_time in env.timestamps:
            idx = env.timestamps.index(target_time)
            return idx, env.timestamps[idx]
        idx = len(env.timestamps) - 1
        return idx, env.timestamps[idx]
    idx = env.dataset_len - 1
    return idx, target_time or f"step_{idx}"


def predict_routes(
    topology: str = "geant",
    topo_path: Path | None = None,
    tm_path: Path | None = None,
    timestamps_path: Path | None = None,
    pred_csv: Path | None = None,
    rl_model_path: Path | None = None,
    num_managed_od: int | None = None,
    output_dir: Path | None = None,
    include_all_pairs: bool = False,
) -> tuple[Path, Path]:
    topo_key = topology.lower()
    cfg = DEFAULTS[topo_key]

    topo_path = topo_path or cfg["topo_path"]
    tm_path = tm_path or cfg["tm_path"]
    timestamps_path = timestamps_path or cfg["timestamps_path"]
    pred_csv = pred_csv or cfg["pred_csv"]
    rl_model_path = rl_model_path or cfg["rl_model"]
    num_managed = num_managed_od or cfg["num_managed"]
    out_dir = output_dir or (PROJECT_ROOT / "results" / "routing")
    out_dir.mkdir(parents=True, exist_ok=True)

    if not rl_model_path.exists():
        raise FileNotFoundError(f"RL model not found: {rl_model_path}. Run rl/train_rl.py first.")

    env = NetworkRoutingEnv(
        topo_path=str(topo_path),
        tm_path=str(tm_path),
        fl_model_path=None,
        num_managed_od=num_managed,
        predicted_metrics_path=str(pred_csv) if pred_csv.exists() else None,
        timestamps_path=str(timestamps_path) if timestamps_path.exists() else None,
    )
    env.reset(seed=42)

    pred_time = None
    pred_delay_map: dict[tuple[int, int], float] = {}
    pred_util_map: dict[tuple[int, int], float] = {}
    if pred_csv.exists():
        df_pred = pd.read_csv(pred_csv)
        if not df_pred.empty:
            pred_time = str(df_pred["time"].iloc[-1]).strip()
            df_latest = df_pred[df_pred["time"].astype(str).str.strip() == pred_time]
            for row in df_latest.itertuples(index=False):
                parts = str(row.link_id).split("-")
                if len(parts) == 2 and parts[0].startswith("r") and parts[1].startswith("r"):
                    u, v = int(parts[0][1:]), int(parts[1][1:])
                    pred_delay_map[(u, v)] = float(row.D_delay_ms)
                    pred_delay_map[(v, u)] = float(row.D_delay_ms)
                    pred_util_map[(u, v)] = float(row.U_utilization)
                    pred_util_map[(v, u)] = float(row.U_utilization)

    time_idx, time_label = resolve_time_index(env, pred_time)
    env.time_index = time_idx

    # Initialize current link utilization from baseline OSPF on current TM
    ospf_actions = np.zeros(env.num_managed, dtype=np.int32)
    tm_row = env.tm_data[time_idx]
    _, ospf_utils = compute_link_loads_for_paths(env, tm_row, ospf_actions)
    env.link_utils = np.clip(ospf_utils, 0.0, 2.0).astype(np.float32)

    obs = env._get_observation()
    agent = PPO.load(
        str(rl_model_path),
        custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0},
    )

    if tuple(obs.shape) != tuple(agent.observation_space.shape):
        raise ValueError(
            f"Observation shape mismatch: env gives {obs.shape}, "
            f"but model {rl_model_path.name} expects {agent.observation_space.shape}. "
            f"Re-train RL with: python rl/train_rl.py --topology {topo_key}"
        )

    action, _ = agent.predict(obs, deterministic=True)
    _, rl_utils = compute_link_loads_for_paths(env, tm_row, action)

    rows = []
    ryu_routes: dict[str, list[int]] = {}
    rerouted_count = 0

    for i, (u, v) in enumerate(env.managed_od_pairs):
        k = int(action[i])
        path = env.path_table[(u, v)][k]
        if k != 0:
            rerouted_count += 1

        path_delay = sum(
            pred_delay_map.get((path[m], path[m + 1]), env.topology[path[m]][path[m + 1]]["delay"])
            for m in range(len(path) - 1)
        )
        max_link_util = max(
            [pred_util_map.get((path[m], path[m + 1]), float(rl_utils[env.edge_to_idx[(path[m], path[m + 1])]]))
             for m in range(len(path) - 1)],
            default=0.0,
        )

        key = f"h{u}->h{v}"
        ryu_routes[key] = [int(n) for n in path]
        rows.append(
            {
                "time": time_label,
                "od_pair": f"OD_{u}-{v}",
                "src_host": f"h{u}",
                "dst_host": f"h{v}",
                "demand_mbps": round(float(tm_row[u, v]), 6),
                "is_managed": True,
                "chosen_path_idx": k,
                "router_path": "->".join(f"r{n}" for n in path),
                "hop_count": max(0, len(path) - 1),
                "estimated_path_delay_ms": round(float(path_delay), 4),
                "max_link_utilization_pred": round(float(max_link_util), 6),
                "status": "rerouted" if k != 0 else "shortest_path",
            }
        )

    if include_all_pairs:
        for u, v in env.unmanaged_od_pairs:
            path = env.unmanaged_path_table[(u, v)]
            if not path:
                continue
            path_delay = sum(
                pred_delay_map.get((path[m], path[m + 1]), env.topology[path[m]][path[m + 1]]["delay"])
                for m in range(len(path) - 1)
            )
            max_link_util = max(
                [pred_util_map.get((path[m], path[m + 1]), float(rl_utils[env.edge_to_idx[(path[m], path[m + 1])]]))
                 for m in range(len(path) - 1)],
                default=0.0,
            )
            key = f"h{u}->h{v}"
            ryu_routes[key] = [int(n) for n in path]
            rows.append(
                {
                    "time": time_label,
                    "od_pair": f"OD_{u}-{v}",
                    "src_host": f"h{u}",
                    "dst_host": f"h{v}",
                    "demand_mbps": round(float(tm_row[u, v]), 6),
                    "is_managed": False,
                    "chosen_path_idx": 0,
                    "router_path": "->".join(f"r{n}" for n in path),
                    "hop_count": max(0, len(path) - 1),
                    "estimated_path_delay_ms": round(float(path_delay), 4),
                    "max_link_utilization_pred": round(float(max_link_util), 6),
                    "status": "ospf_fallback",
                }
            )

    csv_out = out_dir / f"{topo_key}_routing_decisions.csv"
    json_out = out_dir / f"{topo_key}_routing_decisions.json"

    for target in (csv_out, json_out):
        if target.exists():
            try:
                target.unlink()
            except OSError:
                pass

    try:
        pd.DataFrame(rows).to_csv(csv_out, index=False)
    except PermissionError as exc:
        raise PermissionError(
            f"Cannot write to {csv_out} (likely owned by root from an earlier 'sudo' run). "
            f"Fix permissions once with: sudo chown -R $USER:$USER {out_dir.parent}"
        ) from exc

    payload = {
        "topology": topo_key.upper(),
        "time": time_label,
        "ospf_mlu": round(float(np.max(ospf_utils)), 6),
        "rl_mlu": round(float(np.max(rl_utils)), 6),
        "rerouted_managed_od_count": rerouted_count,
        "total_managed_od": env.num_managed,
        "routes": ryu_routes,
        "link_weights": {
            f"r{u}-r{v}": round(float(pred_delay_map.get((u, v), 5.0)), 4)
            for (u, v) in env.edges
            if u < v
        },
    }
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("=" * 64)
    print(f"RL ROUTING DECISIONS ({topo_key.upper()}) @ {time_label}")
    print("=" * 64)
    print(f"Managed OD pairs : {env.num_managed} (Rerouted off Path 0: {rerouted_count})")
    print(f"OSPF MLU         : {np.max(ospf_utils):.4f}")
    print(f"RL   MLU         : {np.max(rl_utils):.4f}")
    print(f"CSV Output       : {csv_out}")
    print(f"JSON Output (Ryu): {json_out}")
    print("-" * 64)
    preview_df = pd.DataFrame(rows).head(10)[
        ["src_host", "dst_host", "demand_mbps", "chosen_path_idx", "router_path", "status"]
    ]
    print(preview_df.to_string(index=False))
    return csv_out, json_out


def main():
    parser = argparse.ArgumentParser(description="Generate RL routing decisions from trained PPO + FL metrics")
    parser.add_argument("--topology", type=str, default="geant", choices=["geant", "abilene", "nsfnet"])
    parser.add_argument("--rl_model_path", type=str, default=None)
    parser.add_argument("--pred_csv", type=str, default=None)
    parser.add_argument("--num_managed_od", type=int, default=None)
    parser.add_argument("--include_all_pairs", action="store_true")
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    predict_routes(
        topology=args.topology,
        rl_model_path=Path(args.rl_model_path) if args.rl_model_path else None,
        pred_csv=Path(args.pred_csv) if args.pred_csv else None,
        num_managed_od=args.num_managed_od,
        include_all_pairs=args.include_all_pairs,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )


if __name__ == "__main__":
    main()
