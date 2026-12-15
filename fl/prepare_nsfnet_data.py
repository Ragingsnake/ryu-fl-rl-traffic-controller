from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import networkx as nx
import numpy as np
import pandas as pd

SEQUENCE_LENGTH = 12
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
CAPACITY_NORM = 0.8
BASE_DELAY_MS = 5.0
MAX_QUEUEING_DELAY_MS = 50.0
LOSS_THRESHOLD = 0.8
MAX_PACKET_LOSS = 0.05
EPSILON = 1e-8

NSFNET_CLIENT_RANGES = {
    1: (1, 5),
    2: (6, 10),
    3: (11, 14),
}


def load_nsfnet_topology() -> tuple[dict[int, str], list[tuple[int, int]]]:
    topo_file = PROJECT_ROOT / "topology" / "nsfnet_topology.py"
    tree = ast.parse(topo_file.read_text(encoding="utf-8"), filename=str(topo_file))
    routers, links = None, None
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "ROUTERS":
                routers = ast.literal_eval(node.value)
            elif node.targets[0].id == "LINKS":
                links = ast.literal_eval(node.value)
    if routers is None or links is None:
        raise ValueError(f"Failed to parse ROUTERS/LINKS from {topo_file}")
    return {int(k): str(v) for k, v in routers.items()}, [(int(u), int(v)) for u, v in links]


def compute_od_labels(tm_norm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    u = np.clip(tm_norm / CAPACITY_NORM, 0.0, 1.0)
    b = np.maximum(CAPACITY_NORM - tm_norm, 0.0)
    d = np.clip(
        BASE_DELAY_MS + MAX_QUEUEING_DELAY_MS * u / (1.0 - u + EPSILON),
        BASE_DELAY_MS,
        BASE_DELAY_MS + 500.0,
    )
    loss = np.where(
        u > LOSS_THRESHOLD,
        ((u - LOSS_THRESHOLD) / (1.0 - LOSS_THRESHOLD)) * MAX_PACKET_LOSS,
        0.0,
    )
    loss = np.clip(loss, 0.0, MAX_PACKET_LOSS)
    return u.astype(np.float32), b.astype(np.float32), d.astype(np.float32), loss.astype(np.float32)


def generate_nsfnet_datasets(
    num_timesteps: int = 1200,
    capacity_mbps: float = 100.0,
    target_peak_util: float = 0.85,
    seed: int = 42,
    raw_csv_out: Path | None = None,
    fl_data_dir: Path | None = None,
) -> tuple[Path, Path]:
    """Generate realistic diurnal Gravity-model OD traces & 3 FL client NPZ files for 14-node NSFNET."""
    routers, links = load_nsfnet_topology()
    num_nodes = len(routers)
    num_od = num_nodes * num_nodes

    rng = np.random.default_rng(seed)
    graph = nx.Graph()
    for r in routers:
        graph.add_node(r)
    for u, v in links:
        graph.add_edge(u, v)

    # Node weights (metropolitan population weights across 14 NSFNET PoPs)
    weights = np.array([4.0, 7.0, 3.5, 1.8, 2.9, 1.5, 6.8, 3.0, 4.2, 5.9, 2.5, 1.4, 5.5, 8.5], dtype=np.float64)
    if len(weights) != num_nodes:
        weights = rng.uniform(1.5, 8.0, size=num_nodes)

    hop_dist = dict(nx.all_pairs_shortest_path_length(graph))
    gravity = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    for i in range(num_nodes):
        for j in range(num_nodes):
            if i != j:
                d = max(1, hop_dist[i][j])
                gravity[i, j] = (weights[i] * weights[j]) / (d ** 1.3)

    # Modulate with daily (288 steps @ 5-min) + weekly wave + log-normal burstiness
    t = np.arange(num_timesteps, dtype=np.float64)[:, None, None]
    phase = rng.uniform(0, 2 * np.pi, size=(1, num_nodes, num_nodes))
    diurnal = 1.0 + 0.45 * np.sin(2 * np.pi * t / 288.0 + phase) + 0.15 * np.sin(2 * np.pi * t / 144.0)
    noise = rng.lognormal(mean=0.0, sigma=0.18, size=(num_timesteps, num_nodes, num_nodes))
    tm_series = np.maximum(gravity[None, :, :] * diurnal * noise, 0.0)
    for i in range(num_nodes):
        tm_series[:, i, i] = 0.0

    # Calibrate to target_peak_util * capacity_mbps under shortest-path routing
    all_sp = dict(nx.all_pairs_shortest_path(graph))
    sp_edges = {
        (u, v): [(all_sp[u][v][k], all_sp[u][v][k + 1]) for k in range(len(all_sp[u][v]) - 1)]
        for u in range(num_nodes)
        for v in range(num_nodes)
        if u != v
    }

    peak_loads = []
    for mat in tm_series[:: max(1, num_timesteps // 100)]:
        loads: dict[tuple[int, int], float] = {}
        for (u, v), es in sp_edges.items():
            val = float(mat[u, v])
            for a, b in es:
                loads[(a, b)] = loads.get((a, b), 0.0) + val
        if loads:
            peak_loads.append(max(loads.values()))

    p95 = float(np.percentile(peak_loads, 95)) if peak_loads else 1.0
    scale = (target_peak_util * capacity_mbps) / max(p95, EPSILON)
    tm_mbps = (tm_series * scale).astype(np.float32)  # (T, 14, 14) in Mbps

    start_ts = pd.Timestamp("2026-01-01 00:00:00")
    timestamps = [(start_ts + pd.Timedelta(minutes=5 * k)).strftime("%Y-%m-%d-%H-%M") for k in range(num_timesteps)]

    raw_csv_path = raw_csv_out or (PROJECT_ROOT.parent / "Dataset" / "NSFNET-OD_pair.csv")
    raw_csv_path.parent.mkdir(parents=True, exist_ok=True)
    od_cols = [f"OD_{i}-{j}" for i in range(1, num_nodes + 1) for j in range(1, num_nodes + 1)]
    flat_tm = tm_mbps.reshape(num_timesteps, num_od)
    df_raw = pd.DataFrame(flat_tm, columns=od_cols)
    df_raw.insert(0, "time", timestamps)
    df_raw.to_csv(raw_csv_path, index=False)
    print(f"[NSFNET Data] Saved raw OD CSV: {raw_csv_path} ({num_timesteps} rows, {num_od} OD pairs)")

    # Normalize per OD using first 80% max (matching split_od_clients.py)
    norm_train_end = max(1, int(num_timesteps * 0.80))
    max_vals = np.maximum(flat_tm[:norm_train_end].max(axis=0), EPSILON)
    tm_norm_all = np.clip(flat_tm / max_vals[None, :], 0.0, 1.0).astype(np.float32)

    out_dir = (fl_data_dir or (PROJECT_ROOT / "data")) / "NSFNET"
    out_dir.mkdir(parents=True, exist_ok=True)

    total_seq = num_timesteps - SEQUENCE_LENGTH
    train_end = int(total_seq * TRAIN_RATIO)
    val_end = int(total_seq * (TRAIN_RATIO + VAL_RATIO))

    for client_id, (s_node, e_node) in NSFNET_CLIENT_RANGES.items():
        mask = np.zeros(num_od, dtype=np.float32)
        mask[(s_node - 1) * num_nodes : e_node * num_nodes] = 1.0

        x_mat = tm_norm_all * mask[None, :]
        u_mat, b_mat, d_mat, l_mat = compute_od_labels(x_mat)
        # Zero out non-owned OD pairs across all 5 label blocks to match preprocess_traffic.py
        b_mat = b_mat * mask[None, :]
        d_mat = d_mat * mask[None, :]
        l_mat = l_mat * mask[None, :]
        y_mat = np.concatenate([x_mat, u_mat, b_mat, d_mat, l_mat], axis=1)

        X_seq = np.asarray([x_mat[i : i + SEQUENCE_LENGTH] for i in range(total_seq)], dtype=np.float32)
        Y_seq = np.asarray([y_mat[i + SEQUENCE_LENGTH] for i in range(total_seq)], dtype=np.float32)

        npz_path = out_dir / f"client_{client_id}.npz"
        np.savez_compressed(
            npz_path,
            x_train=X_seq[:train_end],
            y_train=Y_seq[:train_end],
            x_val=X_seq[train_end:val_end],
            y_val=Y_seq[train_end:val_end],
            x_test=X_seq[val_end:],
            y_test=Y_seq[val_end:],
        )
        print(f"[NSFNET Data] Saved FL client {client_id}: {npz_path} (X_train={X_seq[:train_end].shape})")

    return raw_csv_path, out_dir


def main():
    parser = argparse.ArgumentParser(description="Generate NSFNET FL client NPZs and raw OD CSV")
    parser.add_argument("--timesteps", type=int, default=1200)
    parser.add_argument("--capacity_mbps", type=float, default=100.0)
    args = parser.parse_args()
    generate_nsfnet_datasets(num_timesteps=args.timesteps, capacity_mbps=args.capacity_mbps)


if __name__ == "__main__":
    main()
