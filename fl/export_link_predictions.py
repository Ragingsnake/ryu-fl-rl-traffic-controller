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
import torch

from fl.data_utils import resolve_dataset_dir
from fl.model import create_model

SEQUENCE_LENGTH = 12
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
RAW_TRAIN_NORM_RATIO = 0.80

BASE_DELAY_MS = 5.0
MAX_QUEUEING_DELAY_MS = 50.0
LOSS_THRESHOLD = 0.8
MAX_PACKET_LOSS = 0.05
EPSILON = 1e-8

CLIENT_RANGES = {
    "GEANT": {1: (1, 7), 2: (8, 15), 3: (16, 23)},
    "ABILENE": {1: (1, 4), 2: (5, 8), 3: (9, 12)},
    "NSFNET": {1: (1, 5), 2: (6, 10), 3: (11, 14)},
}

TOPOLOGY_FILES = {
    "GEANT": PROJECT_ROOT / "topology" / "geant_topology.py",
    "ABILENE": PROJECT_ROOT / "topology" / "abilene_topology.py",
    "NSFNET": PROJECT_ROOT / "topology" / "nsfnet_topology.py",
}

DEFAULT_RAW_CSVS = {
    "GEANT": PROJECT_ROOT.parent / "Dataset" / "GEANT-OD_pair.csv",
    "ABILENE": PROJECT_ROOT.parent / "Dataset" / "Abilene-OD_pair.csv",
    "NSFNET": PROJECT_ROOT.parent / "Dataset" / "NSFNET-OD_pair.csv",
}

CSV_COLUMNS = [
    "time",
    "link_id",
    "src_host",
    "dst_host",
    "load_mbps",
    "capacity_mbps",
    "U_utilization",
    "B_available_mbps",
    "D_delay_ms",
    "L_packet_loss",
]


def load_topology_definition(topology_name: str) -> tuple[dict[int, str], list[tuple[int, int]]]:
    """Read ROUTERS and LINKS from topology/*.py without importing mininet."""
    topo_key = topology_name.upper()
    if topo_key not in TOPOLOGY_FILES:
        raise ValueError(f"Unsupported topology: {topology_name}")

    topo_path = TOPOLOGY_FILES[topo_key]
    if not topo_path.exists():
        raise FileNotFoundError(f"Topology file not found: {topo_path}")

    tree = ast.parse(topo_path.read_text(encoding="utf-8"), filename=str(topo_path))
    routers = None
    links = None

    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == "ROUTERS":
                routers = ast.literal_eval(node.value)
            elif name == "LINKS":
                links = ast.literal_eval(node.value)

    if routers is None or links is None:
        raise ValueError(f"Could not extract ROUTERS/LINKS from {topo_path}")

    return routers, [(int(u), int(v)) for u, v in links]


def build_routing_graph(routers: dict[int, str], links: list[tuple[int, int]]) -> nx.Graph:
    """Build undirected OSPF/shortest-path graph from physical router links."""
    graph = nx.Graph()
    for router_id in routers:
        graph.add_node(int(router_id))
    for u, v in links:
        graph.add_edge(int(u), int(v))
    return graph


def precompute_shortest_paths(
    graph: nx.Graph,
    num_od_nodes: int,
) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """Precompute shortest-path edge sequences for each 0-indexed OD pair (src, dst)."""
    num_routers = graph.number_of_nodes()
    paths: dict[tuple[int, int], list[tuple[int, int]]] = {}

    # When dataset has 12 nodes (e.g. Abilene OD_1..12) and Mininet has 11 routers (r0..r10),
    # collapse the 12th PoP (node 11, SUNN) onto Sunnyvale (router 1) so no traffic is dropped.
    def to_router(node_idx: int) -> int:
        if node_idx < num_routers:
            return node_idx
        return 1 if num_routers > 1 else 0

    all_sp = dict(nx.all_pairs_shortest_path(graph))
    for src in range(num_od_nodes):
        r_src = to_router(src)
        for dst in range(num_od_nodes):
            r_dst = to_router(dst)
            if r_src == r_dst:
                continue
            node_path = all_sp.get(r_src, {}).get(r_dst)
            if not node_path or len(node_path) < 2:
                continue
            paths[(src, dst)] = [(node_path[k], node_path[k + 1]) for k in range(len(node_path) - 1)]

    return paths


def load_raw_reference(
    raw_csv: Path | None,
    num_od_nodes: int,
) -> tuple[np.ndarray | None, list[str] | None]:
    """Load OD max_values (from first 80% of raw CSV) and full timestamp list."""
    if raw_csv is None or not raw_csv.exists():
        return None, None

    df = pd.read_csv(raw_csv)
    if "time" not in df.columns:
        return None, None

    times = df["time"].astype(str).str.strip().tolist()
    od_cols = [f"OD_{i}-{j}" for i in range(1, num_od_nodes + 1) for j in range(1, num_od_nodes + 1)]
    if not all(col in df.columns for col in od_cols):
        return None, times

    train_end = max(1, int(len(df) * RAW_TRAIN_NORM_RATIO))
    max_values = df.iloc[:train_end][od_cols].to_numpy(dtype=np.float64).max(axis=0)
    max_values = np.maximum(max_values, EPSILON)
    return max_values, times


def resolve_sample_timestamps(
    raw_times: list[str] | None,
    split: str,
    split_offsets: dict[str, int],
    indices: list[int],
    override_time: str | None = None,
) -> list[str]:
    """Map sliding-window sample indices in train/val/test split back to real timestamps."""
    if override_time is not None and len(indices) == 1:
        return [override_time]

    if raw_times is None:
        return [f"{split}_{idx}" for idx in indices]

    split_offset = split_offsets[split]
    resolved = []
    for idx in indices:
        raw_row = split_offset + idx + SEQUENCE_LENGTH
        if 0 <= raw_row < len(raw_times):
            resolved.append(raw_times[raw_row])
        else:
            resolved.append(f"{split}_{idx}")
    return resolved


def predict_client_tm(
    model: torch.nn.Module,
    x_data: np.ndarray,
    num_od: int,
    device: torch.device,
    batch_size: int = 128,
) -> np.ndarray:
    """Run Global LSTM on x_data and extract predicted normalized TM block."""
    preds = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(x_data), batch_size):
            batch = torch.as_tensor(x_data[start : start + batch_size], dtype=torch.float32, device=device)
            out = model(batch).cpu().numpy()
            preds.append(out[:, :num_od])
    tm_pred = np.concatenate(preds, axis=0)
    return np.clip(tm_pred, 0.0, 1.0)


def merge_client_tms(
    client_preds: dict[int, np.ndarray],
    topology_name: str,
    num_od_nodes: int,
) -> np.ndarray:
    """Combine per-client OD predictions according to each client's owned src_node range."""
    topo_key = topology_name.upper()
    ranges = CLIENT_RANGES[topo_key]
    sample_count = next(iter(client_preds.values())).shape[0]
    merged = np.zeros((sample_count, num_od_nodes * num_od_nodes), dtype=np.float64)

    for client_id, pred in client_preds.items():
        if client_id not in ranges:
            continue
        start_node, end_node = ranges[client_id]
        start_idx = (start_node - 1) * num_od_nodes
        end_idx = end_node * num_od_nodes
        merged[:, start_idx:end_idx] = pred[:, start_idx:end_idx]

    return merged


def compute_directional_link_loads(
    tm_mbps: np.ndarray,
    paths: dict[tuple[int, int], list[tuple[int, int]]],
    num_od_nodes: int,
) -> dict[tuple[int, int], float]:
    """Route a single (num_od_nodes*num_od_nodes,) OD vector onto directed edges."""
    loads: dict[tuple[int, int], float] = {}
    for (src, dst), edge_seq in paths.items():
        demand = float(tm_mbps[src * num_od_nodes + dst])
        if demand <= 0.0:
            continue
        for u, v in edge_seq:
            loads[(u, v)] = loads.get((u, v), 0.0) + demand
    return loads


def compute_link_qos(
    load_mbps: float,
    capacity_mbps: float,
) -> tuple[float, float, float, float]:
    """Compute U_utilization, B_available_mbps, D_delay_ms, L_packet_loss from link load."""
    utilization = float(np.clip(load_mbps / max(capacity_mbps, EPSILON), 0.0, 1.0))
    available_mbps = float(max(capacity_mbps - load_mbps, 0.0))

    queueing_delay = MAX_QUEUEING_DELAY_MS * utilization / (1.0 - utilization + EPSILON)
    delay_ms = float(np.clip(BASE_DELAY_MS + queueing_delay, BASE_DELAY_MS, BASE_DELAY_MS + 500.0))

    if utilization > LOSS_THRESHOLD:
        loss_ratio = ((utilization - LOSS_THRESHOLD) / (1.0 - LOSS_THRESHOLD)) * MAX_PACKET_LOSS
    else:
        loss_ratio = 0.0
    packet_loss = float(np.clip(loss_ratio, 0.0, MAX_PACKET_LOSS))

    return utilization, available_mbps, delay_ms, packet_loss


def calibrate_scale_factor(
    ref_tm_mbps_candidates: np.ndarray,
    paths: dict[tuple[int, int], list[tuple[int, int]]],
    links: list[tuple[int, int]],
    num_od_nodes: int,
    capacity_mbps: float,
    target_peak_util: float,
) -> float:
    """Scale raw OD traffic so peak link utilization matches target_peak_util * capacity_mbps."""
    sample_step = max(1, len(ref_tm_mbps_candidates) // 50)
    peak_link_load = 0.0

    for row in ref_tm_mbps_candidates[::sample_step]:
        dir_loads = compute_directional_link_loads(row, paths, num_od_nodes)
        for u, v in links:
            link_load = max(dir_loads.get((u, v), 0.0), dir_loads.get((v, u), 0.0))
            if link_load > peak_link_load:
                peak_link_load = link_load

    if peak_link_load <= EPSILON:
        return 1.0
    return (target_peak_util * capacity_mbps) / peak_link_load


def export_link_predictions(
    topology: str = "geant",
    model_path: Path | None = None,
    data_dir: Path | None = None,
    raw_csv: Path | None = None,
    output_csv: Path | None = None,
    split: str = "test",
    mode: str = "latest",
    capacity_mbps: float = 100.0,
    traffic_scale: float | None = None,
    target_peak_util: float = 0.85,
    directed: bool = False,
    prediction_time: str | None = None,
) -> Path:
    topo_key = topology.upper()
    topo_lower = topology.lower()

    data_root = resolve_dataset_dir(data_dir or (PROJECT_ROOT / "data"), topo_key)
    if model_path is None:
        model_path = PROJECT_ROOT / "models" / f"fl_global_model_{topo_lower}_fedadam.pt"
    if not model_path.is_absolute():
        model_path = PROJECT_ROOT / model_path
    if not model_path.exists():
        raise FileNotFoundError(f"FL model checkpoint not found: {model_path}")

    if raw_csv is None:
        raw_csv = DEFAULT_RAW_CSVS.get(topo_key)
    if output_csv is None:
        output_csv = PROJECT_ROOT / "results" / "predictions" / topo_key / "predicted_link_metrics.csv"
    if not output_csv.is_absolute():
        output_csv = PROJECT_ROOT / output_csv

    routers, links = load_topology_definition(topo_key)
    graph = build_routing_graph(routers, links)

    x_key = f"x_{split}"
    y_key = f"y_{split}"

    client_arrays: dict[int, tuple[np.ndarray, int, int]] = {}
    split_offsets: dict[str, int] = {"train": 0, "val": 0, "test": 0}
    for client_id in (1, 2, 3):
        npz_path = data_root / f"client_{client_id}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"Client dataset not found: {npz_path}")
        with np.load(npz_path) as data:
            x_split = data[x_key].astype(np.float32)
            y_split = data[y_key].astype(np.float32)
            if client_id == 1:
                train_len = len(data["x_train"])
                val_len = len(data["x_val"])
                split_offsets = {
                    "train": 0,
                    "val": train_len,
                    "test": train_len + val_len,
                }
        client_arrays[client_id] = (x_split, x_split.shape[-1], y_split.shape[-1])

    f_in = client_arrays[1][1]
    f_out = client_arrays[1][2]
    num_od = f_in
    num_od_nodes = int(round(np.sqrt(num_od)))
    if num_od_nodes * num_od_nodes != num_od:
        raise ValueError(f"Expected square OD matrix size, got f_in={f_in}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = create_model(f_in=f_in, f_out=f_out).to(device)
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    # model.load_state_dict(state_dict, strict=True)
    print("\n========== CHECKPOINT INFO ==========")

    for key, value in state_dict.items():
        print(key, tuple(value.shape))

    print("\n========== CURRENT MODEL INFO ==========")

    for key, value in model.state_dict().items():
        print(key, tuple(value.shape))

    print("======================================")
    model.eval()

    sample_count = client_arrays[1][0].shape[0]
    if mode == "latest":
        selected_indices = [sample_count - 1]
    elif mode == "all":
        selected_indices = list(range(sample_count))
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    client_preds: dict[int, np.ndarray] = {}
    for client_id, (x_split, c_in, c_out) in client_arrays.items():
        if c_in != f_in or c_out != f_out:
            raise ValueError(f"Client {client_id} dimension mismatch: ({c_in}, {c_out}) vs ({f_in}, {f_out})")
        x_subset = x_split[selected_indices]
        client_preds[client_id] = predict_client_tm(model, x_subset, num_od=num_od, device=device)

    merged_tm_norm = merge_client_tms(client_preds, topo_key, num_od_nodes)
    max_values, raw_times = load_raw_reference(raw_csv, num_od_nodes)

    if max_values is not None:
        tm_raw = merged_tm_norm * max_values[None, :]
    else:
        tm_raw = merged_tm_norm

    paths = precompute_shortest_paths(graph, num_od_nodes)

    if traffic_scale is not None:
        scale_factor = float(traffic_scale)
    else:
        # Calibrate using full split predictions (or true split TM if single sample) so scale is stable
        if mode == "latest":
            full_preds = {
                cid: predict_client_tm(model, arr[0], num_od=num_od, device=device)
                for cid, arr in client_arrays.items()
            }
            ref_norm = merge_client_tms(full_preds, topo_key, num_od_nodes)
            ref_raw = ref_norm * max_values[None, :] if max_values is not None else ref_norm
        else:
            ref_raw = tm_raw
        scale_factor = calibrate_scale_factor(
            ref_tm_mbps_candidates=ref_raw,
            paths=paths,
            links=links,
            num_od_nodes=num_od_nodes,
            capacity_mbps=capacity_mbps,
            target_peak_util=target_peak_util,
        )

    tm_mbps_all = tm_raw * scale_factor
    timestamps = resolve_sample_timestamps(
        raw_times=raw_times,
        split=split,
        split_offsets=split_offsets,
        indices=selected_indices,
        override_time=prediction_time,
    )

    records = []
    for row_idx, time_label in enumerate(timestamps):
        dir_loads = compute_directional_link_loads(tm_mbps_all[row_idx], paths, num_od_nodes)
        link_pairs = [(u, v) for u, v in links] + ([(v, u) for u, v in links] if directed else [])

        for u, v in link_pairs:
            if directed:
                load_mbps = dir_loads.get((u, v), 0.0)
            else:
                load_mbps = max(dir_loads.get((u, v), 0.0), dir_loads.get((v, u), 0.0))

            u_util, b_avail, delay_ms, loss_ratio = compute_link_qos(load_mbps, capacity_mbps)
            records.append(
                {
                    "time": time_label,
                    "link_id": f"r{u}-r{v}",
                    "src_host": f"h{u}",
                    "dst_host": f"h{v}",
                    "load_mbps": round(load_mbps, 6),
                    "capacity_mbps": float(capacity_mbps),
                    "U_utilization": round(u_util, 6),
                    "B_available_mbps": round(b_avail, 6),
                    "D_delay_ms": round(delay_ms, 6),
                    "L_packet_loss": round(loss_ratio, 8),
                }
            )

    df_out = pd.DataFrame(records, columns=CSV_COLUMNS)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_csv.with_suffix(".csv.tmp")
    df_out.to_csv(tmp_path, index=False)
    tmp_path.replace(output_csv)

    print(f"[FL Link Export] Topology      : {topo_key}")
    print(f"[FL Link Export] Model         : {model_path}")
    print(f"[FL Link Export] Mode / Split  : {mode} / {split}")
    print(f"[FL Link Export] Capacity      : {capacity_mbps} Mbps")
    print(f"[FL Link Export] Scale factor  : {scale_factor:.8g}")
    print(f"[FL Link Export] Links exported: {len(link_pairs)} per timestamp")
    print(f"[FL Link Export] Rows written  : {len(df_out)}")
    print(f"[FL Link Export] Output CSV    : {output_csv}")
    return output_csv


def main():
    parser = argparse.ArgumentParser(
        description="Export link-level SDN metrics from a trained Global FL model."
    )
    parser.add_argument(
        "--topology",
        type=str,
        default="geant",
        choices=["geant", "abilene", "nsfnet"],
        help="Target network topology",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to Global FL checkpoint (.pt)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=None,
        help="Root directory containing GEANT/ or Abilene/ client_*.npz",
    )
    parser.add_argument(
        "--raw_csv",
        type=str,
        default=None,
        help="Raw OD CSV path for timestamps and OD max_values",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Output CSV path",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["train", "val", "test"],
        help="Dataset split to run inference on",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="latest",
        choices=["latest", "all"],
        help="Export only the latest window ('latest') or all windows in split ('all')",
    )
    parser.add_argument(
        "--capacity_mbps",
        type=float,
        default=100.0,
        help="Physical link capacity in Mbps (default: 100.0)",
    )
    parser.add_argument(
        "--traffic_scale",
        type=float,
        default=None,
        help="Optional explicit multiplier from raw OD units to Mbps (overrides auto calibration)",
    )
    parser.add_argument(
        "--target_peak_util",
        type=float,
        default=0.85,
        help="Target peak link utilization used when auto-calibrating scale (default: 0.85)",
    )
    parser.add_argument(
        "--directed",
        action="store_true",
        help="Emit both directions (r{u}-r{v} and r{v}-r{u}) instead of 1 row per physical link",
    )
    parser.add_argument(
        "--prediction_time",
        type=str,
        default=None,
        help="Override timestamp string when --mode latest",
    )

    args = parser.parse_args()

    export_link_predictions(
        topology=args.topology,
        model_path=Path(args.model_path) if args.model_path else None,
        data_dir=Path(args.data_dir) if args.data_dir else None,
        raw_csv=Path(args.raw_csv) if args.raw_csv else None,
        output_csv=Path(args.output_csv) if args.output_csv else None,
        split=args.split,
        mode=args.mode,
        capacity_mbps=args.capacity_mbps,
        traffic_scale=args.traffic_scale,
        target_peak_util=args.target_peak_util,
        directed=args.directed,
        prediction_time=args.prediction_time,
    )


if __name__ == "__main__":
    main()
