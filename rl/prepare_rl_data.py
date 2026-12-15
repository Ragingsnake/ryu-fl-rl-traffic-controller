from __future__ import annotations

import argparse
import ast
import json
import re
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

from fl.data_utils import resolve_dataset_dir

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

DEFAULT_OD_STATE_CSVS = {
    "GEANT": PROJECT_ROOT.parent / "Dataset" / "output" / "geant_od_state.csv",
    "ABILENE": PROJECT_ROOT.parent / "Dataset" / "output" / "abilene_od_state.csv",
    "NSFNET": PROJECT_ROOT.parent / "Dataset" / "output" / "nsfnet_od_state.csv",
}

DEFAULT_WIDE_OD_CSVS = {
    "GEANT": PROJECT_ROOT.parent / "Dataset" / "GEANT-OD_pair.csv",
    "ABILENE": PROJECT_ROOT.parent / "Dataset" / "Abilene-OD_pair.csv",
    "NSFNET": PROJECT_ROOT.parent / "Dataset" / "NSFNET-OD_pair.csv",
}

HOST_RE = re.compile(r"h(\d+)")


def load_topology_from_py(topology_name: str) -> tuple[dict[int, str], list[tuple[int, int]]]:
    topo_key = topology_name.upper()
    topo_path = TOPOLOGY_FILES[topo_key]
    tree = ast.parse(topo_path.read_text(encoding="utf-8"), filename=str(topo_path))
    routers = None
    links = None

    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == "ROUTERS":
                routers = ast.literal_eval(node.value)
            elif node.targets[0].id == "LINKS":
                links = ast.literal_eval(node.value)

    if routers is None or links is None:
        raise ValueError(f"Could not read ROUTERS/LINKS from {topo_path}")

    return {int(k): str(v) for k, v in routers.items()}, [(int(u), int(v)) for u, v in links]


def write_topology_json(
    topology_name: str,
    routers: dict[int, str],
    links: list[tuple[int, int]],
    output_path: Path,
    capacity_mbps: float = 100.0,
    delay_ms: float = 5.0,
) -> Path:
    topo_key = topology_name.upper()
    num_nodes = len(routers)
    if topo_key == "GEANT":
        # 3 geographical domains matching CLIENT_RANGES (1-7, 8-15, 16-23 -> 0-6, 7-14, 15-22)
        def get_domain(nid: int) -> str:
            return "A" if nid <= 6 else ("B" if nid <= 14 else "C")
    elif topo_key == "NSFNET":
        def get_domain(nid: int) -> str:
            return "A" if nid <= 4 else ("B" if nid <= 9 else "C")
    else:
        def get_domain(nid: int) -> str:
            return "A" if nid <= 3 else ("B" if nid <= 7 else "C")

    topo_json = {
        "nodes": [
            {
                "id": nid,
                "label": f"r{nid}",
                "city": routers[nid],
                "domain": get_domain(nid),
            }
            for nid in range(num_nodes)
        ],
        "links": [
            {
                "source": u,
                "target": v,
                "capacity": float(capacity_mbps),
                "delay_ms": float(delay_ms),
            }
            for u, v in links
        ],
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(topo_json, indent=2), encoding="utf-8")
    print(f"[RL Data] Saved topology JSON: {output_path} ({num_nodes} nodes, {len(links)} links)")
    return output_path


def _parse_host_index(host_series: pd.Series, num_routers: int) -> np.ndarray:
    """Convert 1-based host names ('h1'..'hN') to 0-based router indices ('0'..'N-1')."""
    nums = host_series.astype(str).str.extract(r"h(\d+)", expand=False).astype(int).to_numpy() - 1
    # Abilene OD dataset has 12 nodes (h1..h12) while topology has 11 routers (r0..r10).
    # Collapse node 11 (SUNN) onto Sunnyvale (router 1) cleanly.
    if num_routers > 1:
        nums = np.where(nums >= num_routers, 1, nums)
    else:
        nums = np.where(nums >= num_routers, 0, nums)
    return nums


def build_tm_from_od_state(
    od_state_csv: Path,
    routers: dict[int, str],
    links: list[tuple[int, int]],
    capacity_mbps: float = 100.0,
    target_peak_util: float = 0.85,
    max_timesteps: int | None = None,
    chunksize: int = 500_000,
) -> tuple[np.ndarray, list[str], float]:
    """Stream *_od_state.csv into a calibrated (T, N, N) traffic matrix array in Mbps."""
    if not od_state_csv.exists():
        raise FileNotFoundError(f"OD state CSV not found: {od_state_csv}")

    num_routers = len(routers)
    print(f"[RL Data] Reading {od_state_csv.name} in chunks of {chunksize:,}...")

    time_to_idx: dict[str, int] = {}
    times: list[str] = []
    # Collect per-chunk triplets and resize matrix dynamically in blocks
    block_size = 2048
    tm = np.zeros((block_size, num_routers, num_routers), dtype=np.float32)

    for chunk in pd.read_csv(
        od_state_csv,
        usecols=["time", "src_host", "dst_host", "load_mbps"],
        chunksize=chunksize,
    ):
        chunk_times = chunk["time"].astype(str).str.strip().tolist()
        src_idx = _parse_host_index(chunk["src_host"], num_routers)
        dst_idx = _parse_host_index(chunk["dst_host"], num_routers)
        loads = pd.to_numeric(chunk["load_mbps"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float32)

        t_indices = np.empty(len(chunk), dtype=np.int32)
        for i, t_str in enumerate(chunk_times):
            idx = time_to_idx.get(t_str)
            if idx is None:
                if max_timesteps is not None and len(times) >= max_timesteps:
                    idx = -1
                else:
                    idx = len(times)
                    time_to_idx[t_str] = idx
                    times.append(t_str)
                    if idx >= tm.shape[0]:
                        extra = np.zeros((block_size, num_routers, num_routers), dtype=np.float32)
                        tm = np.concatenate([tm, extra], axis=0)
            t_indices[i] = idx

        valid = (t_indices >= 0) & (src_idx != dst_idx)
        if np.any(valid):
            np.add.at(tm, (t_indices[valid], src_idx[valid], dst_idx[valid]), loads[valid])

        if max_timesteps is not None and len(times) >= max_timesteps and t_indices[-1] == -1:
            break

    tm = tm[: len(times)]
    if len(tm) == 0:
        raise ValueError(f"No valid timesteps parsed from {od_state_csv}")

    # Calibrate traffic magnitude to link capacity using 99th percentile shortest-path link load
    # so outliers (e.g., in Abilene traces) do not crush normal traffic to zero.
    graph = nx.Graph()
    for r in routers:
        graph.add_node(r)
    for u, v in links:
        graph.add_edge(u, v)

    all_sp = dict(nx.all_pairs_shortest_path(graph))
    sp_edges: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for u in range(num_routers):
        for v in range(num_routers):
            if u != v and v in all_sp.get(u, {}):
                p = all_sp[u][v]
                sp_edges[(u, v)] = [(p[k], p[k + 1]) for k in range(len(p) - 1)]

    sample_step = max(1, len(tm) // 200)
    sampled_max_loads = []
    for t_mat in tm[::sample_step]:
        edge_loads: dict[tuple[int, int], float] = {}
        for (u, v), e_seq in sp_edges.items():
            d = float(t_mat[u, v])
            if d <= 0.0:
                continue
            for a, b in e_seq:
                edge_loads[(a, b)] = edge_loads.get((a, b), 0.0) + d
        if edge_loads:
            sampled_max_loads.append(max(edge_loads.values()))

    ref_peak = float(np.percentile(sampled_max_loads, 95)) if sampled_max_loads else 1.0
    if ref_peak <= 1e-8:
        scale_factor = 1.0
    else:
        scale_factor = (target_peak_util * capacity_mbps) / ref_peak

    tm = (tm * scale_factor).astype(np.float32)
    print(
        f"[RL Data] Built TM shape={tm.shape}, p95_link_load_before={ref_peak:.4f} Mbps, "
        f"scale={scale_factor:.6g}, target_peak={target_peak_util * capacity_mbps:.1f} Mbps"
    )
    return tm, times, scale_factor


def _calibrate_tm_to_capacity(
    tm: np.ndarray,
    routers: dict[int, str],
    links: list[tuple[int, int]],
    capacity_mbps: float,
    target_peak_util: float,
) -> tuple[np.ndarray, float]:
    num_routers = len(routers)
    for r in range(num_routers):
        tm[:, r, r] = 0.0

    graph = nx.Graph()
    for r in routers:
        graph.add_node(r)
    for u, v in links:
        graph.add_edge(u, v)
    all_sp = dict(nx.all_pairs_shortest_path(graph))
    sp_edges = {
        (u, v): [(all_sp[u][v][k], all_sp[u][v][k + 1]) for k in range(len(all_sp[u][v]) - 1)]
        for u in range(num_routers)
        for v in range(num_routers)
        if u != v and v in all_sp.get(u, {})
    }

    sample_step = max(1, len(tm) // 200)
    sampled_max_loads = []
    for t_mat in tm[::sample_step]:
        edge_loads: dict[tuple[int, int], float] = {}
        for (u, v), e_seq in sp_edges.items():
            d = float(t_mat[u, v])
            if d > 0.0:
                for a, b in e_seq:
                    edge_loads[(a, b)] = edge_loads.get((a, b), 0.0) + d
        if edge_loads:
            sampled_max_loads.append(max(edge_loads.values()))

    ref_peak = float(np.percentile(sampled_max_loads, 95)) if sampled_max_loads else 1.0
    scale_factor = 1.0 if ref_peak <= 1e-8 else (target_peak_util * capacity_mbps) / ref_peak
    return (tm * scale_factor).astype(np.float32), scale_factor


def _collapse_od_grid_to_routers(od_grid: np.ndarray, num_routers: int) -> np.ndarray:
    """Map (T, M, M) OD grid onto (T, num_routers, num_routers), collapsing extra PoPs onto router 1."""
    num_od_nodes = od_grid.shape[1]
    if num_od_nodes == num_routers:
        return od_grid.astype(np.float32)

    tm = np.zeros((od_grid.shape[0], num_routers, num_routers), dtype=np.float32)
    fallback_r = 1 if num_routers > 1 else 0
    for s in range(num_od_nodes):
        rs = s if s < num_routers else fallback_r
        for d in range(num_od_nodes):
            rd = d if d < num_routers else fallback_r
            if rs != rd:
                tm[:, rs, rd] += od_grid[:, s, d]
    return tm


def build_tm_from_wide_od_csv(
    wide_csv: Path,
    routers: dict[int, str],
    links: list[tuple[int, int]],
    capacity_mbps: float = 100.0,
    target_peak_util: float = 0.85,
    max_timesteps: int | None = None,
) -> tuple[np.ndarray, list[str], float]:
    """Load wide OD CSV (time, OD_1-1..OD_M-M) into a calibrated (T, N, N) TM array in Mbps."""
    df = pd.read_csv(wide_csv, nrows=max_timesteps)
    times = df["time"].astype(str).str.strip().tolist()
    od_cols_present = [c for c in df.columns if c.startswith("OD_")]
    num_od_nodes = int(round(np.sqrt(len(od_cols_present))))
    ordered_cols = [f"OD_{i}-{j}" for i in range(1, num_od_nodes + 1) for j in range(1, num_od_nodes + 1)]
    raw_vals = df[ordered_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=np.float32)
    od_grid = raw_vals.reshape(len(df), num_od_nodes, num_od_nodes)
    tm = _collapse_od_grid_to_routers(od_grid, len(routers))
    tm, scale_factor = _calibrate_tm_to_capacity(tm, routers, links, capacity_mbps, target_peak_util)
    print(f"[RL Data] Built TM from wide CSV {wide_csv.name}: shape={tm.shape}, scale={scale_factor:.6g}")
    return tm, times, scale_factor


def build_tm_from_fl_client_npz(
    topology_name: str,
    routers: dict[int, str],
    links: list[tuple[int, int]],
    data_root: Path | None = None,
    capacity_mbps: float = 100.0,
    target_peak_util: float = 0.85,
    max_timesteps: int | None = None,
) -> tuple[np.ndarray, list[str], float]:
    """
    Fallback when external Dataset/*.csv is absent (e.g. on a VM with only repo data/<TOPO>/client_*.npz):
    reconstruct chronological OD traffic matrices directly from the 3 FL client NPZ archives.
    """
    topo_key = topology_name.upper()
    topo_dir = resolve_dataset_dir(data_root or (PROJECT_ROOT / "data"), topo_key)
    ranges = CLIENT_RANGES[topo_key]

    merged_flat: np.ndarray | None = None
    times: list[str] = []
    num_od_nodes = 0

    for cid in (1, 2, 3):
        npz_path = topo_dir / f"client_{cid}.npz"
        if not npz_path.exists():
            raise FileNotFoundError(f"FL client archive not found: {npz_path}")
        with np.load(npz_path) as z:
            x_train = z["x_train"].astype(np.float32)
            num_od = x_train.shape[-1]
            num_od_nodes = int(round(np.sqrt(num_od)))
            y_train_tm = z["y_train"][:, :num_od].astype(np.float32)
            y_val_tm = z["y_val"][:, :num_od].astype(np.float32)
            y_test_tm = z["y_test"][:, :num_od].astype(np.float32)

        client_seq = np.concatenate([x_train[0], y_train_tm, y_val_tm, y_test_tm], axis=0)
        client_seq = np.clip(client_seq, 0.0, 1.0)

        if merged_flat is None:
            merged_flat = np.zeros_like(client_seq)
            times = (
                [f"warmup_{i}" for i in range(len(x_train[0]))]
                + [f"train_{i}" for i in range(len(y_train_tm))]
                + [f"val_{i}" for i in range(len(y_val_tm))]
                + [f"test_{i}" for i in range(len(y_test_tm))]
            )

        s_node, e_node = ranges[cid]
        s_idx = (s_node - 1) * num_od_nodes
        e_idx = e_node * num_od_nodes
        merged_flat[:, s_idx:e_idx] = client_seq[:, s_idx:e_idx]

    assert merged_flat is not None
    if max_timesteps is not None:
        merged_flat = merged_flat[:max_timesteps]
        times = times[:max_timesteps]

    od_grid = merged_flat.reshape(len(merged_flat), num_od_nodes, num_od_nodes)
    tm = _collapse_od_grid_to_routers(od_grid, len(routers))
    tm, scale_factor = _calibrate_tm_to_capacity(tm, routers, links, capacity_mbps, target_peak_util)
    print(
        f"[RL Data] Built TM from repo FL archives ({topo_dir}): "
        f"shape={tm.shape}, scale={scale_factor:.6g}"
    )
    return tm, times, scale_factor


def prepare_topology_data(
    topology: str,
    od_state_csv: Path | None = None,
    capacity_mbps: float = 100.0,
    target_peak_util: float = 0.85,
    max_timesteps: int | None = None,
) -> tuple[Path, Path, Path]:
    topo_key = topology.upper()
    topo_lower = topology.lower()

    routers, links = load_topology_from_py(topo_key)
    topo_json_path = PROJECT_ROOT / "data" / f"{topo_lower}_topology.json"
    tm_npy_path = PROJECT_ROOT / "data" / "generated" / f"{topo_lower}_traffic_matrices.npy"
    times_json_path = PROJECT_ROOT / "data" / "generated" / f"{topo_lower}_timestamps.json"

    write_topology_json(
        topology_name=topo_key,
        routers=routers,
        links=links,
        output_path=topo_json_path,
        capacity_mbps=capacity_mbps,
    )

    csv_path = od_state_csv or DEFAULT_OD_STATE_CSVS[topo_key]
    if csv_path.exists():
        tm, times, _ = build_tm_from_od_state(
            od_state_csv=csv_path,
            routers=routers,
            links=links,
            capacity_mbps=capacity_mbps,
            target_peak_util=target_peak_util,
            max_timesteps=max_timesteps,
        )
    else:
        wide_csv = DEFAULT_WIDE_OD_CSVS[topo_key]
        if not wide_csv.exists() and topo_key == "NSFNET":
            from fl.prepare_nsfnet_data import generate_nsfnet_datasets

            generate_nsfnet_datasets(capacity_mbps=capacity_mbps)
        if wide_csv.exists():
            tm, times, _ = build_tm_from_wide_od_csv(
                wide_csv=wide_csv,
                routers=routers,
                links=links,
                capacity_mbps=capacity_mbps,
                target_peak_util=target_peak_util,
                max_timesteps=max_timesteps,
            )
        else:
            tm, times, _ = build_tm_from_fl_client_npz(
                topology_name=topo_key,
                routers=routers,
                links=links,
                capacity_mbps=capacity_mbps,
                target_peak_util=target_peak_util,
                max_timesteps=max_timesteps,
            )

    tm_npy_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(tm_npy_path, tm)
    if topo_key == "NSFNET":
        np.save(PROJECT_ROOT / "data" / "generated" / "traffic_matrices.npy", tm)
    times_json_path.write_text(json.dumps(times), encoding="utf-8")
    print(f"[RL Data] Saved TM: {tm_npy_path} | Timestamps: {len(times)}")
    return topo_json_path, tm_npy_path, times_json_path


def main():
    parser = argparse.ArgumentParser(description="Prepare topology JSON and traffic_matrices.npy from *_od_state.csv")
    parser.add_argument("--topology", type=str, default="all", choices=["geant", "abilene", "nsfnet", "all"])
    parser.add_argument("--od_state_csv", type=str, default=None, help="Optional path to *_od_state.csv")
    parser.add_argument("--capacity_mbps", type=float, default=100.0)
    parser.add_argument("--target_peak_util", type=float, default=0.85)
    parser.add_argument("--max_timesteps", type=int, default=None)
    args = parser.parse_args()

    targets = ["geant", "abilene", "nsfnet"] if args.topology == "all" else [args.topology]
    for topo in targets:
        prepare_topology_data(
            topology=topo,
            od_state_csv=Path(args.od_state_csv) if args.od_state_csv and args.topology != "all" else None,
            capacity_mbps=args.capacity_mbps,
            target_peak_util=args.target_peak_util,
            max_timesteps=args.max_timesteps,
        )


if __name__ == "__main__":
    main()
