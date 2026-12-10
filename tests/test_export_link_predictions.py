"""Tests for fl.export_link_predictions."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fl.export_link_predictions import (
    CSV_COLUMNS,
    build_routing_graph,
    compute_directional_link_loads,
    compute_link_qos,
    export_link_predictions,
    load_topology_definition,
    merge_client_tms,
    precompute_shortest_paths,
)
from fl.model import create_model


def test_merge_client_tms_combines_disjoint_sources():
    num_nodes = 12
    c1 = np.full((2, num_nodes * num_nodes), 0.1, dtype=np.float32)
    c2 = np.full((2, num_nodes * num_nodes), 0.2, dtype=np.float32)
    c3 = np.full((2, num_nodes * num_nodes), 0.3, dtype=np.float32)

    merged = merge_client_tms({1: c1, 2: c2, 3: c3}, "abilene", num_nodes)
    assert merged.shape == (2, 144)
    assert np.allclose(merged[:, 0 : 4 * 12], 0.1)
    assert np.allclose(merged[:, 4 * 12 : 8 * 12], 0.2)
    assert np.allclose(merged[:, 8 * 12 : 12 * 12], 0.3)


def test_shortest_path_routing_and_qos():
    routers, links = load_topology_definition("abilene")
    graph = build_routing_graph(routers, links)
    paths = precompute_shortest_paths(graph, num_od_nodes=12)

    tm = np.zeros(144, dtype=np.float64)
    tm[0 * 12 + 1] = 25.0  # r0 -> r1 direct link
    loads = compute_directional_link_loads(tm, paths, num_od_nodes=12)
    assert loads[(0, 1)] == 25.0

    u, b, d, loss = compute_link_qos(85.0, capacity_mbps=100.0)
    assert np.isclose(u, 0.85)
    assert np.isclose(b, 15.0)
    assert d > 5.0
    assert 0.0 < loss <= 0.05


def test_export_link_predictions_end_to_end_synthetic(tmp_path: Path):
    num_od_nodes = 12
    num_od = num_od_nodes * num_od_nodes
    f_in = num_od
    f_out = num_od * 5

    data_dir = tmp_path / "data"
    topo_dir = data_dir / "ABILENE"
    topo_dir.mkdir(parents=True)

    rng = np.random.default_rng(42)
    for cid in (1, 2, 3):
        x_train = rng.random((4, 12, f_in), dtype=np.float32)
        y_train = rng.random((4, f_out), dtype=np.float32)
        x_val = rng.random((2, 12, f_in), dtype=np.float32)
        y_val = rng.random((2, f_out), dtype=np.float32)
        x_test = rng.random((3, 12, f_in), dtype=np.float32)
        y_test = rng.random((3, f_out), dtype=np.float32)
        np.savez(
            topo_dir / f"client_{cid}.npz",
            x_train=x_train,
            y_train=y_train,
            x_val=x_val,
            y_val=y_val,
            x_test=x_test,
            y_test=y_test,
        )

    model = create_model(f_in=f_in, f_out=f_out)
    model_path = tmp_path / "fl_abilene.pt"
    torch.save(model.state_dict(), model_path)

    # Raw CSV with 21 timestamps (12 + 4 + 2 + 3)
    raw_csv = tmp_path / "Abilene-OD_pair.csv"
    od_cols = [f"OD_{i}-{j}" for i in range(1, 13) for j in range(1, 13)]
    raw_df = pd.DataFrame(rng.uniform(10.0, 100.0, size=(21, num_od)), columns=od_cols)
    raw_df.insert(0, "time", [f"2026-01-01-00-{m:02d}" for m in range(21)])
    raw_df.to_csv(raw_csv, index=False)

    out_csv = tmp_path / "out_links.csv"
    export_link_predictions(
        topology="abilene",
        model_path=model_path,
        data_dir=data_dir,
        raw_csv=raw_csv,
        output_csv=out_csv,
        mode="latest",
        capacity_mbps=100.0,
    )

    df = pd.read_csv(out_csv)
    assert list(df.columns) == CSV_COLUMNS
    assert len(df) == 14  # 14 physical links in Abilene topology
    assert df["time"].iloc[0] == "2026-01-01-00-20"
    assert df["link_id"].iloc[0] == "r0-r1"
    assert df["src_host"].iloc[0] == "h0"
    assert df["dst_host"].iloc[0] == "h1"
    assert (df["capacity_mbps"] == 100.0).all()
    assert (df["load_mbps"] >= 0.0).all()
    assert ((df["U_utilization"] >= 0.0) & (df["U_utilization"] <= 1.0)).all()
