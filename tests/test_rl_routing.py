"""Tests for RL data integration with predicted_link_metrics.csv and route export."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from rl.env import NetworkRoutingEnv
from rl.predict_routes import predict_routes
from rl.prepare_rl_data import build_tm_from_fl_client_npz, load_topology_from_py


def test_env_uses_predicted_link_metrics_csv(tmp_path: Path):
    topo_data = {
        "nodes": [{"id": i, "label": f"r{i}"} for i in range(4)],
        "links": [
            {"source": 0, "target": 1, "capacity": 100.0, "delay_ms": 5.0},
            {"source": 1, "target": 2, "capacity": 100.0, "delay_ms": 5.0},
            {"source": 2, "target": 3, "capacity": 100.0, "delay_ms": 5.0},
            {"source": 0, "target": 3, "capacity": 100.0, "delay_ms": 5.0},
        ],
    }
    topo_path = tmp_path / "topo.json"
    topo_path.write_text(json.dumps(topo_data), encoding="utf-8")

    tm_data = np.full((120, 4, 4), 5.0, dtype=np.float32)
    tm_path = tmp_path / "tm.npy"
    np.save(tm_path, tm_data)

    pred_csv = tmp_path / "predicted_link_metrics.csv"
    pd.DataFrame(
        [
            {"time": "t0", "link_id": "r0-r1", "U_utilization": 0.77},
            {"time": "t0", "link_id": "r1-r2", "U_utilization": 0.33},
        ]
    ).to_csv(pred_csv, index=False)

    env = NetworkRoutingEnv(
        topo_path=str(topo_path),
        tm_path=str(tm_path),
        num_managed_od=4,
        predicted_metrics_path=str(pred_csv),
    )
    obs, _ = env.reset(seed=1)

    u_pred_slice = obs[env.num_edges : 2 * env.num_edges]
    assert np.isclose(u_pred_slice[env.edge_to_idx[(0, 1)]], 0.77, atol=1e-5)
    assert np.isclose(u_pred_slice[env.edge_to_idx[(1, 0)]], 0.77, atol=1e-5)
    assert np.isclose(u_pred_slice[env.edge_to_idx[(1, 2)]], 0.33, atol=1e-5)


def test_predict_routes_exports_csv_and_json(tmp_path: Path):
    topo_data = {
        "nodes": [{"id": i, "label": f"r{i}"} for i in range(4)],
        "links": [
            {"source": 0, "target": 1, "capacity": 100.0, "delay_ms": 5.0},
            {"source": 1, "target": 2, "capacity": 100.0, "delay_ms": 5.0},
            {"source": 2, "target": 3, "capacity": 100.0, "delay_ms": 5.0},
            {"source": 0, "target": 2, "capacity": 100.0, "delay_ms": 5.0},
            {"source": 1, "target": 3, "capacity": 100.0, "delay_ms": 5.0},
        ],
    }
    topo_path = tmp_path / "topo.json"
    topo_path.write_text(json.dumps(topo_data), encoding="utf-8")

    rng = np.random.default_rng(7)
    tm_data = rng.uniform(1.0, 20.0, size=(120, 4, 4)).astype(np.float32)
    tm_path = tmp_path / "tm.npy"
    np.save(tm_path, tm_data)

    timestamps = [f"2026-01-01-00-{i:02d}" for i in range(120)]
    ts_path = tmp_path / "timestamps.json"
    ts_path.write_text(json.dumps(timestamps), encoding="utf-8")

    pred_csv = tmp_path / "pred.csv"
    pd.DataFrame(
        [
            {"time": "2026-01-01-00-119", "link_id": "r0-r1", "U_utilization": 0.88, "D_delay_ms": 15.0},
            {"time": "2026-01-01-00-119", "link_id": "r1-r2", "U_utilization": 0.25, "D_delay_ms": 6.0},
        ]
    ).to_csv(pred_csv, index=False)

    env = NetworkRoutingEnv(
        topo_path=str(topo_path),
        tm_path=str(tm_path),
        num_managed_od=4,
        predicted_metrics_path=str(pred_csv),
        timestamps_path=str(ts_path),
    )
    model = PPO("MlpPolicy", env, n_steps=16, batch_size=8, n_epochs=1, verbose=0)
    model_path = tmp_path / "ppo_test.zip"
    model.save(model_path)

    csv_out, json_out = predict_routes(
        topology="abilene",
        topo_path=topo_path,
        tm_path=tm_path,
        timestamps_path=ts_path,
        pred_csv=pred_csv,
        rl_model_path=model_path,
        num_managed_od=4,
        output_dir=tmp_path / "out",
        include_all_pairs=True,
    )

    df = pd.read_csv(csv_out)
    assert len(df) == 12  # 4 * 3 non-diagonal OD pairs
    assert set(["src_host", "dst_host", "router_path", "chosen_path_idx"]).issubset(df.columns)
    assert (df["time"] == "2026-01-01-00-119").all()

    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert len(payload["routes"]) == 12
    assert "h0->h3" in payload["routes"]


def test_build_tm_from_fl_client_npz_fallback(tmp_path: Path):
    """Verify RL TM generation works on VMs that only have data/<TOPO>/client_*.npz without Dataset/*.csv."""
    abilene_dir = tmp_path / "data" / "Abilene"
    abilene_dir.mkdir(parents=True)
    rng = np.random.default_rng(11)

    for cid in (1, 2, 3):
        np.savez(
            abilene_dir / f"client_{cid}.npz",
            x_train=rng.random((20, 12, 144), dtype=np.float32),
            y_train=rng.random((20, 720), dtype=np.float32),
            x_val=rng.random((5, 12, 144), dtype=np.float32),
            y_val=rng.random((5, 720), dtype=np.float32),
            x_test=rng.random((6, 12, 144), dtype=np.float32),
            y_test=rng.random((6, 720), dtype=np.float32),
        )

    routers, links = load_topology_from_py("abilene")
    tm, times, scale = build_tm_from_fl_client_npz(
        topology_name="abilene",
        routers=routers,
        links=links,
        data_root=tmp_path / "data",
        capacity_mbps=100.0,
    )

    assert tm.shape == (12 + 20 + 5 + 6, 11, 11)
    assert len(times) == 43
    assert times[-1] == "test_5"
    assert scale > 0.0
    assert np.all(np.diagonal(tm, axis1=1, axis2=2) == 0.0)

