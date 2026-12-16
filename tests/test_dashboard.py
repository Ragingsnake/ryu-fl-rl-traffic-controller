"""Unit and HTTP integration tests for the Realtime Network Status Dashboard."""

from __future__ import annotations

import json
import threading
import urllib.request
from pathlib import Path

from dashboard.server import (
    _build_dataset_baseline,
    build_dashboard_payload,
    create_dashboard_server,
    load_topology_spec,
)
from dashboard.state_writer import (
    read_live_state,
    record_fl_round,
    record_rl_progress,
    update_pipeline_status,
)


def test_state_writer_tracks_fl_rounds_and_rl_progress(tmp_path: Path) -> None:
    state_file = tmp_path / "dashboard_live_state.json"

    record_fl_round(
        topology="abilene",
        strategy="fedadam",
        current_round=0,
        total_rounds=5,
        reset_history=True,
        state_path=state_file,
    )
    record_fl_round(
        topology="abilene",
        strategy="fedadam",
        current_round=1,
        total_rounds=5,
        mean_val_loss=0.0425,
        client_losses=[0.041, 0.043, 0.0435],
        state_path=state_file,
    )
    record_fl_round(
        topology="abilene",
        strategy="fedadam",
        current_round=2,
        total_rounds=5,
        mean_val_loss=0.0312,
        client_losses=[0.030, 0.031, 0.0326],
        state_path=state_file,
    )

    st = read_live_state(state_file)
    assert st["topology"] == "abilene"
    assert st["stage"] == "FL_TRAINING"
    fl_ab = st["fl"]["abilene"]
    assert fl_ab["round"] == 2
    assert fl_ab["total_rounds"] == 5
    assert len(fl_ab["history"]) == 2
    assert fl_ab["history"][0]["client_losses"]["client_1"] == 0.041
    assert fl_ab["history"][1]["mean_val_loss"] == 0.0312

    record_rl_progress(
        topology="abilene",
        step=2048,
        total_steps=10000,
        episode=20,
        reward=-5.25,
        mlu=0.412,
        avg_delay=12.4,
        avg_loss=0.0,
        state_path=state_file,
    )
    st2 = read_live_state(state_file)
    assert st2["stage"] == "RL_TRAINING"
    assert st2["rl"]["abilene"]["step"] == 2048
    assert st2["rl"]["abilene"]["mlu"] == 0.412

    update_pipeline_status(stage="COMPLETED", topology="abilene", message="Done", state_path=state_file)
    assert read_live_state(state_file)["stage"] == "COMPLETED"


def test_topology_specs_load_without_mininet() -> None:
    expected = {
        "abilene": (11, 14),
        "nsfnet": (14, 21),
        "geant": (23, 35),
    }
    for topo, (n_routers, n_links) in expected.items():
        spec = load_topology_spec(topo)
        assert len(spec["routers"]) == n_routers
        assert len(spec["links"]) == n_links
        assert len(spec["nodes"]) == n_routers


def test_dashboard_http_endpoints_and_payload() -> None:
    payload = build_dashboard_payload(requested_topology="abilene", requested_source="auto")
    assert payload["topology"] == "abilene"
    assert payload["network"]["num_routers"] == 11
    assert payload["network"]["num_links"] == 14
    assert len(payload["network"]["links"]) == 14
    first_link = payload["network"]["links"][0]
    for col in (
        "link_id",
        "src_host",
        "dst_host",
        "load_mbps",
        "capacity_mbps",
        "U_utilization",
        "B_available_mbps",
        "D_delay_ms",
        "L_packet_loss",
    ):
        assert col in first_link

    server = create_dashboard_server(host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=3) as r_health:
            assert r_health.status == 200
            h_json = json.loads(r_health.read().decode("utf-8"))
            assert h_json["status"] == "ok"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=3) as r_html:
            assert r_html.status == 200
            html = r_html.read().decode("utf-8")
            assert "SDN + Federated Learning + RL Realtime Network Monitor" in html

        for topo in ("abilene", "nsfnet", "geant"):
            with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/state?topology={topo}&source=auto",
                timeout=3,
            ) as r_state:
                assert r_state.status == 200
                s_json = json.loads(r_state.read().decode("utf-8"))
                assert s_json["topology"] == topo
                assert "server_host" in s_json
                assert len(s_json["network"]["links"]) > 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_dataset_baseline_populates_non_zero_traffic_when_results_empty() -> None:
    for topo in ("abilene", "nsfnet", "geant"):
        spec = load_topology_spec(topo)
        links, routing = _build_dataset_baseline(topo, spec)
        assert len(links) == len(spec["links"])
        assert any(lk["load_mbps"] > 0.0 for lk in links)
        assert routing["available"] is True
        assert len(routing["flows"]) > 0

        payload = build_dashboard_payload(requested_topology=topo, requested_source="baseline")
        assert payload["active_source"] == "dataset_baseline"
        assert payload["network"]["kpis"]["mlu"] > 0.0


def test_permission_error_on_primary_state_falls_back_to_temp(tmp_path: Path, monkeypatch) -> None:
    fallback_file = tmp_path / "fallback_live_state.json"
    monkeypatch.setattr("dashboard.state_writer.FALLBACK_STATE_PATH", fallback_file)

    orig_open = open

    def fake_open(file, mode="r", *args, **kwargs):
        if "w" in mode and "dashboard_live_state" in str(file) and "fallback" not in str(file):
            raise PermissionError("Simulated root-owned results directory")
        return orig_open(file, mode, *args, **kwargs)

    monkeypatch.setattr("builtins.open", fake_open)
    record_fl_round(
        topology="abilene",
        strategy="fedadam",
        current_round=0,
        total_rounds=10,
        mean_val_loss=12.345,
        client_losses=[11.0, 12.0, 14.035],
        reset_history=True,
    )
    assert fallback_file.exists()
    state = read_live_state()
    assert state["topology"] == "abilene"
    assert state["fl"]["abilene"]["history"][0]["round"] == 0
    assert state["fl"]["abilene"]["history"][0]["mean_val_loss"] == 12.345

