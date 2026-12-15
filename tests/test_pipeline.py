"""Smoke tests for scripts.run_full_pipeline orchestration."""

from unittest.mock import patch

from scripts.run_full_pipeline import run_topology_pipeline


def test_run_topology_pipeline_invokes_expected_steps(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.run_full_pipeline.PROJECT_ROOT", tmp_path)
    (tmp_path / "data" / "generated").mkdir(parents=True)
    (tmp_path / "models").mkdir(parents=True)
    (tmp_path / "results" / "predictions" / "GEANT").mkdir(parents=True)

    commands = []

    def fake_run_step(cmd, name):
        commands.append((name, cmd))

    with patch("scripts.run_full_pipeline.run_step", side_effect=fake_run_step):
        run_topology_pipeline(
            topology="geant",
            strategy="fedadam",
            fl_rounds=2,
            rl_timesteps=2048,
            n_envs=2,
            capacity_mbps=100.0,
            force_prepare=True,
        )

    assert len(commands) == 7
    assert "fl/train_fl.py" in commands[0][1][1]
    assert "fl/evaluate_fl.py" in commands[1][1][1]
    assert "fl/export_link_predictions.py" in commands[2][1][1]
    assert "rl/prepare_rl_data.py" in commands[3][1][1]
    assert "rl/train_rl.py" in commands[4][1][1]
    assert "rl/predict_routes.py" in commands[5][1][1]
    assert "topology/geant_topology.py" in commands[6][1][1]

