from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results"
STATE_FILE_PATH = RESULTS_DIR / "dashboard_live_state.json"
SERVER_LOG_PATH = RESULTS_DIR / "dashboard_server.log"
FALLBACK_STATE_PATH = Path(tempfile.gettempdir()) / "ryu_fl_rl_dashboard_live_state.json"
FALLBACK_LOG_PATH = Path(tempfile.gettempdir()) / "ryu_fl_rl_dashboard_server.log"
_WARNED_PERMISSION = False


def _restore_sudo_ownership(*paths: Path) -> None:
    """When invoked under sudo on Linux, restore file ownership to the original user."""
    if not hasattr(os, "chown"):
        return
    uid_str = os.environ.get("SUDO_UID")
    gid_str = os.environ.get("SUDO_GID")
    if not uid_str or not gid_str:
        return
    try:
        uid, gid = int(uid_str), int(gid_str)
        for p in paths:
            if p.exists():
                os.chown(p, uid, gid)
    except OSError:
        pass


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _read_single_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def read_live_state(state_path: Path | None = None) -> dict[str, Any]:
    if state_path is not None:
        return _read_single_json(Path(state_path))

    primary = _read_single_json(STATE_FILE_PATH)
    fallback = _read_single_json(FALLBACK_STATE_PATH)
    if primary and fallback:
        return primary if float(primary.get("updated_ts", 0.0)) >= float(fallback.get("updated_ts", 0.0)) else fallback
    return primary or fallback


def _write_live_state(state: dict[str, Any], state_path: Path | None = None) -> None:
    global _WARNED_PERMISSION
    target_paths = [Path(state_path)] if state_path is not None else [STATE_FILE_PATH, FALLBACK_STATE_PATH]
    state["updated_at"] = _now_iso()
    state["updated_ts"] = round(time.time(), 3)

    for idx, path in enumerate(target_paths):
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix(f".{os.getpid()}.tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(state, f, indent=2, ensure_ascii=False)
            os.replace(tmp_path, path)
            _restore_sudo_ownership(path.parent, path)
            return
        except PermissionError:
            if idx == 0 and state_path is None and not _WARNED_PERMISSION:
                _WARNED_PERMISSION = True
                print(
                    f"[Dashboard] Cảnh báo: Không có quyền ghi vào {path} (có thể thư mục results/ thuộc quyền root). "
                    f"Đang tự động chuyển state sang {FALLBACK_STATE_PATH}. "
                    f"Khuyến nghị chạy: sudo chown -R $USER:$USER {RESULTS_DIR}",
                    flush=True,
                )
            continue
        except OSError:
            continue


def update_pipeline_status(
    stage: str,
    topology: str | None = None,
    message: str = "",
    extra: dict[str, Any] | None = None,
    state_path: Path | None = None,
) -> dict[str, Any]:
    """Atomically update current pipeline stage and active topology for the realtime dashboard."""
    state = read_live_state(state_path)
    state["stage"] = stage
    if topology:
        state["topology"] = topology.lower()
    if message:
        state["message"] = message
    if extra:
        for k, v in extra.items():
            state[k] = v
    _write_live_state(state, state_path)
    return state


def record_fl_round(
    topology: str,
    strategy: str,
    current_round: int,
    total_rounds: int,
    mean_val_loss: float | None = None,
    client_losses: list[float] | dict[str, float] | None = None,
    message: str | None = None,
    reset_history: bool = False,
    state_path: Path | None = None,
) -> dict[str, Any]:
    """Record live Federated Learning round progress and validation losses."""
    topo = topology.lower()
    state = read_live_state(state_path)
    state["topology"] = topo
    state["stage"] = "FL_TRAINING" if current_round < total_rounds else "FL_COMPLETED"

    fl_map = state.setdefault("fl", {})
    topo_fl = fl_map.get(topo, {}) if not reset_history else {}
    history: list[dict[str, Any]] = list(topo_fl.get("history", [])) if not reset_history else []

    normalized_clients: dict[str, float] = {}
    if isinstance(client_losses, list):
        for idx, val in enumerate(client_losses, start=1):
            if val is not None:
                normalized_clients[f"client_{idx}"] = round(float(val), 6)
    elif isinstance(client_losses, dict):
        for k, val in client_losses.items():
            if val is not None:
                normalized_clients[str(k)] = round(float(val), 6)

    if current_round >= 0 and mean_val_loss is not None:
        entry = {
            "round": int(current_round),
            "mean_val_loss": round(float(mean_val_loss), 6),
            "client_losses": normalized_clients,
            "timestamp": _now_iso(),
        }
        # Replace if same round already exists, else append
        history_filtered = [h for h in history if int(h.get("round", -1)) != int(current_round)]
        history_filtered.append(entry)
        history_filtered.sort(key=lambda h: int(h.get("round", 0)))
        history = history_filtered

    topo_fl.update(
        {
            "topology": topo,
            "strategy": strategy.upper(),
            "round": int(current_round),
            "total_rounds": int(total_rounds),
            "mean_val_loss": round(float(mean_val_loss), 6) if mean_val_loss is not None else topo_fl.get("mean_val_loss"),
            "client_losses": normalized_clients or topo_fl.get("client_losses", {}),
            "history": history,
            "updated_at": _now_iso(),
        }
    )
    fl_map[topo] = topo_fl

    if message:
        state["message"] = message
    elif current_round == 0:
        state["message"] = f"[{topo.upper()}] Khởi tạo huấn luyện FL ({strategy.upper()}, {total_rounds} rounds)..."
    else:
        loss_txt = f" | Mean Val Loss: {mean_val_loss:.6f}" if mean_val_loss is not None else ""
        state["message"] = f"[{topo.upper()}] FL Round {current_round}/{total_rounds} ({strategy.upper()}){loss_txt}"

    _write_live_state(state, state_path)
    return state


def record_rl_progress(
    topology: str,
    step: int,
    total_steps: int | None = None,
    episode: int | None = None,
    reward: float | None = None,
    mlu: float | None = None,
    avg_delay: float | None = None,
    avg_loss: float | None = None,
    stage: str = "RL_TRAINING",
    message: str | None = None,
    state_path: Path | None = None,
) -> dict[str, Any]:
    """Record live PPO Reinforcement Learning progress."""
    topo = topology.lower()
    state = read_live_state(state_path)
    state["topology"] = topo
    state["stage"] = stage

    rl_map = state.setdefault("rl", {})
    topo_rl = rl_map.get(topo, {})
    topo_rl["topology"] = topo
    topo_rl["step"] = int(step)
    if total_steps is not None:
        topo_rl["total_steps"] = int(total_steps)
    if episode is not None:
        topo_rl["episode"] = int(episode)
    if reward is not None:
        topo_rl["reward"] = round(float(reward), 4)
    if mlu is not None:
        topo_rl["mlu"] = round(float(mlu), 4)
    if avg_delay is not None:
        topo_rl["avg_delay"] = round(float(avg_delay), 4)
    if avg_loss is not None:
        topo_rl["avg_loss"] = round(float(avg_loss), 6)
    topo_rl["updated_at"] = _now_iso()
    rl_map[topo] = topo_rl

    if message:
        state["message"] = message
    else:
        total_txt = f"/{topo_rl.get('total_steps')}" if topo_rl.get("total_steps") else ""
        mlu_txt = f" | MLU: {mlu:.3f}" if mlu is not None else ""
        rew_txt = f" | Reward: {reward:.2f}" if reward is not None else ""
        state["message"] = f"[{topo.upper()}] RL PPO Step {step}{total_txt}{rew_txt}{mlu_txt}"

    _write_live_state(state, state_path)
    return state


def is_dashboard_running(host: str = "127.0.0.1", port: int = 8050, timeout: float = 0.4) -> bool:
    check_host = "127.0.0.1" if host in ("0.0.0.0", "::", "") else host
    url = f"http://{check_host}:{port}/api/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def ensure_dashboard_running(
    host: str = "0.0.0.0",
    port: int = 8050,
    open_browser: bool = True,
    topology: str | None = None,
) -> tuple[bool, str]:
    """
    Ensure the realtime HTTP Dashboard server is running in the background.
    Safe to call from fl/train_fl.py, scripts/run_full_pipeline.py, or anywhere else.
    """
    local_url = f"http://localhost:{port}"
    if topology:
        local_url_with_topo = f"{local_url}/?topology={topology.lower()}"
    else:
        local_url_with_topo = local_url

    if os.environ.get("DASHBOARD_DISABLED", "").strip() in ("1", "true", "TRUE", "yes"):
        return False, local_url_with_topo

    if is_dashboard_running("127.0.0.1", port):
        print(f"[Dashboard] Realtime Network Dashboard đang hoạt động tại: {local_url_with_topo}", flush=True)
        return True, local_url_with_topo

    server_script = PROJECT_ROOT / "dashboard" / "server.py"
    if not server_script.exists():
        return False, local_url_with_topo

    try:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        _restore_sudo_ownership(RESULTS_DIR)
    except OSError:
        pass

    cmd = [
        sys.executable,
        str(server_script),
        "--host",
        host,
        "--port",
        str(port),
        "--no_browser",
    ]

    popen_kwargs: dict[str, Any] = {
        "cwd": str(PROJECT_ROOT),
        "stdin": subprocess.DEVNULL,
    }
    env = os.environ.copy()
    env["PYTHONPATH"] = str(PROJECT_ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    popen_kwargs["env"] = env

    if os.name == "nt":
        creationflags = 0
        creationflags |= getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        creationflags |= getattr(subprocess, "CREATE_NO_WINDOW", 0)
        popen_kwargs["creationflags"] = creationflags
    else:
        popen_kwargs["start_new_session"] = True

    active_log_path = SERVER_LOG_PATH
    try:
        try:
            log_handle = open(SERVER_LOG_PATH, "a", encoding="utf-8")
            _restore_sudo_ownership(SERVER_LOG_PATH)
        except PermissionError:
            active_log_path = FALLBACK_LOG_PATH
            log_handle = open(FALLBACK_LOG_PATH, "a", encoding="utf-8")
        popen_kwargs["stdout"] = log_handle
        popen_kwargs["stderr"] = log_handle
        subprocess.Popen(cmd, **popen_kwargs)
    except OSError as exc:
        print(f"[Dashboard] Warning: Không thể khởi chạy background server ({exc}).", flush=True)
        return False, local_url_with_topo

    started = False
    for _ in range(25):
        if is_dashboard_running("127.0.0.1", port, timeout=0.25):
            started = True
            break
        time.sleep(0.12)

    if started:
        print("=" * 60)
        print(f"[Dashboard] Realtime Network Dashboard đã khởi động!")
        print(f"  -> Local URL : {local_url_with_topo}")
        if os.name != "nt":
            print(f"  -> Remote VM : Mở cổng {port} hoặc chạy SSH tunnel từ máy cá nhân:")
            print(f"                 ssh -L {port}:localhost:{port} <user>@<vm-ip>")
        print("=" * 60, flush=True)

        if open_browser:
            can_open = os.name == "nt" or sys.platform == "darwin" or bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
            if can_open:
                try:
                    webbrowser.open(local_url_with_topo, new=2)
                except Exception:
                    pass
    else:
        print(
            f"[Dashboard] Warning: Server chưa phản hồi trên cổng {port} (kiểm tra {active_log_path}).",
            flush=True,
        )

    return started, local_url_with_topo
