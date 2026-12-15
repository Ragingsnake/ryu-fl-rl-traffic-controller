#!/usr/bin/env python3
"""
Zero-dependency Realtime Network Status & FL/RL Training Dashboard Server.
Uses only Python's standard library so it works in (.venv), system python3,
Windows, and headless Linux VMs without extra packages.
"""

from __future__ import annotations

import argparse
import ast
import csv
import io
import json
import math
import os
import sys
import time
import urllib.parse
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.state_writer import STATE_FILE_PATH, read_live_state

STATIC_DIR = Path(__file__).resolve().parent / "static"
SUPPORTED_TOPOLOGIES = ("abilene", "nsfnet", "geant")
SDN_LIVE_WINDOW_SEC = 45.0

BASE_DELAY_MS = 5.0
MAX_QUEUEING_DELAY_MS = 50.0
LOSS_THRESHOLD = 0.8
MAX_PACKET_LOSS = 0.05
EPSILON = 1e-8

# Normalized (x, y) geographic layout coordinates in [0.06, 0.94]
TOPOLOGY_COORDS: dict[str, dict[int, tuple[float, float]]] = {
    "abilene": {
        0: (0.10, 0.15),   # Seattle
        1: (0.08, 0.48),   # Sunnyvale
        2: (0.14, 0.78),   # Los Angeles
        3: (0.33, 0.44),   # Denver
        4: (0.49, 0.48),   # Kansas City
        5: (0.48, 0.84),   # Houston
        6: (0.62, 0.28),   # Chicago
        7: (0.67, 0.48),   # Indianapolis
        8: (0.73, 0.76),   # Atlanta
        9: (0.90, 0.26),   # New York
        10: (0.86, 0.54),  # Washington
    },
    "nsfnet": {
        0: (0.09, 0.15),   # Seattle
        1: (0.07, 0.48),   # Palo Alto
        2: (0.13, 0.79),   # San Diego
        3: (0.23, 0.42),   # Salt Lake City
        4: (0.35, 0.48),   # Boulder
        5: (0.47, 0.40),   # Lincoln
        6: (0.46, 0.85),   # Houston
        7: (0.59, 0.45),   # Champaign
        8: (0.65, 0.24),   # Ann Arbor
        9: (0.69, 0.77),   # Atlanta
        10: (0.76, 0.44),  # Pittsburgh
        11: (0.82, 0.20),  # Ithaca
        12: (0.84, 0.59),  # College Park
        13: (0.92, 0.36),  # Princeton
    },
    "geant": {
        0: (0.23, 0.36),   # London
        1: (0.12, 0.30),   # Dublin
        2: (0.26, 0.50),   # Paris
        3: (0.32, 0.41),   # Brussels
        4: (0.37, 0.32),   # Boulder (NL/AMS core slot)
        5: (0.44, 0.28),   # Lincoln (DE-North slot)
        6: (0.49, 0.19),   # Copenhagen
        7: (0.56, 0.10),   # Stockholm
        8: (0.43, 0.43),   # Frankfurt
        9: (0.40, 0.56),   # Zurich
        10: (0.57, 0.50),  # Vienna
        11: (0.18, 0.76),  # Madrid
        12: (0.44, 0.67),  # Milan
        13: (0.08, 0.80),  # Lisbon
        14: (0.50, 0.52),  # Munich
        15: (0.49, 0.81),  # Rome
        16: (0.65, 0.54),  # Budapest
        17: (0.68, 0.87),  # Athens
        18: (0.72, 0.70),  # Sofia
        19: (0.82, 0.78),  # Istanbul
        20: (0.79, 0.44),  # Kyiv
        21: (0.90, 0.28),  # Moscow
        22: (0.80, 0.14),  # St. Petersburg
    },
}

_TOPOLOGY_CACHE: dict[str, dict[str, Any]] = {}


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val in (None, ""):
        return default
    try:
        num = float(val)
        return num if math.isfinite(num) else default
    except (ValueError, TypeError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    if val in (None, ""):
        return default
    try:
        return int(float(val))
    except (ValueError, TypeError):
        return default


def _compute_qos(load_mbps: float, capacity_mbps: float) -> tuple[float, float, float]:
    util = min(max(load_mbps / max(capacity_mbps, EPSILON), 0.0), 1.0)
    q_delay = MAX_QUEUEING_DELAY_MS * util / (1.0 - util + EPSILON)
    delay_ms = min(max(BASE_DELAY_MS + q_delay, BASE_DELAY_MS), BASE_DELAY_MS + 500.0)
    if util > LOSS_THRESHOLD:
        loss = ((util - LOSS_THRESHOLD) / (1.0 - LOSS_THRESHOLD)) * MAX_PACKET_LOSS
    else:
        loss = 0.0
    return util, delay_ms, min(max(loss, 0.0), MAX_PACKET_LOSS)


def _read_tail_lines(path: Path, max_bytes: int = 196_608) -> tuple[str, list[str]]:
    """Read CSV header line and tail lines without loading multi-MB files into RAM."""
    with open(path, "rb") as f:
        header_bytes = f.readline()
        header = header_bytes.decode("utf-8", errors="replace").strip()
        f.seek(0, os.SEEK_END)
        size = f.tell()
        start_pos = max(len(header_bytes), size - max_bytes)
        f.seek(start_pos)
        chunk = f.read().decode("utf-8", errors="replace")

    lines = [ln.strip() for ln in chunk.splitlines() if ln.strip()]
    if start_pos > len(header_bytes) and lines:
        # First line in mid-file seek may be partial; drop it safely
        lines = lines[1:]
    return header, lines


def load_topology_spec(topology: str) -> dict[str, Any]:
    """Parse ROUTERS, LINKS, HOSTS and deterministic switch port mappings via AST."""
    topo = topology.lower()
    if topo in _TOPOLOGY_CACHE:
        return _TOPOLOGY_CACHE[topo]

    topo_file = PROJECT_ROOT / "topology" / f"{topo}_topology.py"
    routers: dict[int, str] = {}
    links: list[tuple[int, int]] = []
    hosts: dict[str, dict[str, Any]] = {}

    if topo_file.exists():
        tree = ast.parse(topo_file.read_text(encoding="utf-8"), filename=str(topo_file))
        for node in tree.body:
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        if target.id == "ROUTERS":
                            raw_r = ast.literal_eval(node.value)
                            routers = {int(k): str(v) for k, v in raw_r.items()}
                        elif target.id == "LINKS":
                            raw_l = ast.literal_eval(node.value)
                            links = [(int(u), int(v)) for u, v in raw_l]
                        elif target.id == "HOSTS":
                            try:
                                raw_h = ast.literal_eval(node.value)
                                hosts = {str(k): dict(v) for k, v in raw_h.items()}
                            except ValueError:
                                hosts = {}

    if not hosts and routers:
        hosts = {
            f"h{r_id}": {
                "ip": f"10.0.{r_id}.2/24",
                "mac": f"00:00:00:00:00:{r_id + 1:02x}",
                "gateway": f"10.0.{r_id}.1",
                "router": r_id,
            }
            for r_id in sorted(routers)
        }

    # Build deterministic OVS port map: (dpid, port_no) -> (u, v)
    next_port = {r: 1 for r in routers}
    dpid_port_to_link: dict[tuple[int, int], tuple[int, int]] = {}
    link_ports: dict[tuple[int, int], tuple[int, int]] = {}

    for u, v in links:
        p_u = next_port.get(u, 1)
        next_port[u] = p_u + 1
        p_v = next_port.get(v, 1)
        next_port[v] = p_v + 1
        dpid_port_to_link[(u + 1, p_u)] = (u, v)
        dpid_port_to_link[(v + 1, p_v)] = (v, u)
        link_ports[(u, v)] = (p_u, p_v)

    coords_map = TOPOLOGY_COORDS.get(topo, {})
    nodes_list = []
    n_total = max(len(routers), 1)
    for idx, r_id in enumerate(sorted(routers)):
        if r_id in coords_map:
            x, y = coords_map[r_id]
        else:
            angle = (2.0 * math.pi * idx) / n_total
            x = round(0.5 + 0.38 * math.cos(angle), 4)
            y = round(0.5 + 0.38 * math.sin(angle), 4)
        host_name = f"h{r_id}"
        host_cfg = hosts.get(host_name, {})
        nodes_list.append(
            {
                "id": r_id,
                "router": f"r{r_id}",
                "city": routers[r_id],
                "host": host_name,
                "ip": host_cfg.get("ip", f"10.0.{r_id}.2/24"),
                "x": x,
                "y": y,
            }
        )

    spec = {
        "topology": topo,
        "routers": routers,
        "links": links,
        "hosts": hosts,
        "nodes": nodes_list,
        "dpid_port_to_link": dpid_port_to_link,
        "link_ports": link_ports,
    }
    _TOPOLOGY_CACHE[topo] = spec
    return spec


def _detect_active_topology(live_state: dict[str, Any]) -> str:
    state_topo = str(live_state.get("topology", "")).lower()
    if state_topo in SUPPORTED_TOPOLOGIES:
        return state_topo

    best_topo = "abilene"
    best_mtime = -1.0
    for topo in SUPPORTED_TOPOLOGIES:
        candidates = [
            PROJECT_ROOT / "results" / "routing" / f"{topo}_applied_topo_metrics.csv",
            PROJECT_ROOT / "results" / "routing" / f"{topo}_routing_decisions.json",
            PROJECT_ROOT / "results" / "predictions" / topo.upper() / "predicted_link_metrics.csv",
            PROJECT_ROOT / "results" / "logs" / topo / "training_metrics.csv",
        ]
        for c in candidates:
            if c.exists():
                mt = c.stat().st_mtime
                if mt > best_mtime:
                    best_mtime = mt
                    best_topo = topo
    return best_topo


def _parse_sdn_telemetry(spec: dict[str, Any]) -> dict[str, Any]:
    """Parse Ryu Controller/rl_metrics.csv and Controller/network_stats.csv."""
    rl_metrics_path = PROJECT_ROOT / "Controller" / "rl_metrics.csv"
    net_stats_candidates = [
        PROJECT_ROOT / "Controller" / "network_stats.csv",
        PROJECT_ROOT / "topology" / "network_stats.csv",
    ]
    net_stats_path = next((p for p in net_stats_candidates if p.exists() and p.stat().st_size > 0), None)

    now = time.time()
    is_live = False
    latest_mtime = 0.0

    series: list[dict[str, Any]] = []
    if rl_metrics_path.exists() and rl_metrics_path.stat().st_size > 0:
        mt = rl_metrics_path.stat().st_mtime
        latest_mtime = max(latest_mtime, mt)
        if now - mt <= SDN_LIVE_WINDOW_SEC:
            is_live = True
        header, lines = _read_tail_lines(rl_metrics_path, max_bytes=65_536)
        reader = csv.reader(lines)
        for row in reader:
            if len(row) < 5:
                continue
            tp = _safe_float(row[1], -1.0)
            dl = _safe_float(row[2], -1.0)
            pl = _safe_float(row[3], -1.0)
            mlu = _safe_float(row[4], -1.0)
            if tp < 0 and dl < 0 and mlu < 0:
                continue
            series.append(
                {
                    "timestamp": row[0],
                    "throughput_mbps": round(max(tp, 0.0), 3) if tp >= 0 else None,
                    "e2e_delay_ms": round(max(dl, 0.0), 3) if dl >= 0 else None,
                    "packet_loss_pct": round(max(pl, 0.0), 3) if pl >= 0 else None,
                    "mlu_pct": round(max(mlu, 0.0), 3) if mlu >= 0 else None,
                }
            )
        series = series[-80:]

    port_rates: dict[tuple[int, int], dict[str, Any]] = {}
    e2e_probes: dict[tuple[str, str], dict[str, Any]] = {}
    observed_dpids: set[int] = set()
    latest_stats_timestamp = ""

    if net_stats_path is not None:
        mt = net_stats_path.stat().st_mtime
        latest_mtime = max(latest_mtime, mt)
        if now - mt <= SDN_LIVE_WINDOW_SEC:
            is_live = True
        _, lines = _read_tail_lines(net_stats_path, max_bytes=196_608)
        for row in csv.reader(lines):
            if len(row) < 4:
                continue
            ts = row[0].strip()
            rec_type = row[1].strip()
            if ts:
                latest_stats_timestamp = ts
            if rec_type == "port" and len(row) >= 8:
                dpid = _safe_int(row[2], -1)
                port_no = _safe_int(row[3], -1)
                if dpid > 0 and port_no > 0:
                    observed_dpids.add(dpid)
                    port_rates[(dpid, port_no)] = {
                        "timestamp": ts,
                        "rx_mbps": _safe_float(row[4], 0.0),
                        "tx_mbps": _safe_float(row[5], 0.0),
                        "rx_util_pct": _safe_float(row[6], 0.0),
                        "tx_util_pct": _safe_float(row[7], 0.0),
                    }
            elif rec_type == "end_to_end" and len(row) >= 16:
                src = row[2].strip()
                dst = row[3].strip()
                rtt = _safe_float(row[14], -1.0)
                loss = _safe_float(row[15], 0.0)
                e2e_probes[(src, dst)] = {
                    "timestamp": ts,
                    "source": src,
                    "destination": dst,
                    "rtt_avg_ms": round(rtt, 3) if rtt >= 0 else None,
                    "packet_loss_pct": round(loss, 3),
                }

    # Build link metrics from port counters if switch DPIDs fit this topology
    num_routers = len(spec["routers"])
    dpid_port_to_link = spec["dpid_port_to_link"]
    sdn_links: list[dict[str, Any]] = []
    dpid_matches_topo = bool(port_rates) and max(observed_dpids, default=0) <= num_routers

    avg_probe_rtt = None
    avg_probe_loss = None
    if e2e_probes:
        rtts = [p["rtt_avg_ms"] for p in e2e_probes.values() if p["rtt_avg_ms"] is not None]
        losses = [p["packet_loss_pct"] for p in e2e_probes.values() if p["packet_loss_pct"] is not None]
        if rtts:
            avg_probe_rtt = sum(rtts) / len(rtts)
        if losses:
            avg_probe_loss = sum(losses) / len(losses)

    if dpid_matches_topo:
        directional_tx: dict[tuple[int, int], float] = {}
        for (dpid, port_no), stats in port_rates.items():
            uv = dpid_port_to_link.get((dpid, port_no))
            if uv is not None:
                directional_tx[uv] = max(stats["tx_mbps"], stats["rx_mbps"])

        for u, v in spec["links"]:
            load = max(directional_tx.get((u, v), 0.0), directional_tx.get((v, u), 0.0))
            cap = 100.0
            util, q_delay, q_loss = _compute_qos(load, cap)
            delay_val = avg_probe_rtt if (avg_probe_rtt is not None and load > 0) else q_delay
            loss_val = (avg_probe_loss / 100.0) if (avg_probe_loss is not None and load > 0) else q_loss
            sdn_links.append(
                {
                    "time": latest_stats_timestamp or "live",
                    "link_id": f"r{u}-r{v}",
                    "u": u,
                    "v": v,
                    "src_host": f"h{u}",
                    "dst_host": f"h{v}",
                    "load_mbps": round(load, 4),
                    "capacity_mbps": cap,
                    "U_utilization": round(util, 6),
                    "B_available_mbps": round(max(cap - load, 0.0), 4),
                    "D_delay_ms": round(delay_val, 4),
                    "L_packet_loss": round(loss_val, 6),
                    "active_rl_flows": 0,
                }
            )

    probe_list = sorted(
        e2e_probes.values(),
        key=lambda x: (x["rtt_avg_ms"] is None, -(x["rtt_avg_ms"] or 0.0)),
    )[:30]

    return {
        "is_live": is_live,
        "mtime": latest_mtime,
        "has_port_links": bool(sdn_links),
        "links": sdn_links,
        "series": series,
        "probes": probe_list,
        "latest_summary": series[-1] if series else None,
    }


def _read_applied_rl_links(topo: str, spec: dict[str, Any]) -> tuple[float, list[dict[str, Any]]]:
    path = PROJECT_ROOT / "results" / "routing" / f"{topo}_applied_topo_metrics.csv"
    if not path.exists() or path.stat().st_size == 0:
        return 0.0, []

    by_pair: dict[tuple[int, int], dict[str, Any]] = {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                lid = str(row.get("link_id", "")).strip()
                if "-" not in lid:
                    continue
                a, b = lid.split("-", 1)
                u = _safe_int(a.lstrip("rs"), -1)
                v = _safe_int(b.lstrip("rs"), -1)
                if u < 0 or v < 0:
                    continue
                key = (min(u, v), max(u, v))
                by_pair[key] = {
                    "time": row.get("time", ""),
                    "link_id": f"r{u}-r{v}",
                    "u": u,
                    "v": v,
                    "src_host": row.get("src_host", f"h{u}"),
                    "dst_host": row.get("dst_host", f"h{v}"),
                    "load_mbps": round(_safe_float(row.get("load_mbps")), 4),
                    "capacity_mbps": round(_safe_float(row.get("capacity_mbps"), 100.0), 2),
                    "U_utilization": round(_safe_float(row.get("U_utilization")), 6),
                    "B_available_mbps": round(_safe_float(row.get("B_available_mbps")), 4),
                    "D_delay_ms": round(_safe_float(row.get("D_delay_ms"), BASE_DELAY_MS), 4),
                    "L_packet_loss": round(_safe_float(row.get("L_packet_loss")), 6),
                    "active_rl_flows": _safe_int(row.get("active_rl_flows"), 0),
                }
    except OSError:
        return 0.0, []

    links_out = _normalize_links_to_spec(spec, by_pair)
    return path.stat().st_mtime, links_out


def _read_fl_predicted_links(topo: str, spec: dict[str, Any]) -> tuple[float, list[dict[str, Any]], str]:
    path = PROJECT_ROOT / "results" / "predictions" / topo.upper() / "predicted_link_metrics.csv"
    if not path.exists() or path.stat().st_size == 0:
        return 0.0, [], ""

    try:
        header, lines = _read_tail_lines(path, max_bytes=131_072)
        if not header or not lines:
            return 0.0, [], ""
        text = header + "\n" + "\n".join(lines)
        rows = list(csv.DictReader(io.StringIO(text)))
        if not rows:
            return 0.0, [], ""
        latest_time = str(rows[-1].get("time", ""))
        slice_rows = [r for r in rows if str(r.get("time", "")) == latest_time]
    except OSError:
        return 0.0, [], ""

    by_pair: dict[tuple[int, int], dict[str, Any]] = {}
    for row in slice_rows:
        lid = str(row.get("link_id", "")).strip()
        if "-" not in lid:
            continue
        a, b = lid.split("-", 1)
        u = _safe_int(a.lstrip("rs"), -1)
        v = _safe_int(b.lstrip("rs"), -1)
        if u < 0 or v < 0:
            continue
        key = (min(u, v), max(u, v))
        by_pair[key] = {
            "time": latest_time,
            "link_id": f"r{u}-r{v}",
            "u": u,
            "v": v,
            "src_host": row.get("src_host", f"h{u}"),
            "dst_host": row.get("dst_host", f"h{v}"),
            "load_mbps": round(_safe_float(row.get("load_mbps")), 4),
            "capacity_mbps": round(_safe_float(row.get("capacity_mbps"), 100.0), 2),
            "U_utilization": round(_safe_float(row.get("U_utilization")), 6),
            "B_available_mbps": round(_safe_float(row.get("B_available_mbps")), 4),
            "D_delay_ms": round(_safe_float(row.get("D_delay_ms"), BASE_DELAY_MS), 4),
            "L_packet_loss": round(_safe_float(row.get("L_packet_loss")), 6),
            "active_rl_flows": 0,
        }

    links_out = _normalize_links_to_spec(spec, by_pair)
    return path.stat().st_mtime, links_out, latest_time


def _normalize_links_to_spec(
    spec: dict[str, Any],
    by_pair: dict[tuple[int, int], dict[str, Any]],
) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for u, v in spec["links"]:
        key = (min(u, v), max(u, v))
        item = by_pair.get(key)
        if item is not None:
            entry = dict(item)
            entry["u"] = u
            entry["v"] = v
            entry["link_id"] = f"r{u}-r{v}"
            entry["src_host"] = f"h{u}"
            entry["dst_host"] = f"h{v}"
            result.append(entry)
        else:
            result.append(
                {
                    "time": "-",
                    "link_id": f"r{u}-r{v}",
                    "u": u,
                    "v": v,
                    "src_host": f"h{u}",
                    "dst_host": f"h{v}",
                    "load_mbps": 0.0,
                    "capacity_mbps": 100.0,
                    "U_utilization": 0.0,
                    "B_available_mbps": 100.0,
                    "D_delay_ms": BASE_DELAY_MS,
                    "L_packet_loss": 0.0,
                    "active_rl_flows": 0,
                }
            )
    return result


def _read_rl_training_history(topo: str, max_points: int = 160) -> list[dict[str, Any]]:
    csv_path = PROJECT_ROOT / "results" / "logs" / topo / "training_metrics.csv"
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return []

    by_step: dict[int, list[tuple[int, float, float, float, float]]] = {}
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                step = _safe_int(row.get("step"), -1)
                if step < 0:
                    continue
                ep = _safe_int(row.get("episode"), 0)
                rew = _safe_float(row.get("reward"), 0.0)
                mlu = _safe_float(row.get("mlu"), 0.0)
                delay = _safe_float(row.get("avg_delay"), 0.0)
                loss = _safe_float(row.get("avg_loss"), 0.0)
                by_step.setdefault(step, []).append((ep, rew, mlu, delay, loss))
    except OSError:
        return []

    aggregated: list[dict[str, Any]] = []
    for step in sorted(by_step):
        vals = by_step[step]
        n = len(vals)
        aggregated.append(
            {
                "step": step,
                "episode": max(v[0] for v in vals),
                "reward": round(sum(v[1] for v in vals) / n, 3),
                "mlu": round(sum(v[2] for v in vals) / n, 4),
                "avg_delay": round(sum(v[3] for v in vals) / n, 3),
                "avg_loss": round(sum(v[4] for v in vals) / n, 6),
            }
        )

    if len(aggregated) > max_points:
        stride = max(1, len(aggregated) // max_points)
        sampled = aggregated[::stride]
        if sampled[-1]["step"] != aggregated[-1]["step"]:
            sampled.append(aggregated[-1])
        return sampled
    return aggregated


def _read_routing_decisions(topo: str, max_rows: int = 240) -> dict[str, Any]:
    json_path = PROJECT_ROOT / "results" / "routing" / f"{topo}_routing_decisions.json"
    csv_path = PROJECT_ROOT / "results" / "routing" / f"{topo}_routing_decisions.csv"

    summary: dict[str, Any] = {
        "available": False,
        "timestamp": None,
        "ospf_mlu": None,
        "rl_mlu": None,
        "mlu_delta_pct": None,
        "rerouted_count": 0,
        "total_routes": 0,
        "flows": [],
    }

    if json_path.exists() and json_path.stat().st_size > 0:
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                jdata = json.load(f)
            ospf_mlu = jdata.get("ospf_mlu")
            rl_mlu = jdata.get("rl_mlu")
            delta_pct = None
            if ospf_mlu and ospf_mlu > 1e-6 and rl_mlu is not None:
                delta_pct = round(((ospf_mlu - rl_mlu) / ospf_mlu) * 100.0, 2)
            summary.update(
                {
                    "available": True,
                    "timestamp": jdata.get("timestamp"),
                    "ospf_mlu": round(float(ospf_mlu), 4) if ospf_mlu is not None else None,
                    "rl_mlu": round(float(rl_mlu), 4) if rl_mlu is not None else None,
                    "mlu_delta_pct": delta_pct,
                    "rerouted_count": _safe_int(jdata.get("rerouted_managed_od_count"), 0),
                    "total_routes": len(jdata.get("routes", {})),
                }
            )
        except (OSError, json.JSONDecodeError):
            pass

    if csv_path.exists() and csv_path.stat().st_size > 0:
        flows: list[dict[str, Any]] = []
        rerouted_total = 0
        try:
            with open(csv_path, "r", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    status = str(row.get("status", "")).strip()
                    if status == "rerouted":
                        rerouted_total += 1
                    r_path = str(row.get("router_path", "")).strip()
                    nodes = [
                        _safe_int(tok.strip().lstrip("rs"), -1)
                        for tok in r_path.split("->")
                        if tok.strip()
                    ]
                    nodes = [n for n in nodes if n >= 0]
                    flows.append(
                        {
                            "src_host": row.get("src_host", ""),
                            "dst_host": row.get("dst_host", ""),
                            "demand_mbps": round(_safe_float(row.get("demand_mbps")), 4),
                            "hop_count": _safe_int(row.get("hop_count"), max(len(nodes) - 1, 1)),
                            "router_path": r_path,
                            "nodes": nodes,
                            "is_managed": str(row.get("is_managed_by_rl", "")).lower() == "true",
                            "status": status,
                        }
                    )
            summary["available"] = True
            summary["total_routes"] = max(summary["total_routes"], len(flows))
            summary["rerouted_count"] = max(summary["rerouted_count"], rerouted_total)
            flows.sort(
                key=lambda item: (
                    0 if item["status"] == "rerouted" else (1 if item["is_managed"] else 2),
                    -item["demand_mbps"],
                )
            )
            summary["flows"] = flows[:max_rows]
        except OSError:
            pass

    return summary


def _read_fl_evaluation_summary(topo: str) -> dict[str, Any] | None:
    eval_path = PROJECT_ROOT / "results" / f"fl_evaluation_{topo}.csv"
    if not eval_path.exists() or eval_path.stat().st_size == 0:
        return None
    try:
        rmses, maes, r2s = [], [], []
        with open(eval_path, "r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                rmses.append(_safe_float(row.get("RMSE")))
                maes.append(_safe_float(row.get("MAE")))
                r2s.append(_safe_float(row.get("R2")))
        if not rmses:
            return None
        return {
            "num_od_evaluated": len(rmses),
            "mean_rmse": round(sum(rmses) / len(rmses), 5),
            "mean_mae": round(sum(maes) / len(maes), 5),
            "mean_r2": round(sum(r2s) / len(r2s), 5),
        }
    except OSError:
        return None


def build_dashboard_payload(requested_topology: str = "auto", requested_source: str = "auto") -> dict[str, Any]:
    """Assemble full realtime network & FL/RL state snapshot."""
    live_state = read_live_state()
    if requested_topology in SUPPORTED_TOPOLOGIES:
        topo = requested_topology
    else:
        topo = _detect_active_topology(live_state)

    spec = load_topology_spec(topo)
    sdn_info = _parse_sdn_telemetry(spec)
    rl_mtime, rl_links = _read_applied_rl_links(topo, spec)
    fl_mtime, fl_links, fl_pred_time = _read_fl_predicted_links(topo, spec)

    available_sources = []
    if fl_links:
        available_sources.append("fl")
    if rl_links:
        available_sources.append("rl")
    if sdn_info["has_port_links"]:
        available_sources.append("sdn")

    active_source = "idle"
    active_links: list[dict[str, Any]] = []

    if requested_source == "sdn" and sdn_info["has_port_links"]:
        active_source = "sdn_live" if sdn_info["is_live"] else "sdn_recorded"
        active_links = sdn_info["links"]
    elif requested_source == "rl" and rl_links:
        active_source = "rl_applied"
        active_links = rl_links
    elif requested_source == "fl" and fl_links:
        active_source = "fl_predicted"
        active_links = fl_links
    else:
        # Auto mode: Live SDN > newest between RL Applied and FL Predicted > Recorded SDN > Baseline Idle
        if sdn_info["is_live"] and sdn_info["has_port_links"]:
            active_source = "sdn_live"
            active_links = sdn_info["links"]
        elif rl_links and rl_mtime >= fl_mtime:
            active_source = "rl_applied"
            active_links = rl_links
        elif fl_links:
            active_source = "fl_predicted"
            active_links = fl_links
        elif sdn_info["has_port_links"]:
            active_source = "sdn_recorded"
            active_links = sdn_info["links"]
        else:
            active_source = "topology_idle"
            active_links = _normalize_links_to_spec(spec, {})

    # Compute aggregate network KPIs across active links
    n_links = max(len(active_links), 1)
    utils = [lk["U_utilization"] for lk in active_links]
    loads = [lk["load_mbps"] for lk in active_links]
    avails = [lk["B_available_mbps"] for lk in active_links]
    delays = [lk["D_delay_ms"] for lk in active_links]
    losses = [lk["L_packet_loss"] for lk in active_links]

    bottleneck_link = max(active_links, key=lambda lk: lk["U_utilization"]) if active_links else None
    kpis = {
        "mlu": round(max(utils, default=0.0), 6),
        "mlu_pct": round(max(utils, default=0.0) * 100.0, 2),
        "mean_utilization_pct": round((sum(utils) / n_links) * 100.0, 2),
        "bottleneck_link": bottleneck_link["link_id"] if bottleneck_link else "-",
        "total_load_mbps": round(sum(loads), 2),
        "mean_available_mbps": round(sum(avails) / n_links, 2),
        "avg_delay_ms": round(sum(delays) / n_links, 3),
        "max_delay_ms": round(max(delays, default=0.0), 3),
        "avg_packet_loss_pct": round((sum(losses) / n_links) * 100.0, 4),
        "congested_links_count": sum(1 for u_val in utils if u_val >= 0.8),
        "warning_links_count": sum(1 for u_val in utils if 0.5 <= u_val < 0.8),
        "healthy_links_count": sum(1 for u_val in utils if u_val < 0.5),
    }

    fl_all = live_state.get("fl", {})
    fl_topo_state = fl_all.get(topo, {})
    rl_all = live_state.get("rl", {})
    rl_topo_state = rl_all.get(topo, {})
    rl_history = _read_rl_training_history(topo)
    routing_summary = _read_routing_decisions(topo)
    fl_eval = _read_fl_evaluation_summary(topo)

    stage = str(live_state.get("stage", "IDLE"))
    if sdn_info["is_live"]:
        stage = "SDN_LIVE"
    elif stage == "IDLE":
        if active_source == "rl_applied":
            stage = "TOPO_APPLIED"
        elif active_source == "fl_predicted":
            stage = "FL_LINK_EXPORT"

    return {
        "server_time": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
        "topology": topo,
        "requested_topology": requested_topology,
        "supported_topologies": list(SUPPORTED_TOPOLOGIES),
        "stage": stage,
        "status_message": live_state.get("message") or f"Đang giám sát mạng {topo.upper()} ({active_source})",
        "state_updated_at": live_state.get("updated_at"),
        "active_source": active_source,
        "available_sources": available_sources,
        "fl_prediction_timestamp": fl_pred_time,
        "network": {
            "num_routers": len(spec["routers"]),
            "num_links": len(spec["links"]),
            "num_hosts": len(spec["hosts"]),
            "nodes": spec["nodes"],
            "links": active_links,
            "kpis": kpis,
        },
        "fl": {
            "live": fl_topo_state,
            "evaluation": fl_eval,
        },
        "rl": {
            "live": rl_topo_state,
            "history": rl_history,
        },
        "routing": routing_summary,
        "sdn": {
            "is_live": sdn_info["is_live"],
            "latest": sdn_info["latest_summary"],
            "series": sdn_info["series"],
            "probes": sdn_info["probes"],
        },
    }


class DashboardRequestHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving static UI and JSON realtime state API."""

    def log_message(self, format: str, *args: Any) -> None:
        # Quiet per-second polling logs unless DASHBOARD_VERBOSE=1
        if os.environ.get("DASHBOARD_VERBOSE") == "1":
            super().log_message(format, *args)

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html_bytes: bytes, status: int = HTTPStatus.OK) -> None:
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html_bytes)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(html_bytes)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        route = parsed.path.rstrip("/") or "/"
        query = urllib.parse.parse_qs(parsed.query)

        if route == "/api/health":
            self._send_json({"status": "ok", "state_file": str(STATE_FILE_PATH)})
            return

        if route == "/api/state":
            req_topo = query.get("topology", ["auto"])[0].lower()
            req_src = query.get("source", ["auto"])[0].lower()
            try:
                payload = build_dashboard_payload(requested_topology=req_topo, requested_source=req_src)
                self._send_json(payload)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return

        if route in ("/", "/index.html"):
            index_file = STATIC_DIR / "index.html"
            if index_file.exists():
                self._send_html(index_file.read_bytes())
            else:
                self._send_html(b"<h1>Dashboard UI missing: dashboard/static/index.html</h1>", HTTPStatus.NOT_FOUND)
            return

        self._send_json({"error": f"Not found: {route}"}, status=HTTPStatus.NOT_FOUND)


def create_dashboard_server(host: str = "0.0.0.0", port: int = 8050) -> ThreadingHTTPServer:
    ThreadingHTTPServer.allow_reuse_address = True
    return ThreadingHTTPServer((host, port), DashboardRequestHandler)


def main() -> None:
    parser = argparse.ArgumentParser(description="Realtime SDN + Federated Learning + RL Network Status Dashboard")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8050, help="HTTP port (default: 8050)")
    parser.add_argument("--topology", type=str, default="auto", choices=["auto", "abilene", "nsfnet", "geant"])
    parser.add_argument("--no_browser", action="store_true", help="Do not auto-open web browser")
    args = parser.parse_args()

    server = create_dashboard_server(host=args.host, port=args.port)
    actual_port = server.server_address[1]
    url = f"http://localhost:{actual_port}"
    if args.topology != "auto":
        url += f"/?topology={args.topology}"

    print("=" * 64)
    print("  REALTIME SDN + FL + RL NETWORK OPERATIONS DASHBOARD")
    print("=" * 64)
    print(f"  Listening on : http://{args.host}:{actual_port}")
    print(f"  Open in Web  : {url}")
    if os.name != "nt":
        print(f"  SSH Tunnel   : ssh -L {actual_port}:localhost:{actual_port} <user>@<vm-ip>")
    print("  Press Ctrl+C to stop.")
    print("=" * 64, flush=True)

    if not args.no_browser:
        can_open = os.name == "nt" or sys.platform == "darwin" or bool(
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        )
        if can_open:
            try:
                webbrowser.open(url, new=2)
            except Exception:
                pass

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[Dashboard] Shutting down...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
