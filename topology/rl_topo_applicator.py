from __future__ import annotations

import csv
import json
import os
import shlex
from pathlib import Path
from typing import Any

from dashboard.state_writer import update_pipeline_status

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ROUTER_VIRTUAL_MAC = "00:00:00:00:fe:fe"

BASE_DELAY_MS = 5.0
MAX_QUEUEING_DELAY_MS = 50.0
LOSS_THRESHOLD = 0.8
MAX_PACKET_LOSS = 0.05
EPSILON = 1e-8


def build_port_map(
    routers: dict[int, str],
    links: list[tuple[int, int]],
    hosts: dict[str, dict[str, Any]],
) -> tuple[dict[tuple[int, int], int], dict[int, int]]:
    """
    Compute deterministic OVS port numbers matching Topo.build():
    inter-router links are added first in LINKS order, followed by host links in HOSTS order.
    """
    next_port = {int(r): 1 for r in routers}
    inter_router_port: dict[tuple[int, int], int] = {}
    host_edge_port: dict[int, int] = {}

    for u, v in links:
        u_i, v_i = int(u), int(v)
        inter_router_port[(u_i, v_i)] = next_port[u_i]
        next_port[u_i] += 1
        inter_router_port[(v_i, u_i)] = next_port[v_i]
        next_port[v_i] += 1

    for _host_name, cfg in hosts.items():
        r_i = int(cfg["router"])
        host_edge_port[r_i] = next_port[r_i]
        next_port[r_i] += 1

    return inter_router_port, host_edge_port


def _extract_live_mininet_ports(
    net: Any,
    routers: dict[int, str],
    links: list[tuple[int, int]],
    hosts: dict[str, dict[str, Any]],
) -> tuple[dict[tuple[int, int], int], dict[int, int]]:
    """Extract live OVS port numbers directly from a running Mininet instance."""
    inter_router_port: dict[tuple[int, int], int] = {}
    host_edge_port: dict[int, int] = {}

    for u, v in links:
        ru = net.get(f"r{u}")
        rv = net.get(f"r{v}")
        conns = ru.connectionsTo(rv)
        if conns:
            intf_u, intf_v = conns[0]
            inter_router_port[(int(u), int(v))] = int(ru.ports[intf_u])
            inter_router_port[(int(v), int(u))] = int(rv.ports[intf_v])

    for host_name, cfg in hosts.items():
        r_i = int(cfg["router"])
        h_node = net.get(host_name)
        r_node = net.get(f"r{r_i}")
        conns = r_node.connectionsTo(h_node)
        if conns:
            intf_r, _ = conns[0]
            host_edge_port[r_i] = int(r_node.ports[intf_r])

    return inter_router_port, host_edge_port


def _restore_sudo_ownership(*paths: Path) -> None:
    """When invoked via sudo on Linux, restore file/dir ownership back to the invoking user."""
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


def _clip(value: float, low: float, high: float) -> float:
    return min(max(float(value), low), high)


def _compute_qos(load_mbps: float, capacity_mbps: float) -> tuple[float, float, float]:
    util = _clip(load_mbps / max(capacity_mbps, EPSILON), 0.0, 1.0)
    q_delay = MAX_QUEUEING_DELAY_MS * util / (1.0 - util + EPSILON)
    delay_ms = _clip(BASE_DELAY_MS + q_delay, BASE_DELAY_MS, BASE_DELAY_MS + 500.0)
    if util > LOSS_THRESHOLD:
        loss = ((util - LOSS_THRESHOLD) / (1.0 - LOSS_THRESHOLD)) * MAX_PACKET_LOSS
    else:
        loss = 0.0
    return util, delay_ms, _clip(loss, 0.0, MAX_PACKET_LOSS)


def apply_rl_decisions_to_topology(
    topology_name: str,
    routers: dict[int, str],
    links: list[tuple[int, int]],
    hosts: dict[str, dict[str, Any]],
    routing_json_path: Path | None = None,
    routing_csv_path: Path | None = None,
    output_dir: Path | None = None,
    capacity_mbps: float = 100.0,
    net: Any | None = None,
    priority: int = 25,
) -> dict[str, Any]:
    """
    Compile RL routing decisions into router-level OpenFlow 1.3 rules, verify hop validity
    on the physical topology, optionally install them onto a live Mininet network via ovs-ofctl,
    and export post-apply link state metrics.
    """
    topo_lower = topology_name.lower()
    out_dir = output_dir or (PROJECT_ROOT / "results" / "routing")
    out_dir.mkdir(parents=True, exist_ok=True)
    _restore_sudo_ownership(out_dir.parent, out_dir)

    json_path = routing_json_path or (out_dir / f"{topo_lower}_routing_decisions.json")
    csv_path = routing_csv_path or (out_dir / f"{topo_lower}_routing_decisions.csv")

    if not json_path.exists():
        msg = f"RL routing JSON not found: {json_path}. Run 'python scripts/run_full_pipeline.py --topology {topo_lower}' first."
        if net is not None:
            print(f"[RL Apply] WARNING: {msg}")
            print("[RL Apply] Mininet will continue; Ryu Controller will auto-sync routes once generated.")
            return {
                "topology": topology_name.upper(),
                "mode": "live_mininet_pending_rl",
                "applied_od_routes": 0,
            }
        raise FileNotFoundError(msg)

    decision_data = json.loads(json_path.read_text(encoding="utf-8"))
    routes: dict[str, list[int]] = decision_data.get("routes", {})
    time_label = decision_data.get("time", "latest")

    demands: dict[str, float] = {}
    if csv_path.exists():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                src_h = row.get("src_host", "")
                dst_h = row.get("dst_host", "")
                if src_h and dst_h:
                    try:
                        demands[f"{src_h}->{dst_h}"] = float(row.get("demand_mbps") or 0.0)
                    except ValueError:
                        demands[f"{src_h}->{dst_h}"] = 0.0

    if net is not None:
        inter_ports, host_ports = _extract_live_mininet_ports(net, routers, links, hosts)
    else:
        inter_ports, host_ports = build_port_map(routers, links, hosts)

    ovs_commands: list[str] = ["#!/usr/bin/env bash", "set -e", f"# OpenFlow 1.3 RL rules for {topology_name.upper()} @ {time_label}"]
    per_router_rules: dict[int, list[str]] = {int(r): [] for r in routers}

    dir_rl_loads: dict[tuple[int, int], float] = {}
    dir_flow_counts: dict[tuple[int, int], int] = {}
    applied_routes = 0
    skipped_routes = 0

    for pair_key, path in routes.items():
        if "->" not in pair_key or len(path) < 1:
            skipped_routes += 1
            continue
        src_host, dst_host = pair_key.split("->", 1)
        if src_host not in hosts or dst_host not in hosts:
            skipped_routes += 1
            continue

        # Validate every hop exists on physical topology
        valid_hops = True
        for i in range(len(path) - 1):
            hop = (int(path[i]), int(path[i + 1]))
            if hop not in inter_ports:
                valid_hops = False
                break
        if not valid_hops:
            skipped_routes += 1
            continue

        src_ip = hosts[src_host]["ip"].split("/")[0]
        dst_ip = hosts[dst_host]["ip"].split("/")[0]
        dst_mac = hosts[dst_host]["mac"]
        demand = demands.get(pair_key, 0.0)

        for i, curr_r in enumerate(path):
            curr_r = int(curr_r)
            if i == len(path) - 1:
                out_port = host_ports[curr_r]
                flow_spec = (
                    f"priority={priority},ip,nw_src={src_ip},nw_dst={dst_ip},"
                    f"actions=mod_dl_src:{ROUTER_VIRTUAL_MAC},mod_dl_dst:{dst_mac},output:{out_port}"
                )
            else:
                next_r = int(path[i + 1])
                out_port = inter_ports[(curr_r, next_r)]
                flow_spec = f"priority={priority},ip,nw_src={src_ip},nw_dst={dst_ip},actions=output:{out_port}"
                dir_rl_loads[(curr_r, next_r)] = dir_rl_loads.get((curr_r, next_r), 0.0) + demand
                dir_flow_counts[(curr_r, next_r)] = dir_flow_counts.get((curr_r, next_r), 0) + 1

            per_router_rules[curr_r].append(flow_spec)
            ovs_commands.append(f"ovs-ofctl -O OpenFlow13 add-flow r{curr_r} {shlex.quote(flow_spec)}")

        applied_routes += 1

    # Push live OpenFlow rules & static gateway ARP if Mininet instance is active
    live_installed_flows = 0
    if net is not None:
        for host_name, cfg in hosts.items():
            h_node = net.get(host_name)
            h_node.cmd(f"arp -s {cfg['gateway']} {ROUTER_VIRTUAL_MAC}")

        for r_id, flow_specs in per_router_rules.items():
            if not flow_specs:
                continue
            r_node = net.get(f"r{r_id}")
            # Batch install via stdin file / ovs-ofctl add-flows for speed
            batch_file = f"/tmp/rl_flows_{topo_lower}_r{r_id}.txt"
            Path(batch_file).write_text("\n".join(flow_specs) + "\n", encoding="utf-8")
            r_node.cmd(f"ovs-ofctl -O OpenFlow13 add-flows r{r_id} {batch_file}")
            live_installed_flows += len(flow_specs)

    rules_path = out_dir / f"{topo_lower}_openflow_rules.sh"
    rules_path.write_text("\n".join(ovs_commands) + "\n", encoding="utf-8")

    # Build post-apply physical link state table
    link_rows = []
    for u, v in links:
        u_i, v_i = int(u), int(v)
        load_uv = dir_rl_loads.get((u_i, v_i), 0.0)
        load_vu = dir_rl_loads.get((v_i, u_i), 0.0)
        bottleneck_load = max(load_uv, load_vu)
        flows_uv = dir_flow_counts.get((u_i, v_i), 0) + dir_flow_counts.get((v_i, u_i), 0)
        util, delay_ms, loss = _compute_qos(bottleneck_load, capacity_mbps)

        link_rows.append(
            {
                "time": time_label,
                "link_id": f"r{u_i}-r{v_i}",
                "src_host": f"h{u_i}",
                "dst_host": f"h{v_i}",
                "src_port": inter_ports[(u_i, v_i)],
                "dst_port": inter_ports[(v_i, u_i)],
                "load_mbps": round(bottleneck_load, 6),
                "capacity_mbps": float(capacity_mbps),
                "U_utilization": round(util, 6),
                "B_available_mbps": round(max(capacity_mbps - bottleneck_load, 0.0), 6),
                "D_delay_ms": round(delay_ms, 6),
                "L_packet_loss": round(loss, 8),
                "active_rl_flows": flows_uv,
            }
        )

    applied_csv_path = out_dir / f"{topo_lower}_applied_topo_metrics.csv"
    fieldnames = [
        "time",
        "link_id",
        "src_host",
        "dst_host",
        "src_port",
        "dst_port",
        "load_mbps",
        "capacity_mbps",
        "U_utilization",
        "B_available_mbps",
        "D_delay_ms",
        "L_packet_loss",
        "active_rl_flows",
    ]
    with applied_csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(link_rows)

    _restore_sudo_ownership(out_dir.parent, out_dir, rules_path, applied_csv_path)

    total_flow_entries = sum(len(v) for v in per_router_rules.values())
    max_util = max((row["U_utilization"] for row in link_rows), default=0.0)

    summary = {
        "topology": topology_name.upper(),
        "time": time_label,
        "mode": "live_mininet_ovs" if net is not None else "topology_port_compiled",
        "routers": len(routers),
        "physical_links": len(links),
        "applied_od_routes": applied_routes,
        "skipped_od_routes": skipped_routes,
        "total_openflow_entries": total_flow_entries,
        "live_installed_flows": live_installed_flows,
        "post_apply_mlu": round(float(max_util), 6),
        "openflow_script": str(rules_path),
        "applied_metrics_csv": str(applied_csv_path),
    }

    print("=" * 64)
    print(f"APPLIED RL DECISIONS TO TOPOLOGY: {summary['topology']} ({summary['mode']})")
    print("=" * 64)
    print(f"Routers / Links     : {summary['routers']} routers, {summary['physical_links']} links")
    print(f"Applied Host Routes : {applied_routes} OD pairs ({total_flow_entries} OpenFlow 1.3 rules)")
    print(f"Post-Apply MLU      : {summary['post_apply_mlu']:.4f}")
    print(f"OpenFlow Rules File : {rules_path}")
    print(f"Applied Link Metrics: {applied_csv_path}")
    print("=" * 64)

    if output_dir is None:
        update_pipeline_status(
            stage="TOPO_APPLIED",
            topology=topo_lower,
            message=(
                f"[{summary['topology']}] Đã áp dụng {applied_routes} luồng định tuyến RL vào Topology "
                f"({total_flow_entries} OpenFlow rules | Post-Apply MLU: {summary['post_apply_mlu'] * 100:.1f}%)"
            ),
        )

    return summary
