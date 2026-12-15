"""Tests for applying RL routing decisions onto Abilene, GEANT, and NSFNET topologies."""

import json
from pathlib import Path

import pandas as pd

from topology import abilene_topology, geant_topology, nsfnet_topology
from topology.rl_topo_applicator import apply_rl_decisions_to_topology, build_port_map


def test_port_maps_for_all_three_topologies():
    for mod, expected_routers, expected_links in [
        (abilene_topology, 11, 14),
        (nsfnet_topology, 14, 21),
        (geant_topology, 23, 35),
    ]:
        assert len(mod.ROUTERS) == expected_routers
        assert len(mod.LINKS) == expected_links
        inter_ports, host_ports = build_port_map(mod.ROUTERS, mod.LINKS, mod.HOSTS)
        assert len(inter_ports) == expected_links * 2
        assert len(host_ports) == expected_routers


def test_apply_rl_decisions_compiles_openflow_rules_and_metrics(tmp_path: Path):
    routing_json = tmp_path / "abilene_routing_decisions.json"
    routing_csv = tmp_path / "abilene_routing_decisions.csv"

    routing_json.write_text(
        json.dumps(
            {
                "topology": "ABILENE",
                "time": "2026-12-15-15-00",
                "routes": {
                    "h0->h2": [0, 1, 2],
                    "h3->h2": [3, 0, 1, 2],
                },
            }
        ),
        encoding="utf-8",
    )
    pd.DataFrame(
        [
            {"src_host": "h0", "dst_host": "h2", "demand_mbps": 15.0},
            {"src_host": "h3", "dst_host": "h2", "demand_mbps": 10.0},
        ]
    ).to_csv(routing_csv, index=False)

    summary = apply_rl_decisions_to_topology(
        topology_name="abilene",
        routers=abilene_topology.ROUTERS,
        links=abilene_topology.LINKS,
        hosts=abilene_topology.HOSTS,
        routing_json_path=routing_json,
        routing_csv_path=routing_csv,
        output_dir=tmp_path,
        capacity_mbps=100.0,
    )

    assert summary["applied_od_routes"] == 2
    assert summary["total_openflow_entries"] == 3 + 4
    rules_text = Path(summary["openflow_script"]).read_text(encoding="utf-8")
    assert "ovs-ofctl -O OpenFlow13 add-flow r0" in rules_text
    assert "nw_src=10.0.3.2,nw_dst=10.0.2.2" in rules_text

    df_metrics = pd.read_csv(summary["applied_metrics_csv"])
    assert len(df_metrics) == 14
    r1_r2 = df_metrics[df_metrics["link_id"] == "r1-r2"].iloc[0]
    assert r1_r2["load_mbps"] == 25.0
    assert r1_r2["active_rl_flows"] == 2
