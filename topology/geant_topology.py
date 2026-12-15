#!/usr/bin/env python3
"""
11-router Abilene Backbone topology for Mininet + Ryu/OpenFlow 1.3.

Topology:
- 11 OVS logical routers: r0-r10
- 14 bidirectional inter-router links
- 11 end hosts: h0-h10 (each attached to its corresponding router)

End hosts:
- h{i}: 10.0.{i}.2/24, gateway 10.0.{i}.1

Ryu Controller:
- Default IP: 127.0.0.1
- Default port: 6633
"""

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from topology.rl_topo_applicator import apply_rl_decisions_to_topology

try:
    from mininet.cli import CLI
    from mininet.link import TCLink
    from mininet.log import info, setLogLevel
    from mininet.net import Mininet
    from mininet.node import OVSSwitch, RemoteController
    from mininet.topo import Topo

    MININET_AVAILABLE = True
except ImportError:
    Topo = object  # type: ignore[assignment,misc]
    MININET_AVAILABLE = False


# ============================================================
# 1. GEANT ROUTERS 
# ============================================================

ROUTERS = {
    0: "London",
    1: "Dublin",
    2: "Paris",
    3: "Brussels",
    4: "Boulder",
    5: "Lincoln",
    6: "Copenhagen",
    7: "Stockholm",
    8: "Frankfurt",
    9: "Zurich",
    10: "Vienna",
    11: "Madrid",
    12: "Milan",
    13: "Lisbon",
    14: "Munich",
    15: "Rome",
    16: "Budapest",
    17: "Athens",
    18: "Sofia",
    19: "Istanbul",
    20: "Kyiv",
    21: "Moscow",
    22: "St. Petersburg",
}

# ============================================================
# 2. GEANT PHYSICAL LINKS 
# ============================================================

LINKS = [
    (0, 1),
    (0, 3),
    (0, 4),
    (1, 2),
    (1, 3),
    (2, 3),
    (2, 9),
    (3, 4),
    (3, 8),

    (4, 5),
    (5, 6),
    (5, 8),
    (6, 7),
    (7, 10),
    (8, 9),
    (8, 10),
    (9, 11),
    (9, 12),
    (10, 14),
    (11, 12),
    (11, 13),
    (12, 13),
    (12, 14),
    (12, 15),
    (13, 15),

    (14, 16),
    (15, 16),
    (15, 17),
    (16, 18),
    (16, 20),
    (17, 18),
    (18, 19),
    (19, 20),
    (20, 21),
    (21, 22)
]

# ============================================================
# 3. END HOST CONFIGURATION
# ============================================================

HOSTS = {
    f"h{i}": {
        "ip": f"10.0.{i}.2/24",
        "mac": f"00:00:00:00:00:{i + 1:02x}",  # 00:00:00:00:00:01 -> 00:00:00:00:00:0b
        "gateway": f"10.0.{i}.1",
        "router": i,
    }
    for i in range(len(ROUTERS))
}


# ============================================================
# 4. GEANT TOPOLOGY
# ============================================================

class GeantTopo(Topo):
    """
    23 logical routers implemented by Open vSwitch datapaths.

    Inter-router links are created before host links so that
    router interconnection ports remain consistently numbered.
    """

    def build(self):
        routers = {}

        for router_id in ROUTERS:
            routers[router_id] = self.addSwitch(
                f"r{router_id}",
                dpid=f"{router_id + 1:016x}",
                protocols="OpenFlow13",
                failMode="secure",
            )

        for src, dst in LINKS:
            self.addLink(
                routers[src],
                routers[dst],
                bw=100,
            )

        for host_name, config in HOSTS.items():
            host = self.addHost(
                host_name,
                ip=config["ip"],
                mac=config["mac"],
            )
            self.addLink(
                host,
                routers[config["router"]],
                bw=100,
            )


# Alias kept for backward compatibility
AbileneTopo = GeantTopo


# ============================================================
# 5. START MININET & APPLY RL ROUTING
# ============================================================

def run(
    controller_ip="127.0.0.1",
    controller_port=6633,
    apply_rl=True,
    routing_json=None,
    headless=False,
    no_cli=False,
):
    if headless or not MININET_AVAILABLE:
        if not headless and not MININET_AVAILABLE:
            print("[GEANT] Mininet not installed on this OS; compiling & applying RL rules to topology port map.")
        return apply_rl_decisions_to_topology(
            topology_name="geant",
            routers=ROUTERS,
            links=LINKS,
            hosts=HOSTS,
            routing_json_path=Path(routing_json) if routing_json else None,
            net=None,
        )

    topo = GeantTopo()

    net = Mininet(
        topo=topo,
        controller=None,
        switch=OVSSwitch,
        link=TCLink,
        autoSetMacs=False,
        autoStaticArp=False,
        build=True,
    )

    net.addController(
        "c0",
        controller=RemoteController,
        ip=controller_ip,
        port=int(controller_port),
    )

    info("\n*** Starting GEANT topology\n")
    info(f"*** Routers: {len(ROUTERS)}\n")
    info(f"*** Inter-router links: {len(LINKS)}\n")
    info(f"*** End hosts: {len(HOSTS)}\n")

    net.start()

    info("*** Configuring host default gateways\n")
    for host_name, config in HOSTS.items():
        net.get(host_name).cmd(f"ip route replace default via {config['gateway']}")

    info(f"*** Ryu Controller: {controller_ip}:{controller_port}\n")

    if apply_rl:
        info("*** Applying RL routing decisions onto GEANT OVS routers\n")
        apply_rl_decisions_to_topology(
            topology_name="geant",
            routers=ROUTERS,
            links=LINKS,
            hosts=HOSTS,
            routing_json_path=Path(routing_json) if routing_json else None,
            net=net,
        )

    info("\n*** GEANT topology started successfully\n")
    time.sleep(2)

    try:
        if no_cli:
            net.pingAll()
        else:
            CLI(net)
    finally:
        info("*** Stopping GEANT topology\n")
        net.stop()


# ============================================================
# 6. MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="23-router GEANT Backbone topology integrated with FL+RL routing."
    )
    parser.add_argument("--controller", default="127.0.0.1", help="Ryu Controller IP address")
    parser.add_argument("--port", type=int, default=6633, help="Ryu OpenFlow port")
    parser.add_argument("--apply_rl", action="store_true", default=True, help="Apply RL routing decisions")
    parser.add_argument("--no_rl", action="store_true", help="Disable applying RL routing rules on startup")
    parser.add_argument("--routing_json", type=str, default=None, help="Path to geant_routing_decisions.json")
    parser.add_argument("--headless", action="store_true", help="Compile & verify RL topology rules without Mininet")
    parser.add_argument("--no_cli", action="store_true", help="Run pingAll verification and exit without CLI")

    args = parser.parse_args()
    if MININET_AVAILABLE and not args.headless:
        setLogLevel("info")

    run(
        controller_ip=args.controller,
        controller_port=args.port,
        apply_rl=not args.no_rl,
        routing_json=args.routing_json,
        headless=args.headless,
        no_cli=args.no_cli,
    )
