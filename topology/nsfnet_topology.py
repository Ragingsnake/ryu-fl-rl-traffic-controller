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
import os
import time
import threading

from mininet.topo import Topo
from mininet.net import Mininet
from mininet.node import RemoteController, OVSSwitch
from mininet.link import TCLink
from mininet.cli import CLI
from mininet.log import setLogLevel, info
from delay_loss_monitor import DelayLossMonitor
from traffic_generator import TrafficGenerator



# ============================================================
# 1. NSFNET ROUTERS
# ============================================================

ROUTERS = {
    0: "Seattle",
    1: "Palo Alto",
    2: "San Diego",
    3: "Salt Lake City",
    4: "Boulder",
    5: "Lincoln",
    6: "Houston",
    7: "Champaign",
    8: "Ann Arbor",
    9: "Atlanta",
    10: "Pittsburgh",
    11: "Ithaca",
    12: "College Park",
    13: "Princeton",
}

# ============================================================
# 2. NSFNET PHYSICAL LINKS
# ============================================================

LINKS = [
    (0, 1), (0, 2), (0, 7),
    (1, 2), (1, 3), (1, 8),
    (2, 6),
    (3, 4),
    (4, 5), (4, 6),
    (5, 7),
    (7, 10),
    (8, 11), (8, 13),
    (9, 6), (9, 10),
    (10, 11), (10, 13),
    (11, 12),
    (12, 13), (12, 6),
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
# 4. NSFNET TOPOLOGY
# ============================================================

class MonitorCLI(CLI):

    def __init__(self, net, monitor, traffic, scenario, duration):
        self.monitor = monitor
        self.traffic = traffic
        self.scenario = scenario
        self.duration = duration
        self.traffic_thread = None

        super().__init__(net)

    def run_traffic(self):

        if self.scenario == "normal":
            self.traffic.normal(
                duration=self.duration,
                rate="10M"
            )

        elif self.scenario == "gradual":
            self.traffic.gradual(
                duration=self.duration,
                start_rate="10M",
                end_rate="25M",
                steps=5
            )

        elif self.scenario == "spike":
            self.traffic.spike(
                duration=self.duration,
                normal_rate="10M",
                high_rate="35M",
                spike_start=30,
                spike_duration=20
            )

        elif self.scenario == "link_failure":
            self.traffic.link_failure(
                duration=self.duration,
                rate="15M",
                link=("r0", "r1"),
                down_seconds=30
            )

    def preloop(self):
        self.monitor.start()
        self.traffic_thread = threading.Thread(
            target=self.run_traffic,
            daemon=True
        )

        self.traffic_thread.start()
        super().preloop()

    def postloop(self):
        if self.traffic_thread is not None:
            self.traffic_thread.join()

        self.traffic.stop()
        self.monitor.stop()
        super().postloop()

class NSFNETTopo(Topo):
    """
    11 logical routers implemented by Open vSwitch datapaths.

    Inter-router links are created before host links so that
    router interconnection ports remain consistently numbered.
    """

    def build(self):
        routers = {}

        # Create 11 OVS routers (dpid: 1 -> 11)
        for router_id in ROUTERS:
            routers[router_id] = self.addSwitch(
                f"r{router_id}",
                dpid=f"{router_id + 1:016x}",
                protocols="OpenFlow13",
                failMode="secure",
            )

        # Create 14 bidirectional inter-router links
        for src, dst in LINKS:
            self.addLink(
                routers[src],
                routers[dst],
                bw=100,
            )

        # Create and connect all 11 end hosts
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


# ============================================================
# 5. START MININET
# ============================================================

def run(controller_ip="127.0.0.1", controller_port=6633, scenario="normal", duration=120):
    topo = NSFNETTopo()

    net = Mininet(
        topo=topo,
        controller=None,
        switch=OVSSwitch,
        link=TCLink,
        autoSetMacs=False,
        autoStaticArp=False,
        build=True,
    )

    # Add Ryu Remote Controller
    net.addController(
        "c0",
        controller=RemoteController,
        ip=controller_ip,
        port=int(controller_port),
    )

    info("\n*** Starting Abilene topology\n")
    info(f"*** Routers: {len(ROUTERS)}\n")
    info(f"*** Inter-router links: {len(LINKS)}\n")
    info(f"*** End hosts: {len(HOSTS)}\n")

    # Start switches, hosts and controller connections
    net.start()

    # Lấy danh sách tất cả host
    hosts = net.hosts

    # Configure default gateways
    info("*** Configuring host default gateways\n")

    for host_name, config in HOSTS.items():
        net.get(host_name).cmd(
            f"ip route replace default via {config['gateway']}"
        )

    info("*** Default gateways configured\n")

    # Configure default gateways on all 11 end hosts
    info("*** Configuring host default gateways\n")
    for host_name, config in HOSTS.items():
        net.get(host_name).cmd(f"ip route replace default via {config['gateway']}")

    info("*** Default gateways configured for all hosts (h0 - h10)\n")
    info(f"*** Ryu Controller: {controller_ip}:{controller_port}\n")

    delay_loss_monitor = DelayLossMonitor(
        net=net,
        interval=10,
        ping_count=3,
        max_workers=20,
        output_file=os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "network_stats.csv"
        ),
        controller_ip=controller_ip,
        controller_port=9999
    )
    
    # Initialize Traffic Generator
    traffic = TrafficGenerator(
        net=net,

        flows=[
            ("h0", "h10"),
            ("h1", "h9"),
            ("h2", "h8"),
            ("h3", "h7"),
            ("h4", "h6"),
        ],

        base_rate="10M",
        max_rate="25M",
        spike_rate="35M",

        link_to_fail=("r0", "r1"),
        link_down_seconds=30
    )

    try:
        info("*** Starting Mininet CLI\n")
        MonitorCLI(
            net,
            delay_loss_monitor,
            traffic,
            scenario,
            duration
        )

    finally:
        delay_loss_monitor.stop()
        traffic.stop()
        info("*** Stopping NSFNET topology\n")
        net.stop()


# ============================================================
# 6. MAIN
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="11-router Abilene Backbone topology."
    )
    
    parser.add_argument(
        "--scenario",
        choices=["normal", "gradual", "spike", "link_failure"],
        default="normal",
        help="Traffic generation scenario"
    )
    
    parser.add_argument(
        "--duration",
        type=int,
        default=120,
        help="Traffic duration in seconds"
    )

    parser.add_argument(
        "--controller",
        default="127.0.0.1",
        help="Ryu Controller IP address",
    )

    parser.add_argument(
        "--port",
        type=int,
        default=6633,
        help="Ryu OpenFlow port",
    )

    args = parser.parse_args()

    setLogLevel("info")

    run(
        controller_ip=args.controller,
        controller_port=args.port,
        scenario=args.scenario,
        duration=args.duration
    )
