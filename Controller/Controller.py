#!/usr/bin/env python3
"""
Universal SDN L3 Router & Topology-Aware Controller (OpenFlow 1.3)
- Automatically discovers any arbitrary topology via LLDP (requires --observe-links flag)
- Dynamically learns MAC / IP / attachment points of all end hosts
- Packet buffering for unknown destinations (prevents 1st-packet loss during ARP discovery)
- Proxy ARP: Directly answers ARP requests (prevents broadcast storms in loopy topologies)
- ICMP Responder: Answers ping (ICMP Echo Request) to any router gateway IP (10.0.x.1)
- Shortest Path Routing (Dijkstra) between any pair of hosts across different subnets
"""

import networkx as nx
import csv
import os
import time
import json
import socket
import re
import threading
from datetime import datetime

from ryu.lib import hub
from ryu.base import app_manager
from ryu.controller import ofp_event
from ryu.controller.handler import CONFIG_DISPATCHER, MAIN_DISPATCHER, set_ev_cls
from ryu.ofproto import ofproto_v1_3
from ryu.lib.packet import packet, ethernet, ether_types, arp, ipv4, icmp
from ryu.topology import event
from ryu.topology.api import get_switch, get_link


class UniversalRouterController(app_manager.RyuApp):
    OFP_VERSIONS = [ofproto_v1_3.OFP_VERSION]

    def __init__(self, *args, **kwargs):
        super(UniversalRouterController, self).__init__(*args, **kwargs)

        # Directed graph: nodes are switch DPIDs, edges are links with output ports.
        self.net = nx.DiGraph()

        # Connected switches: {dpid: datapath}
        self.datapaths = {}
        
        self.host_ip_to_name = {
            f"10.0.{i}.2": f"h{i}"
            for i in range(32)
        }
        self.name_to_host_ip = {v: k for k, v in self.host_ip_to_name.items()}
        self.routing_dir = os.path.abspath(
            os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "routing")
        )
        self.rl_routing_json_env = os.environ.get("RL_ROUTING_JSON")
        self.rl_routes_cache = {}
        self.rl_link_weights = {}
        self._rl_last_mtime = 0.0
        self._rl_last_path = None

        # Learned hosts: {ip: {"mac": mac, "dpid": dpid, "port": port}}
        self.hosts = {}

        # Buffered packets waiting for destination host discovery.
        self.packet_buffer = {}

        # Virtual MAC address representing router gateways.
        self.ROUTER_MAC = "00:00:00:00:fe:fe"

        # Traffic monitoring configuration.
        self.stats_interval = 5
        self.link_bw_mbps = 100.0
        self.port_stats_previous = {}
        # Save CSV next to this controller file.
        self.stats_csv = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "network_stats.csv"
        )

        # Delay/Loss is measured by a Mininet-side probe and sent to Ryu via UDP.
        self.delay_loss_udp_host = "0.0.0.0"
        self.delay_loss_udp_port = 9999
        self.csv_lock = hub.Semaphore(1)

        # Metrics for the Reinforcement Learning (RL) agent.
        self.rl_metrics_interval = 5
        self.metrics_max_age = 15
        self.latest_port_stats = {}       # {(dpid, port): latest rate/utilization}
        self.latest_delay_loss = {}       # {(source, destination): latest probe result}
        self.rl_metrics_csv = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "rl_metrics.csv"
        )

        # Create a separate CSV that RL can read without parsing raw port records.
        if not os.path.exists(self.rl_metrics_csv) or os.path.getsize(self.rl_metrics_csv) == 0:
            with open(self.rl_metrics_csv, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp",
                    "throughput_mbps",
                    "e2e_delay_ms",
                    "packet_loss_ratio_pct",
                    "mlu_pct"
                ])

        # Create CSV file and header once.
        if not os.path.exists(self.stats_csv) or os.path.getsize(self.stats_csv) == 0:
            with open(self.stats_csv, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp",
                    "record_type",

                    # Switch port information
                    "dpid",
                    "port",
                    "rx_mbps",
                    "tx_mbps",
                    "rx_utilization_pct",
                    "tx_utilization_pct",
                    "rx_packets",
                    "tx_packets",
                    "rx_errors",
                    "tx_errors",

                    ])

        # Start background tasks only after all attributes are initialized.
        self.monitor_thread = hub.spawn(self._topology_sync_loop)
        self.stats_thread = hub.spawn(self._monitor_ports)
        self.delay_loss_thread = hub.spawn(self._receive_delay_loss)
        self.rl_metrics_thread = hub.spawn(self._write_rl_metrics_loop)
        self.rl_sync_thread = hub.spawn(self._rl_route_sync_loop)

    def _topology_sync_loop(self):
        """Refresh the discovered switch/link topology every 2 seconds."""
        while True:
            hub.sleep(2)
            try:
                self.update_topology(None)
            except Exception as e:
                self.logger.exception("Topology synchronization failed: %s", e)

    def _monitor_ports(self):
        """Request OpenFlow port counters from every connected switch."""
        while True:
            for datapath in list(self.datapaths.values()):
                try:
                    ofproto = datapath.ofproto
                    parser = datapath.ofproto_parser
                    request = parser.OFPPortStatsRequest(
                        datapath,
                        0,
                        ofproto.OFPP_ANY
                    )
                    datapath.send_msg(request)
                except Exception as e:
                    self.logger.warning(
                        "Could not request port stats from switch %s: %s",
                        datapath.id,
                        e
                    )
            hub.sleep(self.stats_interval)

    def _receive_delay_loss(self):
        """
        Receive RTT and packet-loss measurements from a Mininet-side probe.
        Each UDP JSON message represents one source-destination measurement.
        """
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.delay_loss_udp_host, self.delay_loss_udp_port))
        self.logger.info(
            "[Delay/Loss] UDP receiver listening on %s:%s",
            self.delay_loss_udp_host,
            self.delay_loss_udp_port
        )

        while True:
            try:
                data, address = sock.recvfrom(4096)
                item = json.loads(data.decode("utf-8"))

                source = str(item["source"])
                destination = str(item["destination"])
                rtt_avg = item.get("rtt_avg_ms")
                packet_loss = item.get("packet_loss_pct")
                transmitted = item.get("ping_transmitted")
                received = item.get("ping_received")
                timestamp = item.get("timestamp") or time.strftime(
                    "%Y-%m-%d %H:%M:%S", time.localtime()
                )

                # Keep the newest measurement for each host pair for RL metrics.
                pair_key = (source, destination)
                self.latest_delay_loss[pair_key] = {
                    "received_at": time.time(),
                    "rtt_avg_ms": (
                        float(rtt_avg) if rtt_avg not in (None, "") else None
                    ),
                    "packet_loss_pct": (
                        float(packet_loss) if packet_loss not in (None, "") else None
                    ),
                    "ping_transmitted": (
                        int(transmitted) if transmitted not in (None, "") else 0
                    ),
                    "ping_received": (
                        int(received) if received not in (None, "") else 0
                    )
                }

                # Same 18-column CSV structure as the port-stat records.
                row = [
                    timestamp, "end_to_end", source, destination,
                    "", "", "", "", "", "", "", "", "", "",
                    rtt_avg if rtt_avg is not None else "",
                    packet_loss if packet_loss is not None else "",
                    transmitted if transmitted is not None else "",
                    received if received is not None else ""
                ]

                with self.csv_lock:
                    with open(self.stats_csv, "a", newline="") as f:
                        csv.writer(f).writerow(row)

                self.logger.info(
                    "[Delay/Loss] %s -> %s | RTT: %s ms | Loss: %s%%",
                    source, destination, rtt_avg, packet_loss
                )

            except (ValueError, KeyError, UnicodeDecodeError) as e:
                self.logger.warning("[Delay/Loss] Invalid UDP measurement: %s", e)
            except OSError as e:
                self.logger.error("[Delay/Loss] UDP/CSV error: %s", e)
                hub.sleep(1)
            except Exception as e:
                self.logger.exception("[Delay/Loss] Receiver error: %s", e)


    @set_ev_cls(ofp_event.EventOFPPortStatsReply, MAIN_DISPATCHER)
    def port_stats_reply_handler(self, ev):
        """Calculate per-port RX/TX rates and append them to the CSV file."""
        msg = ev.msg
        datapath = msg.datapath
        dpid = datapath.id

        current_time = time.time()
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(current_time))
        rows = []

        for stat in msg.body:
            port_no = stat.port_no

            # Ignore reserved OpenFlow ports.
            if port_no >= datapath.ofproto.OFPP_MAX:
                continue

            key = (dpid, port_no)
            current_rx = stat.rx_bytes
            current_tx = stat.tx_bytes

            previous = self.port_stats_previous.get(key)
            if previous is not None:
                elapsed = current_time - previous["time"]

                if elapsed > 0:
                    # max() protects against counter reset/restart.
                    rx_delta = max(0, current_rx - previous["rx_bytes"])
                    tx_delta = max(0, current_tx - previous["tx_bytes"])

                    # Convert bytes over the interval to megabits per second.
                    rx_mbps = (rx_delta * 8.0) / elapsed / 1_000_000
                    tx_mbps = (tx_delta * 8.0) / elapsed / 1_000_000

                    rx_util = (rx_mbps / self.link_bw_mbps) * 100.0
                    tx_util = (tx_mbps / self.link_bw_mbps) * 100.0

                    self.latest_port_stats[key] = {
                        "sampled_at": current_time,
                        "rx_mbps": rx_mbps,
                        "tx_mbps": tx_mbps,
                        "rx_utilization_pct": rx_util,
                        "tx_utilization_pct": tx_util
                    }

                    rows.append([
                        timestamp,
                        "port",
                        dpid,
                        port_no,
                        round(rx_mbps, 4),
                        round(tx_mbps, 4),
                        round(rx_util, 2),
                        round(tx_util, 2),
                        stat.rx_packets,
                        stat.tx_packets,
                        stat.rx_errors,
                        stat.tx_errors,
                    ])

            # Store current counters for the next sample.
            self.port_stats_previous[key] = {
                "time": current_time,
                "rx_bytes": current_rx,
                "tx_bytes": current_tx
            }

        if rows:
            try:
                with self.csv_lock:
                    with open(self.stats_csv, "a", newline="") as f:
                        writer = csv.writer(f)
                        writer.writerows(rows)

                self.logger.info(
                    "[Port Stats] Switch %s: recorded %s ports",
                    dpid,
                    len(rows)
                )
            except OSError as e:
                self.logger.error("Could not write %s: %s", self.stats_csv, e)

    def _write_rl_metrics_loop(self):
        """Aggregate current network measurements into rl_metrics.csv."""
        while True:
            hub.sleep(self.rl_metrics_interval)
            try:
                now = time.time()
                timestamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now))

                # Identify switch-to-switch output ports from the discovered topology.
                inter_switch_ports = {
                    (src_dpid, link_data["port"])
                    for src_dpid, _dst_dpid, link_data in self.net.edges(data=True)
                    if "port" in link_data
                }

                # Use fresh port samples only; stale counters must not affect RL state.
                fresh_ports = {
                    key: value
                    for key, value in self.latest_port_stats.items()
                    if now - value["sampled_at"] <= self.metrics_max_age
                }

                # Aggregate throughput at host-facing egress ports.
                # Inter-switch ports are excluded to avoid counting traffic at every hop.
                host_egress_rates = [
                    value["tx_mbps"]
                    for key, value in fresh_ports.items()
                    if key not in inter_switch_ports
                ]
                throughput_mbps = (
                    sum(host_egress_rates)
                    if self.net.number_of_edges() > 0 and host_egress_rates
                    else None
                )

                # MLU is the maximum TX utilization over all directed inter-switch links.
                link_utilizations = [
                    fresh_ports[key]["tx_utilization_pct"]
                    for key in inter_switch_ports
                    if key in fresh_ports
                ]
                mlu_pct = max(link_utilizations) if link_utilizations else None

                # Keep only recent end-to-end probe measurements.
                fresh_delay_loss = [
                    value
                    for value in self.latest_delay_loss.values()
                    if now - value["received_at"] <= self.metrics_max_age
                ]

                # Average RTT across pairs that received at least one ping reply.
                valid_rtts = [
                    value["rtt_avg_ms"]
                    for value in fresh_delay_loss
                    if value["rtt_avg_ms"] is not None
                    and value["ping_received"] > 0
                ]
                e2e_delay_ms = (
                    sum(valid_rtts) / len(valid_rtts) if valid_rtts else None
                )

                # Weighted PLR: total lost packets / total transmitted packets.
                total_transmitted = sum(
                    value["ping_transmitted"] for value in fresh_delay_loss
                )
                total_received = sum(
                    value["ping_received"] for value in fresh_delay_loss
                )
                packet_loss_ratio_pct = (
                    ((total_transmitted - total_received) / total_transmitted) * 100.0
                    if total_transmitted > 0 else None
                )

                row = [
                    timestamp,
                    "" if throughput_mbps is None else round(throughput_mbps, 4),
                    "" if e2e_delay_ms is None else round(e2e_delay_ms, 4),
                    "" if packet_loss_ratio_pct is None else round(packet_loss_ratio_pct, 4),
                    "" if mlu_pct is None else round(mlu_pct, 4)
                ]

                with self.csv_lock:
                    with open(self.rl_metrics_csv, "a", newline="") as f:
                        csv.writer(f).writerow(row)

                self.logger.info(
                    "[RL Metrics] Throughput=%s Mbps | E2E Delay=%s ms | "
                    "PLR=%s%% | MLU=%s%%",
                    row[1] if row[1] != "" else "N/A",
                    row[2] if row[2] != "" else "N/A",
                    row[3] if row[3] != "" else "N/A",
                    row[4] if row[4] != "" else "N/A"
                )

            except Exception as e:
                self.logger.exception("[RL Metrics] Could not aggregate metrics: %s", e)

    # ============================================================
    # 1. SWITCH INITIALIZATION & TABLE-MISS FLOW
    # ============================================================
    @set_ev_cls(ofp_event.EventOFPSwitchFeatures, CONFIG_DISPATCHER)
    def switch_features_handler(self, ev):
        datapath = ev.msg.datapath
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser

        self.datapaths[datapath.id] = datapath

        # Install table-miss flow entry to forward unmatched packets to the controller
        match = parser.OFPMatch()
        actions = [parser.OFPActionOutput(ofproto.OFPP_CONTROLLER,
                                          ofproto.OFPCML_NO_BUFFER)]
        self.add_flow(datapath, 0, match, actions)

        self.logger.info(f"[Switch Connected] r{datapath.id - 1} (DPID: {datapath.id})")

    def add_flow(self, datapath, priority, match, actions, idle_timeout=0):
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser
        inst = [parser.OFPInstructionActions(ofproto.OFPIT_APPLY_ACTIONS, actions)]
        mod = parser.OFPFlowMod(
            datapath=datapath,
            priority=priority,
            match=match,
            instructions=inst,
            idle_timeout=idle_timeout
        )
        datapath.send_msg(mod)

    # ============================================================
    # 2. DYNAMIC TOPOLOGY DISCOVERY (LLDP)
    # ============================================================
    @set_ev_cls([event.EventSwitchEnter, event.EventSwitchLeave,
                 event.EventLinkAdd, event.EventLinkDelete])
    def update_topology(self, ev):
        switches = get_switch(self, None)
        links = get_link(self, None)

        old_nodes = self.net.number_of_nodes()
        old_edges = self.net.number_of_edges()

        self.net.clear()
        for sw in switches:
            self.net.add_node(sw.dp.id)

        for link in links:
            src = link.src.dpid
            dst = link.dst.dpid
            w = self.rl_link_weights.get((src, dst), 1.0)
            # Store output port and RL/FL-informed link metric for routing algorithms
            self.net.add_edge(src, dst, port=link.src.port_no, weight=w)

        new_nodes = self.net.number_of_nodes()
        new_edges = self.net.number_of_edges()

        if new_nodes != old_nodes or new_edges != old_edges:
            self.logger.info(
                f"[Topology Updated] Nodes: {new_nodes} | Directed Links: {new_edges}"
            )

    # ============================================================
    # 3. PACKET-IN HANDLER (HOST LEARNING, PROXY ARP, ICMP & L3 ROUTING)
    # ============================================================
    @set_ev_cls(ofp_event.EventOFPPacketIn, MAIN_DISPATCHER)
    def _packet_in_handler(self, ev):
        msg = ev.msg
        datapath = msg.datapath
        dpid = datapath.id
        in_port = msg.match['in_port']

        pkt = packet.Packet(msg.data)
        eth = pkt.get_protocol(ethernet.ethernet)

        # Ignore LLDP packets (used internally for topology discovery) and IPv6
        if eth.ethertype in (ether_types.ETH_TYPE_LLDP, ether_types.ETH_TYPE_IPV6):
            return

        # Check whether the ingress port is an inter-router link
        is_inter_router_port = any(
            data['port'] == in_port for _, _, data in self.net.out_edges(dpid, data=True)
        )

        # --- HANDLE ARP PACKETS (HOST LEARNING & PROXY ARP) ---
        arp_pkt = pkt.get_protocol(arp.arp)
        if arp_pkt:
            src_ip = arp_pkt.src_ip
            src_mac = arp_pkt.src_mac
            dst_ip = arp_pkt.dst_ip

            # Learn host location only if packet arrives from an edge (host-facing) port
            if not is_inter_router_port and src_ip not in self.hosts:
                self.hosts[src_ip] = {'mac': src_mac, 'dpid': dpid, 'port': in_port, "host_name": self.host_ip_to_name.get(src_ip, src_ip)}
                self.logger.info(f"[Host Learned] IP: {src_ip} | MAC: {src_mac} | Router: r{dpid-1} (port {in_port})")

                # Flush any buffered packets waiting for this newly discovered host
                if src_ip in self.packet_buffer:
                    for buf_src_ip, buf_msg in self.packet_buffer.pop(src_ip):
                        self.install_shortest_path(buf_src_ip, src_ip, buf_msg)

            # If host sends an ARP Request -> controller replies directly on behalf of the gateway/target
            if arp_pkt.opcode == arp.ARP_REQUEST:
                target_mac = self.hosts[dst_ip]['mac'] if dst_ip in self.hosts else self.ROUTER_MAC
                self.send_arp_reply(datapath, in_port, target_mac, dst_ip, src_mac, src_ip)
            return

        # --- HANDLE IPv4 PACKETS (ICMP GATEWAY PING & L3 ROUTING) ---
        ip_pkt = pkt.get_protocol(ipv4.ipv4)
        if ip_pkt:
            src_ip = ip_pkt.src
            dst_ip = ip_pkt.dst

            # Learn source host if the first packet is IPv4
            if not is_inter_router_port and src_ip not in self.hosts:
                self.hosts[src_ip] = {'mac': eth.src, 'dpid': dpid, 'port': in_port, "host_name": self.host_ip_to_name.get(src_ip, src_ip)}
                self.logger.info(f"[Host Learned] IP: {src_ip} | MAC: {eth.src} | Router: r{dpid-1} (port {in_port})")

            # Reply to ICMP Echo Request (ping) destined to any Router Gateway IP (10.0.x.1)
            icmp_pkt = pkt.get_protocol(icmp.icmp)
            if icmp_pkt and icmp_pkt.type == icmp.ICMP_ECHO_REQUEST and dst_ip.endswith(".1"):
                try:
                    target_router_id = int(dst_ip.split('.')[2])
                    if (target_router_id + 1) in self.datapaths:
                        self.send_icmp_reply(datapath, in_port, eth.src, src_ip, dst_ip, ip_pkt, icmp_pkt)
                except ValueError:
                    pass
                return

            # If destination host is unknown, buffer packet and send ARP probes out edge ports
            if dst_ip not in self.hosts:
                self.packet_buffer.setdefault(dst_ip, []).append((src_ip, msg))
                self.discover_host(dst_ip)
                return

            # Compute shortest path and install flow rules along the entire route
            self.install_shortest_path(src_ip, dst_ip, msg)

    # ============================================================
    # 4. ARP REPLY, ICMP REPLY & UNKNOWN HOST DISCOVERY
    # ============================================================
    def send_arp_reply(self, datapath, out_port, src_mac, src_ip, dst_mac, dst_ip):
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser

        pkt = packet.Packet()
        pkt.add_protocol(ethernet.ethernet(
            ethertype=ether_types.ETH_TYPE_ARP,
            dst=dst_mac,
            src=src_mac
        ))
        pkt.add_protocol(arp.arp(
            opcode=arp.ARP_REPLY,
            src_mac=src_mac,
            src_ip=src_ip,
            dst_mac=dst_mac,
            dst_ip=dst_ip
        ))
        pkt.serialize()

        actions = [parser.OFPActionOutput(out_port)]
        out = parser.OFPPacketOut(
            datapath=datapath,
            buffer_id=ofproto.OFP_NO_BUFFER,
            in_port=ofproto.OFPP_CONTROLLER,
            actions=actions,
            data=pkt.data
        )
        datapath.send_msg(out)

    def send_icmp_reply(self, datapath, out_port, dst_mac, dst_ip, src_ip, ip_pkt, icmp_pkt):
        """Send ICMP Echo Reply when a host pings a router gateway IP (10.0.x.1)"""
        ofproto = datapath.ofproto
        parser = datapath.ofproto_parser

        pkt = packet.Packet()
        pkt.add_protocol(ethernet.ethernet(
            ethertype=ether_types.ETH_TYPE_IP,
            dst=dst_mac,
            src=self.ROUTER_MAC
        ))
        pkt.add_protocol(ipv4.ipv4(
            dst=dst_ip,
            src=src_ip,
            proto=ip_pkt.proto
        ))
        pkt.add_protocol(icmp.icmp(
            type_=icmp.ICMP_ECHO_REPLY,
            code=icmp.ICMP_ECHO_REPLY_CODE,
            csum=0,
            data=icmp_pkt.data
        ))
        pkt.serialize()

        actions = [parser.OFPActionOutput(out_port)]
        out = parser.OFPPacketOut(
            datapath=datapath,
            buffer_id=ofproto.OFP_NO_BUFFER,
            in_port=ofproto.OFPP_CONTROLLER,
            actions=actions,
            data=pkt.data
        )
        datapath.send_msg(out)

    def discover_host(self, target_ip):
        """Broadcast ARP requests only on edge (non-inter-router) ports to locate target host"""
        parts = target_ip.split('.')
        if len(parts) != 4:
            return
        gw_ip = f"{parts[0]}.{parts[1]}.{parts[2]}.1"

        for dpid, datapath in self.datapaths.items():
            parser = datapath.ofproto_parser
            ofproto = datapath.ofproto
            inter_ports = {data['port'] for _, _, data in self.net.out_edges(dpid, data=True)}

            for port_no in datapath.ports:
                if port_no <= ofproto.OFPP_MAX and port_no not in inter_ports:
                    pkt = packet.Packet()
                    pkt.add_protocol(ethernet.ethernet(
                        ethertype=ether_types.ETH_TYPE_ARP,
                        dst="ff:ff:ff:ff:ff:ff",
                        src=self.ROUTER_MAC
                    ))
                    pkt.add_protocol(arp.arp(
                        opcode=arp.ARP_REQUEST,
                        src_mac=self.ROUTER_MAC,
                        src_ip=gw_ip,
                        dst_mac="00:00:00:00:00:00",
                        dst_ip=target_ip
                    ))
                    pkt.serialize()
                    actions = [parser.OFPActionOutput(port_no)]
                    datapath.send_msg(parser.OFPPacketOut(
                        datapath=datapath,
                        buffer_id=ofproto.OFP_NO_BUFFER,
                        in_port=ofproto.OFPP_CONTROLLER,
                        actions=actions,
                        data=pkt.data
                    ))

    # ============================================================
    # 5. ROUTING ALGORITHM (DIJKSTRA / CUSTOMIZABLE)
    # ============================================================
    def _resolve_rl_routing_json(self):
        """Auto-detect routing JSON matching the active topology switch count (11/14/23)."""
        if self.rl_routing_json_env:
            return self.rl_routing_json_env
        n_sw = len(self.datapaths) or self.net.number_of_nodes()
        if n_sw == 11:
            fname = "abilene_routing_decisions.json"
        elif n_sw == 14:
            fname = "nsfnet_routing_decisions.json"
        else:
            fname = "geant_routing_decisions.json"
        return os.path.join(self.routing_dir, fname)

    def _reload_rl_decisions_if_changed(self):
        """Reload RL routes and link weights when the JSON file changes on disk."""
        json_path = self._resolve_rl_routing_json()
        if not json_path or not os.path.exists(json_path):
            return False
        try:
            mtime = os.path.getmtime(json_path)
            if json_path == self._rl_last_path and mtime <= self._rl_last_mtime:
                return False
            with open(json_path, encoding="utf-8") as f:
                data = json.load(f)
            self.rl_routes_cache = data.get("routes", {})
            weights = {}
            for link_key, w_val in data.get("link_weights", {}).items():
                parts = str(link_key).split("-")
                if len(parts) == 2 and parts[0].startswith("r") and parts[1].startswith("r"):
                    u_dpid = int(parts[0][1:]) + 1
                    v_dpid = int(parts[1][1:]) + 1
                    weights[(u_dpid, v_dpid)] = max(float(w_val), 0.1)
                    weights[(v_dpid, u_dpid)] = max(float(w_val), 0.1)
            self.rl_link_weights = weights
            for (u_dpid, v_dpid), w_val in weights.items():
                if self.net.has_edge(u_dpid, v_dpid):
                    self.net[u_dpid][v_dpid]["weight"] = w_val
            self._rl_last_mtime = mtime
            self._rl_last_path = json_path
            self.logger.info(
                "[RL Sync] Loaded %d routes & %d link weights from %s",
                len(self.rl_routes_cache),
                len(weights) // 2,
                os.path.basename(json_path),
            )
            return True
        except Exception as e:
            self.logger.warning("[RL Routing] Failed to reload %s: %s", json_path, e)
            return False

    def _rl_route_sync_loop(self):
        """Periodically sync RL routing decisions and push flow mods for learned hosts."""
        while True:
            hub.sleep(5)
            if self._reload_rl_decisions_if_changed():
                self._push_proactive_rl_flows()

    def _push_proactive_rl_flows(self):
        """Proactively install/update OpenFlow rules for learned host pairs in RL table."""
        installed = 0
        for pair_key, router_ids in self.rl_routes_cache.items():
            if "->" not in pair_key or len(router_ids) < 2:
                continue
            src_h, dst_h = pair_key.split("->", 1)
            src_ip = self.name_to_host_ip.get(src_h)
            dst_ip = self.name_to_host_ip.get(dst_h)
            if not src_ip or not dst_ip or src_ip not in self.hosts or dst_ip not in self.hosts:
                continue
            dpid_path = [int(r) + 1 for r in router_ids]
            if all(
                dpid_path[i] in self.datapaths and self.net.has_edge(dpid_path[i], dpid_path[i + 1])
                for i in range(len(dpid_path) - 1)
            ) and dpid_path[-1] in self.datapaths:
                self._install_path_flows(src_ip, dst_ip, dpid_path, priority=20, idle_timeout=120)
                installed += 1
        if installed:
            self.logger.info("[RL Sync] Proactively pushed %d end-to-end RL routes to switches", installed)

    def _lookup_rl_path(self, src_ip, dst_ip):
        """Return RL-selected DPID path if routing JSON exists and hops are active."""
        self._reload_rl_decisions_if_changed()
        src_host = self.host_ip_to_name.get(src_ip)
        dst_host = self.host_ip_to_name.get(dst_ip)
        if not src_host or not dst_host:
            return None
        router_ids = self.rl_routes_cache.get(f"{src_host}->{dst_host}")
        if not router_ids or len(router_ids) < 2:
            return None
        dpid_path = [int(r) + 1 for r in router_ids]
        for i in range(len(dpid_path) - 1):
            if not self.net.has_edge(dpid_path[i], dpid_path[i + 1]):
                return None
        return dpid_path

    def _install_path_flows(self, src_ip, dst_ip, path, priority=10, idle_timeout=60):
        dst_info = self.hosts[dst_ip]
        dst_dpid = dst_info["dpid"]

        for i in range(len(path)):
            curr_dpid = path[i]
            dp = self.datapaths[curr_dpid]
            parser = dp.ofproto_parser

            if curr_dpid == dst_dpid:
                out_port = dst_info["port"]
                actions = [
                    parser.OFPActionSetField(eth_src=self.ROUTER_MAC),
                    parser.OFPActionSetField(eth_dst=dst_info["mac"]),
                    parser.OFPActionOutput(out_port),
                ]
            else:
                next_dpid = path[i + 1]
                out_port = self.net[curr_dpid][next_dpid]["port"]
                actions = [parser.OFPActionOutput(out_port)]

            match = parser.OFPMatch(
                eth_type=ether_types.ETH_TYPE_IP,
                ipv4_src=src_ip,
                ipv4_dst=dst_ip,
            )
            self.add_flow(dp, priority=priority, match=match, actions=actions, idle_timeout=idle_timeout)

    def install_shortest_path(self, src_ip, dst_ip, msg):
        src_info = self.hosts[src_ip]
        dst_info = self.hosts[dst_ip]

        src_dpid = src_info['dpid']
        dst_dpid = dst_info['dpid']

        path = self._lookup_rl_path(src_ip, dst_ip)
        is_rl = path is not None
        if path is None:
            try:
                path = nx.shortest_path(self.net, source=src_dpid, target=dst_dpid, weight='weight')
            except nx.NetworkXNoPath:
                self.logger.warning(f"[No Path] No route found from r{src_dpid-1} to r{dst_dpid-1}")
                return
            self.logger.info(f"[Route Installed - OSPF] {src_ip} -> {dst_ip} | Path: {[f'r{n-1}' for n in path]}")
        else:
            self.logger.info(f"[Route Installed - RL] {src_ip} -> {dst_ip} | Path: {[f'r{n-1}' for n in path]}")

        self._install_path_flows(
            src_ip,
            dst_ip,
            path,
            priority=20 if is_rl else 10,
            idle_timeout=120 if is_rl else 60,
        )

        # Immediately forward the current packet out of the ingress router
        first_dp = self.datapaths[src_dpid]
        parser = first_dp.ofproto_parser
        ofproto = first_dp.ofproto

        if src_dpid == dst_dpid:
            first_actions = [
                parser.OFPActionSetField(eth_src=self.ROUTER_MAC),
                parser.OFPActionSetField(eth_dst=dst_info['mac']),
                parser.OFPActionOutput(dst_info['port'])
            ]
        else:
            next_dpid = path[1]
            out_port = self.net[src_dpid][next_dpid]['port']
            first_actions = [parser.OFPActionOutput(out_port)]

        out = parser.OFPPacketOut(
            datapath=first_dp,
            buffer_id=ofproto.OFP_NO_BUFFER,
            in_port=msg.match['in_port'],
            actions=first_actions,
            data=msg.data
        )
        first_dp.send_msg(out)


# ============================================================
# MININET-SIDE PROBE (same file; instantiated by the Mininet topology)
# ============================================================
class DelayLossProbe:
    def __init__(
        self,
        net,
        host_pairs=None,
        interval=5,
        ping_count=5,
        controller_ip="127.0.0.1",
        controller_port=9999,
    ):
        self.net = net
        self.host_pairs = host_pairs or [("h0", "h13")]
        self.interval = interval
        self.ping_count = ping_count
        self.controller_address = (controller_ip, controller_port)
        self.stop_event = threading.Event()
        self.thread = None
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def measure_pair(self, src_name, dst_name):
        src = self.net.get(src_name)
        dst = self.net.get(dst_name)

        command = (
            f"ping -n -c {self.ping_count} -W 1 -i 0.2 {dst.IP()}"
        )
        output = src.cmd(command)

        packet_match = re.search(
            r"(\d+)\s+packets transmitted,\s*"
            r"(\d+)\s+(?:packets )?received,\s*"
            r"([\d.]+)%\s*packet loss",
            output,
            re.IGNORECASE,
        )

        if packet_match:
            transmitted = int(packet_match.group(1))
            received = int(packet_match.group(2))
            packet_loss = float(packet_match.group(3))
        else:
            transmitted = self.ping_count
            received = 0
            packet_loss = 100.0

        rtt_match = re.search(
            r"(?:rtt|round-trip).*?=\s*[\d.]+/([\d.]+)/[\d.]+",
            output,
            re.IGNORECASE | re.DOTALL,
        )
        rtt_avg = (
            float(rtt_match.group(1))
            if rtt_match and received > 0
            else None
        )

        return rtt_avg, packet_loss, transmitted, received

    def _send_measurement(self, src_name, dst_name, rtt, loss, sent, received):
        payload = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source": src_name,
            "destination": dst_name,
            "rtt_avg_ms": rtt,
            "packet_loss_pct": loss,
            "ping_transmitted": sent,
            "ping_received": received,
        }
        self.sock.sendto(
            json.dumps(payload).encode("utf-8"),
            self.controller_address,
        )

    def _monitor_loop(self):
        while not self.stop_event.is_set():
            cycle_start = time.time()

            for src_name, dst_name in self.host_pairs:
                if self.stop_event.is_set():
                    break
                try:
                    rtt, loss, sent, received = self.measure_pair(
                        src_name, dst_name
                    )
                    self._send_measurement(
                        src_name, dst_name, rtt, loss, sent, received
                    )
                    print(
                        f"[DELAY/LOSS] {src_name} -> {dst_name} | "
                        f"RTT={rtt if rtt is not None else 'N/A'} ms | "
                        f"PLR={loss:.2f}% ({received}/{sent}) | "
                        f"sent to {self.controller_address[0]}:{self.controller_address[1]}"
                    )
                except Exception as exc:
                    print(
                        f"[DELAY/LOSS ERROR] {src_name} -> {dst_name}: {exc}"
                    )

            elapsed = time.time() - cycle_start
            self.stop_event.wait(max(0, self.interval - elapsed))

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(
            target=self._monitor_loop,
            name="delay-loss-probe",
            daemon=True,
        )
        self.thread.start()
        print(
            f"[DELAY/LOSS] Probe started; UDP target="
            f"{self.controller_address[0]}:{self.controller_address[1]}"
        )

    def stop(self):
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=7)
        self.sock.close()
        print("[DELAY/LOSS] Probe stopped")
