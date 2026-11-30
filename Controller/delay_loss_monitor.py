#!/usr/bin/env python3
"""End-to-end RTT and packet-loss monitor for Mininet hosts."""

import csv
import os
import re
import threading
from datetime import datetime


class DelayLossMonitor:
    def __init__(
        self,
        net,
        host_pairs=None,
        interval=5,
        ping_count=5,
        output_file="monitoring/delay_loss.csv",
    ):
        self.net = net
        self.host_pairs = host_pairs or [("h0", "h13")]
        self.interval = interval
        self.ping_count = ping_count
        self.output_file = output_file
        self.stop_event = threading.Event()
        self.thread = None

        os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)

        if not os.path.exists(output_file):
            with open(output_file, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "source", "destination",
                    "rtt_avg_ms", "packet_loss_pct",
                    "transmitted", "received",
                ])

    def measure_pair(self, src_name, dst_name):
        src = self.net.get(src_name)
        dst = self.net.get(dst_name)
        dst_ip = dst.IP()

        command = (
            f"ping -n -c {self.ping_count} "
            f"-W 1 -i 0.2 {dst_ip}"
        )
        output = src.cmd(command)

        # Typical Linux ping summary:
        # 5 packets transmitted, 5 received, 0% packet loss, time ...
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
            # Do not report a false zero-loss result if ping output is unknown.
            transmitted = self.ping_count
            received = 0
            packet_loss = 100.0

        # Linux iputils reports rtt min/avg/max/mdev = ...
        rtt_match = re.search(
            r"(?:rtt|round-trip).*?=\s*"
            r"[\d.]+/([\d.]+)/[\d.]+",
            output,
            re.IGNORECASE | re.DOTALL,
        )
        rtt_avg = (
            float(rtt_match.group(1))
            if rtt_match and received > 0
            else None
        )

        return rtt_avg, packet_loss, transmitted, received

    def _monitor_loop(self):
        while not self.stop_event.is_set():
            for src, dst in self.host_pairs:
                if self.stop_event.is_set():
                    break
                try:
                    rtt, loss, sent, received = self.measure_pair(src, dst)
                    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

                    with open(
                        self.output_file, "a", newline="", encoding="utf-8"
                    ) as f:
                        writer = csv.writer(f)
                        writer.writerow([
                            timestamp, src, dst,
                            "" if rtt is None else round(rtt, 4),
                            round(loss, 2), sent, received,
                        ])

                    print(
                        f"[DELAY/LOSS] {src} -> {dst} | "
                        f"RTT avg={rtt if rtt is not None else 'N/A'} ms | "
                        f"PLR={loss:.2f}% ({received}/{sent} received)"
                    )
                except Exception as exc:
                    print(f"[DELAY/LOSS ERROR] {src} -> {dst}: {exc}")

            self.stop_event.wait(self.interval)

    def start(self):
        if self.thread and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(
            target=self._monitor_loop,
            name="delay-loss-monitor",
            daemon=True,
        )
        self.thread.start()
        print("[DELAY/LOSS] Monitor started")

    def stop(self):
        self.stop_event.set()
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=7)
        print("[DELAY/LOSS] Monitor stopped")
