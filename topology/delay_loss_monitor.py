#!/usr/bin/env python3

import csv
import os
import socket
import json
import re
import threading
import subprocess
from itertools import combinations
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed


CSV_HEADER = [
    "timestamp", "record_type", "source", "destination",
    "dpid", "port",
    "rx_mbps", "tx_mbps",
    "rx_utilization_pct", "tx_utilization_pct",
    "rx_packets", "tx_packets",
    "rx_errors", "tx_errors",
    "rtt_avg_ms", "packet_loss_pct",
    "ping_transmitted", "ping_received"
]


class DelayLossMonitor:

    def __init__(
        self,
        net,
        host_pairs=None,
        interval=10,
        ping_count=3,
        max_workers=20,
        output_file="network_stats.csv",
        controller_ip="127.0.0.1",
        controller_port=9999
    ):
        self.net = net
        self.interval = interval
        self.ping_count = ping_count
        self.max_workers = max_workers
        self.output_file = os.path.abspath(output_file)
        self.controller_ip = controller_ip
        self.controller_port = controller_port

        self.stop_event = threading.Event()
        self.thread = None
        self.csv_lock = threading.Lock()

        # Automatically generate all 91 unique host pairs
        if host_pairs is None:
            host_names = sorted(
                [host.name for host in net.hosts],
                key=lambda name: int(name[1:])
            )
            self.host_pairs = list(combinations(host_names, 2))
        else:
            self.host_pairs = host_pairs

        os.makedirs(
            os.path.dirname(self.output_file),
            exist_ok=True
        )

        if (
            not os.path.exists(self.output_file)
            or os.path.getsize(self.output_file) == 0
        ):
            with open(
                self.output_file, "w",
                newline="", encoding="utf-8"
            ) as f:
                csv.writer(f).writerow(CSV_HEADER)

        print(
            f"[DELAY/LOSS] Initialized: "
            f"{len(self.host_pairs)} host pairs"
        )
        
    def send_to_controller(
        self, src, dst, rtt, loss, sent, received
    ):
        data = {
            "source": self.net.get(src).IP(),
            "destination": self.net.get(dst).IP(),
            "rtt_avg_ms": rtt,
            "packet_loss_pct": loss,
            "ping_transmitted": sent,
            "ping_received": received
        }

        try:
            sock = socket.socket(
                socket.AF_INET,
                socket.SOCK_DGRAM
            )

            sock.sendto(
                json.dumps(data).encode("utf-8"),
                (self.controller_ip, self.controller_port)
            )

            sock.close()

        except Exception as exc:
            print(f"[UDP ERROR] {exc}")

    def measure_pair(self, src_name, dst_name):

        src = self.net.get(src_name)
        dst = self.net.get(dst_name)

        dst_ip = dst.IP()

        command = [
            "ping",
            "-n",
            "-c", str(self.ping_count),
            "-W", "1",
            "-i", "0.2",
            dst_ip
        ]

        process = src.popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True
        )

        try:
            output, _ = process.communicate(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            output, _ = process.communicate()

        packet_match = re.search(
            r"(\d+)\s+packets transmitted,\s*"
            r"(\d+)\s+(?:packets )?received,\s*"
            r"([\d.]+)%\s*packet loss",
            output,
            re.IGNORECASE
        )

        if packet_match:
            sent = int(packet_match.group(1))
            received = int(packet_match.group(2))
            loss = float(packet_match.group(3))
        else:
            sent = self.ping_count
            received = 0
            loss = 100.0

        rtt_match = re.search(
            r"(?:rtt|round-trip).*?=\s*"
            r"[\d.]+/([\d.]+)/[\d.]+",
            output,
            re.IGNORECASE | re.DOTALL
        )

        rtt = (
            float(rtt_match.group(1))
            if rtt_match and received > 0
            else None
        )

        return rtt, loss, sent, received

    def save_result(
        self, src, dst, rtt, loss, sent, received
    ):

        timestamp = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        row = [
            timestamp,
            "end_to_end",
            src,
            dst,
            "", "", "", "", "", "",
            "", "", "", "",
            "" if rtt is None else round(rtt, 4),
            round(loss, 2),
            sent,
            received
        ]

        with self.csv_lock:
            with open(
                self.output_file,
                "a",
                newline="",
                encoding="utf-8"
            ) as f:
                csv.writer(f).writerow(row)

        print(
            f"[DELAY/LOSS] {src} -> {dst} | "
            f"RTT={rtt if rtt is not None else 'N/A'} ms | "
            f"PLR={loss:.2f}% ({received}/{sent})"
        )

    def _monitor_loop(self):

        print(
            f"[DELAY/LOSS] Monitoring "
            f"{len(self.host_pairs)} pairs"
        )

        with ThreadPoolExecutor(
            max_workers=self.max_workers
        ) as executor:

            while not self.stop_event.is_set():

                cycle_start = datetime.now()

                futures = {
                    executor.submit(
                        self.measure_pair, src, dst
                    ): (src, dst)
                    for src, dst in self.host_pairs
                }

                for future in as_completed(futures):

                    if self.stop_event.is_set():
                        break

                    src, dst = futures[future]

                    try:
                        rtt, loss, sent, received = future.result()

                        self.save_result(
                            src, dst,
                            rtt, loss, sent, received
                        )
                        
                        self.send_to_controller(
                            src, dst,
                            rtt, loss, sent, received
                        )

                    except Exception as exc:
                        print(
                            f"[DELAY/LOSS ERROR] "
                            f"{src} -> {dst}: {exc}"
                        )

                elapsed = (
                    datetime.now() - cycle_start
                ).total_seconds()

                print(
                    f"[DELAY/LOSS] Completed 91 pairs "
                    f"in {elapsed:.2f} seconds"
                )

                self.stop_event.wait(self.interval)

    def start(self):

        if self.thread and self.thread.is_alive():
            return

        self.stop_event.clear()

        self.thread = threading.Thread(
            target=self._monitor_loop,
            name="delay-loss-monitor",
            daemon=True
        )

        self.thread.start()

        print("[DELAY/LOSS] Monitor started")

    def stop(self):

        self.stop_event.set()

        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=15)

        print("[DELAY/LOSS] Monitor stopped")
