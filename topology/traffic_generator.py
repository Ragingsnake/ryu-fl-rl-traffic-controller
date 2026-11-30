"""
traffic_generator.py
Sinh traffic cho Mininet NSFNET theo 4 kịch bản:
  1. normal       : lưu lượng ổn định
  2. gradual      : lưu lượng tăng dần theo từng giai đoạn
  3. spike        : lưu lượng tăng đột biến rồi giảm về mức bình thường
  4. link_failure : duy trì traffic, ngắt một liên kết trong thời gian cấu hình rồi khôi phục

Cách dùng: import TrafficGenerator vào nsfnet_topology.py và truyền đối tượng net
sau khi net.start(). Xem ví dụ tích hợp ở cuối file.

Yêu cầu: iperf3 đã được cài trên các Mininet host.
"""

import time
from dataclasses import dataclass
from typing import List, Tuple, Optional


@dataclass
class TrafficFlow:
    src: str
    dst: str
    port: int
    server: object = None
    client: object = None


class TrafficGenerator:
    def __init__(
        self,
        net,
        flows: Optional[List[Tuple[str, str]]] = None,
        interval: int = 1,
        base_rate: str = "30M",
        max_rate: str = "65M",
        spike_rate: str = "90M",
        link_to_fail: Tuple[str, str] = ("s1", "s2"),
        link_down_seconds: int = 30,
        server_start_wait: float = 2.0,
    ):
        
        self.net = net
        self.interval = max(1, int(interval))
        self.base_rate = base_rate
        self.max_rate = max_rate
        self.spike_rate = spike_rate
        self.link_to_fail = link_to_fail
        self.link_down_seconds = max(1, int(link_down_seconds))
        self.server_start_wait = server_start_wait
        self.flows = []

        if flows is None:
            flows = [
                ("h1", "h14"),
                ("h2", "h13"),
                ("h3", "h12"),
                ("h4", "h11"),
                ("h5", "h10"),
                ("h6", "h9"),
                ("h7", "h8"),
            ]

        # Mỗi luồng dùng một cổng riêng để có thể chạy nhiều iperf3 server
        # trên cùng một host đích.
        for index, (src, dst) in enumerate(flows):
            self.flows.append(TrafficFlow(src, dst, 5201 + index))

        self._servers_started = False
        self._validate_hosts()

    def _validate_hosts(self):
        for flow in self.flows:
            try:
                self.net.get(flow.src)
                self.net.get(flow.dst)
            except Exception as exc:
                raise ValueError(
                    f"Không tìm thấy host {flow.src} hoặc {flow.dst}. "
                    "Hãy kiểm tra tên host trong topology."
                ) from exc

    def _start_servers(self):
        if self._servers_started:
            return

        for flow in self.flows:
            dst = self.net.get(flow.dst)
            flow.server = dst.popen(
                ["iperf3", "-s", "-p", str(flow.port)],
                stdout=open("/dev/null", "w"),
                stderr=open("/dev/null", "w"),
            )

        time.sleep(self.server_start_wait)
        self._servers_started = True
        print(f"[TRAFFIC] Đã khởi động {len(self.flows)} iperf3 server.")

    def _run_phase(self, rate: str, duration: int, label: str):
        """Chạy đồng thời tất cả luồng UDP trong một giai đoạn."""
        duration = max(1, int(duration))
        print(
            f"[TRAFFIC] {label}: {rate}/flow trong {duration}s "
            f"({len(self.flows)} luồng)"
        )

        processes = []
        for flow in self.flows:
            src = self.net.get(flow.src)
            dst = self.net.get(flow.dst)
            dst_ip = dst.IP()

            command = [
                "iperf3", "-c", dst_ip,
                "-p", str(flow.port),
                "-u", "-b", rate,
                "-t", str(duration),
                "-i", "1",
                "--connect-timeout", "3000",
            ]
            proc = src.popen(
                command,
                stdout=open("/dev/null", "w"),
                stderr=open("/dev/null", "w"),
            )
            processes.append(proc)

        # Đợi tất cả client kết thúc để các giai đoạn không chồng lấn.
        for proc in processes:
            proc.wait()

    def normal(self, duration: int = 120, rate: Optional[str] = None):
        """Traffic ổn định ở một mức tốc độ."""
        self._start_servers()
        self._run_phase(rate or self.base_rate, duration, "NORMAL")

    def gradual(
        self,
        duration: int = 120,
        start_rate: str = "1M",
        end_rate: Optional[str] = None,
        steps: int = 4,
    ):
        """Tăng đều traffic qua các mức tốc độ."""
        self._start_servers()
        end_rate = end_rate or self.max_rate
        steps = max(2, int(steps))
        phase_duration = max(1, int(duration) // steps)

        start_mbps = self._rate_to_mbps(start_rate)
        end_mbps = self._rate_to_mbps(end_rate)

        for step in range(steps):
            fraction = step / (steps - 1)
            rate = start_mbps + (end_mbps - start_mbps) * fraction
            self._run_phase(
                f"{rate:.2f}M",
                phase_duration,
                f"GRADUAL {step + 1}/{steps}",
            )

    def spike(
        self,
        duration: int = 120,
        normal_rate: Optional[str] = None,
        high_rate: Optional[str] = None,
        spike_start: int = 30,
        spike_duration: int = 20,
    ):

        self._start_servers()
        normal_rate = normal_rate or self.base_rate
        high_rate = high_rate or self.spike_rate

        spike_start = max(0, min(int(spike_start), int(duration)))
        spike_duration = max(1, int(spike_duration))
        before = spike_start
        during = min(spike_duration, max(0, duration - before))
        after = max(0, duration - before - during)

        if before:
            self._run_phase(normal_rate, before, "SPIKE - NORMAL BEFORE")
        if during:
            self._run_phase(high_rate, during, "SPIKE - HIGH LOAD")
        if after:
            self._run_phase(normal_rate, after, "SPIKE - NORMAL AFTER")

    def link_failure(
        self,
        duration: int = 120,
        rate: Optional[str] = None,
        link: Optional[Tuple[str, str]] = None,
        down_seconds: Optional[int] = None,
    ):

        self._start_servers()
        rate = rate or self.base_rate
        link = link or self.link_to_fail
        down_seconds = max(1, int(down_seconds or self.link_down_seconds))
        a, b = link

        # Kiểm tra tên node trước khi chạy kịch bản.
        self.net.get(a)
        self.net.get(b)

        before = max(1, (int(duration) - down_seconds) // 2)
        after = max(0, int(duration) - before - down_seconds)

        self._run_phase(rate, before, "LINK FAILURE - BEFORE")
        print(f"[TRAFFIC] Ngắt liên kết {a} <-> {b} trong {down_seconds}s")
        self.net.configLinkStatus(a, b, "down")

        try:
            self._run_phase(rate, down_seconds, "LINK FAILURE - LINK DOWN")
        finally:
            print(f"[TRAFFIC] Khôi phục liên kết {a} <-> {b}")
            self.net.configLinkStatus(a, b, "up")

        if after:
            self._run_phase(rate, after, "LINK FAILURE - AFTER RESTORE")

    @staticmethod
    def _rate_to_mbps(rate: str) -> float:
        value = str(rate).strip().upper()
        if value.endswith("M"):
            return float(value[:-1])
        if value.endswith("K"):
            return float(value[:-1]) / 1000.0
        if value.endswith("G"):
            return float(value[:-1]) * 1000.0
        return float(value)  # mặc định Mbps

    def stop(self):
        """Dừng các iperf3 server do lớp này khởi chạy."""
        for flow in self.flows:
            if flow.server is not None and flow.server.poll() is None:
                flow.server.terminate()
        self._servers_started = False
        print("[TRAFFIC] Đã dừng iperf3 servers.")
