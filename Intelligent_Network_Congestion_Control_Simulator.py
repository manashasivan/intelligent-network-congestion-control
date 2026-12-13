"""
Project: Intelligent Network Congestion Control using Hybrid Algorithms
Author:  Manasha
Stack:   Python 3.x (OOPS, Telemetry Simulation, Hybrid Delay-Loss Control)
"""

from dataclasses import dataclass
from typing import List, Dict
import random
import statistics


@dataclass
class NetworkTelemetry:
    """Represents a single time-step network measurement."""
    tick: int
    incoming_rate_mbps: float
    queue_occupancy_pct: float
    rtt_ms: float
    packet_drop_pct: float
    throughput_mbps: float
    control_mode: str


class HybridCongestionController:
    """
    Hybrid Congestion Control Engine combining:
      1. Delay-Gradient Proactive Pacing (prevents bufferbloat before drops occur)
      2. Multiplicative Loss Recovery (rapidly stabilizes links under sudden bursts)
    """

    def __init__(
        self,
        link_capacity_mbps: float = 100.0,
        buffer_capacity_packets: int = 500,
        base_rtt_ms: float = 12.0,
        delay_threshold_ms: float = 28.0,
    ) -> None:
        self.link_capacity = link_capacity_mbps
        self.buffer_capacity = buffer_capacity_packets
        self.base_rtt = base_rtt_ms
        self.delay_threshold = delay_threshold_ms

        self.cwnd_mbps: float = 40.0  # Dynamic congestion window / pacing rate
        self.current_queue_packets: float = 50.0
        self.history: List[NetworkTelemetry] = []

    def _compute_rtt(self) -> float:
        """Calculates Round-Trip Time based on propagation delay + queuing delay."""
        queuing_delay = (self.current_queue_packets / self.buffer_capacity) * 45.0
        return round(self.base_rtt + queuing_delay, 2)

    def step(self, tick: int, incoming_demand_mbps: float, hybrid_enabled: bool = True) -> NetworkTelemetry:
        """Advances the network simulation by one telemetry interval."""
        effective_send_rate = min(incoming_demand_mbps, self.cwnd_mbps) if hybrid_enabled else incoming_demand_mbps

        # Net packet accumulation in router buffer
        net_flow = effective_send_rate - self.link_capacity
        self.current_queue_packets = max(0.0, self.current_queue_packets + net_flow * 2.2)

        # Check for buffer overflow (packet drops)
        dropped_packets = 0.0
        if self.current_queue_packets > self.buffer_capacity:
            dropped_packets = self.current_queue_packets - self.buffer_capacity
            self.current_queue_packets = float(self.buffer_capacity)

        rtt = self._compute_rtt()
        queue_pct = round((self.current_queue_packets / self.buffer_capacity) * 100.0, 2)
        drop_pct = round((dropped_packets / max(effective_send_rate * 2.2, 1.0)) * 100.0, 2)
        delivered_mbps = round(min(effective_send_rate, self.link_capacity) * (1.0 - drop_pct / 100.0), 2)

        # Hybrid Control Decision Logic
        if not hybrid_enabled:
            mode = "UNCONTROLLED"
        elif drop_pct > 0.5:
            # Loss-Recovery Mode: Multiplicative Decrease
            self.cwnd_mbps = max(15.0, self.cwnd_mbps * 0.65)
            mode = "LOSS_RECOVERY"
        elif rtt > self.delay_threshold or queue_pct > 55.0:
            # Delay-Proactive Mode: Smooth Gradient Throttle
            self.cwnd_mbps = max(20.0, self.cwnd_mbps * 0.88)
            mode = "DELAY_PACING"
        else:
            # Additive Increase toward optimal link utilization
            self.cwnd_mbps = min(self.link_capacity * 0.98, self.cwnd_mbps + 4.5)
            mode = "ADDITIVE_PROBE"

        record = NetworkTelemetry(
            tick=tick,
            incoming_rate_mbps=round(incoming_demand_mbps, 2),
            queue_occupancy_pct=queue_pct,
            rtt_ms=rtt,
            packet_drop_pct=drop_pct,
            throughput_mbps=delivered_mbps,
            control_mode=mode,
        )
        self.history.append(record)
        return record

    def summarize(self) -> Dict[str, float]:
        """Aggregates key performance indicators across the simulation run."""
        return {
            "avg_throughput_mbps": round(statistics.mean(r.throughput_mbps for r in self.history), 2),
            "avg_rtt_ms": round(statistics.mean(r.rtt_ms for r in self.history), 2),
            "avg_queue_pct": round(statistics.mean(r.queue_occupancy_pct for r in self.history), 2),
            "avg_drop_pct": round(statistics.mean(r.packet_drop_pct for r in self.history), 2),
        }


def run_benchmark(ticks: int = 30, seed: int = 42) -> None:
    """Runs a side-by-side comparison of Hybrid Control vs. Uncontrolled Traffic."""
    random.seed(seed)
    traffic_profile = [
        random.uniform(65.0, 125.0) if 10 <= t <= 22 else random.uniform(45.0, 80.0)
        for t in range(1, ticks + 1)
    ]

    hybrid_engine = HybridCongestionController()
    baseline_engine = HybridCongestionController()

    for tick, demand in enumerate(traffic_profile, start=1):
        hybrid_engine.step(tick, demand, hybrid_enabled=True)
        baseline_engine.step(tick, demand, hybrid_enabled=False)

    print("=== HYBRID CONGESTION CONTROL BENCHMARK (30 TICKS) ===")
    print("With Hybrid Algorithm   :", hybrid_engine.summarize())
    print("Without Congestion Ctrl :", baseline_engine.summarize())


if __name__ == "__main__":
    run_benchmark()