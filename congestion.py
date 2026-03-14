"""Congestion analysis: queue estimation, flow rate, clearance time prediction."""
from collections import deque
import time


class CongestionAnalyzer:
    SATURATION_FLOW = 0.5   # vehicles/second per lane (~1800 veh/hr/lane)
    GREEN_DURATION = 30     # seconds
    RED_DURATION = 30       # seconds

    def __init__(self, stop_line_y, queue_zone_height=200, fps=30.0, lanes=2, auto_signal=True):
        self.stop_line_y = stop_line_y
        self.queue_top_y = stop_line_y - queue_zone_height
        self.fps = fps
        self.lanes = lanes
        self.auto_signal = auto_signal
        self.max_flow_rate = self.SATURATION_FLOW * lanes
        self._phase_start = time.time()
        self.signal_state = "RED"
        self._crossed_times = deque(maxlen=60)
        self._tracked_prev = {}
        self.queue_count = 0
        self.queue_length_m = 0.0
        self.flow_rate = 0.0
        self.green_flow_rate = 0.0
        self.clearance_time = 0.0

    def update_signal(self):
        elapsed = time.time() - self._phase_start
        cycle = self.GREEN_DURATION + self.RED_DURATION
        self.signal_state = "GREEN" if (elapsed % cycle) < self.GREEN_DURATION else "RED"

    def set_signal(self, state):
        if state != self.signal_state:
            self._phase_start = time.time()
        self.signal_state = state

    def update(self, tracks):
        """tracks: list of (id, x1, y1, x2, y2). Returns metrics dict."""
        if self.auto_signal:
            self.update_signal()
        now = time.time()
        queue = 0
        queue_length_px = 0.0
        current_ids = {}
        for (tid, x1, y1, x2, y2) in tracks:
            cy = (y1 + y2) / 2
            current_ids[tid] = cy
            if self.queue_top_y <= cy <= self.stop_line_y:
                queue += 1
                queue_length_px = max(queue_length_px, self.stop_line_y - cy)
            if tid in self._tracked_prev:
                if self._tracked_prev[tid] <= self.stop_line_y < cy:
                    self._crossed_times.append(now)
        self._tracked_prev = current_ids
        self.queue_count = queue
        # Calibrated approximation: about 10 px ~= 1 meter for typical fixed CCTV views.
        self.queue_length_m = queue_length_px / 10.0
        window = 10.0
        recent = [t for t in self._crossed_times if now - t <= window]
        self.flow_rate = len(recent) / window if recent else 0.0
        self.green_flow_rate = self.flow_rate if self.signal_state == "GREEN" else 0.0
        eff = self.flow_rate if self.flow_rate > 0 else self.max_flow_rate
        if self.signal_state == "RED":
            elapsed_phase = (now - self._phase_start) % (self.GREEN_DURATION + self.RED_DURATION)
            time_to_green = max(0.0, self.RED_DURATION - elapsed_phase)
            self.clearance_time = time_to_green + (self.queue_count / eff)
        else:
            self.clearance_time = self.queue_count / eff if eff > 0 else 0.0
        return {
            "queue_count": self.queue_count,
            "queue_length_m": round(self.queue_length_m, 1),
            "flow_rate": round(self.flow_rate, 2),
            "green_flow_rate": round(self.green_flow_rate, 2),
            "clearance_time": round(self.clearance_time, 1),
            "signal": self.signal_state,
        }
