"""Camera timing for interactive sessions. All durations are in seconds."""

from dataclasses import dataclass


@dataclass
class FrameBudget:
    # Time spent advancing one simulated second (without rendering or pacing sleeps).
    work: float | None = None
    capture: float | None = None
    previous: tuple[float, float] | None = None
    last_capture: float = 0.0

    def step(self, now, wall):
        if self.previous is None:
            return
        sim, start = self.previous
        self.previous = None
        if now > sim:
            cost = (wall - start) / (now - sim)
            self.work = cost if self.work is None else self.work + 0.06 * (cost - self.work)

    def rendered(self, elapsed):
        self.last_capture = elapsed
        self.capture = elapsed if self.capture is None else self.capture + 0.25 * (elapsed - self.capture)

    def recovery(self, speed):
        """Time recoverable within two simulated seconds after one delayed render."""
        if self.work is None:
            return 0.0
        spare = max(0.0, 1.0 - self.work * speed)
        return min(self.last_capture, 0.75, 2 * spare)

    def interval(self, speed):
        """Simulated seconds between frames. Keep control independent of frame rate."""
        if self.work is None or self.capture is None:
            return speed / 2
        # Leave headroom for jitter. Budget the full previous capture after a
        # GPU stall so the next frame cannot immediately consume the recovery time.
        load = self.work * speed
        share = max(0.08, 0.92 - load)
        # Up to 10 Hz on light scenes. The control clock still runs at 50 Hz.
        wall_interval = min(1.0, max(0.1, max(self.last_capture, self.capture) / share))
        return wall_interval * speed / max(1.0, load)
