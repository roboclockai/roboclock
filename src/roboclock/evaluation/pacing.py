"""Wall-clock pacing for the optional real-time model evaluation environment."""

import time


class EpisodeClock:
    """Limit simulation to 1x without charging sleeps to the policy or changing physics."""

    def __init__(self, sim_time):
        self.start_sim = sim_time
        self.start_wall = time.monotonic()
        self.origin = self.start_wall - sim_time

    def pace(self, sim_time):
        wall = time.monotonic()
        remaining = self.origin + sim_time - wall
        if remaining > 0:
            time.sleep(remaining)
        elif remaining < -0.25:
            # A GPU stall or a blocking model call can leave the simulator behind.
            # Rebase the schedule instead of rushing through subsequent actions.
            self.origin = wall - sim_time

    def metrics(self, sim_time, frames):
        elapsed = time.monotonic() - self.start_wall
        return {
            "episode_wall_time_s": elapsed,
            "rtf": (sim_time - self.start_sim) / elapsed if elapsed else 0.0,
            "render_fps": frames / elapsed if elapsed else 0.0,
        }
