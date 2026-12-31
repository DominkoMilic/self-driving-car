"""Lap counting from progress along the centre line."""


class LapCounter:
    """Counts full laps, measured from the position where the run started.

    Every update adds the signed movement since the last one, so distance driven
    backwards must be driven forwards again before it counts. Updates must be less
    than half a lap apart. `direction` is 1 for counter-clockwise runs and -1 for
    clockwise ones, so progress that moves the intended way always counts as forward.
    """

    def __init__(self, track_length_m: float, start_progress_m: float, direction: int = 1) -> None:
        if direction not in (1, -1):
            raise ValueError(f"direction must be 1 or -1, not {direction}")
        self.laps = 0
        self.distance_m = 0.0  # net distance along the track, negative = backwards
        self.backward_m = 0.0  # total distance driven the wrong way
        self._track_length_m = track_length_m
        self._last_progress_m = start_progress_m
        self._direction = direction

    def update(self, progress_m: float) -> int:
        """Record the current progress and return the number of completed laps."""
        half = self._track_length_m / 2
        moved = (progress_m - self._last_progress_m + half) % self._track_length_m - half
        forward = moved * self._direction
        self.distance_m += forward
        self.backward_m += max(-forward, 0.0)
        self._last_progress_m = progress_m
        self.laps = max(self.laps, int(self.distance_m // self._track_length_m))
        return self.laps
