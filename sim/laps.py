"""Lap counting from progress along the centre line."""


class LapCounter:
    """Counts full forward laps, measured from the position where the run started.

    Every update adds the signed movement since the last one, so distance driven
    backwards must be driven forwards again before it counts. Updates must be less
    than half a lap apart.
    """

    def __init__(self, track_length_m: float, start_progress_m: float) -> None:
        self.laps = 0
        self.distance_m = 0.0  # net distance along the track, negative = backwards
        self._track_length_m = track_length_m
        self._last_progress_m = start_progress_m

    def update(self, progress_m: float) -> int:
        """Record the current progress and return the number of completed laps."""
        half = self._track_length_m / 2
        moved = (progress_m - self._last_progress_m + half) % self._track_length_m - half
        self.distance_m += moved
        self._last_progress_m = progress_m
        self.laps = max(self.laps, int(self.distance_m // self._track_length_m))
        return self.laps
