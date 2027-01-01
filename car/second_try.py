"""Another try for a car that could not park: back the way it came, then once more.

The car remembers its own commands. To go back, it gives them in the opposite order and with the
opposite speed. This way was free a moment ago, and the guard (car/parking_guard.py) checks it too.
A new try is not the same as the last one: by now the car knows better where the space is.

It works on many cars at once, like the guard.
"""

import numpy as np


class SecondTry:
    def __init__(self, count: int, most_steps: int) -> None:
        self._steering = np.zeros((most_steps, count))
        self._speed = np.zeros((most_steps, count))
        self._left = np.zeros(count, dtype=int)  # commands that are not yet taken back
        self.going_back = np.zeros(count, dtype=bool)

    def remember(self, steering: np.ndarray, speed: np.ndarray, which: np.ndarray) -> None:
        """The commands that were really given. Standing still is not worth remembering."""
        cars = np.flatnonzero(which & ~self.going_back & (speed != 0.0))
        cars = cars[self._left[cars] < len(self._speed)]
        self._steering[self._left[cars], cars] = steering[cars]
        self._speed[self._left[cars], cars] = speed[cars]
        self._left[cars] += 1

    def start(self, which: np.ndarray) -> None:
        self.going_back |= which

    def commands(self, steering: np.ndarray, speed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The same commands, but the way back for cars that are going back."""
        steering, speed = steering.copy(), speed.copy()
        speed[self.going_back] = 0.0
        cars = np.flatnonzero(self.going_back & (self._left > 0))
        self._left[cars] -= 1
        steering[cars] = self._steering[self._left[cars], cars]
        speed[cars] = -self._speed[self._left[cars], cars]
        return steering, speed

    def arrived(self, standing: np.ndarray) -> np.ndarray:
        """Cars that are back and stand still. They may begin again."""
        back = self.going_back & (self._left == 0) & standing
        self.going_back &= ~back
        return back
