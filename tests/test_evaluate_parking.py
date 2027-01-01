from types import SimpleNamespace

import numpy as np
import pytest

import ml.evaluate_parking as evaluate_parking
from ml.evaluate_parking import NEW_LOTS_FROM, test_new_lots
from ml.evolve_parking import Setting

CAR = np.zeros(1)
test_new_lots.__test__ = False  # its name only looks like a test


def drive(ends: dict[int, str], monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Every lot ends with "parked", except for the given ones. Returns which lots were driven."""
    driven: list[int] = []

    def drive_all(cars: np.ndarray, seeds: list[int], *_: object, **__: object) -> list[list]:
        driven.extend(seeds)
        return [
            [
                SimpleNamespace(end=ends.get(s, "parked"), tries=1, time_s=5.0, off_goal_m=0.0)
                for s in seeds
            ]
        ]

    monkeypatch.setattr(evaluate_parking, "drive_all", drive_all)
    return driven


def test_a_refused_lot_is_replaced_by_a_new_one(monkeypatch: pytest.MonkeyPatch) -> None:
    first = NEW_LOTS_FROM
    ends = {first + k: "refused" for k in range(0, 60, 3)} | {first + 4: "hit", first + 5: "stuck"}
    drive(ends, monkeypatch)
    report = test_new_lots(CAR, first, 40, "sideways", 12, None, Setting(refuse=True))
    assert report["accepted"] == 40 == report["lots"] - report["refused"]
    assert report["lots"] == 60  # every third one was refused, and not one more was counted
    assert (report["parked"], report["touched"]) == (38, 1)
    assert [f["lot"] for f in report["failed"]] == [first + 4, first + 5]


def test_without_refusing_exactly_these_lots_are_driven(monkeypatch: pytest.MonkeyPatch) -> None:
    driven = drive({}, monkeypatch)
    report = test_new_lots(CAR, NEW_LOTS_FROM, 25, "forwards", 12, None, Setting())
    assert driven == list(range(NEW_LOTS_FROM, NEW_LOTS_FROM + 25))
    assert report["parked"] == report["lots"] == 25


def test_a_car_that_refuses_everything_ends_the_test(monkeypatch: pytest.MonkeyPatch) -> None:
    drive({NEW_LOTS_FROM + k: "refused" for k in range(1000)}, monkeypatch)
    with pytest.raises(SystemExit):
        test_new_lots(CAR, NEW_LOTS_FROM, 20, "sideways", 12, None, Setting(refuse=True))
