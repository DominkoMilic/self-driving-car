from ml.evaluate_parking import CHOICE_LOTS, FINAL_LOTS, VALIDATION_LOTS
from ml.evolve_parking import TRAINING_LOTS
from tools.build_parking import CARS, GENERATIONS, SHOWCASE_LOTS, chosen_cars, shown_generations


def test_the_lots_of_the_page_are_used_for_nothing_else() -> None:
    assert min(SHOWCASE_LOTS) >= TRAINING_LOTS
    for others in (CHOICE_LOTS, VALIDATION_LOTS, FINAL_LOTS):
        assert not set(SHOWCASE_LOTS) & set(others)


def test_shown_generations_include_the_first_and_the_last() -> None:
    for count in (1, 7, 60, 300):
        shown = shown_generations(count)
        assert shown[0] == 0 and shown[-1] == count - 1
        assert len(shown) <= GENERATIONS + 1


def test_shown_cars_include_the_best_and_the_middle() -> None:
    for best in (0, 5, 239):
        cars = chosen_cars(3, 240, best)
        assert {0, best} <= set(cars) and len(set(cars)) == len(cars) == CARS
        assert cars == chosen_cars(3, 240, best)
