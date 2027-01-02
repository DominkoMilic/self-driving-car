import json
import re
from pathlib import Path

import pytest
import yaml

from tools.build_history import DATA, POINTS, WORDS, collect, some

WORDS_DATA = yaml.safe_load(WORDS.read_text(encoding="utf-8"))
LOG = Path("docs/LOG.md").read_text(encoding="utf-8")


def test_every_run_in_the_log_is_in_the_history() -> None:
    known = {run["run"] for run in WORDS_DATA["runs"].values()}
    known |= {run["run"] for run in WORDS_DATA["false_starts"]}
    named = set(re.findall(r"park-[a-z]+(?:-errors)?-\d{8}-\d{6}", LOG))
    named |= set(re.findall(r"road-\d{8}-\d{6}", LOG))
    named |= set(re.findall(r"one-network-\d{8}-\d{6}", LOG))
    named |= set(re.findall(r"(?:`|runs/)(m8-[a-z0-9-]+)", LOG))
    assert named and named <= known


def test_every_step_names_a_heading_of_the_log() -> None:
    headings = [line.lstrip("# ") for line in LOG.splitlines() if line.startswith("#")]
    for step in WORDS_DATA["steps"]:
        assert any(h.startswith(step["log"]) for h in headings), step["log"]


def test_the_numbers_of_the_page_agree_with_the_log() -> None:
    runs = {run["id"]: run for run in json.loads(DATA.read_text(encoding="utf-8"))["runs"]}

    def result(run: str, test: str) -> tuple[int, int]:
        found = next(t for t in runs[run]["tests"] if t["id"] == test)
        return found["good"], found["total"]

    assert result("m8-small", "tracks final test 20 True") == (19, 20)
    assert result("m8-plain-perfect", "tracks validation 100 True") == (9, 100)
    assert result("park-sideways", "lots final") == (48, 50)
    assert result("hard-sideways", "lots 40000 3000 True, may refuse a space") == (2970, 3000)
    assert result("one-network", "mixed 36200 3000") == (2969, 3000)
    assert ["Drives in total", 1_720_320] in runs["park-sideways"]["settings"]
    assert ["Drives in total", 579_840] in runs["park-backwards"]["settings"]


def test_a_run_without_files_keeps_its_numbers(tmp_path: Path) -> None:
    old = json.loads(DATA.read_text(encoding="utf-8"))
    new = collect(WORDS_DATA, tmp_path, old)
    assert [r["tests"] for r in new["runs"]] == [r["tests"] for r in old["runs"]]
    with pytest.raises(SystemExit):
        collect(WORDS_DATA, tmp_path, {})


@pytest.mark.parametrize("count", [1, 2, POINTS, 448])
def test_a_curve_has_its_first_and_last_point(count: int) -> None:
    shown = some(count)
    assert shown[0] == 0 and shown[-1] == count - 1 and len(shown) <= POINTS
