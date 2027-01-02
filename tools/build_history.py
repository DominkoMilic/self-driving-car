"""Write the data of the project history on the web page (web/, /history).

Usage: uv run python -m tools.build_history              # numbers of all runs
       uv run python -m tools.build_history --replays    # and some generations to watch

docs/history.yaml says which runs there are, in words. Every number comes from the files in runs/.
Those are not in git, so a run whose files are missing keeps what the page already knows about it.
"""

import argparse
import csv
import json
import re
import time
from pathlib import Path
from typing import Any

import yaml

from tools.build_parking import build as build_replay

ROOT = Path(__file__).resolve().parent.parent
WORDS = ROOT / "docs" / "history.yaml"
DATA = ROOT / "web" / "content" / "history.json"
REPLAYS = ROOT / "web" / "public" / "history"
POINTS = 150  # of every curve, at most
GENERATIONS = 7  # about this many can be watched
CARS = 10
SCORING = ("curve_m", "closer_from_m", "turn_cost_m", "closer", "precise", "precise_m", "parked")
SCORING += ("quick", "hit_punishment", "center_loss", "jerk_loss", "off_track_punishment")


def read_rows(path: Path) -> list[dict[str, float]]:
    with path.open(newline="", encoding="utf-8") as file:
        return [{k: float(v) for k, v in row.items()} for row in csv.DictReader(file)]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def some(count: int) -> list[int]:
    """Evenly spread places, with the first and the last."""
    if count <= POINTS:
        return list(range(count))
    return sorted({round(i * (count - 1) / (POINTS - 1)) for i in range(POINTS)})


def date_of(run_dir: Path) -> str:
    """Most runs have the time of their start in the name."""
    stamp = re.search(r"(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)\d\d$", run_dir.name)
    if stamp:
        year, month, day, hour, minute = stamp.groups()
        return f"{year}-{month}-{day} {hour}:{minute}"
    changed = (run_dir / "config.json").stat().st_mtime
    return time.strftime("%Y-%m-%d %H:%M", time.gmtime(changed))


def line(name: str, rows: list[dict[str, float]], value: Any, digits: int = 1) -> dict[str, Any]:
    return {"name": name, "values": [round(value(rows[i]), digits) for i in some(len(rows))]}


def evolution(run_dir: Path, info: dict[str, Any]) -> dict[str, Any]:
    rows, config = read_rows(run_dir / "stats.csv"), info["evolve"]
    parking = "way" in info
    good = "parked_runs" if parking else "finished_runs"
    share = line("All cars", rows, lambda r: 100 * r[good] / r["runs"])
    score = [
        line(n, rows, lambda r, k=k: r[k])
        for n, k in (("Best car", "best"), ("Average car", "mean"))
    ]
    charts = [
        {
            "id": "share",
            "title": "Drives parked" if parking else "Laps finished",
            "unit": "%",
            "lines": [share],
        },
        {"id": "score", "title": "Score", "unit": "", "lines": score},
    ]
    if parking:
        level = line("Difficulty", rows, lambda r: 100 * r["difficulty"])
        charts[0]["lines"].append(level)
    each = config.get("lots_per_generation") or config["tracks_per_generation"]
    old = {"errors": info.get("errors", False), "guard": info.get("guarded", False)}
    help_ = info.get("setting", old)
    settings = [
        ["Generations", len(rows)],
        ["Cars in a generation", config["population"]],
        ["Drives of every car", each],
        ["Drives in total", int(sum(r["runs"] for r in rows))],
        ["Weights of a network", info["weights"]],
    ]
    if parking:
        settings += [
            ["Drives that touched a car", int(sum(r["hit_runs"] for r in rows))],
            ["Errors of a real car", yes(help_["errors"])],
            ["Guard", yes(help_["guard"])],
            ["Finds the space itself", yes(help_.get("finder", False))],
            ["Hard lots in a generation", config.get("hard_lots", 0)],
        ]
    return {
        "kind": "evolution",
        "way": info.get("way"),
        "unit": "Generation",
        "numbers": some(len(rows)),
        "charts": charts,
        "settings": settings,
        "hours": round(sum(r["seconds"] for r in rows) / 3600, 1),
        # Scores can only be compared if they are counted in the same way
        "measure": "evolution " + json.dumps({k: config.get(k) for k in SCORING}),
    }


def yes(value: bool) -> str:
    return "yes" if value else "no"


def training(run_dir: Path, info: dict[str, Any]) -> dict[str, Any]:
    rows = read_rows(run_dir / "metrics.csv")
    best = min(range(len(rows)), key=lambda i: rows[i]["val_loss"])
    return {
        "kind": "training",
        "way": None,
        "unit": "Round",
        "numbers": some(len(rows)),
        "charts": [
            {
                "id": "error",
                "title": "Average steering error",
                "unit": "",
                "lines": [line("On images it never learned from", rows, lambda r: r["val_mae"], 4)],
            }
        ],
        "settings": [
            ["Rounds of training", len(rows) - 1],
            ["Best round", best],
            ["Images to learn from", info["frames"]["train"]],
            ["Images to check", info["frames"]["val"]],
            ["Error of the best round", round(rows[best]["val_mae"], 4)],
            ["Error of always steering straight", round(info["baselines"]["always_0"]["mae"], 4)],
        ],
        "hours": round(sum(r["seconds"] for r in rows) / 3600, 1),
        "measure": f"training {info['baselines']['always_0']['mae']:.6f}",  # the same check images
    }


def copying(run_dir: Path, info: dict[str, Any]) -> dict[str, Any]:
    """The one network that learned to park from the finished car (ml/one_network.py)."""
    lines = (run_dir / "rounds.jsonl").read_text(encoding="utf-8").splitlines()
    rows = [json.loads(text) for text in lines]
    parked = line("On lots for choosing", rows, lambda r: 100 * r["parked"] / r["accepted"])
    error = line("On the examples it learned from", rows, lambda r: r["error"], 4)
    return {
        "kind": "training",
        "way": None,
        "unit": "Round",
        "numbers": some(len(rows)),
        "charts": [
            {"id": "copied", "title": "Lots parked", "unit": "%", "lines": [parked]},
            {"id": "difference", "title": "Average difference", "unit": "", "lines": [error]},
        ],
        "settings": [
            ["Rounds", len(rows)],
            ["Lots in a round", info["lots"]],
            ["Examples to learn from", rows[-1]["examples"]],
            ["Weights of the network", info["weights"]],
        ],
        "hours": round(info["seconds"] / 3600, 1),
        "measure": "copying the parking car",
    }


def road_finding(run_dir: Path, info: dict[str, Any]) -> dict[str, Any]:
    """The network that says where the road is (ml/train_road.py)."""
    rows = read_rows(run_dir / "metrics.csv")[1:]  # round 0 is before the training, and far off
    best = min(range(len(rows)), key=lambda i: rows[i]["val_loss"])
    near = line("Up to 1 m ahead", rows, lambda r: 100 * r["within_1m_m"], 2)
    far = line("From 1 to 2 m ahead", rows, lambda r: 100 * r["beyond_1m_m"], 2)
    return {
        "kind": "training",
        "way": None,
        "unit": "Round",
        "numbers": [i + 1 for i in some(len(rows))],
        "charts": [
            {"id": "road", "title": "Average error of the road", "unit": "cm", "lines": [near, far]}
        ],
        "settings": [
            ["Rounds of training", len(rows)],
            ["Best round", best + 1],
            ["Images to learn from", info["frames"]["train"]],
            ["Images to check", info["frames"]["val"]],
            ["Error up to 1 m ahead", f"{100 * rows[best]['within_1m_m']:.1f} cm"],
            ["Error of the road beside the car", f"{100 * rows[best]['beside_m']:.1f} cm"],
            ["Weights of the network", info["weights"]],
        ],
        "hours": round(sum(r["seconds"] for r in rows) / 3600, 1),
        "measure": "finding the road",
    }


AROUND_WORDS = {
    "room": "obstacles with room beside them",
    "narrow": "obstacles with a narrow gap",
    "no room": "obstacles without room",
}


def around_tests(run_dir: Path) -> list[dict[str, Any]]:
    """Drives with obstacles on the road, written by tools/around_test.py and copied here."""
    tests = []
    for path in sorted(run_dir.glob("around-*.json")):
        data = read_json(path)
        if data["mode"] not in AROUND_WORDS:
            continue
        room, what = data["mode"] != "no room", AROUND_WORDS[data["mode"]]
        good = data["obstacles_passed"] if room else data["ends"].get("stopped", 0)
        total = data["obstacles_on_road"]

        tests.append(
            {
                "id": f"around {data['mode']} {data['first_track']} {data['drives']}",
                "title": f"{total:,} {what}, on {data['drives']:,} new tracks",
                "good": good,
                "total": total,
                "word": "passed" if room else "stopped before",
                "facts": [
                    ["Touched an obstacle", data["touched"]],
                    ["Nearest to an obstacle", f"{100 * data['smallest_gap_m']:.1f} cm"],
                ],
            }
        )
    return tests


def mixed_tests(run_dir: Path) -> list[dict[str, Any]]:
    """Each test was driven by this network and by the finished car, in the same lots."""
    tests = []
    for path in sorted(run_dir.glob("test-*.json")):
        both = read_json(path)
        data, other = both["one network"], both["three networks"]
        tests.append(
            {
                "id": f"mixed {data['first_lot']} {data['accepted']}",
                "title": f"{data['accepted']:,} mixed lots that it accepted",
                "good": data["parked"],
                "total": data["accepted"],
                "word": "parked",
                "facts": [
                    ["Touched a parked car", data["touched"]],
                    ["Refused before parking", f"{data['refused']:,} of {data['lots']:,}"],
                    [
                        "The car with three networks",
                        f"{other['parked']:,} of {other['accepted']:,}",
                    ],
                ],
            }
        )
    return tests


def track_test(path: Path) -> dict[str, Any]:
    data = read_json(path)
    changing, final = data.get("randomized", False), data["tracks_used"] == "final test"
    tracks = "final" if final else "new"
    world = "a changing world" if changing else "the perfect world"
    return {
        "id": f"tracks {data['tracks_used']} {data['tracks']} {changing}",
        "title": f"{data['tracks']} {tracks} tracks in {world}",
        "good": data["tracks_finished"],
        "total": data["tracks"],
        "word": "finished",
        "facts": [
            ["Distance from the centre", f"{100 * data['mean_center_error_m']:.1f} cm on average"],
            ["Left the road", f"{data['off_track_count']} of {data['runs']} drives"],
        ],
    }


def lot_tests(run_dir: Path) -> list[dict[str, Any]]:
    tests = []
    names = {
        "validation": "50 lots for checking",
        "validation-errors": "50 lots for checking, with the errors of a real car",
        "final": "50 final lots, used once",
    }
    for name, title in names.items():
        if not (run_dir / f"{name}.json").exists():
            continue
        data = read_json(run_dir / f"{name}.json")
        ends = [r["end"] for r in data["chosen car"]]
        first = sum(r["end"] == "parked" for r in data["generation 0"])
        tests.append(
            {
                "id": f"lots {name}",
                "title": title,
                "good": ends.count("parked"),
                "total": len(ends),
                "word": "parked",
                "facts": [
                    ["Touched a parked car", ends.count("hit")],
                    ["Best car of generation 0", f"{first} of {len(ends)}"],
                ],
            }
        )
    for path in sorted(run_dir.glob("lots-*.json")):
        data = read_json(path)
        setting = data["setting"]
        errors = ", with the errors of a real car" if setting["errors"] else ""
        refuse = ", may refuse a space" if setting.get("refuse") else ""
        accepted = data["lots"] - data.get("refused", 0)
        judge = "itself" if setting["finder"] else "the simulator"
        tests.append(
            {
                "id": f"lots {data['first_lot']} {accepted} {setting['errors']}{refuse}",
                "title": f"{accepted:,} new lots{' that it accepted' if refuse else ''}{errors}",
                "good": data["parked"],
                "total": accepted,
                "word": "parked",
                "facts": [
                    ["Touched a parked car", data["touched"]],
                    ["Parked at the first try", data["parked_at_first_try"]],
                    ["Tries allowed", setting["tries"]],
                    *(
                        [["Refused before parking", f"{data['refused']:,} of {data['lots']:,}"]]
                        if setting.get("refuse")
                        else []
                    ),
                    ["Told that it has parked by", judge],
                ],
            }
        )
    return tests


def numbers_of(words: dict[str, Any], runs: Path) -> dict[str, Any]:
    run_dir = runs / words["run"]
    info = read_json(run_dir / "config.json")
    kinds = {"evolve": evolution, "rounds": copying, "road": road_finding}
    read = next((kind for key, kind in kinds.items() if key in info), training)
    data = read(run_dir, info)
    tests = [track_test(runs / name / "results.json") for name in words.get("tests", [])]
    return {
        **data,
        "date": date_of(run_dir),
        "commit": info["git_commit"].removesuffix("-dirty")[:7],
        "tests": tests
        + (lot_tests(run_dir) if "way" in info else [])
        + mixed_tests(run_dir)
        + around_tests(run_dir),
    }


def collect(words: dict[str, Any], runs: Path, old: dict[str, Any]) -> dict[str, Any]:
    known = {run["id"]: run for run in old.get("runs", [])}
    steps = {run: step["id"] for step in words["steps"] for run in step.get("runs", [])}
    result = []
    for name, text in words["runs"].items():
        if (runs / text["run"] / "config.json").exists():
            numbers = numbers_of(text, runs)
        elif name in known:
            print(f"{name}: no files in {runs / text['run']}, its numbers stay as they are")
            numbers = known[name]
        else:
            raise SystemExit(f"{name}: no files in {runs / text['run']}")
        own = {k: text.get(k) for k in ("run", "title", "goal", "result", "status", "from", "page")}
        replay = (REPLAYS / f"{name}.json").exists()
        result.append({**numbers, **own, "id": name, "step": steps[name], "replay": replay})
    return {"steps": words["steps"], "runs": result, "falseStarts": words["false_starts"]}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--replays", nargs="*", metavar="RUN", help="record these, or all")
    args = parser.parse_args()
    words = yaml.safe_load(WORDS.read_text(encoding="utf-8"))
    if args.replays is not None:
        for name, text in words["runs"].items():
            run_dir = args.runs / text["run"]
            if text["run"].startswith("park-") and (not args.replays or name in args.replays):
                build_replay(run_dir, REPLAYS, name, GENERATIONS, CARS)
    old = read_json(DATA) if DATA.exists() else {}
    data = collect(words, args.runs, old)
    DATA.parent.mkdir(parents=True, exist_ok=True)
    DATA.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"saved {DATA}, {len(data['runs'])} runs, {DATA.stat().st_size / 1e3:.0f} kB")


if __name__ == "__main__":
    main()
