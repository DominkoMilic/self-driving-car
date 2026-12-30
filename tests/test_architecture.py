import ast
from pathlib import Path

CAR_DIR = Path(__file__).resolve().parent.parent / "car"


def imported_modules(source: str) -> set[str]:
    modules = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules.add(node.module)
    return modules


def test_car_never_imports_sim() -> None:
    files = list(CAR_DIR.rglob("*.py"))
    assert files
    for path in files:
        packages = {name.split(".")[0] for name in imported_modules(path.read_text("utf-8"))}
        assert "sim" not in packages, f"{path.name} imports from sim/"
