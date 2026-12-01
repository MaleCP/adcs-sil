"""Checks the Truth vs. FSW separation (bonus requirement):
the flight software may not import the plant or the sensor models."""
import ast
import pathlib

FSW = pathlib.Path(__file__).resolve().parent.parent / "src" / "flight_software.py"
FORBIDDEN = {"environment_plant", "sensors"}


def imported_modules(path):
    """Names of all modules imported by a Python file (looks at real imports only)."""
    names = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            names.update(a.name.split(".")[-1] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                names.add(node.module.split(".")[-1])
            names.update(a.name for a in node.names)
    return names


def test_fsw_does_not_import_plant():
    bad = imported_modules(FSW) & FORBIDDEN
    assert not bad, f"flight_software.py must not import: {bad}"


if __name__ == "__main__":
    test_fsw_does_not_import_plant()
    print("FSW decoupling check passed.")
