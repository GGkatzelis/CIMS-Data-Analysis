"""Open the window before a run: see the settings and every limit, agree or change them, process.

Run this file (in VS Code: "Run Python File", or ``python scripts/start_run.py``).

    python scripts/start_run.py                                  # choose settings and raw files in the window
    python scripts/start_run.py settings.toml raw_1.h5 raw_2.h5

The same window opens with ``fairtof run``. fairtof need not be installed for this
script: it then uses the code of this repository. The Python that runs it needs numpy,
scipy, h5py, netCDF4, PyQt6 and matplotlib (``pip install -e .[viewer]`` installs all).
"""
import sys
from pathlib import Path

if __name__ == "__main__":
    try:
        import fairtof  # noqa: F401
    except ImportError:  # not installed in this Python: use the code of this repository as it is
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
    try:
        from fairtof.viewer import start_run
    except ImportError as problem:
        sys.exit(f"A package the window needs is missing in this Python ({sys.executable}): {problem}\n"
                 "In the folder of this repository run:  pip install -e .[viewer]")
    try:
        sys.exit(start_run(sys.argv[1] if len(sys.argv) > 1 else None, sys.argv[2:]))
    except (RuntimeError, ValueError, OSError) as problem:
        sys.exit(f"error: {problem}")
