"""Look through processed files in the viewer window.

Run this file (in VS Code: "Run Python File", or ``python scripts/view_results.py``).
A dialog asks which result file (``*.fairtof.nc``) to open; it starts in the folder
of the file opened last. More files can be opened from the window (File > Open).

    python scripts/view_results.py                      # choose a file in a dialog
    python scripts/view_results.py path/to/file.fairtof.nc

The same window opens with ``fairtof view``. fairtof need not be installed for this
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
        from fairtof.viewer import main
    except ImportError as problem:
        sys.exit(f"A package the viewer needs is missing in this Python ({sys.executable}): {problem}\n"
                 "In the folder of this repository run:  pip install -e .[viewer]")
    try:
        sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
    except (RuntimeError, ValueError, OSError) as problem:
        sys.exit(f"error: {problem}")
