"""Look through processed files in the viewer window.

Run this file (in VS Code: "Run Python File", or ``python scripts/view_results.py``).
A dialog asks which result file (``*.fairtof.nc``) to open; it starts in the folder
of the file opened last. More files can be opened from the window (File > Open).

    python scripts/view_results.py                      # choose a file in a dialog
    python scripts/view_results.py path/to/file.fairtof.nc

The same window opens with ``fairtof view``. It needs PyQt6 and matplotlib:
``pip install -e .[viewer]`` in the folder of this repository.
"""
import sys

if __name__ == "__main__":
    try:
        from fairtof.viewer import main
    except ImportError:
        sys.exit("fairtof is not installed in this Python (" + sys.executable + ").\n"
                 "Choose the environment it was installed in, or run:  pip install -e .[viewer]")
    try:
        sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else None))
    except (RuntimeError, ValueError, OSError) as problem:
        sys.exit(f"error: {problem}")
