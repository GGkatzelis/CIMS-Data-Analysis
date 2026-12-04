"""A window to look through a processed file: `fairtof view FILE.fairtof.nc`.

It reads one result file (`fairtof.results.Result`) and nothing else: the checks
of each processing step, the mass calibration, baseline and peak shape, every
unit mass with the part of each fitted peak, and every ion with its time series
and all its numbers. Changes to the peak list can be marked and tried in a folder of
their own (`fairtof.trial`); no result and no peak table is ever changed.

The window needs PyQt6 and matplotlib (``pip install fairtof[viewer]``). The
figures themselves need only matplotlib and can be drawn from a script, see
`fairtof.viewer.plots`.
"""


def main(path=None):
    """Open the viewer with the result file ``path``, or ask for one; returns when the window is closed."""
    try:
        from PyQt6.QtWidgets import QApplication
    except ImportError:
        raise RuntimeError("the viewer needs PyQt6 and matplotlib: pip install fairtof[viewer]") from None
    from fairtof.viewer.window import Viewer

    application = QApplication.instance() or QApplication([])
    window = Viewer(path)
    window.show()
    if path is None:
        window._choose()  # nothing to look at yet: ask which file
    return application.exec()
