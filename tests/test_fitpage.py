"""The page with every unit mass and its fitted peaks: each peak on its own is the peak the fit used, and all of them are shown."""
import re
from types import SimpleNamespace

import numpy as np
import pytest

from fairtof.baseline import DEFAULT_WINDOW
from fairtof.config import load_config
from fairtof.fit import PeakFitter
from fairtof.fitpage import UnitFit, _ticks, unit_fits, write_fits
from fairtof.peaklist import ion_mass, isotope_peaks
from fairtof.process import process_file
from fairtof.results import Result
from test_beside_source import OXYGEN, SETTINGS, STRONG, TABLE
from test_speed_same_values import CAL, ISOTOPES, MASSES, N, SOURCE, model

AREAS = np.array([5e5, 300.0, 200.0, 100.0, 4000.0, 50.0, 20.0, 0.0])


def taken_apart(fitter, areas, isotopes):
    out = np.zeros(fitter.n_samples)
    for k, satellites in enumerate(isotopes):
        own = fitter.own_piece(k)
        if own is None:
            assert not fitter.inside[k] and all(fitter.isotope_piece(k, mass, ratio) is None for mass, ratio in satellites)
            continue
        for first, values in [own] + [fitter.isotope_piece(k, mass, ratio) for mass, ratio in satellites]:
            out[first : first + len(values)] += areas[k] * values
    return out


@pytest.mark.parametrize("lend", [None, {SOURCE: 0.01}], ids=["the ion lends its shape to all its isotope peaks", "only to the large one"])
def test_the_peaks_one_by_one_add_up_to_the_fitted_spectrum(lend):
    fitter = PeakFitter(MASSES, CAL, model(lend_from=lend), N, isotope_peaks=ISOTOPES)
    whole = fitter.model(AREAS)
    assert taken_apart(fitter, AREAS, ISOTOPES) == pytest.approx(whole, rel=1e-12, abs=1e-12 * whole.max())
    first, own = fitter.own_piece(1)
    assert own.sum() == pytest.approx(1.0, abs=0.02) and first < CAL.bin(MASSES[1]) < first + len(own)   # unit area, around its mass
    assert fitter.isotope_piece(1, 1e9, 0.5) is None                      # an isotope peak off the bin axis


def stub(tied_ratio=0.033):
    """A file average with two peaks at m/z 59, one at 60 that follows the first of them, one at 73 and the strong ion at 54."""
    masses = np.array([SOURCE, 59.0491, 59.0855, 60.0525, 73.0648, 0.3])
    tied = [None, None, None, (1, tied_ratio), None, None]
    satellites = [[(SOURCE + 1.0034, 0.02)], [(60.0525, tied_ratio)], [(60.0889, 0.044)], [], [(74.0682, 0.044)], []]
    free = [k for k, entry in enumerate(tied) if entry is None]
    shapes = model()
    fitter = PeakFitter(masses[free], CAL, shapes, N, isotope_peaks=[satellites[k] for k in free])
    areas = np.array([5e5, 300.0, 200.0, 100.0, np.nan])
    cps = np.full((4, len(masses)), np.nan)
    cps[:, free] = 2.0 * areas
    cps[:, 3] = tied_ratio * cps[:, 1]
    fit = SimpleNamespace(peak_shape=SimpleNamespace(model=shapes), calibration=CAL, counts_to_cps=2.0, cps=cps,
                          mean_model=fitter.model(areas), mean_baseline=np.full(N, 0.5), mean_spectrum=fitter.model(areas) + 0.6)
    names = ["C3H4N+", "C3H7O+", "C4H11+", "C2[13C]H7O+", "C4H9O+", "off"]
    return fit, SimpleNamespace(masses=masses, names=names), satellites, tied


def test_every_unit_mass_shows_each_of_its_peaks_and_what_else_was_fitted_there():
    fit, peak_list, satellites, tied = stub()
    notes = ["", "not to be trusted", "", "", "", ""]
    units = unit_fits(fit, peak_list, satellites, tied, notes=notes, not_reproduced={59: 0.07})
    assert [unit.nominal for unit in units] == [54, 59, 60, 73] and all(isinstance(unit, UnitFit) for unit in units)   # the peak off the axis has none
    by = {unit.nominal: unit for unit in units}
    assert [(peak.name, peak.note) for peak in by[59].peaks] == [("C3H7O+", "not to be trusted"), ("C4H11+", "")]
    assert [peak.cps for peak in by[59].peaks] == [600.0, 400.0] and by[59].not_reproduced == 0.07 and np.isnan(by[60].not_reproduced)
    for unit in units:
        assert len(unit.mz) == len(unit.measured) == len(unit.fitted) == len(unit.other) and np.all(np.diff(unit.mz) > 0)
        assert all(unit.mz[0] < peak.mass < unit.mz[-1] and len(peak.values) == len(unit.mz) for peak in unit.peaks)
        assert unit.mz[-1] - unit.mz[0] < 0.5                             # the range of the fit, not the whole unit mass
        assert unit.measured - unit.fitted == pytest.approx(0.2) and unit.baseline == pytest.approx(1.0)
        # the peaks and the other fitted signal are the whole fit
        assert sum(peak.values for peak in unit.peaks) + unit.other + unit.baseline == pytest.approx(unit.fitted, rel=1e-9)
    assert np.abs(by[59].other).max() < 1e-9 * by[59].fitted.max() and np.abs(by[73].other).max() < 1e-9 * by[73].fitted.max()
    follower = by[60].peaks[0]                                           # the listed isotope peak has the peak the fit gave it
    assert follower.name == "C2[13C]H7O+" and follower.values.sum() == pytest.approx(0.033 * 600.0, rel=0.02)
    assert by[60].other.max() > 0.5 * 0.044 * 400.0 / len(by[60].mz)      # beside it the isotope peak of C4H11+, which is not in the list
    for peak in by[59].peaks:                                             # each peak at its mean size over the file
        assert peak.values.sum() == pytest.approx(peak.cps, rel=0.02)
    plain = unit_fits(SimpleNamespace(**{**vars(fit), "cps": fit.cps[:, [0, 1, 2, 4]]}),
                      SimpleNamespace(masses=peak_list.masses[[0, 1, 2, 4]], names=["a", "b", "c", "d"]))
    assert [unit.nominal for unit in plain] == [54, 59, 73] and [peak.note for peak in plain[1].peaks] == ["", ""]   # no isotope peaks, nothing tied, no notes


def test_a_unit_mass_holds_what_the_evaluation_counts_to_it():
    fit, peak_list, satellites, tied = stub()
    low, high = 59.0 - 0.2 + 1e-6, 59.0 + DEFAULT_WINDOW[0] - 1e-6        # the ends of unit mass 59
    masses = np.array([low, high, 59.0 + DEFAULT_WINDOW[0] + 0.05])        # the last lies where the baseline is measured: no unit mass
    cps = np.full((2, 3), 100.0)
    one = SimpleNamespace(**{**vars(fit), "cps": cps})
    units = unit_fits(one, SimpleNamespace(masses=masses, names=["low", "high", "between"]))
    assert [unit.nominal for unit in units] == [59] and [peak.name for peak in units[0].peaks] == ["low", "high"]
    assert unit_fits(SimpleNamespace(**{**vars(fit), "cps": cps[:, :0]}), SimpleNamespace(masses=masses[:0], names=[])) == []


def test_the_page_draws_every_unit_mass_with_its_peaks(tmp_path):
    fit, peak_list, satellites, tied = stub()
    units = unit_fits(fit, peak_list, satellites, tied, notes=["", "not to be trusted", "", "", "", ""], not_reproduced={59: 0.07, 73: 0.4})
    page = write_fits(tmp_path / "one.fits.html", "a <file>.h5", units, limit=0.2).read_text(encoding="utf-8")
    assert page.count("<svg") == 4 and "a &lt;file&gt;.h5" in page and "4 unit masses with listed peaks, 5 peaks" in page
    assert [int(found) for found in re.findall(r"<div class=one id=m(\d+)>", page)] == [54, 59, 60, 73]
    block = page.split("id=m59>")[1].split("</div>")[0]
    assert "2 peaks" in block and "<span>7 % not reproduced</span>" in block and "C3H7O+" in block and "C4H11+" in block
    assert "59.0491" in block and "<td class=n>600</td>" in block and "not to be trusted" in block
    assert block.count("<polyline") == 4                                   # two peaks, measured − fitted, the whole fit; nothing else was fitted here
    assert block.count("<circle") == len(units[1].mz) and "1: C3H7O+, m/z 59.0491, 600 ions per second" in block
    assert "other fitted signal" in page.split("id=m60>")[1].split("</div>")[0]      # the isotope peak that is not in the list
    assert "<span class=look>40 % not reproduced</span>" in page.split("id=m73>")[1]  # above the limit: pointed out
    assert "not reproduced" not in page.split("id=m60>")[1].split("</div>")[0] and "1 peak</span>" in page
    numbers = [float(value) for points in re.findall(r'points="([^"]+)"', page) for pair in points.split() for value in pair.split(",")]
    assert np.all(np.isfinite(numbers)) and min(numbers) >= 0 and max(numbers) <= 460     # every line lies inside its picture
    many = UnitFit(100, units[1].mz, units[1].measured, units[1].baseline, units[1].fitted, units[1].peaks * 5, units[1].other, float("nan"))
    crowded = write_fits(tmp_path / "many.html", "many", [many]).read_text(encoding="utf-8")
    assert crowded.count("stroke-dasharray=\"5 2\"") == 3                  # past the colours, a peak is told by its number and a broken line
    assert "0 unit masses" in write_fits(tmp_path / "none.html", "none", []).read_text(encoding="utf-8")


def test_round_numbers_for_the_axes():
    assert _ticks(0.0, 1.0) == pytest.approx([0.0, 0.5, 1.0]) and _ticks(59.01, 59.13) == pytest.approx([59.05, 59.10])
    assert _ticks(-30.0, 950.0, 3) == pytest.approx([0.0, 500.0]) and _ticks(2.0, 2.0) == [2.0]
    assert all(len(_ticks(0.0, top, 4)) <= 5 for top in (0.003, 0.7, 14.0, 99.0, 1234.0, 5e6))


def test_a_processed_file_gets_the_page_beside_its_report_and_the_report_links_to_it(tmp_path, write_raw_file):
    (tmp_path / "table.csv").write_text(TABLE, encoding="latin1")
    peaks = [(ion_mass(ion), 40000.0) for ion in STRONG] + [(OXYGEN, 400000.0), (ion_mass("H2O2+"), 600.0), (ion_mass("H4P+"), 3000.0)]
    peaks += [(mass, ratio * 400000.0) for mass, ratio in isotope_peaks("O2+", 1e-5)]
    write_raw_file(tmp_path / "first.h5", peaks)
    (tmp_path / "settings.toml").write_text(SETTINGS.format(line='source_ions = ["O2+"]', more="[output]\nhistory = false\n"), encoding="utf-8")
    config = load_config(tmp_path / "settings.toml")
    done = process_file(tmp_path / "first.h5", config, tmp_path / "out", report=True)
    page = tmp_path / "out" / "first.fairtof.fits.html"
    assert page in done.review_files and str(done.review_files[-1]).endswith(".report.html")
    text = page.read_text(encoding="utf-8")
    result = Result.open(done.result)
    fitted = [name for name, value in zip(result.names, result.mean_cps) if np.isfinite(value)]
    assert fitted and all(f"<td>{name}</td>" in text for name in fitted)   # every fitted peak of the list is drawn
    assert text.count("<svg") == len(re.findall(r"id=m\d+>", text)) >= 3
    assert 'href="first.fairtof.fits.html"' in (tmp_path / "out" / "first.fairtof.report.html").read_text(encoding="utf-8")
    quiet = process_file(tmp_path / "first.h5", config, tmp_path / "plain", report=False)
    assert not (tmp_path / "plain" / "first.fairtof.fits.html").exists() and not any(str(path).endswith(".html") for path in quiet.review_files)
