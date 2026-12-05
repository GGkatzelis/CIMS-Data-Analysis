"""The mass axis outside the range of the calibration ions: ions there that are strong are followed one by one."""

import numpy as np
import pytest

from conftest import RESULT_IONS, RESULT_SETTINGS, RESULT_TABLE, TEST_CALIBRATION
from fairtof.config import load_config
from fairtof.masscal import Calibration, calibrate_spectrum, follow, select_calibrants
from fairtof.peaklist import ion_mass
from fairtof.process import process_file
from fairtof.results import Result
from fairtof.synthetic import synthetic_spectrum

N = 320_000
CAL = Calibration(16854.0, 2935.0)
INSIDE = [33.033491, 39.032651, 45.033491, 59.049141, 79.054227, 93.069877, 121.064791, 150.0, 180.937310, 182.934360]
LIGHT, LIGHTER, HEAVY = 21.022086, 18.033826, 250.0
OFF = {LIGHT: -30.0, LIGHTER: -70.0, HEAVY: 25.0}  # ppm beside the axis of the ions in between


def spectrum(seed=0, without=()):
    peaks = [(m, 2e4) for m in INSIDE] + [(m * (1 + ppm * 1e-6), 2e4) for m, ppm in OFF.items() if m not in without]
    return np.random.default_rng(seed).poisson(synthetic_spectrum(N, CAL.p1, CAL.p2, peaks, 2200.0, baseline=0.02)).astype(float)


def test_an_axis_with_a_local_shift_reads_both_ways_and_is_unchanged_between_the_calibration_ions():
    plain = Calibration(CAL.p1, CAL.p2)
    nodes = tuple(float(plain.bin(m)) for m in (18.0, 21.0, 39.0, 183.0, 250.0))
    axis = Calibration(CAL.p1, CAL.p2, 0.5, nodes, (-1.5, -0.6, 0.0, 0.0, 0.8))
    masses = np.array([10.0, 18.0, 19.3, 21.0, 30.0, 39.0, 100.0, 183.0, 200.0, 250.0, 400.0])
    assert axis.mass(axis.bin(masses)) == pytest.approx(masses, rel=1e-12)
    shift = axis.bin(masses) - plain.bin(masses)
    assert shift[[0, 1, 3, 9, 10]] == pytest.approx([-1.5, -1.5, -0.6, 0.8, 0.8])   # at the nodes, and kept beyond the ends
    assert shift[[5, 6, 7]] == pytest.approx(0.0)                                   # nothing between the calibration ions
    assert -1.5 < shift[2] < -0.6 and -0.6 < shift[4] < 0.0 and 0.0 < shift[8] < 0.8
    assert float(axis.bin(100.0)) == float(plain.bin(100.0)) and plain.nodes == ()


def test_the_axis_passes_through_the_ions_it_follows_and_through_the_calibration_ions_as_before():
    data = spectrum()
    followed = [(m, ppm) for m, ppm in OFF.items()]
    plain = calibrate_spectrum(data, INSIDE, CAL, "sqrt")
    result = calibrate_spectrum(data, INSIDE, CAL, "sqrt", followed=followed)
    axis = result.calibration
    assert (axis.p1, axis.p2) == (plain.calibration.p1, plain.calibration.p2)
    assert result.residual_ppm == pytest.approx(plain.residual_ppm)
    for mass, ppm in OFF.items():
        at = (axis.mass(CAL.bin(mass * (1 + ppm * 1e-6))) / mass - 1) * 1e6   # where the peak really is, read on the axis
        assert at == pytest.approx(0.0, abs=2.0)
        assert (plain.calibration.mass(CAL.bin(mass * (1 + ppm * 1e-6))) / mass - 1) * 1e6 == pytest.approx(ppm, abs=6.0)
    assert axis.bin(np.array(INSIDE)) == pytest.approx(plain.calibration.bin(np.array(INSIDE)))


def test_where_a_followed_ion_is_missing_the_place_known_from_the_file_is_kept():
    axis = calibrate_spectrum(spectrum(without=[LIGHTER]), INSIDE, CAL, "sqrt", followed=[(LIGHTER, -70.0), (LIGHT, -30.0)]).calibration
    assert (axis.mass(CAL.bin(LIGHTER * (1 - 70e-6))) / LIGHTER - 1) * 1e6 == pytest.approx(0.0, abs=6.0)
    moved = calibrate_spectrum(spectrum(), INSIDE, CAL, "sqrt", reject_ppm=15.0, followed=[(LIGHTER, -20.0)]).calibration
    assert (moved.mass(CAL.bin(LIGHTER * (1 - 70e-6))) / LIGHTER - 1) * 1e6 == pytest.approx(0.0, abs=2.0)  # the peak has drifted: it is followed


def test_an_ion_between_the_calibration_ions_cannot_be_followed():
    plain = calibrate_spectrum(spectrum(), INSIDE, CAL, "sqrt").calibration
    with pytest.raises(ValueError, match="outside the mass range"):
        follow(plain, spectrum(), [(100.0, 3.0)], min(INSIDE), max(INSIDE))


class FakeRaw:
    n_samples, units_per_ion = N, 1.0

    def __init__(self, n_spectra=40):
        self.n_spectra = n_spectra

    def instrument_calibration(self):
        return CAL.p1, CAL.p2

    def spectra(self, start, stop):
        return np.array([spectrum(seed=i) for i in range(start, stop)])


def test_only_ions_marked_strong_and_outside_the_range_are_followed():
    inside_off = 110.0
    masses = np.array(sorted(INSIDE + list(OFF) + [inside_off]))
    raw = FakeRaw()
    assert select_calibrants(raw, masses, model="sqrt", n_blocks=4).followed is None
    marked = np.array([m != HEAVY for m in masses])
    chosen = select_calibrants(raw, masses, model="sqrt", n_blocks=4, follow=marked)
    result = dict(zip(masses, zip(chosen.used, chosen.followed, chosen.remark, chosen.offset_ppm)))
    assert all(result[m][0] and not result[m][1] for m in INSIDE)
    for mass in (LIGHT, LIGHTER):
        assert result[mass][1] and "the mass axis follows this ion" in result[mass][2]
        assert result[mass][3] == pytest.approx(OFF[mass], abs=6.0)
    assert not result[HEAVY][1] and "ppm from the mass axis" in result[HEAVY][2]     # off and outside, but not marked
    assert not result[inside_off][1]                                                  # absent, and between the ions used


def process(tmp_path, write_raw_file, line=""):
    folder = tmp_path / ("run" + str(len(line)))
    folder.mkdir()
    (folder / "table.csv").write_text(RESULT_TABLE, encoding="latin1")
    settings = RESULT_SETTINGS.replace('ions = ["H3[18O]+"', 'ions = ["NH4+", "H3[18O]+"').replace("block = 5", "block = 5\n" + line)
    (folder / "settings.toml").write_text(settings, encoding="utf-8")
    peaks = [(ion_mass(ion), float(n)) for ion, n in RESULT_IONS.items()] + [(ion_mass("NH4+") * (1 - 60e-6), 50000.0)]
    raw = write_raw_file(folder / "2024.01.01-00h00m00s.h5", peaks, writes=3, seed=5)
    return Result.open(process_file(raw, load_config(folder / "settings.toml"), folder / "out").result)


def test_a_run_follows_a_named_light_ion_and_says_so(tmp_path, write_raw_file):
    result = process(tmp_path, write_raw_file)
    mass = ion_mass("NH4+")
    assert result.followed_masses == pytest.approx([mass]) and result.followed_offsets == pytest.approx([-60.0], abs=5.0)
    expected = TEST_CALIBRATION.bin(mass * (1 - 60e-6)) - TEST_CALIBRATION.bin(mass)
    for block in range(len(result.calibration)):
        axis = result.mass_axis(block)
        assert axis.bin(mass) - Calibration(*result.calibration[block]).bin(mass) == pytest.approx(expected, abs=0.08)
    told = [check for check in result.checks if "made to pass" in check["question"]]
    assert len(told) == 1 and "m/z 18.034 (-6" in told[0]["result"] and told[0]["limit"] == "for information"
    remark = [c["remark"] for c in result.candidates if abs(c["mass"] - mass) < 1e-4][0]
    assert "the mass axis follows this ion" in remark
    window = result.window(17.9, 18.2, parts=False)
    assert window.mass[np.argmax(window.signal)] == pytest.approx(mass, rel=40e-6)   # the top of the peak is read at the mass of the ion


def test_a_run_follows_no_ion_when_the_settings_say_so(tmp_path, write_raw_file):
    result = process(tmp_path, write_raw_file, "follow_outside = false")
    assert result.followed_masses is None and result.mass_axis(0).nodes == ()
    assert not [check for check in result.checks if "made to pass" in check["question"]]



class WideLightIon:
    """A file in which the lightest ion is 40 ppm beside the mass axis of the others and 1.6 times as wide."""

    n_samples, units_per_ion, counts_to_cps = N, 1.0, 1.0
    LIGHT_IONS, NEIGHBOUR = 2e4, 18.033826 * (1 + 4.0 / 2200.0)

    def __init__(self, n_spectra=10):
        self.n_spectra = n_spectra
        self.time = np.datetime64("2024-01-01") + np.arange(n_spectra) * np.timedelta64(1, "s")
        place = 18.033826 * (1 - 40e-6)
        wide = [(place, self.LIGHT_IONS), (self.NEIGHBOUR * (1 - 40e-6), 2000.0)]
        self._expected = (synthetic_spectrum(N, CAL.p1, CAL.p2, [(m, 2e4) for m in INSIDE], 2200.0, baseline=0.02)
                          + synthetic_spectrum(N, CAL.p1, CAL.p2, wide, 1375.0, baseline=0.0))

    def instrument_calibration(self):
        return CAL.p1, CAL.p2

    def spectra(self, start, stop):
        return np.array([np.random.default_rng(i).poisson(self._expected).astype(float) for i in range(start, stop)])


def test_the_width_measured_on_a_followed_ion_is_used_around_it():
    from fairtof.fit import fit_file

    raw, light = WideLightIon(), 18.033826
    masses = np.array([light, raw.NEIGHBOUR] + INSIDE)
    plain = fit_file(raw, masses, INSIDE, model="sqrt")
    followed = fit_file(raw, masses, INSIDE, model="sqrt", followed=[(light, -40.0)], width_masses=[light])
    model = followed.peak_shape.model
    assert float(model.resolution(light)) == pytest.approx(1375.0, rel=0.04)
    assert float(model.resolution(raw.NEIGHBOUR)) == pytest.approx(1375.0, rel=0.04)      # the peaks around it as well
    assert model.resolution(np.array(INSIDE)) == pytest.approx(plain.peak_shape.model.resolution(np.array(INSIDE)), rel=1e-4)
    assert float(plain.peak_shape.model.resolution(light)) == pytest.approx(2200.0, rel=0.04)
    assert followed.cps[:, 0].mean() == pytest.approx(raw.LIGHT_IONS, rel=0.02)
    assert followed.cps[:, 1].mean() == pytest.approx(2000.0, rel=0.05)
    assert plain.cps[:, 0].mean() < 0.9 * raw.LIGHT_IONS                                    # too narrow a peak holds too little
    alone = fit_file(raw, masses, INSIDE, model="sqrt", followed=[(light, -40.0)], own_shape_masses=[light])
    assert light in alone.peak_shape.model.own and alone.peak_shape.model.masses.min() == pytest.approx(min(INSIDE))   # no width for others unless asked
    assert alone.cps[:, 0].mean() == pytest.approx(raw.LIGHT_IONS + 2000.0, rel=0.05)       # its own shape holds the neighbour, which gets a narrow rest
    both = fit_file(raw, masses, INSIDE, model="sqrt", followed=[(light, -40.0)], own_shape_masses=[light], width_masses=[light])
    assert light in both.peak_shape.model.own and float(both.peak_shape.model.resolution(raw.NEIGHBOUR)) == pytest.approx(1375.0, rel=0.04)


def test_a_followed_ion_keeps_its_shape_and_gives_its_width_to_the_peaks_around_it(tmp_path, write_raw_file, monkeypatch):
    import fairtof.process as module

    seen, original = {}, module.fit_file

    def watched(*args, **keywords):
        seen.update(keywords)
        return original(*args, **keywords)

    monkeypatch.setattr(module, "fit_file", watched)
    process(tmp_path, write_raw_file)
    for key in ("own_shape_masses", "width_masses"):
        assert seen[key] == pytest.approx([ion_mass("NH4+")])
    assert seen["followed"][:, 0] == pytest.approx([ion_mass("NH4+")])
    process(tmp_path, write_raw_file, "follow_outside = false")
    assert len(seen["own_shape_masses"]) == 0 and len(seen["width_masses"]) == 0 and seen["followed"] is None
