"""The documents name what the code has.

The example settings file is where every setting is explained: this fails when the code accepts
a setting the example does not show, or when the example shows one the code would refuse. The
README lists the modules: this fails when a module is added without a line there, or when a file
it names is gone.
"""
import re
import tomllib
from pathlib import Path

from fairtof.config import _ALLOWED

ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = (ROOT / "examples" / "ptr_h3o.toml").read_text(encoding="utf-8")
README = (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_example_settings_show_every_setting_the_code_accepts_and_no_other():
    # a setting that is switched off in the example ("# directory = ...") counts as shown
    switched_on = re.sub(r"^# (\w+ = )", r"\1", EXAMPLE, flags=re.M)
    shown = {section: set(content) for section, content in tomllib.loads(switched_on).items()}
    assert shown == _ALLOWED
    assert set(tomllib.loads(EXAMPLE)) == set(_ALLOWED)                # and as it stands it is valid


def test_every_setting_is_explained_on_its_line_or_the_lines_above():
    lines = EXAMPLE.splitlines()
    bare = []
    for number, line in enumerate(lines):
        if re.match(r"^(# )?\w+ = ", line) and "#" not in line.lstrip("# ") and not lines[number - 1].lstrip().startswith(("#", '"')):
            bare.append(line)
    assert not bare


def test_every_file_named_in_the_readme_exists_and_every_module_is_named():
    named = set(re.findall(r"`((?:src|tests|examples|scripts|docs|\.github)/[\w/.\-]*)`", README))
    assert len(named) >= 12
    missing = sorted(path for path in named if not (ROOT / path).exists())
    assert not missing, f"named in README.md and not there: {missing}"
    modules = sorted(p.name for p in (ROOT / "src" / "fairtof").glob("*.py") if p.name != "__init__.py")
    unlisted = [name for name in modules if f"{name}`" not in README]
    assert not unlisted, f"modules without a line in README.md: {unlisted}"
