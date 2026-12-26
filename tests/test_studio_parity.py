"""Keep the solver, export and local Studio on the same inputs."""

import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from fluidjet import studio
from fluidjet.presets import build_config, list_presets


@pytest.mark.parametrize("preset", list_presets(), ids=lambda p: p.preset_id)
def test_every_default_survives_ui_roundtrip(preset):
    query = {
        "preset": [preset.preset_id],
        "re": [str(preset.re)],
        "steps": [str(preset.steps)],
        "aoa": [str(preset.aoa_deg)],
    }
    params = studio.parse_params(query)
    params.pop("mode")
    _, config = build_config(**params)
    assert config.re == preset.re and config.steps == preset.steps
    assert config.aoa_deg == preset.aoa_deg
    assert 'id="re" type="range" min="10" max="10000"' in studio.build_studio_html()


def test_render_and_telemetry_share_one_solver(monkeypatch):
    monkeypatch.setattr(studio, "_CACHE", OrderedDict())
    requests = []
    barrier = threading.Barrier(2)

    def solve(*args, **kwargs):
        requests.append(kwargs)
        time.sleep(0.03)
        return object(), []

    def request(query):
        barrier.wait(timeout=5)
        return studio.get_result(studio.parse_params(query))

    monkeypatch.setattr(studio, "simulate", solve)
    with ThreadPoolExecutor(2) as pool:
        a, b = pool.map(request, [{}, {"re": ["180"], "mode": ["speed"], "aoa": ["8"]}])
    assert a is b and len(requests) == 1
    assert studio.get_result(studio.parse_params({"re": ["200"]})) is not a


@pytest.mark.parametrize("key,value", [("steps", "inf"), ("steps", "100.5"), ("aoa", "NaN"), ("re", "12000")])
def test_invalid_studio_numbers_fail_before_solving(key, value):
    with pytest.raises(ValueError, match=key):
        studio.parse_params({key: [value]})


@pytest.mark.parametrize("kwargs", [{"scale": 0}, {"scale": np.inf}, {"aoa_deg": np.nan}])
def test_invalid_dimensions_do_not_build_a_different_grid(kwargs):
    with pytest.raises(ValueError):
        build_config("airfoil-stall", **kwargs)
