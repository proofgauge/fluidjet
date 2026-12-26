"""Test suite for fluidjet."""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from PIL import Image

from fluidjet import PRESET_ORDER, __version__, simulate
from fluidjet.cli import main
from fluidjet.lbm import CX, CY, OPP, LBMSolver, W, equilibrium, macroscopic
from fluidjet.presets import build_config, get_preset
from fluidjet.renderer import compose_panel, render_demo_gif, render_proof_sheet
from fluidjet.studio import build_studio_html, make_handler, parse_params

RESULTS: dict = {}


@pytest.fixture(scope="module", autouse=True)
def _runs():
    for pid in PRESET_ORDER:
        RESULTS[pid], _ = simulate(pid, scale=0.6, steps=max(600, get_preset(pid).steps // 5))
    return RESULTS


def test_version_and_presets():
    assert __version__ == "1.0.0"
    assert len(PRESET_ORDER) == 6
    with pytest.raises(ValueError):
        get_preset("nope")


def test_lattice_constants():
    assert np.isclose(W.sum(), 1.0)
    assert np.all(CX[OPP] == -CX) and np.all(CY[OPP] == -CY)
    rho = np.ones((4, 5))
    ux = np.full((4, 5), 0.05)
    uy = np.zeros((4, 5))
    r, u, v = macroscopic(equilibrium(rho, ux, uy))
    assert np.allclose(r, 1.0) and np.allclose(u, 0.05) and np.allclose(v, 0.0)


@pytest.mark.parametrize("pid", PRESET_ORDER)
def test_fields_finite(pid):
    res = RESULTS[pid]
    for name, arr in res.fields.items():
        assert np.isfinite(arr).all(), f"{pid}:{name}"
    assert res.max_speed < 0.4
    assert res.peak_vorticity > 0


@pytest.mark.parametrize("pid", PRESET_ORDER)
def test_obstacle_interior_zero_velocity(pid):
    res = RESULTS[pid]
    if res.solid.any():
        assert np.all(res.fields["ux"][res.solid] == 0.0)
        assert np.all(res.fields["uy"][res.solid] == 0.0)
        assert np.all(res.fields["speed"][res.solid] == 0.0)


def test_bounce_back_no_penetration_cylinder():
    _, cfg = build_config("karman-cylinder", scale=0.6)
    s = LBMSolver(cfg).run(800)
    fl = s.fields()
    # velocity inside the solid mask is zero and density stays positive
    assert np.all(fl["speed"][s.solid] == 0.0)
    assert np.all(fl["rho"] > 0)


def test_cavity_mass_conservation():
    _, cfg = build_config("lid-driven-cavity", scale=0.6)
    s = LBMSolver(cfg)
    m0 = s.f.sum()
    s.run(500)
    assert np.isclose(s.f.sum(), m0, rtol=1e-9)


def test_kh_mass_conservation_periodic():
    _, cfg = build_config("kelvin-helmholtz", scale=0.6)
    s = LBMSolver(cfg)
    m0 = s.f.sum()
    s.run(500)
    assert np.isclose(s.f.sum(), m0, rtol=1e-9)


def test_higher_reynolds_stronger_enstrophy():
    low, _ = simulate("kelvin-helmholtz", re=500.0, scale=0.6, steps=1500)
    high, _ = simulate("kelvin-helmholtz", re=20000.0, scale=0.6, steps=1500)
    assert high.history[-1]["enstrophy"] > low.history[-1]["enstrophy"]


def test_karman_lift_oscillates_and_strouhal():
    res, _ = simulate("karman-cylinder", scale=0.7)
    cl = np.array([h["cl"] for h in res.history])
    tail = cl[len(cl) // 2 :]
    assert tail.max() - tail.min() > 0.05
    assert 0.1 < res.strouhal < 0.4
    assert res.cd > 0


def test_history_recorded():
    for pid in PRESET_ORDER:
        assert len(RESULTS[pid].history) > 5


def test_telemetry_json_serialisable():
    t = RESULTS["karman-cylinder"].telemetry()
    json.dumps(t)
    assert t["preset"] == "karman-cylinder"
    assert "drag_coefficient_cd" in t


@pytest.mark.parametrize("mode", ["vorticity", "speed", "pressure"])
def test_renderer_modes(mode):
    img = compose_panel(RESULTS["airfoil-stall"], 480, 270, mode=mode)
    assert img.size == (480, 270)
    assert np.asarray(img).std() > 5


def test_proof_sheet(tmp_path):
    sheet = render_proof_sheet(960, 600)
    p = tmp_path / "sheet.png"
    sheet.save(p)
    with Image.open(p) as image:
        assert image.size == (960, 600)


def test_demo_gif(tmp_path):
    out = render_demo_gif(tmp_path / "demo.gif", width=240, height=135, fps=5, seconds=1.0)
    with Image.open(out) as im:
        assert im.size == (240, 135)
        assert getattr(im, "n_frames", 1) >= 3


def test_cli_list(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    for pid in PRESET_ORDER:
        assert pid in out


def test_cli_simulate(capsys, tmp_path):
    j = tmp_path / "t.json"
    assert (
        main(["simulate", "--preset", "lid-driven-cavity", "--steps", "300", "--json", str(j)]) == 0
    )
    data = json.loads(capsys.readouterr().out)
    assert data["steps"] == 300
    assert json.loads(j.read_text())["preset"] == "lid-driven-cavity"


def test_cli_render(tmp_path):
    out = tmp_path / "r.png"
    assert (
        main(
            [
                "render",
                "--preset",
                "jet-impingement",
                "--steps",
                "300",
                "--mode",
                "speed",
                "--out",
                str(out),
                "--width",
                "320",
                "--height",
                "180",
            ]
        )
        == 0
    )
    with Image.open(out) as image:
        assert image.size == (320, 180)


def test_cli_sheet_and_demo(tmp_path):
    s = tmp_path / "s.png"
    assert main(["sheet", "--out", str(s), "--width", "720", "--height", "450"]) == 0
    assert s.exists()
    g = tmp_path / "d.gif"
    assert (
        main(
            [
                "demo",
                "--out",
                str(g),
                "--width",
                "240",
                "--height",
                "135",
                "--fps",
                "5",
                "--seconds",
                "0.6",
            ]
        )
        == 0
    )
    assert g.exists()


def test_studio_html_and_params():
    html = build_studio_html()
    for token in ("Reynolds Number", "Field Mode", "Angle of Attack", "Export PNG", "Export JSON"):
        assert token in html
    p = parse_params({"preset": ["airfoil-stall"], "re": ["500"], "mode": ["speed"], "aoa": ["22"]})
    assert p["preset_id"] == "airfoil-stall" and p["re"] == 500 and p["mode"] == "speed"
    assert parse_params({"preset": ["bogus"]})["preset_id"] == "karman-cylinder"


def test_studio_http_endpoints():
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler())
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert b"FLUIDJET STUDIO" in urllib.request.urlopen(base + "/").read()
        body = urllib.request.urlopen(
            base + "/api/telemetry?preset=kelvin-helmholtz&steps=200"
        ).read()
        assert json.loads(body)["preset"] == "kelvin-helmholtz"
        png = urllib.request.urlopen(base + "/api/render?preset=kelvin-helmholtz&steps=200").read()
        assert png[:8] == b"\x89PNG\r\n\x1a\n"
        with pytest.raises(urllib.error.HTTPError) as failure:
            urllib.request.urlopen(base + "/missing")
        failure.value.close()
    finally:
        server.shutdown()
        server.server_close()
