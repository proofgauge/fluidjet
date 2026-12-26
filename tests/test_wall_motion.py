"""Fluid-only mass, wall impulse and time-aligned reporting."""

import json

import numpy as np
import pytest

from fluidjet import simulate
from fluidjet.cli import main
from fluidjet.lbm import CX, CY, OPP, LBMConfig, LBMSolver, equilibrium, macroscopic


def cavity(speed):
    return LBMSolver(LBMConfig(nx=32, ny=32, kind="cavity", lid_speed=speed, char_length=30, re=100))


def test_lid_imparts_tangential_momentum_and_preserves_fluid_mass():
    for speed in (0.08, -0.08):
        solver = cavity(speed)
        before = solver.f[:, ~solver.solid].sum()
        solver.step()
        rho, ux, uy = macroscopic(solver.f)
        # At rest each diagonal reflection contributes |u_lid|/6 of x momentum.
        np.testing.assert_allclose(ux[-2, 1:-1], speed / 3, atol=1e-14)
        np.testing.assert_allclose(uy[-2, 1:-1], 0, atol=1e-14)
        np.testing.assert_allclose(rho[~solver.solid], 1, atol=1e-14)
        solver.run(200)
        assert solver.f[:, ~solver.solid].sum() == pytest.approx(before, abs=1e-9)
        assert np.sign(solver.fields()["ux"][-2, 3:-3].mean()) == np.sign(speed)
        assert solver.forces() == (0, 0)


def test_cavity_reversing_lid_mirrors_velocity_field():
    forward = cavity(0.08).run(50).fields()
    reverse = cavity(-0.08).run(50).fields()
    np.testing.assert_allclose(forward["ux"], -reverse["ux"][:, ::-1], atol=1e-12)
    np.testing.assert_allclose(forward["uy"], reverse["uy"][:, ::-1], atol=1e-12)


def test_obstacle_force_matches_fluid_impulse_in_periodic_box():
    solid = np.zeros((20, 30), dtype=bool)
    solid[8:13, 12:15] = True
    solver = LBMSolver(LBMConfig(nx=30, ny=20, kind="periodic", obstacle=solid))
    ux = np.where(solid, 0.0, 0.06)
    solver.f = equilibrium(np.ones_like(ux), ux, -0.25 * ux)
    directions = np.stack([CX, CY])
    for _ in range(12):
        p0 = directions @ solver.f[:, ~solid].sum(axis=1)
        solver.step()
        p1 = directions @ solver.f[:, ~solid].sum(axis=1)
        np.testing.assert_allclose(p0 - p1, solver.forces(), atol=1e-11)


def test_jet_open_edges_reconstruct_only_incoming_populations():
    solver = LBMSolver(LBMConfig(nx=40, ny=32, kind="jet", extra={"nozzle_half": 2}))
    assert solver.nozzle.sum() == 5
    solver.f[:] = np.random.default_rng(7).uniform(0.01, 0.02, solver.f.shape)
    old = solver.f.copy()
    solver._apply_boundaries()
    for i in (2, 5, 6):
        np.testing.assert_array_equal(solver.f[i, 0, 1:-1], old[i, 1, 1:-1])
        np.testing.assert_array_equal(solver.f[i, -1, 1:-1], old[i, -1, 1:-1])
        np.testing.assert_array_equal(solver.f[OPP[i], -1, 1:-1], old[OPP[i], -2, 1:-1])


def test_frames_end_on_requested_step_and_do_not_see_future_history():
    snapshots = []
    result, stored = simulate("lid-driven-cavity", scale=0.3, steps=101, record_frames=5,
                              frame_start=0.35, on_frame=snapshots.append)
    assert not stored and len(snapshots) == 5
    assert snapshots[0].steps == 36 and snapshots[-1].steps == result.steps == 101
    for frame in snapshots:
        assert frame.history[-1]["step"] == frame.steps
        assert frame.max_speed == pytest.approx(frame.fields["speed"].max())
        assert frame.strouhal is None
    _, frames = simulate("lid-driven-cavity", scale=0.3, steps=37, record_frames=6)
    assert len(frames) == 6


@pytest.mark.parametrize("preset", ["kelvin-helmholtz", "lid-driven-cavity", "karman-cylinder"])
def test_no_false_strouhal_without_a_resolved_lift_record(preset):
    r, _ = simulate(preset, scale=0.3, steps=80)
    assert json.loads(json.dumps(r.telemetry(), allow_nan=False))["strouhal"] is None


@pytest.mark.parametrize("args", [["--steps", "-1"], ["--re", "0"], ["--re", "nan"]])
def test_cli_rejects_nonphysical_inputs(args, capsys):
    with pytest.raises(SystemExit) as exc:
        main(["simulate", "--preset", "lid-driven-cavity", *args])
    assert exc.value.code == 2 and capsys.readouterr().out == ""
