"""Simulation driver: run presets and package fields plus telemetry."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from fluidjet.lbm import LBMSolver
from fluidjet.presets import Preset, build_config

FIELD_MODES = ("vorticity", "speed", "pressure")


@dataclass
class SimResult:
    preset: Preset
    solver: LBMSolver
    fields: dict[str, np.ndarray]
    solid: np.ndarray
    steps: int
    re: float
    cd: float
    cl: float
    strouhal: float | None
    max_speed: float
    peak_vorticity: float
    history: list[dict[str, float]]

    def telemetry(self) -> dict:
        return {
            "preset": self.preset.preset_id,
            "title": self.preset.title,
            "grid": [int(self.solver.cfg.nx), int(self.solver.cfg.ny)],
            "steps": int(self.steps),
            "reynolds": round(float(self.re), 3),
            "angle_of_attack_deg": float(self.preset.aoa_deg),
            "tau": round(float(self.solver.cfg.tau), 5),
            "drag_coefficient_cd": round(float(self.cd), 4),
            "lift_coefficient_cl": round(float(self.cl), 4),
            "strouhal": round(self.strouhal, 4) if self.strouhal is not None else None,
            "mass_fluid": round(float(self.fields["rho"][~self.solid].sum()), 9),
            "force_sample_interval": self.solver.record_every,
            "max_speed": round(float(self.max_speed), 5),
            "peak_vorticity": round(float(self.peak_vorticity), 5),
            "history": [{k: round(float(v), 6) for k, v in h.items()} for h in self.history],
        }


def simulate(
    preset_id: str,
    *,
    re: float | None = None,
    steps: int | None = None,
    aoa_deg: float | None = None,
    scale: float = 1.0,
    record_frames: int = 0,
    frame_start: float = 0.0,
    on_frame: Callable[[SimResult], None] | None = None,
) -> tuple[SimResult, list[dict[str, np.ndarray]]]:
    """Capture distinct, evenly spaced steps. A callback consumes each live result
    immediately instead of keeping full fields for all frames. The solver is live.
    """
    if record_frames < 0 or not 0 <= frame_start <= 1:
        raise ValueError("Use a nonnegative frame count and a start fraction in [0, 1]")
    spec, cfg = build_config(preset_id, re=re, steps=steps, aoa_deg=aoa_deg, scale=scale)
    solver = LBMSolver(cfg)
    frames: list[dict[str, np.ndarray]] = []
    first = max(1, int(np.ceil(cfg.steps * frame_start)))
    count = min(record_frames, cfg.steps - first + 1)
    targets = {cfg.steps} if count == 1 else set(
        np.rint(np.linspace(first, cfg.steps, count)).astype(int)
    )

    def cb(s: LBMSolver) -> None:
        if s.step_count in targets:
            if on_frame is None:
                frames.append(s.fields())
            else:
                on_frame(_snapshot(spec, s))

    solver.run(callback=cb if targets else None)
    return _snapshot(spec, solver), frames


def _snapshot(spec: Preset, solver: LBMSolver) -> SimResult:
    """Package fields and diagnostics from the same solver step."""
    cfg = solver.cfg
    fields = solver.fields()
    hist = solver.history.copy()
    if not hist or hist[-1]["step"] != solver.step_count:
        hist.append(solver.diagnostics())
    tail = hist[len(hist) // 2 :] or hist
    cd = float(np.mean([h["cd"] for h in tail])) if tail else 0.0
    cl = float(np.mean([h["cl"] for h in tail])) if tail else 0.0
    fluid = ~solver.solid
    return SimResult(
        preset=spec,
        solver=solver,
        fields=fields,
        solid=solver.solid,
        steps=solver.step_count,
        re=cfg.re,
        cd=cd,
        cl=cl,
        strouhal=solver.strouhal(),
        max_speed=float(fields["speed"][fluid].max()),
        peak_vorticity=float(np.abs(fields["vorticity"][fluid]).max()),
        history=hist,
    )
