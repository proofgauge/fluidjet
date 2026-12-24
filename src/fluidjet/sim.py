"""Simulation driver: run presets and package fields plus telemetry."""

from __future__ import annotations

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
    strouhal: float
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
            "strouhal": round(float(self.strouhal), 4),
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
) -> tuple[SimResult, list[dict[str, np.ndarray]]]:
    """Run a preset to completion; optionally capture evenly spaced frames."""
    spec, cfg = build_config(preset_id, re=re, steps=steps, aoa_deg=aoa_deg, scale=scale)
    solver = LBMSolver(cfg)
    frames: list[dict[str, np.ndarray]] = []
    every = max(1, cfg.steps // record_frames) if record_frames else 0

    def cb(s: LBMSolver) -> None:
        if every and (s.step_count % every == 0 or s.step_count == cfg.steps):
            frames.append(s.fields())

    solver.run(callback=cb if every else None)
    fields = solver.fields()
    hist = solver.history
    tail = hist[len(hist) // 2 :] or hist
    cd = float(np.mean([h["cd"] for h in tail])) if tail else 0.0
    cl = float(np.mean([h["cl"] for h in tail])) if tail else 0.0
    fluid = ~solver.solid
    result = SimResult(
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
    return result, frames
