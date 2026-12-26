"""Vectorized D2Q9 Lattice-Boltzmann solver (BGK) with diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# D2Q9 lattice: 0 rest, 1 E, 2 N, 3 W, 4 S, 5 NE, 6 NW, 7 SW, 8 SE
CX = np.array([0, 1, 0, -1, 0, 1, -1, -1, 1], dtype=np.int64)
CY = np.array([0, 0, 1, 0, -1, 1, 1, -1, -1], dtype=np.int64)
W = np.array([4 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 36, 1 / 36, 1 / 36, 1 / 36])
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6])
SMAGORINSKY_CS = 0.17


@dataclass
class LBMConfig:
    """Grid, forcing and boundary configuration for one simulation."""

    nx: int = 240
    ny: int = 96
    u_in: float = 0.08
    re: float = 180.0
    char_length: float = 16.0
    kind: str = "tunnel"  # tunnel | channel | periodic | cavity | kh | jet
    obstacle: np.ndarray | None = None
    aoa_deg: float = 0.0
    steps: int = 1200
    lid_speed: float = 0.1
    seed: int = 7
    extra: dict = field(default_factory=dict)

    @property
    def tau(self) -> float:
        speed = abs(self.lid_speed) if self.kind == "cavity" else self.u_in
        nu = speed * self.char_length / self.re
        return 0.5 + 3.0 * nu

    @property
    def omega(self) -> float:
        return 1.0 / self.tau


def equilibrium(rho: np.ndarray, ux: np.ndarray, uy: np.ndarray) -> np.ndarray:
    """D2Q9 equilibrium distribution (per-direction evaluation, allocation-light)."""
    out = np.empty((9, *rho.shape), dtype=rho.dtype)
    u2 = -1.5 * (ux * ux + uy * uy)
    ru = 3.0 * ux
    rv = 3.0 * uy
    out[0] = W[0] * rho * (1.0 + u2)
    for i in range(1, 9):
        cu = CX[i] * ru + CY[i] * rv
        out[i] = W[i] * rho * (1.0 + cu + 0.5 * cu * cu + u2)
    return out


def macroscopic(f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rho = f.sum(axis=0)
    ux = (f[1] - f[3] + f[5] - f[6] - f[7] + f[8]) / rho
    uy = (f[2] - f[4] + f[5] + f[6] - f[7] - f[8]) / rho
    return rho, ux, uy


class LBMSolver:
    """Single-relaxation-time (BGK) D2Q9 Lattice-Boltzmann solver."""

    def __init__(self, cfg: LBMConfig) -> None:
        if not 0 < cfg.re < np.inf or not 0 < cfg.char_length < np.inf:
            raise ValueError("Use a positive finite Reynolds number and reference length")
        if not 0 < cfg.u_in < 1 or not 0 < abs(cfg.lid_speed) < 1:
            raise ValueError("Use a nonzero lattice speed below one")
        if cfg.steps < 1:
            raise ValueError("Use at least one time step")
        self.cfg = cfg
        ny, nx = cfg.ny, cfg.nx
        self.solid = np.zeros((ny, nx), dtype=bool) if cfg.obstacle is None else np.asarray(cfg.obstacle, dtype=bool).copy()
        if cfg.kind == "cavity":
            self.solid[:, 0] = self.solid[:, -1] = True
            self.solid[0, :] = True
        if cfg.kind == "jet":
            ys = np.arange(ny)
            self.nozzle = np.abs(ys - ny / 2.0) <= cfg.extra.get("nozzle_half", ny * 0.09)
            self.solid[~self.nozzle, 0] = True
        if cfg.kind == "channel":
            self.solid[0, :] = self.solid[-1, :] = True
        self.lid = np.zeros_like(self.solid)
        if cfg.kind == "cavity":
            self.lid[-1, 1:-1] = True
            self.solid[-1, :] = True
        self._force = (0.0, 0.0)
        self._links = []
        obstacle = self.solid & ~self._domain_walls()
        for i in range(1, 9):
            offset = (-int(CY[i]), -int(CX[i]))
            incoming = np.roll(self.solid, offset, axis=(0, 1)) & ~self.solid
            if cfg.kind in ("tunnel", "channel", "jet") and CX[i]:
                incoming[:, -1 if CX[i] > 0 else 0] = False
            if cfg.kind == "jet" and CY[i]:
                incoming[-1 if CY[i] > 0 else 0, :] = False
            y, x = np.nonzero(incoming)
            if y.size:
                body = np.roll(obstacle, offset, axis=(0, 1))[y, x]
                self._links.append((i, y, x, body))
        self.step_count = 0
        rho = np.ones((ny, nx))
        ux = np.zeros((ny, nx))
        uy = np.zeros((ny, nx))
        rng = np.random.default_rng(cfg.seed)
        if cfg.kind == "kh":
            y = np.arange(ny)[:, None] / ny
            x = np.arange(nx)[None, :] / nx
            width = 0.025
            prof = np.tanh((y - 0.25) / width) - np.tanh((y - 0.75) / width) - 1.0
            ux = cfg.u_in * prof + 0.0 * x
            uy = (
                0.01
                * cfg.u_in
                * np.sin(4 * np.pi * x)
                * (
                    np.exp(-((y - 0.25) ** 2) / (2 * width**2))
                    + np.exp(-((y - 0.75) ** 2) / (2 * width**2))
                )
            )
        elif cfg.kind in ("jet", "cavity"):
            ux[:] = 0.0
        else:
            ux[:] = 0.0
            # tiny symmetry-breaking perturbation to trigger shedding early
            uy += 1e-3 * cfg.u_in * rng.standard_normal((ny, nx))
        ux[self.solid] = 0.0
        uy[self.solid] = 0.0
        self.f = equilibrium(rho, ux, uy)
        self.history: list[dict[str, float]] = []
        self.record_every = max(1, cfg.steps // 240)

    # ------------------------------------------------------------------ core
    def step(self) -> None:
        cfg = self.cfg
        f = self.f
        rho, ux, uy = macroscopic(f)
        # Only one scratch distribution is needed until streaming. Reuse it
        # for equilibrium, the non-equilibrium part and post-collision values.
        fneq = equilibrium(rho, ux, uy)
        np.subtract(f, fneq, out=fneq)
        # Smagorinsky sub-grid model: locally raise the relaxation time where the
        # strain is large, which keeps coarse / low-viscosity grids stable.
        diagonal = fneq[5] + fneq[6] + fneq[7] + fneq[8]
        pixx = fneq[1] + fneq[3] + diagonal
        piyy = fneq[2] + fneq[4] + diagonal
        pixy = fneq[5] - fneq[6] + fneq[7] - fneq[8]
        q = np.sqrt(pixx**2 + piyy**2 + 2.0 * pixy**2)
        rho_safe = np.where(np.abs(rho) > 1e-6, np.abs(rho), 1e-6)
        tau0 = cfg.tau
        tau_eff = 0.5 * (
            tau0 + np.sqrt(tau0 * tau0 + 18.0 * np.sqrt(2.0) * SMAGORINSKY_CS**2 * q / rho_safe)
        )
        np.divide(fneq, tau_eff, out=fneq)
        fpost = np.subtract(f, fneq, out=fneq)
        streamed = np.empty_like(fpost)
        streamed[0] = fpost[0]
        for i in range(1, 9):
            streamed[i] = np.roll(fpost[i], (CY[i], CX[i]), axis=(0, 1))
        # Reflect each outgoing fluid population at its link midpoint.
        # Keep solid storage inert and measure only the obstacle impulse.
        if self._links:
            streamed[:, self.solid] = f[:, self.solid]
        fx = fy = 0.0
        for i, y, x, body in self._links:
            outgoing = fpost[i, y, x]
            streamed[OPP[i], y, x] = outgoing
            if body.any():
                impulse = 2.0 * outgoing[body].sum()
                fx += CX[i] * impulse
                fy += CY[i] * impulse
        self._force = float(fx), float(fy)
        if cfg.kind == "cavity":
            # For a +x lid, the reflected SE population gains exactly what
            # SW loses at the same fluid node, including both end cells.
            correction = rho[-2, 1:-1] * cfg.lid_speed / 6.0
            streamed[8, -2, 1:-1] += correction
            streamed[7, -2, 1:-1] -= correction
        self.f = streamed
        self._apply_boundaries()
        self.step_count += 1
        if self.step_count % self.record_every == 0 or self.step_count == cfg.steps:
            self.history.append(self.diagnostics())

    def _apply_boundaries(self) -> None:
        f = self.f
        kind = self.cfg.kind
        u = self.cfg.u_in
        if self.step_count < 400:
            u = u * 0.5 * (1.0 - np.cos(np.pi * self.step_count / 400.0))
        if kind in ("tunnel", "channel"):
            # Zou-He velocity inlet on the left column (skip walls)
            rows = slice(1, -1) if kind == "channel" else slice(None)
            f0, f2, f3, f4 = f[0, rows, 0], f[2, rows, 0], f[3, rows, 0], f[4, rows, 0]
            f6, f7 = f[6, rows, 0], f[7, rows, 0]
            rho = (f0 + f2 + f4 + 2.0 * (f3 + f6 + f7)) / (1.0 - u)
            f[1, rows, 0] = f3 + (2.0 / 3.0) * rho * u
            f[5, rows, 0] = f7 - 0.5 * (f2 - f4) + (1.0 / 6.0) * rho * u
            f[8, rows, 0] = f6 + 0.5 * (f2 - f4) + (1.0 / 6.0) * rho * u
            # open (zero-gradient) outlet
            f[[3, 6, 7], :, -1] = f[[3, 6, 7], :, -2]
        if kind == "jet":
            ny = self.cfg.ny
            yc = ny / 2.0
            half = self.cfg.extra.get("nozzle_half", ny * 0.09)
            ys = np.arange(ny)
            jet = np.abs(ys - yc) <= half
            prof = u * np.clip(1.0 - ((ys - yc) / (half + 0.5)) ** 8, 0.0, 1.0)
            feq = equilibrium(np.ones((ny, 1)), prof[:, None], np.zeros((ny, 1)))[:, :, 0]
            f[:, jet, 0] = feq[:, jet]
            f[[3, 6, 7], :, -1] = f[[3, 6, 7], :, -2]
            # open top/bottom: zero-gradient outflow
            f[[2, 5, 6], 0, :] = f[[2, 5, 6], 1, :]
            f[[4, 7, 8], -1, :] = f[[4, 7, 8], -2, :]

    # ----------------------------------------------------------- diagnostics
    def fields(self) -> dict[str, np.ndarray]:
        rho, ux, uy = macroscopic(self.f)
        ux = np.where(self.solid, 0.0, ux)
        uy = np.where(self.solid, 0.0, uy)
        speed = np.hypot(ux, uy)
        dvdx = np.gradient(uy, axis=1)
        dudy = np.gradient(ux, axis=0)
        vort = dvdx - dudy
        vort = np.where(self.solid, 0.0, vort)
        return {
            "rho": rho,
            "ux": ux,
            "uy": uy,
            "speed": speed,
            "vorticity": vort,
            "pressure": (rho - 1.0) / 3.0,
        }

    def forces(self) -> tuple[float, float]:
        """Momentum-exchange force on the obstacle (lattice units)."""
        return self._force

    def _domain_walls(self) -> np.ndarray:
        walls = np.zeros_like(self.solid)
        if self.cfg.kind == "cavity":
            walls[:] = True
        if self.cfg.kind == "jet":
            walls[:, 0] = True
        if self.cfg.kind == "channel":
            walls[0, :] = walls[-1, :] = True
        return walls

    def coefficients(self) -> tuple[float, float]:
        fx, fy = self.forces()
        u = self.cfg.u_in
        d = self.cfg.char_length
        denom = u * u * d
        return 2.0 * fx / denom, 2.0 * fy / denom

    def diagnostics(self) -> dict[str, float]:
        fl = self.fields()
        fluid = ~self.solid
        cd, cl = self.coefficients()
        enstrophy = 0.5 * float(np.sum(fl["vorticity"][fluid] ** 2))
        return {
            "step": float(self.step_count),
            "cd": cd,
            "cl": cl,
            "max_speed": float(fl["speed"].max()),
            "peak_vorticity": float(np.abs(fl["vorticity"]).max()),
            "enstrophy": enstrophy,
            "mass": float(fl["rho"][fluid].sum()),
        }

    def run(self, steps: int | None = None, callback=None) -> LBMSolver:
        total = self.cfg.steps if steps is None else steps
        for _ in range(total):
            self.step()
            if callback is not None:
                callback(self)
        return self

    def strouhal(self) -> float | None:
        """Resolved dominant lift oscillation after the inlet ramp, in lattice time."""
        if self.cfg.obstacle is None or not self.cfg.obstacle.any():
            return None
        start = max(400, self.step_count // 2)
        samples = [
            h["cl"] for h in self.history
            if h["step"] > start and h["step"] % self.record_every == 0
        ]
        if len(samples) < 16:
            return None
        cl = np.asarray(samples)
        if not np.isfinite(cl).all() or cl.std() < 1e-5:
            return None
        spectrum = np.abs(np.fft.rfft((cl - cl.mean()) * np.hanning(len(cl)))) ** 2
        k = 1 + int(np.argmax(spectrum[1:]))
        if k < 3 or k == len(spectrum) - 1:
            return None
        if spectrum[k - 1:k + 2].sum() < spectrum[1:].sum() / 2:
            return None
        frequency = k / (len(samples) * self.record_every)
        return float(frequency * self.cfg.char_length / self.cfg.u_in)
