"""Declarative table of the six iconic fluid-dynamics presets."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from fluidjet.lbm import LBMConfig


@dataclass(frozen=True)
class Preset:
    preset_id: str
    title: str
    subtitle: str
    kind: str
    nx: int
    ny: int
    re: float
    u_in: float
    steps: int
    char_length: float
    aoa_deg: float = 0.0
    shape: str = "none"
    field_mode: str = "vorticity"


PRESETS: dict[str, Preset] = {
    p.preset_id: p
    for p in (
        Preset(
            "karman-cylinder",
            "Von Karman Vortex Street",
            "Circular cylinder at Re = 180 with alternating vortex shedding",
            "tunnel",
            260,
            100,
            180.0,
            0.1,
            6000,
            26.0,
            shape="cylinder",
        ),
        Preset(
            "airfoil-stall",
            "Airfoil Stall",
            "Cambered NACA-style airfoil at 18 deg: leading-edge separation",
            "tunnel",
            260,
            110,
            400.0,
            0.08,
            4000,
            64.0,
            aoa_deg=18.0,
            shape="airfoil",
        ),
        Preset(
            "cybertruck-aero",
            "Cybertruck Aero",
            "Angular stainless wedge pickup: roof-peak shear and bed recirculation",
            "channel",
            280,
            110,
            250.0,
            0.08,
            5000,
            40.0,
            shape="truck",
        ),
        Preset(
            "kelvin-helmholtz",
            "Kelvin-Helmholtz Instability",
            "Counter-streaming shear layers rolling into billow vortices",
            "kh",
            192,
            192,
            10000.0,
            0.05,
            5000,
            192.0,
        ),
        Preset(
            "jet-impingement",
            "Jet Impingement",
            "Nozzle jet striking a flat plate and splitting into wall jets",
            "jet",
            220,
            140,
            300.0,
            0.1,
            3000,
            24.0,
            shape="plate",
            field_mode="speed",
        ),
        Preset(
            "lid-driven-cavity",
            "Lid-Driven Cavity",
            "Classic CFD benchmark: moving lid, primary and corner vortices",
            "cavity",
            129,
            129,
            1000.0,
            0.1,
            12000,
            127.0,
            shape="none",
        ),
    )
}

PRESET_ORDER: tuple[str, ...] = tuple(PRESETS)


def list_presets() -> list[Preset]:
    return [PRESETS[k] for k in PRESET_ORDER]


def get_preset(preset_id: str) -> Preset:
    try:
        return PRESETS[preset_id]
    except KeyError as exc:
        raise ValueError(
            f"unknown preset {preset_id!r}; choose from {', '.join(PRESET_ORDER)}"
        ) from exc


# ------------------------------------------------------------------ geometry
def _cylinder(nx: int, ny: int, d: float) -> np.ndarray:
    yy, xx = np.mgrid[0:ny, 0:nx]
    cx, cy = nx * 0.22, ny * 0.5 + 0.7
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= (d / 2) ** 2


def _naca(m: float = 0.04, p: float = 0.4, t: float = 0.12, n: int = 200):
    beta = np.linspace(0, np.pi, n)
    x = 0.5 * (1 - np.cos(beta))
    yt = 5 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    yc = np.where(
        x < p,
        m / p**2 * (2 * p * x - x**2),
        m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * x - x**2),
    )
    dyc = np.where(x < p, 2 * m / p**2 * (p - x), 2 * m / (1 - p) ** 2 * (p - x))
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    px = np.concatenate([xu[::-1], xl[1:]])
    py = np.concatenate([yu[::-1], yl[1:]])
    return px, py


def _points_in_polygon(xx: np.ndarray, yy: np.ndarray, px, py) -> np.ndarray:
    inside = np.zeros(xx.shape, dtype=bool)
    n = len(px)
    j = n - 1
    for i in range(n):
        cond = ((py[i] > yy) != (py[j] > yy)) & (
            xx < (px[j] - px[i]) * (yy - py[i]) / (py[j] - py[i] + 1e-12) + px[i]
        )
        inside ^= cond
        j = i
    return inside


def _airfoil(nx: int, ny: int, chord: float, aoa: float) -> np.ndarray:
    px, py = _naca()
    # rotate about quarter chord; positive AoA = nose up
    a = np.deg2rad(aoa)
    xr, yr = px - 0.25, py
    rx = xr * np.cos(a) + yr * np.sin(a)
    ry = -xr * np.sin(a) + yr * np.cos(a)
    x0, y0 = nx * 0.27, ny * 0.5
    pxw = x0 + rx * chord
    pyw = y0 + ry * chord
    yy, xx = np.mgrid[0:ny, 0:nx]
    return _points_in_polygon(xx, yy, pxw, pyw)


TRUCK = np.array(
    [
        (0.00, 0.08),
        (0.00, 0.30),
        (0.14, 0.36),
        (0.34, 0.62),
        (0.50, 0.62),
        (0.52, 0.40),
        (0.97, 0.40),
        (1.00, 0.36),
        (1.00, 0.08),
    ]
)


def _truck(nx: int, ny: int, length: float) -> np.ndarray:
    ground = 3
    x0 = nx * 0.18
    px = x0 + TRUCK[:, 0] * length
    py = ground + TRUCK[:, 1] * length * 0.62
    yy, xx = np.mgrid[0:ny, 0:nx]
    body = _points_in_polygon(xx, yy, px, py)
    for wx in (0.2, 0.78):
        cx = x0 + wx * length
        r = length * 0.1
        body |= ((xx - cx) ** 2 + (yy - ground - length * 0.08) ** 2 <= r * r) & (yy >= ground)
    return body


def _plate(nx: int, ny: int) -> np.ndarray:
    m = np.zeros((ny, nx), dtype=bool)
    xp = int(nx * 0.46)
    m[int(ny * 0.10) : int(ny * 0.90), xp : xp + 4] = True
    return m


def build_config(
    preset_id: str,
    *,
    re: float | None = None,
    steps: int | None = None,
    aoa_deg: float | None = None,
    scale: float = 1.0,
) -> tuple[Preset, LBMConfig]:
    spec = get_preset(preset_id)
    if not 0 < scale < np.inf:
        raise ValueError("Scale must be positive and finite")
    if aoa_deg is not None and not np.isfinite(aoa_deg):
        raise ValueError("Angle must be finite")
    if aoa_deg is not None and spec.shape == "airfoil":
        spec = replace(spec, aoa_deg=aoa_deg)
    nx, ny = max(32, int(spec.nx * scale)), max(32, int(spec.ny * scale))
    d = spec.char_length * scale
    obstacle = None
    extra: dict = {}
    if spec.shape == "cylinder":
        obstacle = _cylinder(nx, ny, d)
    elif spec.shape == "airfoil":
        obstacle = _airfoil(nx, ny, d, spec.aoa_deg)
    elif spec.shape == "truck":
        obstacle = _truck(nx, ny, nx * 0.42)
    elif spec.shape == "plate":
        obstacle = _plate(nx, ny)
    cfg = LBMConfig(
        nx=nx,
        ny=ny,
        u_in=spec.u_in,
        re=spec.re if re is None else re,
        char_length=d,
        kind=spec.kind,
        obstacle=obstacle,
        aoa_deg=spec.aoa_deg,
        steps=spec.steps if steps is None else steps,
        extra=extra,
    )
    if spec.kind == "cavity":
        cfg.char_length = ny - 2
        cfg.lid_speed = spec.u_in
    return spec, cfg
