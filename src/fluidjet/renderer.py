"""Dark wind-tunnel renderer for fluidjet."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from fluidjet._delivery import staged
from fluidjet.presets import PRESET_ORDER, list_presets
from fluidjet.sim import SimResult, simulate

BG = (4, 5, 10)
PANEL = (9, 11, 18)
BORDER = (40, 46, 66)
TEXT = (232, 238, 250)
MUTED = (130, 142, 170)
CYAN = (60, 230, 255)
AMBER = (255, 170, 70)
MAGENTA = (255, 80, 190)
SILVER = (196, 204, 216)

FONT_DIRS = (
    "/usr/share/fonts/truetype/dejavu",
    "/usr/share/fonts/dejavu",
    "/Library/Fonts",
    "C:/Windows/Fonts",
)


@lru_cache(maxsize=64)
def font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    for d in FONT_DIRS:
        p = Path(d) / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # pragma: no cover - very old Pillow
        return ImageFont.load_default()


def _lerp_stops(t: np.ndarray, stops: list[tuple[float, tuple[int, int, int]]]) -> np.ndarray:
    xs = np.array([s[0] for s in stops])
    cols = np.array([s[1] for s in stops], dtype=np.float64)
    out = np.empty((*t.shape, 3))
    for c in range(3):
        out[..., c] = np.interp(t, xs, cols[:, c])
    return out


VORT_STOPS = [
    (0.0, (0, 225, 255)),
    (0.22, (20, 90, 220)),
    (0.5, (7, 9, 20)),
    (0.78, (230, 70, 40)),
    (1.0, (255, 120, 220)),
]
SPEED_STOPS = [
    (0.0, (3, 3, 8)),
    (0.25, (70, 12, 90)),
    (0.5, (190, 50, 70)),
    (0.75, (245, 140, 40)),
    (1.0, (252, 250, 190)),
]
PRES_STOPS = [
    (0.0, (40, 120, 255)),
    (0.5, (8, 10, 22)),
    (1.0, (255, 200, 80)),
]


def colorize(fields: dict[str, np.ndarray], solid: np.ndarray, mode: str) -> np.ndarray:
    fluid = ~solid
    if mode == "speed":
        w = fields["speed"]
        v = np.percentile(w[fluid], 99.5) + 1e-12
        rgb = _lerp_stops(np.clip(w / v, 0, 1), SPEED_STOPS)
    elif mode == "pressure":
        w = fields["pressure"]
        v = np.percentile(np.abs(w[fluid]), 99.0) + 1e-12
        rgb = _lerp_stops(np.clip(w / v, -1, 1) * 0.5 + 0.5, PRES_STOPS)
    else:
        w = fields["vorticity"]
        v = np.percentile(np.abs(w[fluid]), 99.3) + 1e-12
        # negative vorticity (clockwise) -> cyan, positive -> amber/magenta
        rgb = _lerp_stops(np.clip(w / v, -1, 1) * 0.5 + 0.5, VORT_STOPS)
    return rgb


def obstacle_rgb(solid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Metallic silhouette shading and edge mask for solid cells."""
    ny, nx = solid.shape
    shade = np.linspace(0.0, 1.0, ny)[:, None] * np.ones((1, nx))
    base = np.stack([120 + 110 * shade, 126 + 110 * shade, 138 + 105 * shade], axis=-1)
    edge = np.zeros_like(solid)
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        edge |= solid & ~np.roll(np.roll(solid, dy, axis=0), dx, axis=1)
    base[edge] = (240, 246, 255)
    return base, edge


def field_image(
    fields: dict[str, np.ndarray],
    solid: np.ndarray,
    mode: str,
    size: tuple[int, int],
    arrows: bool = True,
    hide_rows: tuple[int, int] = (0, 0),
) -> Image.Image:
    rgb = colorize(fields, solid, mode)
    obstacle_view = solid.copy()
    top, bot = hide_rows
    if top:
        obstacle_view[:top] = False
    if bot:
        obstacle_view[-bot:] = False
    if obstacle_view.any():
        base, _ = obstacle_rgb(obstacle_view)
        rgb[obstacle_view] = base[obstacle_view]
    img = Image.fromarray(np.clip(rgb[::-1], 0, 255).astype(np.uint8)).resize(
        size, Image.Resampling.BICUBIC
    )
    # soft glow
    glow = img.filter(ImageFilter.GaussianBlur(radius=max(2, size[0] // 160)))
    img = Image.blend(img, glow, 0.28)
    if arrows:
        img = _draw_arrows(img, fields, solid, size)
    return img


def _draw_arrows(img, fields, solid, size) -> Image.Image:
    w, h = size
    ny, nx = solid.shape
    overlay = Image.new("RGBA", size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    step = max(8, nx // 26)
    ux, uy = fields["ux"], fields["uy"]
    ref = np.percentile(fields["speed"][~solid], 99) + 1e-12
    for j in range(step // 2, ny, step):
        for i in range(step // 2, nx, step):
            if solid[max(0, j - 2) : j + 3, max(0, i - 2) : i + 3].any():
                continue
            vx, vy = ux[j, i] / ref, uy[j, i] / ref
            m = np.hypot(vx, vy)
            if m < 0.04:
                continue
            x0 = (i + 0.5) / nx * w
            y0 = (ny - j - 0.5) / ny * h
            L = step / nx * w * 0.42
            x1 = x0 + vx / max(m, 1e-9) * L * min(1.0, m * 1.3)
            y1 = y0 - vy / max(m, 1e-9) * L * min(1.0, m * 1.3)
            d.line([(x0, y0), (x1, y1)], fill=(225, 235, 255, 95), width=1)
            ang = np.arctan2(y1 - y0, x1 - x0)
            a = max(2.0, L * 0.35)
            d.polygon(
                [
                    (x1, y1),
                    (x1 - a * np.cos(ang - 0.45), y1 - a * np.sin(ang - 0.45)),
                    (x1 - a * np.cos(ang + 0.45), y1 - a * np.sin(ang + 0.45)),
                ],
                fill=(225, 235, 255, 110),
            )
    return Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")


def _hide_rows(res: SimResult) -> tuple[int, int]:
    kind = res.preset.kind
    if kind == "channel":
        return (1, 3)
    if kind == "cavity":
        return (0, 0)
    return (0, 0)


def history_strip(
    d: ImageDraw.ImageDraw, res: SimResult, box: tuple[int, int, int, int], fs: int
) -> None:
    x0, y0, x1, y1 = box
    d.rectangle(box, fill=PANEL, outline=BORDER)
    hist = res.history
    if len(hist) < 2:
        return
    steps = np.array([h["step"] for h in hist])
    pad_l, pad_r = int(fs * 3.2), int(fs * 6.5)
    px0, px1 = x0 + pad_l, x1 - pad_r
    py0, py1 = y0 + int(fs * 0.6), y1 - int(fs * 0.6)
    has_force = res.preset.kind in ("tunnel", "channel", "jet")
    if has_force:
        cd = np.array([h["cd"] for h in hist])
        cl = np.array([h["cl"] for h in hist])
        series = [(cd, AMBER, "CD"), (cl, CYAN, "CL")]
    else:
        en = np.array([h["enstrophy"] for h in hist])
        series = [(en, MAGENTA, "Enstrophy")]
    vals = np.concatenate([s[0][len(s[0]) // 10 :] for s in series])
    lo, hi = float(vals.min()), float(vals.max())
    if hi - lo < 1e-9:
        hi = lo + 1e-9
    span = hi - lo
    lo -= 0.1 * span
    hi += 0.1 * span
    for gy in np.linspace(py0, py1, 3):
        d.line([(px0, gy), (px1, gy)], fill=(26, 30, 44))
    d.line([(px0, py0), (px0, py1)], fill=BORDER)
    f = font(max(8, int(fs * 0.8)))
    d.text((x0 + 4, py0 - 2), f"{hi:.2f}", fill=MUTED, font=f)
    d.text((x0 + 4, py1 - fs * 0.8), f"{lo:.2f}", fill=MUTED, font=f)
    ly = y0 + int(fs * 0.5)
    for arr, col, label in series:
        pts = []
        for s, v in zip(steps, arr, strict=True):
            x = px0 + (s - steps[0]) / max(steps[-1] - steps[0], 1) * (px1 - px0)
            y = py1 - (np.clip(v, lo, hi) - lo) / (hi - lo) * (py1 - py0)
            pts.append((x, y))
        d.line(pts, fill=col, width=max(1, fs // 9))
        d.line(
            [(px1 + fs * 0.5, ly + fs * 0.45), (px1 + fs * 1.6, ly + fs * 0.45)],
            fill=col,
            width=2,
        )
        d.text(
            (px1 + fs * 2.0, ly),
            label,
            fill=col,
            font=font(max(8, int(fs * 0.85)), True),
        )
        ly += int(fs * 1.2)


def hud_items(res: SimResult) -> list[tuple[str, str]]:
    items = [
        ("Re", f"{res.re:.0f}"),
        ("Steps", f"{res.steps}"),
        ("Max |u|", f"{res.max_speed:.3f}"),
        ("Peak |w|", f"{res.peak_vorticity:.4f}"),
    ]
    if res.preset.kind in ("tunnel", "channel", "jet"):
        items += [("CD", f"{res.cd:.2f}"), ("CL", f"{res.cl:.2f}")]
        if res.preset.preset_id == "karman-cylinder" and res.strouhal is not None:
            items.append(("St", f"{res.strouhal:.3f}"))
    else:
        en = res.history[-1]["enstrophy"] if res.history else 0.0
        items.append(("Enstrophy", f"{en:.3f}"))
    return items


def compose_panel(
    res: SimResult,
    width: int,
    height: int,
    mode: str | None = None,
    fields: dict[str, np.ndarray] | None = None,
    arrows: bool = True,
) -> Image.Image:
    """Compose one titled panel: header, field view, history strip."""
    mode = mode or res.preset.field_mode
    fields = res.fields if fields is None else fields
    img = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(img)
    fs = max(9, width // 52)
    head = int(fs * 2.6)
    strip = int(height * 0.17)
    m = max(4, width // 120)
    d.rectangle([0, 0, width - 1, height - 1], outline=BORDER)
    d.text((m * 2, m), res.preset.title.upper(), fill=TEXT, font=font(int(fs * 1.15), True))
    tag = {"vorticity": "VORTICITY", "speed": "SPEED |u|", "pressure": "PRESSURE"}[mode]
    d.text(
        (m * 2, m + int(fs * 1.35)),
        f"{res.preset.preset_id}  |  {tag}",
        fill=MUTED,
        font=font(int(fs * 0.8)),
    )
    fx0, fy0 = m, head
    fx1, fy1 = width - m, height - strip - m
    fw, fh = fx1 - fx0, fy1 - fy0
    fimg = field_image(fields, res.solid, mode, (fw, fh), arrows=arrows, hide_rows=_hide_rows(res))
    img.paste(fimg, (fx0, fy0))
    d.rectangle([fx0, fy0, fx1 - 1, fy1 - 1], outline=BORDER)
    # HUD chips right-aligned inside the header band (never overlaps the field)
    hf = font(max(8, int(fs * 0.82)), True)
    items = hud_items(res)
    widths = [d.textlength(f"{k} {v}", font=hf) + fs for k, v in items]
    total = sum(widths) + m * (len(items) - 1)
    title_w = d.textlength(res.preset.title.upper(), font=font(int(fs * 1.15), True))
    x = width - m * 2 - total
    y = m + int(fs * 0.35)
    x = max(x, m * 2 + title_w + m)
    for (k, v), tw in zip(items, widths, strict=True):
        if x + tw > width - m:
            break
        d.rectangle([x, y, x + tw, y + fs * 1.5], fill=(5, 6, 12), outline=(50, 60, 86))
        kw = d.textlength(k + " ", font=hf)
        d.text((x + fs * 0.5, y + fs * 0.22), k, fill=MUTED, font=hf)
        d.text(
            (x + fs * 0.5 + kw, y + fs * 0.22),
            v,
            fill=AMBER if k == "CD" else CYAN,
            font=hf,
        )
        x += tw + m
    history_strip(d, res, (m, height - strip, width - m, height - m), fs)
    return img


def render_frame(
    preset_id: str,
    *,
    width: int = 960,
    height: int = 540,
    re: float | None = None,
    steps: int | None = None,
    aoa_deg: float | None = None,
    mode: str | None = None,
) -> tuple[Image.Image, SimResult]:
    res, _ = simulate(preset_id, re=re, steps=steps, aoa_deg=aoa_deg)
    return compose_panel(res, width, height, mode=mode), res


@lru_cache(maxsize=len(PRESET_ORDER))
def _sheet_snapshot(preset_id: str) -> SimResult:
    """Reuse the deterministic default fields when composing multiple sizes."""
    res, _ = simulate(preset_id)
    return res


def render_proof_sheet(width: int = 1920, height: int = 1200) -> Image.Image:
    sheet = Image.new("RGB", (width, height), BG)
    d = ImageDraw.Draw(sheet)
    top = int(height * 0.06)
    d.text(
        (24, int(top * 0.22)),
        "FLUIDJET  -  D2Q9 LATTICE-BOLTZMANN WIND TUNNEL",
        fill=TEXT,
        font=font(int(top * 0.42), True),
    )
    sub = "6 flows  |  BGK collision  |  bounce-back obstacles  |  Zou-He inlet  |  momentum-exchange CD / CL"
    sw = d.textlength(sub, font=font(int(top * 0.26)))
    d.text((width - 24 - sw, int(top * 0.34)), sub, fill=MUTED, font=font(int(top * 0.26)))
    gap = 12
    cw = (width - gap * 4) // 3
    ch = (height - top - gap * 3) // 2
    for idx, spec in enumerate(list_presets()):
        res = _sheet_snapshot(spec.preset_id)
        panel = compose_panel(res, cw, ch)
        r, c = divmod(idx, 3)
        sheet.paste(panel, (gap + c * (cw + gap), top + gap + r * (ch + gap)))
    return sheet


def _gif_delays(count: int, seconds: float) -> list[int]:
    """Round cumulative times on the GIF clock so rounding error cannot accumulate."""
    ticks = max(1, round(100 * seconds))
    if count < 1 or ticks < count or ticks > 65535 * count:
        raise ValueError("GIF duration must fit the available frames in centiseconds")
    stops = [(i * ticks + count // 2) // count for i in range(count + 1)]
    return [(b - a) * 10 for a, b in zip(stops[:-1], stops[1:], strict=True)]


def render_demo_gif(
    out: str | Path,
    *,
    width: int = 480,
    height: int = 270,
    fps: int = 10,
    seconds: float = 6.0,
    preset_id: str = "karman-cylinder",
) -> Path:
    if not 1 <= fps <= 100 or not np.isfinite(seconds) or seconds <= 0:
        raise ValueError("GIF needs 1 to 100 fps and positive, finite seconds")
    n = max(1, round(fps * seconds))
    imgs = []

    def collect(frame: SimResult) -> None:
        panel = compose_panel(frame, width, height, arrows=False)
        imgs.append(panel.quantize(colors=128, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE))

    simulate(preset_id, record_frames=n, frame_start=1 / 3, on_frame=collect)
    out = Path(out)
    delays = _gif_delays(len(imgs), seconds)
    with staged(out) as files:
        imgs[0].save(
            files[out],
            save_all=True,
            append_images=imgs[1:],
            duration=delays,
            loop=0,
            optimize=True,
        )
    return out


__all__ = [
    "PRESET_ORDER",
    "compose_panel",
    "render_demo_gif",
    "render_frame",
    "render_proof_sheet",
]
