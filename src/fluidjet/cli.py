"""Command-line interface for fluidjet."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fluidjet._delivery import staged
from fluidjet.presets import PRESET_ORDER, list_presets
from fluidjet.renderer import render_demo_gif, render_frame, render_proof_sheet
from fluidjet.sim import FIELD_MODES, simulate
from fluidjet.studio import serve_studio


def _add_sim_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--preset", default="karman-cylinder", choices=PRESET_ORDER, help="Preset ID")
    p.add_argument("--re", type=float, default=None, help="Reynolds number override")
    p.add_argument("--steps", type=int, default=None, help="Lattice time steps")
    p.add_argument("--aoa", type=float, default=None, help="Angle of attack in degrees (airfoil)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fluidjet",
        description="Vectorized D2Q9 Lattice-Boltzmann wind-tunnel & vortex-shedding CFD simulator.",
    )
    parser.add_argument("--version", action="version", version="fluidjet 1.0.0")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all available presets")

    p_sim = sub.add_parser("simulate", help="Run a preset and print telemetry JSON")
    _add_sim_args(p_sim)
    p_sim.add_argument("--json", default=None, help="Optional path to write telemetry JSON")

    p_ren = sub.add_parser("render", help="Render a single preset frame to PNG")
    _add_sim_args(p_ren)
    p_ren.add_argument("--mode", default=None, choices=FIELD_MODES, help="Field colour mode")
    p_ren.add_argument("--out", default="fluidjet.png", help="Output PNG path")
    p_ren.add_argument("--width", type=int, default=960)
    p_ren.add_argument("--height", type=int, default=540)
    p_ren.add_argument("--json", default=None, help="Optional path to write telemetry JSON")

    p_sh = sub.add_parser("sheet", help="Render the 3x2 six-preset proof sheet")
    p_sh.add_argument("--out", default="docs/proof-sheet.png")
    p_sh.add_argument("--width", type=int, default=1920)
    p_sh.add_argument("--height", type=int, default=1200)

    p_demo = sub.add_parser("demo", help="Render the animated demo GIF")
    p_demo.add_argument("--out", default="docs/demo.gif")
    p_demo.add_argument("--width", type=int, default=480)
    p_demo.add_argument("--height", type=int, default=270)
    p_demo.add_argument("--fps", type=int, default=10)
    p_demo.add_argument("--seconds", type=float, default=6.0)

    p_st = sub.add_parser("studio", help="Launch the local dark-mode web studio")
    p_st.add_argument("--host", default="127.0.0.1")
    p_st.add_argument("--port", type=int, default=8765)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return _run(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


def _run(args: argparse.Namespace) -> int:
    if args.command == "list":
        for s in list_presets():
            print(f"{s.preset_id:<18} Re={s.re:<7.0f} {s.title} - {s.subtitle}")
        return 0
    if args.command == "simulate":
        res, _ = simulate(args.preset, re=args.re, steps=args.steps, aoa_deg=args.aoa)
        text = json.dumps(res.telemetry(), indent=2, allow_nan=False)
        if args.json:
            path = Path(args.json)
            with staged(path) as files:
                files[path].write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    if args.command == "render":
        out = Path(args.out)
        report = Path(args.json) if args.json else None
        with staged(out, report) as files:
            img, res = render_frame(
                args.preset,
                width=args.width,
                height=args.height,
                re=args.re,
                steps=args.steps,
                aoa_deg=args.aoa,
                mode=args.mode,
            )
            img.save(files[out])
            if report is not None:
                payload = json.dumps(res.telemetry(), indent=2, allow_nan=False)
                files[report].write_text(payload + "\n", encoding="utf-8")
        print(f"wrote {out}")
        return 0
    if args.command == "sheet":
        out = Path(args.out)
        with staged(out) as files:
            render_proof_sheet(args.width, args.height).save(files[out])
        print(f"wrote {out}")
        return 0
    if args.command == "demo":
        out = render_demo_gif(
            args.out,
            width=args.width,
            height=args.height,
            fps=args.fps,
            seconds=args.seconds,
        )
        print(f"wrote {out}")
        return 0
    if args.command == "studio":
        serve_studio(args.host, args.port)
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
