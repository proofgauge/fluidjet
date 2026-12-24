# fluidjet

CPU-only, MIT-licensed **vectorized D2Q9 Lattice-Boltzmann wind-tunnel & vortex-shedding CFD simulator** in pure Python + NumPy.

![demo](docs/demo.gif)

- BGK single-relaxation-time D2Q9 solver with half-way bounce-back obstacles, moving-lid bounce-back, Zou-He velocity inlets, zero-gradient outlets and periodic shear domains.
- Smooth cosine inlet ramp, symmetry-breaking perturbation and momentum-exchange force integration for drag/lift coefficients (**CD**, **CL**) and FFT-based **Strouhal** number.
- Field diagnostics: velocity magnitude, vorticity, pressure and enstrophy history.
- Dark CFD renderer: diverging vorticity palette, speed/pressure colour maps, velocity arrows, metallic obstacle shading, CD/CL history strip and telemetry HUD.
- Six canonical flows from textbook vortex shedding to shear-layer roll-up.

## Presets

| Preset | Flow |
| --- | --- |
| `karman-cylinder` | Circular cylinder at Re = 180 with alternating von Karman vortex shedding |
| `airfoil-stall` | Cambered airfoil at 18 deg angle of attack with leading-edge separation |
| `cybertruck-aero` | Angular stainless wedge pickup: roof-peak shear and bed recirculation |
| `kelvin-helmholtz` | Counter-streaming shear layers rolling into billow vortices |
| `jet-impingement` | Nozzle jet striking a flat plate and splitting into wall jets |
| `lid-driven-cavity` | Classic CFD benchmark: moving lid, primary and corner vortices |

![proof sheet](docs/proof-sheet.png)

## Install

```bash
pip install git+https://github.com/proofgauge/fluidjet
```

## CLI

```bash
fluidjet list
fluidjet simulate --preset karman-cylinder --json karman.json
fluidjet render --preset airfoil-stall --aoa 22 --re 600 --mode speed --out airfoil.png
fluidjet sheet --out docs/proof-sheet.png
fluidjet demo --out docs/demo.gif
fluidjet studio --port 8765
```

Overrides for `simulate` / `render`: `--re` (Reynolds number), `--steps` (lattice time steps), `--aoa` (angle of attack, airfoil). `render` also accepts `--mode vorticity|speed|pressure`.

## Studio

`fluidjet studio` serves a dark local console on `http://127.0.0.1:8765` with a preset selector, sliders for **Reynolds Number** and **Angle of Attack**, a **Field Mode** selector (vorticity / speed / pressure), live telemetry cards, and one-click **PNG** and **JSON** export.

## Python API

```python
from fluidjet import simulate

res, _ = simulate("karman-cylinder")
print(res.cd, res.strouhal)
```

## License

MIT
