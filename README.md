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

## Check the boundary conditions

```python
from fluidjet import simulate

run, _ = simulate("lid-driven-cavity", scale=0.5, steps=300)
print(run.solver.cfg.lid_speed, run.fields["ux"][-2, 5:-5].mean())
print(run.telemetry()["mass_fluid"], run.strouhal)
```

The lid moves in the positive x direction at 0.1 lattice units per step. The mean
fluid speed in x just beneath the lid should be about +0.079. The 62 × 62 fluid
cells conserve their initial total mass of 3844 within roundoff. Exclude the
solid nodes when checking the fluid budget. Inlet and outlet runs exchange
mass with their surroundings.

- Each fluid population traveling toward a wall returns on the opposite link
  at the same fluid cell. The two moving-lid diagonal corrections cancel in
  mass and add horizontal momentum. The body force excludes domain walls.
- Drag and lift use the momentum transferred at obstacle links, normalized by
  half the reference speed squared times the configured length at unit density.
  The reported coefficients average the second half of the diagnostic history.
- JSON `strouhal` is `null` without a resolved oscillation. A cavity has no
  obstacle lift signal. For obstacle runs the code analyzes equally spaced
  samples from the second half, after the 400-step startup ramp. A dominant FFT
  peak needs at least three cycles and half the nonconstant spectral power
  across three adjacent bins. This is a sampling check, not evidence of
  convergence. Compare run lengths and grid resolutions for sensitivity.
- `simulate(..., record_frames=12)` captures up to twelve distinct steps,
  including the final step. A single requested frame is the final state.
  To render without storing every field, pass `on_frame=callback`. The callback
  receives fields and history for the same step. The solver itself keeps
  advancing, so read mutable solver data inside the callback.

This is a two-dimensional educational model. The benchmark uses lattice units
and is unsuitable for certifying physical designs.

## Compare Studio and CLI runs

Select Kelvin-Helmholtz in Studio and check that the exported Reynolds number
is 10000. The equivalent command is
`fluidjet simulate --preset kelvin-helmholtz --re 10000 --steps 5000`.
The local Studio accepts Reynolds numbers from 10 to 10000, whole step counts
from 100 to 20000 and angles from −25° to 30°. Out-of-range API requests
return HTTP 400. The preview and its telemetry share one solve, and changing
the displayed field reuses that solve. The last eight results stay in memory.

## License

MIT

### Small screens

The Studio adapts its controls and preview to narrow windows. Resizing the page leaves the export dimensions unchanged.

To check the layout locally, start `fluidjet studio` on the loopback address.
With Node.js, Playwright and Chromium installed, run the command below in a
second terminal. Set `STUDIO_URL` to the local URL printed by Studio.
The test checks the actual page at eight widths from 320 to 1280 pixels.
Playwright is only needed for this test.

```sh
node tests/check-studio.cjs "$STUDIO_URL"
```

The layout check defaults to Chromium. To check the same page in another
installed Playwright browser, set `STUDIO_BROWSER` to `firefox` or `webkit`.
The test waits for each viewport resize before measuring the page.

## Saving images and reports

Use separate filenames for the image and its optional JSON report. The CLI checks
both destinations before drawing. It rejects directories, links and overlapping
paths. It creates missing parent directories and writes temporary files beside
each destination. An interrupted image write leaves the previous file intact.

With both outputs enabled, the CLI publishes the report last. If that replacement
fails, it tries to restore the previous image or remove the new one. A failed
restore leaves the backup at the path shown in the error. Allow space for the
new files and a copy of the existing image. The two replacements are separate
filesystem operations. Avoid concurrent writers. A power loss can interrupt the pair.

GIF previews distribute delays across the available frames in 10 ms increments.
For example, a one-second preview at 24 fps uses 40 ms and 50 ms delays for
a total of 1,000 ms. Identical consecutive frames may be combined. A viewer
can impose its own minimum delay. The accepted rate is 1 to 100 fps.
When the simulation has fewer samples than requested, the available frames span the requested duration.

Run the focused checks with `python -m pytest -q tests/test_render_delivery.py tests/test_gif_schedule.py`.
