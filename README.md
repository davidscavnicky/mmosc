# MMOSC — Multipolar Models of Stellar Coronae

**Pick a star, set its field, and see its corona.**

Choose a star (T Tauri, the Sun, a young Sun, F, K or M dwarf) or set your own
mass, radius, rotation, field strength and coronal temperature. Choose the
complexity of the magnetic field, from dipole (l = 1) to l = 10. The model
draws the closed field lines in 2D and 3D, shows where the plasma is confined
(β < 1), the pressure along every loop, and the X-ray luminosity that results.
Change a slider and the picture updates. All of it is Python, running in your
browser.

## The story

This started as my BSc thesis, *Multipolar models of stellar coronae*
(University of Dundee, 2021–22, MA40001, supervisor Dr Scott G. Gregory).
The thesis asked why T Tauri stars get fainter in X-rays as their magnetic
fields get more complex.

**2022: hard-coded.** The original code was two scripts with everything fixed
in the file: the star, the multipole order, the step size, the constants. To
see another case you edited a line, ran it again and waited for a plot. I wrote
it with the Python docs open and nothing else: no tests, no version control,
no review. It produced every table and figure in the thesis. It also had bugs
nobody saw, for example gravity was effectively switched off by a units mix-up
(details in section 2).

**2026: revisited with AI.** I came back to it with an AI coding assistant
(Claude) to see how far the idea could go:

1. **Faithful port.** Got the 2022 scripts running on today's Python, NumPy
   and SciPy, then rewrote them as a clean engine that reproduces every
   published number (Tables 4.1, 6.1, 7.1, Fig. 8.1). Tests guard it.
2. **Audit.** Reading the code line by line against the thesis equations
   turned up nine issues. The faithful model keeps all of them on purpose, so
   the 2022 results stay reproducible.
3. **Corrected model.** The same physics with those issues fixed: exact field
   lines, real gravity, β checked along the whole loop. The thesis conclusion
   holds up, and becomes cleaner: X-ray emission falls steadily as l rises.
4. **A product, not a script.** The model is now the thing you use. You feed
   it a star and see the result straight away, for any cool star, not just
   the one hard-coded in 2022. The thesis is one case study inside it: the
   *Thesis 2022* button loads that star and can show the original published
   results next to the corrected ones.

## 0. Layout and running it

```
index.html, app/        web page (Plotly + Pyodide), static, no build step
mmosc/                  Python package, runs in CPython and in the browser
  thesis2022.py           the 2022 model exactly as published (pure Python)
  corrected.py            same physics with the code issues fixed (NumPy)
  extended.py             3D: tilted + mixed multipoles, rotation, PFSS, Λ(T), light curves
  stars.py                constants, Star parameters, presets
  legendre.py             Legendre polynomials and roots (no SciPy needed)
  api.py                  JSON entry points the page calls
tests/                  reproduces Tables 4.1, 6.1, 7.1 and Fig 8.1; checks the 3D model
original/               the 2022 appendix scripts, minimally ported
```

```powershell
python -m pytest -q tests                                   # 29 tests
python -m http.server 8765 --bind 127.0.0.1                  # then open http://127.0.0.1:8765
```

**The page:** one generalised model (`corrected.py`) drives every view, for any
star. The **Thesis 2022 · T Tauri** button (top right) opens the case study: the
star is locked to the thesis parameters and solved with the same model. Inside it,
**Show original 2022 results** adds the published numbers from `thesis2022.py`
for comparison: 2022 loops dashed on the 2D plot, the Fig. 8.1 / Table 7.1
curves on the X-ray tab, and a panel listing r_m per loop, log Lx vs l, and why
each number differs.

**Deploy:** it is a static site. Push the folder to GitHub and turn on Pages
(branch, root folder). `.nojekyll` matters: without it Pages drops `__init__.py`.
Any static host works (Cloudflare Pages, Netlify). Python runs in the visitor's
browser through Pyodide, which loads only NumPy (about 10 MB, cached after the
first visit).

## 1. Faithful port (`original/`)

The two appendix scripts were transcribed from the PDF and run on
**Python 3.12.10 · NumPy 2.5.5 · SciPy 1.18.1 · Matplotlib 3.11.2**.
The original was already Python 3. What broke was NumPy/SciPy drift, not the
language. Every change is tagged `# PORT:` and none of them changes a number.

| PORT change | Why |
|---|---|
| `import scipy.special, scipy.optimize, scipy.constants` | explicit submodule imports |
| `pylab` → `matplotlib.pyplot`, `Agg` backend | pylab deprecated; headless runs |
| `np.squeeze(theta_star)[()]` (App. A, l = 1) | NumPy 2 refuses `math.sqrt` on a 1-element array |
| `np.array(arr_Poly, dtype=object)` (App. B) | NumPy ≥ 1.24 refuses implicit ragged arrays |
| missing `, l, Pfoots)` in `LOOPER` | line was cut off at the PDF page margin |
| CLI args `l`, `--pressures`, `--outdir` | so you don't have to edit the file per plot |

```powershell
python original/appendix_a_multipoles.py 3 --outdir out          # field lines, l = 3
python original/appendix_a_multipoles.py 1 --pressures --outdir out
python original/appendix_b_xray.py --outdir out                  # Table 6.1 + Fig 8.1
```

### Reproduction check against the thesis

| Thesis output | Reproduced |
|---|---|
| Table 4.1, rm for l = 1…10 | identical (3.416; 2.786; 2.248/2.291; … 1.388/1.411/1.412/1.413) |
| Table 6.1, gas pressure column | identical to 3 d.p. (399.705 … 6805.532) |
| Fig 8.1, log Lx | 29.86, 32.21, 32.29, 32.02, 31.86, 31.66, 31.40, 31.24, 31.19, 31.20 |
| Fig 4.x, 6.1 | visually identical |

## 2. What the 2022 code actually computes (findings)

These are in the code as printed. They explain some of the
"higher than expected" remarks in the conclusion. The faithful port keeps all
of them on purpose. A separate *corrected* model will fix them.

1. **Gravity is effectively switched off.** `phiG` uses `scipy.constants.G`
   (SI, 6.674e-11) with cgs mass and radius, so Φg ≈ 3.4e-4 instead of 0.345.
   Appendix B even defines `G = 6.67E-8` but never uses it. Within the 2022
   formula, the cgs value would move the dipole rm from 3.42 to about 3.6.
2. **The hydrostatic factor is near-constant.** `Xi(rm, stellar_radius)`
   divides r (in units of R*) by R* in cm, so ξ ≈ 1e-11. Eq. (28) also has
   `(1/ξ − 1)` while the code has `(ξ − 1)`. Net effect: P_gas ≈ K·B*²·const
   along the whole loop.
3. **P_mag along the loop is evaluated at the apex θ** (the global `limits`),
   not at each point (r, θ) of the traced field line.
4. **The gas-pressure array is mostly magnetic pressure.**
   `P_gasArray = np.append(P_magArray, P_gas)` rebuilds it from `P_magArray`
   on every step. That's why the two columns of Table 6.1 are so close.
5. **Appendix B uses l = 10 inside the bisection for every l.** `frm` reads
   the global `l = 10`, and every `main(L+1, …)` call gets the start angles
   from the roots of P₁₀.
6. **Lx formula:** `1/4*(k*T)**2` is (kT)²/4, not 1/(4(kT)²). Also `int(V)`
   truncates the volumes, and `miumh` is amu in kg × 1e-3 (grams would be × 1e3).

7. **The final loop's footpoint field is taken at r = rm.** After the bisection
   `limits = [Root, theta]`, so `CoronalPressures` uses `limits[0] = rm` as the
   "footpoint" radius. Mirroring this is what makes Table 6.1 match to 3 d.p.
8. **The volumes are doubled.** Table 7.1 is the sum of the loop volumes per l
   (re-derived here with Pappus to within 1–2 %). Each meridional loop already
   sweeps a full torus around the axis, so Appendix B's `×2` counts it twice.
9. **Fig. 6.1's rising "gas pressure" is the magnetic pressure array** in
   reverse order (a consequence of 4 and the `np.sort` in `LOOPER`), not a
   hydrostatic profile.

The field-line tracing (Euler on eq. 16) and the bisection for rm are sound.

### What the corrected model shows

With 1–9 fixed (`mmosc/corrected.py`), the thesis star gives
log Lx = 31.55, 31.01, 30.60, 30.28, 30.02, 29.81, 29.62, 29.46, 29.32, 29.19
for l = 1…10. Emission falls steadily as the field gets more complex, which is
the link the thesis argued for, and the dipole is no longer an outlier.
Closed volume: 73.0, 36.3, 23.9 … 5.6 R*³. The dipole agrees with the analytic
integral to 0.03 %.
The qualitative conclusion (higher l gives more compact coronae and smaller
emitting volume) does not depend on items 1–6.

## 2b. Extended model: the physics the thesis left out (`mmosc/extended.py`)

The thesis restricts the field to one multipole aligned with the rotation
axis, and it drops rotation and the temperature dependence of Λ. Its own
references go further, and the extended model (the **Extended 3D** tab)
follows them:

| Added | Why it matters | Source |
|---|---|---|
| **Several multipoles at once**, each with its own l, strength, tilt and azimuth | ZDI maps of T Tauri stars are dipole + octupole mixtures; the thesis conclusion names this as the missing piece | Donati et al. 2007, 2008; Gregory et al. 2010 |
| **The third angle: tilt of the field from the rotation axis** | Φc x² is measured from the *rotation* axis, so a tilted corona is no longer symmetric and loops at different longitudes see different centrifugal support | Gregory et al. 2010 |
| **Observer inclination and rotation phase** | Optically thin emission only changes as the star hides part of the corona; this gives an X-ray light curve and its modulation | Flaccomio et al. 2005; Gregory et al. 2006, MNRAS 373, 827 |
| **Full rotation (Φc kept) and a break-up check** | When corotation moves into the corona, gas pressure grows outward and loops blow open (centrifugal stripping) | Jardine & Unruh 1999; Jardine 2004, A&A 414, L5 |
| **Optional source surface (PFSS)** | Field lines that reach r_ss are open (the wind), so no loop can close beyond it. The open-flux fraction is reported | Altschuler & Newkirk 1969; Jardine et al. 2002 |
| **Λ(T)** instead of a constant | Eq. 43 calls Λ piecewise in T, but the code used 4.01e-23. The Rosner, Tucker & Vaiana fit gives exactly that at 10⁷ K | Rosner, Tucker & Vaiana 1978, ApJ 220, 643 |

**Method.** Gravity and rotation form a conservative potential, so hydrostatic
pressure on *any* field line is eq. (28) with the footpoints' values. Only the
footpoints matter, not the path. Lines are traced in 3D (RK4) from footpoints
with B_r > 0. Each carries a flux tube with dV = dΦ ds / B, so
EM = Σ ∫ n_e² dΦ ds / B over the lines that close and keep β < 1 everywhere.
The footpoint grid is laid out around the largest-scale field axis and refined
where confinement changes, because the outermost loops hold most of the volume.

**Checks** (`tests/test_extended.py`, 15 tests). These include:

- For one aligned multipole, l = 1, 2, 3, 5, 10, it matches `corrected.py` to
  0.01 dex in Lₓ and 2 % in volume, with an independent method.
- With no rotation, tilting the field changes nothing.
- B is radial at r_ss.
- Pole-on observers see no modulation.
- Λ(10⁷ K) = 4.01e-23.

**First results for the thesis star** (1 kG dipole, P = 5 d):

- **Tilt alone** gives 8–10 % X-ray rotational modulation at i = 60°.
- **Adding a 2 kG octupole** raises log Lₓ from 31.5 to 32.6. It strengthens
  the field near the surface, so base pressure goes up, while the bright
  volume shrinks from 73 to about 21–33 R★³ depending on the octupole's tilt.
  Modulation rises to about 19–25 %.
- **A source surface at 3 R★** opens about half the flux and cuts log Lₓ to
  30.8.
- **Spin-up towards break-up** (0.46 d for this star) shrinks the bright volume
  by more than a quarter, as in Jardine (2004). Lₓ still rises slightly,
  because the centrifugal term packs more plasma into the remaining equatorial
  loops. Reproducing the observed supersaturation dip would need physics this
  model lacks, e.g. base pressure that depends on rotation, or prominence
  support.

## 3. Constants vs per-star parameters (for the interactive model)

**Fixed physical constants (cgs):** G = 6.674e-8, k_B = 1.381e-16,
m_H = 1.674e-24 g, M☉ = 1.989e33 g, R☉ = 6.957e10 cm, L☉ = 3.828e33 erg/s.

**Per-star parameters (user-adjustable, preset by stellar type):**

| Parameter | Thesis value (T Tauri) | Notes |
|---|---|---|
| M* | 0.5 M☉ | sets Φg |
| R* | 2 R☉ | sets Φg, Φc, physical volume |
| T_corona | 1e7 K | sets c_s |
| μ (mean molecular weight) | ≈ 0.6 (code: m = 1e-24 g) | sets c_s |
| P_rot | 5 d | sets ω, Φc |
| B_pole | 1 kG | sets P_mag |
| K | 1e-5 | footpoint pressure P* = K·B² |
| l | 1 … 10 | multipole order |
| Λ(T) | 4.01e-23 erg cm³/s | radiative loss |

Presets: T Tauri (thesis), Sun (G2V), young Sun, F5V, K2V, active M4V, and an
A0V star flagged as "no convective dynamo, model not applicable" (as the thesis
conclusion notes for 2–7 M☉ radiative stars). Presets are illustrative typical
values, not fits to specific stars.

## License

MIT, see [LICENSE](LICENSE). If you use the model in academic work, please cite
the thesis: D. Scavnicky, *Multipolar models of stellar coronae*, BSc thesis,
University of Dundee, 2022.
