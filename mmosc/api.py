"""JSON entry points for the web page (called from JavaScript via Pyodide).

Every function takes and returns JSON strings so the JS side needs no
Pyodide proxy handling.
"""
import json
import math
from . import thesis2022, corrected
from .stars import Star, PRESETS, THESIS_STAR, constants

_FIELDS = set(Star.__dataclass_fields__)


def _star(params_json):
    p = json.loads(params_json) if params_json else {}
    return Star(**{k: v for k, v in p.items() if k in _FIELDS})


def _clean(o):
    """Make NumPy / NaN values JSON-safe."""
    try:
        import numpy as np
        if isinstance(o, np.ndarray):
            return _clean(o.tolist())
        if isinstance(o, np.generic):
            return _clean(o.item())
    except ImportError:
        pass
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    return o


def _dump(o):
    return json.dumps(_clean(o), separators=(",", ":"))


def _thin(seq, n=600):
    step = max(1, len(seq) // n)
    out = list(seq[::step])
    if out and out[-1] != seq[-1]:
        out.append(seq[-1])
    return out


def presets():
    return _dump({k: v.to_dict() for k, v in PRESETS.items()})


def surface_field(star_json, l):
    """B_r on the stellar surface vs colatitude, for colouring the 3D star."""
    import numpy as np
    s = _star(star_json)
    from .legendre import p_dp_vec
    th = np.linspace(0, math.pi, 91)
    P, _ = p_dp_vec(int(l), np.cos(th))
    return _dump(dict(theta=th, br=s.b_pole * P))


def is_thesis_star(s: Star):
    t = THESIS_STAR
    keys = ("mass", "radius", "t_corona", "p_rot", "b_pole", "K", "lam")
    return all(abs(getattr(s, k) - getattr(t, k)) <= 1e-12 * abs(getattr(t, k)) for k in keys)


def run(model, star_json, l):
    l = int(l)
    s = _star(star_json)
    if model == "thesis":
        return _dump(_run_thesis(s, l))
    return _dump(_run_corrected(s, l))


def _run_thesis(s, l):
    a = thesis2022.appendix_a(s, l)
    d = a["derived"]
    loops = []
    for lp in a["loops"]:
        if lp.get("rm") is None:
            loops.append(dict(q=lp["q"], rm=None, error=lp["error"]))
            continue
        pub = lp["published"]
        loops.append(dict(
            q=lp["q"], rm=lp["rm"], theta_apex=lp["theta_apex"],
            x=_thin(lp["x"]), z=_thin(lp["z"]), volume=lp["volume"],
            pressure=dict(r=_thin(pub["r"]), p_mag=_thin(pub["p_mag"]),
                          p_gas=_thin(pub["p_gas"]))))
    return dict(
        model="thesis", l=l,
        derived=dict(cs=d["Cs"], phiG=d["phiG"], phiC=d["phiC"],
                     phiG_intended=d["phiG_intended"]),
        loops=loops,
        volume=sum(lp.get("volume", 0) for lp in a["loops"]),
        notes=[
            "Exactly the 2022 algorithm: Euler steps h = 0.01, beta checked at the apex only.",
            "Gravity is effectively off (SI G with cgs units), so star mass barely matters.",
            "rm depends only on K and l here, because B_pole cancels in beta.",
            "The 'gas pressure' curve is the magnetic pressure array, mirrored (array bug).",
        ])


def _run_corrected(s, l):
    m = corrected.Model(s, l)
    I = m.integrals()
    loops = []
    for j in range(l):
        rm = float(m.rm[j])
        family = []
        for f in (0.25, 0.5, 0.75, 1.0):
            ra = 1 + (rm - 1) * f
            if ra <= 1.0001:
                continue
            lp = m.loop(j, ra, 160)
            family.append(dict(x=lp["r"] * __import__("numpy").sin(lp["theta"]),
                               z=lp["r"] * __import__("numpy").cos(lp["theta"])))
        outer = m.loop(j, rm, 300) if rm > 1.0001 else None
        loops.append(dict(
            q=j, rm=rm, capped=rm >= corrected.R_OUT, theta_apex=float(m.apex[j]),
            family=family,
            x=(outer["r"] * __import__("numpy").sin(outer["theta"])) if outer else [],
            z=(outer["r"] * __import__("numpy").cos(outer["theta"])) if outer else [],
            pressure=dict(theta=outer["theta"], r=outer["r"], p_mag=outer["p_mag"],
                          p_gas=outer["p_gas"], beta=outer["beta"]) if outer else None))
    dm = m.density_map()
    return dict(model="corrected", l=l, derived=m.d, loops=loops,
                volume=I["volume"], volume_cm3=I["volume_cm3"], EM=I["EM"],
                Lx=I["Lx"], logLx=I["logLx"], Lx_Lbol=I["Lx_Lbol"],
                density=dm,
                notes=[
                    "Exact field lines from the flux function (no step error).",
                    "beta < 1 required along the whole loop, cgs gravity and eq. (28).",
                    "Volume and EM integrated over the whole closed corona.",
                ])


WHY_DIFFERENT = [
    ("Gravity was switched off",
     "scipy.constants.G is in SI units but mass and radius were in cgs, so "
     "Φg came out 1000× too small (3.5×10⁻⁴ instead of 0.35)."),
    ("Gas pressure barely varied along the loop",
     "ξ = r/R* divided r (in R*) by R* in cm, and the exponent used "
     "(ξ − 1) where eq. 28 has (1/ξ − 1)."),
    ("The 'gas pressure' array was the magnetic one",
     "P_gasArray was rebuilt from P_magArray on every step, which is why the two "
     "columns of Table 6.1 nearly agree and why Fig. 6.1 shows gas pressure rising."),
    ("β was checked only at the loop apex",
     "and P_mag along the loop was evaluated at the apex colatitude. The "
     "corrected model requires β < 1 at every point of the field line."),
    ("Appendix B used l = 10 for every l",
     "The bisection read the global l = 10, and every l took its start angles "
     "from the P₁₀ roots."),
    ("Volumes were counted twice; Lx had a precedence slip",
     "Each meridional loop already sweeps a full torus, so the ×2 doubles "
     "it. 1/4*(kT)**2 is (kT)²/4, not 1/(4(kT)²), and int(V) truncated."),
]


def thesis_comparison(max_l=10):
    """Published 2022 results next to the corrected model, thesis T Tauri star."""
    s = THESIS_STAR
    max_l = int(max_l)
    pub_rm, cor_rm, cor_V, cor_logLx = [], [], [], []
    for l in range(1, max_l + 1):
        pub_rm.append([lp["rm"] for lp in thesis2022.appendix_a(s, l)["loops"]])
        m = corrected.Model(s, l)
        I = m.integrals(n_r=160, n_t=320)
        cor_rm.append([float(x) for x in m.rm])
        cor_V.append(I["volume"])
        cor_logLx.append(I["logLx"])
    b = thesis2022.appendix_b(s, max_l)
    return _dump(dict(
        l=list(range(1, max_l + 1)),
        published=dict(rm=pub_rm, logLx=b["logLx"],
                       volume=thesis2022.V_THESIS[:max_l],   # as used (x2 included)
                       volume_table=[v / 2 for v in thesis2022.V_THESIS[:max_l]],
                       pressure_sum=b["pressure_sum"]),
        corrected=dict(rm=cor_rm, logLx=cor_logLx, volume=cor_V),
        why=[dict(title=t, text=x) for t, x in WHY_DIFFERENT],
    ))


def original(l):
    """The 2022 model output for the thesis star (loops and published arrays)."""
    return _dump(_run_thesis(THESIS_STAR, int(l)))


def _ext(star_json, cfg_json):
    from . import extended
    s = _star(star_json)
    cfg = extended.Config.from_dict(json.loads(cfg_json) if cfg_json else {})
    return extended, s, cfg


def extended_run(star_json, cfg_json):
    """Extended 3D model: totals, light curve, drawable field lines, surface B_r."""
    ext, s, cfg = _ext(star_json, cfg_json)
    m = ext.Model(s, cfg)
    R = m.solve()
    import numpy as np
    r4 = lambda a: np.round(np.asarray(a, float), 4)
    R["derived"] = m.d
    R["config"] = cfg.to_dict()
    R["lines"] = [dict(lp, x=r4(lp["x"]), y=r4(lp["y"]), z=r4(lp["z"])) for lp in m.lines()]
    sf = m.surface()
    R["surface"] = dict(x=r4(sf["x"]), y=r4(sf["y"]), z=r4(sf["z"]),
                        br=np.round(sf["br"], 3))
    R["lam_rtv"] = ext.lambda_rtv(s.t_corona)
    R["warnings"] = m.warnings()
    return _dump(R)


SWEEPS = {
    # rotation period as a multiple of the break-up period
    "p_rot": ("star", [40, 20, 12, 8, 5, 3.5, 2.5, 2, 1.6, 1.3, 1.1]),
    "tilt": ("comp0", [0, 15, 30, 45, 60, 75, 90]),
    "b2": ("comp1", [0, 0.25, 0.5, 1, 1.5, 2, 3]),
    "r_ss": ("cfg", [12, 8, 6, 4, 3, 2.5, 2, 1.6]),
}


def extended_sweep(star_json, cfg_json, param):
    """log Lx, volume and modulation as one parameter varies, rest fixed."""
    ext, s, cfg = _ext(star_json, cfg_json)
    where, values = SWEEPS[param]
    out = dict(param=param, x=[], logLx=[], volume=[], modulation=[], bright=[])
    p_break = ext.Model(s, cfg).d["p_break_d"]
    if where == "star":
        values = [v * p_break for v in values]
    out["p_break"] = p_break
    for v in values:
        c = ext.Config.from_dict(cfg.to_dict())
        c.quality = 0.55
        st = s
        if where == "star":
            st = s.with_(p_rot=v)
        elif where == "comp0":
            c.components[0].tilt = v
        elif where == "comp1":
            b0 = c.components[0].b
            if len(c.components) < 2:
                c.components.append(ext.Component(l=3, b=0.0))
            c.components[1].b = v * b0
        else:
            c.r_ss = v
        R = ext.Model(st, c).solve()
        out["x"].append(v)
        out["logLx"].append(R["logLx"])
        out["volume"].append(R["volume"])
        out["modulation"].append(R["lightcurve"]["modulation"])
        out["bright"].append(R["flux"]["bright"])
    return _dump(out)


def sweep(model, star_json, max_l=10):
    """log Lx and closed volume for l = 1..max_l."""
    s = _star(star_json)
    max_l = int(max_l)
    if model == "thesis":
        thesis_default = is_thesis_star(s)
        if thesis_default:
            vols = None
        else:   # recompute volumes geometrically, keeping the thesis' x2
            vols = [2 * sum(lp["volume"] for lp in thesis2022.appendix_a(s, l)["loops"]
                            if lp.get("rm"))
                    for l in range(1, max_l + 1)]
        b = thesis2022.appendix_b(s, max_l, volumes=vols)
        return _dump(dict(model="thesis", l=list(range(1, max_l + 1)),
                          logLx=b["logLx"], volume=[v / 2 for v in b["volumes"]],
                          pressure_sum=b["pressure_sum"],
                          volume_source="Table 7.1 (published)" if thesis_default
                          else "recomputed (Pappus), thesis x2 kept"))
    out = dict(model="corrected", l=[], logLx=[], volume=[], Lx_Lbol=[])
    for l in range(1, max_l + 1):
        I = corrected.Model(s, l).integrals(n_r=160, n_t=320)
        out["l"].append(l)
        out["logLx"].append(I["logLx"])
        out["volume"].append(I["volume"])
        out["Lx_Lbol"].append(I["Lx_Lbol"])
    return _dump(out)
