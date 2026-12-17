"""Extended model: the corrected physics opened up to three dimensions.

The thesis (and `corrected.py`) assume one axisymmetric multipole whose axis
is the rotation axis. Real T Tauri fields mapped with ZDI are mixtures of
multipoles, tilted with respect to the rotation axis and to each other
(Donati et al. 2007, 2008; Gregory et al. 2010). This module drops those
restrictions and adds the pieces of physics the thesis mentions but leaves out.

What is new compared with `corrected.py`
-----------------------------------------
1. Several multipole components, each with its own order l, polar strength,
   tilt (obliquity) from the rotation axis and azimuth. The thesis conclusion
   names "combinations of multipole fields" as the missing ingredient.
2. The third angle. Once a field axis is tilted, the corona is no longer
   symmetric about the rotation axis, so the centrifugal term Phi_c x^2 of
   eq. (28) differs from loop to loop around the star. With an observer at
   inclination i, the star hides different parts of the corona as it turns.
   This gives X-ray rotational modulation (Flaccomio et al. 2005; Gregory et al.
   2006, MNRAS 373, 827).
3. An optional source surface (potential-field source-surface model,
   Altschuler & Newkirk 1969; used for T Tauri coronae by Jardine et al. 2002
   and Gregory et al. 2006). Beyond r_ss the field is open (the stellar wind),
   so no loop can close above it.
4. Rotation is kept in full. When the corotation radius moves inside the
   corona, gas pressure grows outward and loops are blown open. This is the
   centrifugal "coronal stripping" of Jardine & Unruh (1999) and Jardine (2004).
   The thesis dropped Phi_c because it is small for the thesis star; for fast
   rotators it is not.
5. Lambda(T): eq. (43) says the radiative loss is a piecewise function of T,
   but the 2022 code used a constant. Here it can be the Rosner, Tucker &
   Vaiana (1978) piecewise fit (which gives 4.0e-23 at 1e7 K, the thesis value)
   joined to thermal bremsstrahlung above ~5e7 K.

Method
------
Hydrostatic balance in the conservative potential
    Phi_eff = -GM/r - (1/2) omega^2 varpi^2      (varpi: distance from rotation axis)
gives, on any field line and independent of its shape,
    p = p0 exp[ Phi_g (1/r - 1) + Phi_c (varpi^2 - varpi_*^2) ]       (thesis eq. 28)
so only the footpoints of each line matter. Field lines are traced in 3D with
RK4 from a grid of equal-area footpoints where B_r > 0. Each line carries a flux
tube with flux dPhi = B_r dA, and its cross-section along the line is dPhi/B, so
    dV = dPhi ds / B,     EM = sum over tubes of  integral of n_e^2 dPhi ds / B.
A line is X-ray bright if it returns to the surface (closed) and has
beta = P_gas / P_mag < 1 at every point, the same criterion as corrected.py.
For one aligned multipole this reproduces corrected.py (see tests).
"""
import math
from dataclasses import dataclass, field, asdict
import numpy as np
from .legendre import p_dp_vec
from .stars import Star, constants as C
from .corrected import derived

R_OUT = 30.0               # lines reaching this radius count as open (no source surface)
LOG_CLIP = 300.0           # guard for exp() on lines that are certainly blown open


# ---------------------------------------------------------------- parameters
@dataclass
class Component:
    """One multipole: order l, polar field b (G) at r = R*, axis direction."""
    l: int = 1
    b: float = 1000.0
    tilt: float = 0.0       # degrees between this component's axis and the rotation axis
    azimuth: float = 0.0    # degrees, longitude of the axis

    def axis(self):
        a, p = math.radians(self.tilt), math.radians(self.azimuth)
        return (math.sin(a) * math.cos(p), math.sin(a) * math.sin(p), math.cos(a))


@dataclass
class Config:
    components: list = field(default_factory=lambda: [Component()])
    r_ss: float = 0.0          # source-surface radius in R*; 0 = none (pure multipoles)
    lam_mode: str = "star"     # "star": star.lam (thesis), "rtv": Lambda(T_corona)
    inclination: float = 60.0  # degrees, observer's line of sight from the rotation axis
    n_phase: int = 36          # rotation phases for the light curve
    n_theta: int = 0           # footpoint grid; 0 = automatic from l
    n_phi: int = 0
    step: float = 0.05         # RK4 step ds = step * r / l_max
    quality: float = 1.0       # scales the automatic footpoint grid (sweeps use less)

    @classmethod
    def from_dict(cls, d):
        d = dict(d or {})
        comps = [Component(**{k: v for k, v in c.items() if k in Component.__dataclass_fields__})
                 for c in d.pop("components", [])] or [Component()]
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(components=comps, **known)

    def to_dict(self):
        return asdict(self)


# ---------------------------------------------------------------- radiative loss
def lambda_rtv(T):
    """Optically thin radiative loss Lambda(T), erg cm^3 s^-1.

    Rosner, Tucker & Vaiana (1978), ApJ 220, 643, piecewise power law, valid
    10^4.3-10^7 K; above 10^7 K the T^-2/3 branch is continued and joined
    to thermal bremsstrahlung (1.7e-27 sqrt(T)), whichever is larger.
    """
    lt = math.log10(T)
    if lt < 4.6:
        return 10 ** -21.85
    if lt < 4.9:
        return 1e-31 * T ** 2
    if lt < 5.4:
        return 10 ** -21.2
    if lt < 5.75:
        return 10 ** -10.4 * T ** -2
    if lt < 6.3:
        return 10 ** -21.94
    lines = 10 ** -17.73 * T ** (-2.0 / 3.0)
    if lt <= 7.0:
        return lines
    return max(lines, 1.7e-27 * math.sqrt(T))


# ---------------------------------------------------------------- field
class Field:
    """Sum of tilted multipoles, optionally with a source surface at r_ss.

    For one component with axis n, in units R* = 1 (B = -grad Psi):
        Psi = c [ r^-(l+1) - s r^l ] P_l(mu),   s = r_ss^-(2l+1)  (0 without r_ss)
        B_r = c [ (l+1) r^-(l+2) + l s r^(l-1) ] P_l(mu)
        B_t = c [ r^-(l+2) - s r^(l-1) ] sin(t) P_l'(mu)
    c is set so B_r(R*, pole) = b. Without r_ss this is thesis eqs. (14)-(15).
    """

    def __init__(self, components, r_ss=0.0):
        self.r_ss = float(r_ss or 0.0)
        self.comps = []
        for c in components:
            if not c.b or c.l < 1:
                continue
            l = int(c.l)
            s = self.r_ss ** -(2 * l + 1) if self.r_ss > 1 else 0.0
            self.comps.append((l, c.axis(), c.b / ((l + 1) + l * s), s))
        if not self.comps:
            raise ValueError("no field component with non-zero strength")
        self.l_max = max(c[0] for c in self.comps)

    def __call__(self, x, y, z):
        r = np.sqrt(x * x + y * y + z * z)
        ir = 1.0 / r
        ux, uy, uz = x * ir, y * ir, z * ir
        Bx = np.zeros_like(x)
        By = np.zeros_like(x)
        Bz = np.zeros_like(x)
        for l, (nx, ny, nz), c, s in self.comps:
            mu = np.clip(ux * nx + uy * ny + uz * nz, -1.0, 1.0)
            P, dP = p_dp_vec(l, mu)
            rin = ir ** (l + 2)
            if s:
                rout = s * r ** (l - 1)
                fr = c * ((l + 1) * rin + l * rout)
                ft = c * (rin - rout)
            else:
                fr = (c * (l + 1)) * rin
                ft = c * rin
            t = ft * dP                      # B_theta theta_hat = t (mu r_hat - n)
            rad = fr * P + t * mu
            Bx += rad * ux - t * nx
            By += rad * uy - t * ny
            Bz += rad * uz - t * nz
        return Bx, By, Bz

    def br_surface(self, x, y, z):
        Bx, By, Bz = self(x, y, z)
        return Bx * x + By * y + Bz * z


# ---------------------------------------------------------------- model
class Model:
    def __init__(self, star: Star, cfg: Config):
        self.star, self.cfg = star, cfg
        self.d = derived(star)
        self.f = Field(cfg.components, cfg.r_ss)
        self.r_out = cfg.r_ss if cfg.r_ss and cfg.r_ss > 1 else R_OUT
        self.lam = lambda_rtv(star.t_corona) if cfg.lam_mode == "rtv" else star.lam
        lm = self.f.l_max
        q = cfg.quality
        self.n_theta = cfg.n_theta or max(24, int(q * min(220, 60 + 16 * lm)))
        self.n_phi = cfg.n_phi or (1 if self.axisymmetric() else max(12, int(q * min(96, 36 + 4 * lm))))
        # rotation faster than break-up puts corotation inside the star
        self.d["p_break_d"] = 2 * math.pi * math.sqrt(
            self.d["R_cm"] ** 3 / (C.G * star.mass * C.M_sun)) / C.day
        self.d["r_ss"] = cfg.r_ss if cfg.r_ss and cfg.r_ss > 1 else None
        self.h = cfg.step / lm
        self.max_steps = int(80 / self.h) + 200

    def axisymmetric(self):
        """All axes along the rotation axis: the problem has no phi dependence."""
        return all(abs(n[0]) < 1e-12 and abs(n[1]) < 1e-12 for _, n, _, _ in self.f.comps)

    # ---- observer directions -------------------------------------------------
    def observers(self):
        i = math.radians(self.cfg.inclination)
        ph = 2 * math.pi * np.arange(self.cfg.n_phase) / self.cfg.n_phase
        # the star turns by +phase, i.e. the observer moves by -phase in the star frame
        return (math.sin(i) * np.cos(-ph), math.sin(i) * np.sin(-ph),
                np.full(ph.shape, math.cos(i)), ph)

    # ---- tracing --------------------------------------------------------------
    def _unit(self, x, y, z):
        Bx, By, Bz = self.f(x, y, z)
        B = np.sqrt(Bx * Bx + By * By + Bz * Bz)
        B = np.where(B > 0, B, 1e-300)
        return Bx / B, By / B, Bz / B, B

    def trace(self, x, y, z, record=False, vis=True):
        """Trace lines from footpoints (r = 1, B_r > 0) along +B.

        Returns per-line arrays: status (1 closed, 2 open, 3 blown open early,
        4 unresolved), end point, |B| at both ends, V = int ds/B,
        Q2 = int q^2 ds/B, Qvis (per phase), and max log(q/B^2), where
        q = exp[Phi_g (1/r - 1) + Phi_c varpi^2].
        """
        phiG, phiC, K = self.d["phiG"], self.d["phiC"], self.star.K
        N = x.size
        ox, oy, oz, _ = self.observers()
        nK = ox.size if vis else 0

        out = dict(status=np.zeros(N, int), xe=np.zeros(N), ye=np.zeros(N), ze=np.zeros(N),
                   B1=np.zeros(N), B2=np.zeros(N), V=np.zeros(N), Q2=np.zeros(N),
                   Qvis=np.zeros((N, nK)), loghmax=np.full(N, -np.inf), steps=np.zeros(N, int))

        def local(px, py, pz, B):
            r = np.sqrt(px * px + py * py + pz * pz)
            lq = phiG * (1.0 / r - 1.0) + phiC * (px * px + py * py)
            f = np.exp(np.minimum(2 * lq, 2 * LOG_CLIP)) / B
            logh = lq - 2 * np.log(B)
            if nK:
                d = np.outer(px, ox) + np.outer(py, oy) + np.outer(pz, oz)
                seen = (d > 0) | ((r * r)[:, None] - d * d >= 1.0)
                fv = f[:, None] * seen
            else:
                fv = None
            return f, fv, logh

        idx = np.arange(N)
        ux, uy, uz, B = self._unit(x, y, z)
        out["B1"][:] = B
        f, fv, logh = local(x, y, z, B)
        lhm = logh.copy()
        # lower bound of log(8 pi A): uses only footpoint 1, valid whatever footpoint 2 is
        lA_lb = np.log(8 * math.pi * K * 0.5 * B * B) - 0.5 * phiC * (x * x + y * y + 1.0)
        V = np.zeros(N)
        Q2 = np.zeros(N)
        Qv = np.zeros((N, nK))
        paths = [] if record else None
        if record:
            paths.append((idx.copy(), x.copy(), y.copy(), z.copy()))

        h = self.h
        step = 0
        while idx.size and step < self.max_steps:
            step += 1
            r = np.sqrt(x * x + y * y + z * z)
            ds = h * r
            # RK4 on dx/ds = B/|B|; k1 is the unit vector at the current point
            k1 = (ux, uy, uz)
            a = self._unit(x + 0.5 * ds * k1[0], y + 0.5 * ds * k1[1], z + 0.5 * ds * k1[2])
            b = self._unit(x + 0.5 * ds * a[0], y + 0.5 * ds * a[1], z + 0.5 * ds * a[2])
            c = self._unit(x + ds * b[0], y + ds * b[1], z + ds * b[2])
            xn = x + ds / 6 * (k1[0] + 2 * a[0] + 2 * b[0] + c[0])
            yn = y + ds / 6 * (k1[1] + 2 * a[1] + 2 * b[1] + c[1])
            zn = z + ds / 6 * (k1[2] + 2 * a[2] + 2 * b[2] + c[2])
            rn = np.sqrt(xn * xn + yn * yn + zn * zn)

            hit = rn < 1.0
            if hit.any():
                t = (r[hit] - 1.0) / np.maximum(r[hit] - rn[hit], 1e-300)
                cx = x[hit] + t * (xn[hit] - x[hit])
                cy = y[hit] + t * (yn[hit] - y[hit])
                cz = z[hit] + t * (zn[hit] - z[hit])
                cr = np.sqrt(cx * cx + cy * cy + cz * cz)
                xn[hit], yn[hit], zn[hit] = cx / cr, cy / cr, cz / cr
                ds = ds.copy()
                ds[hit] = ds[hit] * t

            ux, uy, uz, Bn = self._unit(xn, yn, zn)
            fn, fvn, loghn = local(xn, yn, zn, Bn)
            V += 0.5 * ds * (1.0 / B + 1.0 / Bn)
            Q2 += 0.5 * ds * (f + fn)
            if nK:
                Qv += (0.5 * ds)[:, None] * (fv + fvn)
            lhm = np.maximum(lhm, loghn)
            x, y, z, B, f, fv = xn, yn, zn, Bn, fn, fvn
            if record:
                paths.append((idx.copy(), x.copy(), y.copy(), z.copy()))

            opened = (~hit) & (rn >= self.r_out)
            blown = (~hit) & (~opened) & (lA_lb + lhm > 0.0)
            done = hit | opened | blown
            if step >= self.max_steps:
                done = np.ones_like(done)
            if done.any():
                gi = idx[done]
                st = np.where(hit[done], 1, np.where(opened[done], 2, np.where(blown[done], 3, 4)))
                out["status"][gi] = st
                out["xe"][gi], out["ye"][gi], out["ze"][gi] = x[done], y[done], z[done]
                out["B2"][gi] = B[done]
                out["V"][gi], out["Q2"][gi] = V[done], Q2[done]
                if nK:
                    out["Qvis"][gi] = Qv[done]
                out["loghmax"][gi] = lhm[done]
                out["steps"][gi] = step
                keep = ~done
                idx = idx[keep]
                x, y, z, B, f = x[keep], y[keep], z[keep], B[keep], f[keep]
                ux, uy, uz = ux[keep], uy[keep], uz[keep]
                lhm, lA_lb, V, Q2 = lhm[keep], lA_lb[keep], V[keep], Q2[keep]
                if nK:
                    fv, Qv = fv[keep], Qv[keep]
        if record:
            out["paths"] = paths
        return out

    # ---- footpoint grid -------------------------------------------------------
    def footpoints(self, n_theta=None, n_phi=None):
        nt, nphi = n_theta or self.n_theta, n_phi or self.n_phi
        mu = 1 - (np.arange(nt) + 0.5) * (2.0 / nt)              # equal-area in cos(theta)
        ph = (np.arange(nphi) + 0.5) * (2 * math.pi / nphi)
        MU, PH = np.meshgrid(mu, ph, indexing="ij")
        st = np.sqrt(1 - MU * MU)
        x, y, z = (st * np.cos(PH)).ravel(), (st * np.sin(PH)).ravel(), MU.ravel()
        dA = (2.0 / nt) * (2 * math.pi / nphi)
        return x, y, z, dA

    # ---- per-line physics -----------------------------------------------------
    def classify(self, x, y, z, tr):
        """Base pressure, beta_max and confinement for traced lines."""
        K, phiC = self.star.K, self.d["phiC"]
        closed = tr["status"] == 1
        w1 = x * x + y * y
        w2 = tr["xe"] ** 2 + tr["ye"] ** 2
        A = K * 0.5 * (tr["B1"] ** 2 + tr["B2"] ** 2) * np.exp(-0.5 * phiC * (w1 + w2))
        with np.errstate(divide="ignore"):
            logbeta = np.log(8 * math.pi * A) + tr["loghmax"]
        confined = closed & (logbeta < 0)
        return A, logbeta, confined

    def _to_star(self, x, y, z):
        """Grid frame -> star frame. The footpoint grid's pole is the axis of
        the lowest-order (largest-scale) component, which shapes the outer,
        volume-dominating loops; their confinement edge then lies along grid
        rows, where the theta refinement resolves it."""
        a, p = self.grid_tilt
        if a == 0.0:
            return x, y, z
        ca, sa, cp, sp = math.cos(a), math.sin(a), math.cos(p), math.sin(p)
        x1 = x * ca + z * sa
        z1 = -x * sa + z * ca
        return x1 * cp - y * sp, x1 * sp + y * cp, z1

    @property
    def grid_tilt(self):
        c = min((c for c in self.cfg.components if c.b), key=lambda c: (c.l, -abs(c.b)))
        if self.axisymmetric():
            return 0.0, 0.0
        return math.radians(c.tilt), math.radians(c.azimuth)

    # ---- adaptive footpoint cells ---------------------------------------------
    def _cells(self, levels=3, split=4):
        """Footpoint cells, uniform in theta and phi, refined in theta where the
        confinement changes or the tube volume jumps between neighbours.

        The outermost confined loops hold most of the volume and their volume
        per unit flux rises steeply right up to the beta = 1 cut, so a plain
        midpoint rule needs very fine cells there and nowhere else.
        """
        nt, nphi = self.n_theta, self.n_phi
        dphi = 2 * math.pi / nphi
        e = np.linspace(0, math.pi, nt + 1)
        lo = np.tile(e[:-1], nphi)
        hi = np.tile(e[1:], nphi)
        col = np.repeat(np.arange(nphi), nt)
        def run(lo, hi, col):
            th = 0.5 * (lo + hi)
            ph = (col + 0.5) * dphi
            x, y, z = self._to_star(np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th))
            br = self.f.br_surface(x, y, z)
            dA = (np.cos(lo) - np.cos(hi)) * dphi
            pos = br > 0
            tr = self.trace(x[pos], y[pos], z[pos])
            A, logbeta, conf = self.classify(x[pos], y[pos], z[pos], tr)
            n = lo.size
            full = dict(lo=lo, hi=hi, col=col, x=x, y=y, z=z, br=br, dA=dA, pos=pos,
                        conf=np.zeros(n, bool), status=np.zeros(n, int),
                        A=np.zeros(n), V=np.zeros(n), Q2=np.zeros(n),
                        Qvis=np.zeros((n, self.cfg.n_phase)))
            full["conf"][pos] = conf
            full["status"][pos] = tr["status"]
            full["A"][pos] = A
            full["V"][pos], full["Q2"][pos] = tr["V"], tr["Q2"]
            full["Qvis"][pos] = tr["Qvis"]
            return full

        cur = run(lo, hi, col)
        for level in range(levels + 1):
            order = np.lexsort((cur["lo"], cur["col"]))
            c = {k: v[order] for k, v in cur.items()}
            same = c["col"][1:] == c["col"][:-1]
            wv = c["br"] * c["V"] * c["pos"] / np.maximum(c["dA"], 1e-300) * c["conf"]
            flip = (c["conf"][1:] != c["conf"][:-1]) & c["pos"][1:] & c["pos"][:-1]
            big = np.maximum(wv[1:], wv[:-1])
            jump = (big > 0) & (big > 2.5 * np.minimum(wv[1:], wv[:-1]) + 1e-12)
            edge = same & (flip | jump)
            ref = np.zeros(c["lo"].size, bool)
            ref[1:] |= edge
            ref[:-1] |= edge
            if level == levels or not ref.any():
                return c
            lo, hi, col = c["lo"][ref], c["hi"][ref], c["col"][ref]
            f = np.arange(split + 1) / split
            sub = lo[:, None] + (hi - lo)[:, None] * f[None, :]
            nl, nh = sub[:, :-1].ravel(), sub[:, 1:].ravel()
            new = run(nl, nh, np.repeat(col, split))
            # unrefined cells stay, so neighbours are compared again at the next level
            cur = {k: np.concatenate([c[k][~ref], new[k]]) for k in new}
        return cur

    # ---- whole corona ---------------------------------------------------------
    def solve(self):
        cells = self._cells()
        conf_all = cells["conf"]
        kT2 = (2 * C.k_B * self.star.t_corona) ** 2
        R3 = self.d["R_cm"] ** 3
        pos = cells["pos"]
        fx, fy, fz = cells["x"][pos], cells["y"][pos], cells["z"][pos]
        flux = (cells["br"] * cells["dA"])[pos]              # G R*^2
        conf = conf_all[pos]
        A = cells["A"][pos]
        tr = dict(V=cells["V"][pos], Q2=cells["Q2"][pos], Qvis=cells["Qvis"][pos],
                  status=cells["status"][pos])
        br = cells["br"]
        dA = cells["dA"]
        V = float((flux * tr["V"])[conf].sum())              # R*^3
        EM = float((flux * A * A * tr["Q2"] / kT2)[conf].sum() * R3)
        EMvis = (flux * A * A / kT2)[conf] @ tr["Qvis"][conf] * R3
        Lx = self.lam * EM
        Lvis = self.lam * EMvis
        if self.n_phi == 1 and Lvis.size:
            # one line stands for its whole ring: rotating the ring by a phase is
            # the same as moving the observer, so every phase sees the ring average
            Lvis = np.full_like(Lvis, Lvis.mean())

        tot = float((np.abs(br) * dA).sum())                 # total unsigned surface flux
        st = tr["status"]
        frac = lambda m: float(2 * flux[m].sum() / tot) if tot else 0.0
        ax = self.axisymmetric() and self.cfg.n_phase
        return dict(
            volume=V, volume_cm3=V * R3, EM=EM, Lx=Lx,
            logLx=math.log10(Lx) if Lx > 0 else None,
            Lx_Lbol=Lx / self.d["L_bol"], lam=self.lam,
            flux=dict(total=tot * self.d["R_cm"] ** 2,
                      bright=frac(conf),
                      dark_closed=frac((st == 1) & ~conf),
                      open=frac(st == 2),
                      blown=frac(st == 3),
                      unresolved=frac(st == 4)),
            r_max=self._r_max(fx, fy, fz, tr, conf),
            lightcurve=dict(phase=self.observers()[3] / (2 * math.pi), Lx=Lvis,
                            modulation=float((Lvis.max() - Lvis.min()) / Lvis.mean())
                            if Lvis.size and Lvis.mean() > 0 else 0.0,
                            flat=bool(ax)),
            grid=dict(n_theta=self.n_theta, n_phi=self.n_phi, lines=int(fx.size)),
        )

    def _r_max(self, x, y, z, tr, conf):
        """Rough radial extent of the bright corona: largest r over a few
        confined lines (apex sampling is too costly over all lines)."""
        if not conf.any():
            return 1.0
        # the line with the largest volume per unit flux reaches furthest out
        j = np.flatnonzero(conf)
        sel = j[np.argsort(tr["V"][j])[-8:]]
        t2 = self.trace(x[sel], y[sel], z[sel], record=True, vis=False)
        return float(max(np.sqrt(px * px + py * py + pz * pz).max() for _, px, py, pz in t2["paths"]))

    # ---- lines for drawing ----------------------------------------------------
    def lines(self, n_theta=None, n_phi=None, max_pts=50):
        lm = self.f.l_max
        nt = n_theta or int(10 + 5 * lm)
        nphi = n_phi or (1 if self.axisymmetric() else 14)
        x, y, z, _ = self.footpoints(nt, nphi)
        br = self.f.br_surface(x, y, z)
        pos = br > 0
        x, y, z = x[pos], y[pos], z[pos]
        tr = self.trace(x, y, z, record=True, vis=False)
        A, logbeta, conf = self.classify(x, y, z, tr)
        kT2 = 2 * C.k_B * self.star.t_corona
        per = [[] for _ in range(x.size)]
        for idx, px, py, pz in tr["paths"]:
            for k, i in enumerate(idx):
                per[i].append((px[k], py[k], pz[k]))
        res = []
        for i, pts in enumerate(per):
            st = int(tr["status"][i])
            kind = "bright" if conf[i] else ("open" if st == 2 else "dark")
            step = max(1, len(pts) // max_pts)
            pts = pts[::step] + ([pts[-1]] if (len(pts) - 1) % step else [])
            P = np.array(pts)
            res.append(dict(kind=kind, x=P[:, 0], y=P[:, 1], z=P[:, 2],
                            logn0=math.log10(A[i] / kT2) if conf[i] else None,
                            beta=float(math.exp(min(50.0, logbeta[i]))) if st == 1 else None))
        return res

    def warnings(self):
        w = []
        if self.d["r_corot"] <= 1.0:
            w.append(f"Rotation is faster than break-up (P_break = {self.d['p_break_d']:.2f} d): "
                     "corotation lies inside the star, so this star could not exist.")
        elif self.d["r_corot"] < 2.0:
            w.append(f"Corotation radius {self.d['r_corot']:.2f} R* lies in the corona: "
                     "centrifugal stripping is active.")
        if not self.star.dynamo:
            w.append("No convective dynamo expected for this star; the model does not really apply.")
        return w

    def surface(self, nt=37, nphi=49):
        th = np.linspace(0, math.pi, nt)
        ph = np.linspace(0, 2 * math.pi, nphi)
        TH, PH = np.meshgrid(th, ph, indexing="ij")
        x, y, z = np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)
        br = self.f.br_surface(x.ravel(), y.ravel(), z.ravel()).reshape(x.shape)
        return dict(x=x, y=y, z=z, br=br)


def default_config(star: Star, l: int, tilt=0.0):
    return Config(components=[Component(l=l, b=star.b_pole, tilt=tilt)])
