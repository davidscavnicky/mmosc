"""Corrected model: the thesis physics with the code issues fixed.

Same assumptions as the thesis: an axisymmetric potential field of a single
multipole of order l, aligned with the rotation axis; an isothermal corona
in hydrostatic equilibrium along each field line (eq. 28); and a loop holds
plasma only while beta = P_gas/P_mag < 1 everywhere along it.

What differs from the 2022 code (see README):
  * cgs G, so Phi_g ~ 0.35 for the thesis star (gravity actually acts).
  * xi = r/R* and the exponent Phi_g (1/xi - 1) + Phi_c (x^2 - x*^2) as in eq. 28.
  * P_mag and P_gas are evaluated at each point (r, theta) of the field line,
    and beta < 1 is required along the whole loop, not only at the apex.
  * Field lines come from the exact flux function, not Euler steps:
        g(theta) / r^l = const,   g = (1 - cos^2 theta) P_l'(cos theta)
    (for l = 1 this is r = r_m sin^2 theta, eq. 18).
  * Volume and emission measure are integrated over the whole closed corona
    (each meridional loop sweeps a full torus, so no factor 2).
  * EM = integral of n_e^2 dV, n_e = p / (2 k_B T)  (eqs. 37-40), Lx = Lambda * EM.

Modelling choice (documented, open for discussion): a loop's base pressure
is p0 = K * <B^2> averaged over its two footpoints, and x*^2 is the mean of
sin^2 theta at the two footpoints. For loops symmetric about the equator the
two are equal, so this matters only for the off-equator loops of l >= 3.
"""
import math
import numpy as np
from .legendre import p_dp_vec, root_angles, derivative_root_angles
from .stars import Star, constants as C

R_OUT = 30.0          # largest apex radius searched, R*
N_LOOP = 400          # samples along one loop
N_TABLE = 3000        # samples per half-lobe for the footpoint inverse


def derived(star: Star):
    M = star.mass * C.M_sun
    R = star.radius * C.R_sun
    cs = math.sqrt(C.k_B * star.t_corona / (star.mu * C.m_H))
    omega = 2 * math.pi / (star.p_rot * C.day)
    phiG = C.G * M / (R * cs ** 2)
    phiC = 0.5 * (omega * R / cs) ** 2
    r_corot = (C.G * M / omega ** 2) ** (1 / 3) / R
    L_bol = 4 * math.pi * R ** 2 * C.sigma_SB * star.t_eff ** 4
    return dict(cs=cs, omega=omega, phiG=phiG, phiC=phiC, R_cm=R,
                r_corot=r_corot, L_bol=L_bol)


class Model:
    def __init__(self, star: Star, l: int):
        self.star, self.l = star, l
        self.d = derived(star)
        self.apex = np.array(root_angles(l))                      # B_r = 0
        bounds = [0.0] + derivative_root_angles(l) + [math.pi]    # B_theta = 0
        self.bounds = np.array(bounds)
        self.G = self.g(self.apex)                                # g at apex
        self._tables()
        self.rm = np.array([self._max_apex(j) for j in range(l)])

    # ---- field ----------------------------------------------------------
    def g(self, theta):
        x = np.cos(theta)
        _, dP = p_dp_vec(self.l, x)
        return (1 - x * x) * dP

    def B2(self, r, theta):
        l, B0 = self.l, self.star.b_pole
        x = np.cos(theta)
        P, dP = p_dp_vec(l, x)
        f = B0 * r ** (-(l + 2))
        Br = f * P
        Bt = f / (l + 1) * np.sin(theta) * dP
        return Br * Br + Bt * Bt

    def Br_surface(self, theta):
        P, _ = p_dp_vec(self.l, np.cos(theta))
        return self.star.b_pole * P

    # ---- footpoint inverse tables --------------------------------------
    def _tables(self):
        self.tabs = []
        for j in range(self.l):
            a, q, b = self.bounds[j], self.apex[j], self.bounds[j + 1]
            tA = np.linspace(a, q, N_TABLE)
            tB = np.linspace(q, b, N_TABLE)
            gA = np.abs(self.g(tA))
            gB = np.abs(self.g(tB))[::-1]
            # enforce monotonicity against round-off near the zeros
            self.tabs.append((np.maximum.accumulate(gA), tA,
                              np.maximum.accumulate(gB), tB[::-1]))

    def footpoints(self, j, absc):
        gA, tA, gB, tB = self.tabs[j]
        return np.interp(absc, gA, tA), np.interp(absc, gB, tB)

    # ---- hydrostatic pressure on a set of lines -------------------------
    def _base(self, th1, th2):
        p0 = self.star.K * 0.5 * (self.B2(1.0, th1) + self.B2(1.0, th2))
        xs2 = 0.5 * (np.sin(th1) ** 2 + np.sin(th2) ** 2)
        return p0, xs2

    def pressure(self, r, theta, p0, xs2):
        d = self.d
        x2 = (r * np.sin(theta)) ** 2
        return p0 * np.exp(d["phiG"] * (1 / r - 1) + d["phiC"] * (x2 - xs2))

    # ---- one loop ------------------------------------------------------
    def loop(self, j, r_apex, n=N_LOOP):
        """Sample the field line of lobe j with apex radius r_apex."""
        l, G = self.l, self.G[j]
        absc = abs(G) / r_apex ** l
        th1, th2 = self.footpoints(j, absc)
        # cosine spacing: dense near the footpoints where r changes fast
        s = 0.5 * (1 - np.cos(np.linspace(0, math.pi, n)))
        th = th1 + (th2 - th1) * s
        ratio = np.clip(np.abs(self.g(th)) / absc, 1.0, None)
        r = ratio ** (1 / l)
        p0, xs2 = self._base(th1, th2)
        pg = self.pressure(r, th, p0, xs2)
        pm = self.B2(r, th) / (8 * math.pi)
        return dict(theta=th, r=r, p_gas=pg, p_mag=pm, beta=pg / pm,
                    foot=(float(th1), float(th2)))

    def _max_apex(self, j):
        def h(ra):
            return float(np.max(self.loop(j, ra, 200)["beta"])) - 1.0
        lo, hi = 1.0 + 1e-6, R_OUT
        if h(lo) >= 0:
            return 1.0
        if h(hi) < 0:
            return R_OUT
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if h(mid) < 0:
                lo = mid
            else:
                hi = mid
        return lo

    # ---- whole-corona integrals ---------------------------------------
    def evaluate(self, r, theta):
        """Electron density n_e (cm^-3) at points (r, theta); NaN if open."""
        r = np.asarray(r, float)
        theta = np.asarray(theta, float)
        n = np.full(r.shape, np.nan)
        l = self.l
        gval = self.g(theta)
        j_idx = np.clip(np.searchsorted(self.bounds, theta) - 1, 0, l - 1)
        for j in range(l):
            m = (j_idx == j) & (r >= 1.0)
            if not m.any():
                continue
            G = self.G[j]
            ratio = np.where(gval[m] * G > 0, G / np.where(gval[m] == 0, np.inf, gval[m]), np.inf)
            with np.errstate(divide="ignore", invalid="ignore"):
                r_ap = r[m] * ratio ** (1 / l)
            closed = r_ap <= self.rm[j]
            if not closed.any():
                continue
            absc = np.abs(gval[m][closed]) / r[m][closed] ** l
            th1, th2 = self.footpoints(j, absc)
            p0, xs2 = self._base(th1, th2)
            p = self.pressure(r[m][closed], theta[m][closed], p0, xs2)
            sub = np.full(m.sum(), np.nan)
            sub[closed] = p / (2 * C.k_B * self.star.t_corona)
            n[m] = sub
        return n

    def integrals(self, n_r=240, n_t=480):
        rmax = max(1.0 + 1e-3, float(self.rm.max()))
        re = np.linspace(1.0, rmax, n_r + 1)
        te = np.linspace(0.0, math.pi, n_t + 1)
        rc, tc = 0.5 * (re[1:] + re[:-1]), 0.5 * (te[1:] + te[:-1])
        Rg, Tg = np.meshgrid(rc, tc, indexing="ij")
        dV = 2 * math.pi * Rg ** 2 * np.sin(Tg) * (re[1] - re[0]) * (te[1] - te[0])
        n = self.evaluate(Rg, Tg)
        closed = ~np.isnan(n)
        R3 = self.d["R_cm"] ** 3
        V = float(dV[closed].sum())                       # R*^3
        EM = float((n[closed] ** 2 * dV[closed]).sum() * R3)
        Lx = self.star.lam * EM
        return dict(volume=V, volume_cm3=V * R3, EM=EM, Lx=Lx,
                    logLx=math.log10(Lx) if Lx > 0 else None,
                    Lx_Lbol=Lx / self.d["L_bol"])

    def density_map(self, n=180):
        """log10 n_e on a Cartesian meridional grid (x >= 0) for heatmaps."""
        ext = float(min(R_OUT, max(1.2, self.rm.max()) * 1.05))
        xs = np.linspace(0, ext, n // 2)
        zs = np.linspace(-ext, ext, n)
        X, Z = np.meshgrid(xs, zs)
        r = np.hypot(X, Z)
        th = np.arctan2(X, Z)
        ne = self.evaluate(r, th)
        with np.errstate(divide="ignore", invalid="ignore"):
            logn = np.log10(ne)
        return dict(x=xs, z=zs, logn=logn)
