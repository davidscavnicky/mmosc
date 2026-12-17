"""The 2022 thesis model, exactly as published.

A clean, global-free rewrite of Appendix A (field lines, rm by bisection,
pressure plot) and Appendix B (averaged pressures, X-ray luminosity).
Same algorithm, same constants and the same quirks, so that with the thesis
star it reproduces Table 4.1, Table 6.1 and Fig. 8.1 (see tests/).
The quirks are labelled QUIRK-n and match README section 2.

Pure Python (math only) so it runs unchanged in Pyodide.
"""
import math
from .legendre import p_dp, root_angles
from .stars import Star, THESIS_STAR

# Constants exactly as the 2022 scripts used them
G_SCIPY_SI = 6.6743e-11           # scipy.constants.G  (QUIRK-1: SI, mixed with cgs)
AMU_KG = 1.66053906892e-27        # scipy 'atomic mass unit-kilogram relationship'
MIUMH = AMU_KG * 1e-3             # "unit gram" as written (QUIRK-6)
K_B = 1.38e-16
M_EFF = 1e-24                     # Cs = sqrt(k T / 1e-24)
M_SUN, R_SUN = 1.989e33, 6.957e10
DS = 1e-2                         # Euler step
V_THESIS = [73.4090 * 2, 47.8754 * 2, 27.3317 * 2, 18.70 * 2, 13.99 * 2,
            11.00 * 2, 9.013 * 2, 7.67 * 2, 6.63 * 2, 5.85 * 2]


# --------------------------------------------------------------------------
def derived(star: Star):
    """phiG, phiC, Cs as computed by the thesis code."""
    stellar_mass = star.mass * M_SUN
    stellar_radius = star.radius * R_SUN
    Cs = math.sqrt(K_B * star.t_corona / M_EFF)
    omega = 2 * math.pi / (star.p_rot * 86400.0)
    phiG = (G_SCIPY_SI * stellar_mass) / (stellar_radius * Cs ** 2)
    phiC = 0.5 * ((omega * stellar_radius) / Cs) ** 2
    return dict(Cs=Cs, omega=omega, phiG=phiG, phiC=phiC,
                stellar_radius=stellar_radius,
                phiG_intended=phiG * 1e3)  # what cgs G would have given


def field(l, B0, r, theta):
    """MagneticMoments(): (B_r, B_theta, |B|), thesis normalisation."""
    x = math.cos(theta)
    P, dP = p_dp(l, x)
    f = B0 * (1 / r) ** (l + 2)
    Br = f * P
    Bt = f / (l + 1) * math.sqrt(max(0.0, 1 - x * x)) * dP   # = -lpmv(1,l,x)
    return Br, Bt, math.sqrt(Br * Br + Bt * Bt)


def bisect(f, a, b, xtol=2e-12, rtol=8.881784197001252e-16, maxiter=100):
    """Line-for-line port of scipy.optimize.bisect (C implementation)."""
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("f(a) and f(b) must have different signs")
    if fa == 0:
        return a
    if fb == 0:
        return b
    dm = b - a
    for _ in range(maxiter):
        dm *= 0.5
        xm = a + dm
        fm = f(xm)
        if fm * fa >= 0:
            a = xm
        if fm == 0 or abs(dm) < xtol + rtol * abs(xm):
            return xm
    raise RuntimeError("bisect did not converge")


def trace_half(l, B0, r, theta, sign, ds=DS, pressure=None):
    """_LOOPER(): Euler-trace one half of a field line until r <= 1.

    Returns (rs, thetas, pmag_list, last_pgas, foot_theta). `pressure(r)`
    mimics the in-loop CoronalPressures call (evaluated at the apex theta,
    QUIRK-3).
    """
    rs, ths, pm = [r], [theta], []
    last_gas = None
    while r > 1:
        Br, Bt, B = field(l, B0, r, theta)
        if pressure is not None:
            pmag, pgas = pressure(r)
            pm.append(pmag)
            last_gas = pgas
        dr = ds * Br / B
        dth = ds * Bt / (r * B)
        r, theta = r + sign * dr, theta + sign * dth
        rs.append(r)
        ths.append(theta)
    return rs[:-1], ths[:-1], pm, last_gas, theta


def _theta_star(l, foots):
    # CoronalPressures(): dipole uses the first footpoint, else the mean
    return foots[0] if l == 1 else sum(foots) / len(foots)


def _pressures_A(star, l, B0, phiG, R_cm, theta_apex, foots, r_lim=1.0):
    """CoronalPressures() of Appendix A (phiC omitted), as a closure of r.

    r_lim is limits[0]: R* during the bisection but rm afterwards, so the
    "footpoint" field of the final loop is taken at the apex radius (QUIRK-7).
    """
    _, _, B_star = field(l, B0, r_lim, _theta_star(l, foots))
    P_star = star.K * B_star ** 2

    def pressures(rm):
        _, _, B = field(l, B0, rm, theta_apex)
        P_mag = B ** 2 / (8 * math.pi)
        P_gas = P_star * math.exp(phiG * ((rm / R_cm) - 1) + 0)   # QUIRK-2
        return P_mag, P_gas
    return pressures


def _pressures_B(star, l, B0, phiG, phiC, R_cm, theta_apex, foots, r_lim=1.0):
    """CoronalPressures() of Appendix B (with the phiC*js term). QUIRK-7 as in A."""
    _, _, B_star = field(l, B0, r_lim, _theta_star(l, foots))
    P_star = star.K * B_star ** 2

    def pressures(rm):
        _, _, B = field(l, B0, rm, theta_apex)
        P_mag = B ** 2 / (8 * math.pi)
        theta0 = math.asin((1 / rm) ** 0.5)
        js = (rm / R_cm) * math.sin(theta0) - 1.0 * math.sin(theta_apex)
        P_gas = P_star * math.exp(phiG * ((rm / R_cm) - 1) + phiC * js)
        return P_mag, P_gas
    return pressures


def pappus_volume(xs, zs):
    """Volume (units R*^3) swept around z by the region between a loop and
    the stellar surface: 2*pi * integral of x dA (Pappus), polygon closed
    along the r = 1 arc."""
    t0 = math.atan2(xs[-1], zs[-1])
    t1 = math.atan2(xs[0], zs[0])
    n = 64
    arc = [(math.sin(t0 + (t1 - t0) * i / n), math.cos(t0 + (t1 - t0) * i / n))
           for i in range(1, n)]
    pts = list(zip(xs, zs)) + arc
    s = 0.0
    for (x0, z0), (x1, z1) in zip(pts, pts[1:] + pts[:1]):
        s += (x0 + x1) * (x0 * z1 - x1 * z0)
    return abs(2 * math.pi * s / 6.0)


def _full_line(l, B0, rm, theta_apex, ds, pressure=None):
    st = trace_half(l, B0, rm, theta_apex, +1, ds, pressure)
    nd = trace_half(l, B0, rm, theta_apex, -1, ds, pressure)
    return st, nd


# --------------------------------------------------------------------------
def appendix_a(star: Star = THESIS_STAR, l: int = 1, ds: float = DS):
    """Field lines and maximum radial extents for multipole order l."""
    d = derived(star)
    B0, R_cm, phiG = star.b_pole, d["stellar_radius"], d["phiG"]
    loops = []
    for q, th in enumerate(root_angles(l)):
        # trial loop from r = Rmax = 2 to get the footpoints
        st, nd = _full_line(l, B0, 2.0, th, ds)
        foots = [st[4], nd[4]]
        press = _pressures_A(star, l, B0, phiG, R_cm, th, foots)

        def f(rm):
            P_mag, P_gas = press(rm)
            return P_gas / P_mag - 1
        try:
            rm = bisect(f, 1, 4)
        except ValueError:
            loops.append(dict(q=q, theta_apex=th, rm=None,
                              error="no root of beta-1 in [1, 4] R*"))
            continue
        press = _pressures_A(star, l, B0, phiG, R_cm, th, foots, r_lim=rm)
        st, nd = _full_line(l, B0, rm, th, ds, press)
        # geometry: footpoint(+) ... apex ... footpoint(-)
        rs = st[0][::-1] + nd[0][1:]
        ts = st[1][::-1] + nd[1][1:]
        xs = [r * math.sin(t) for r, t in zip(rs, ts)]
        zs = [r * math.cos(t) for r, t in zip(rs, ts)]
        # the pressure arrays exactly as Appendix A plotted them (QUIRK-4)
        R_pub = sorted(st[0]) + nd[0]
        Pmag_pub = st[2][::-1] + nd[2]
        Pgas_pub = st[2] + sorted(nd[2])[::-1]
        loops.append(dict(
            q=q, theta_apex=th, rm=rm, foots_trial=foots,
            x=xs, z=zs, r=rs, theta=ts,
            volume=pappus_volume(xs, zs),
            published=dict(r=R_pub, p_mag=Pmag_pub, p_gas=Pgas_pub)))
    return dict(l=l, derived=d, loops=loops)


def appendix_b(star: Star = THESIS_STAR, max_l: int = 10, ds: float = DS,
               volumes=None):
    """Summed loop-averaged pressures and log Lx for l = 1..max_l.

    QUIRK-5: as in the script, the bisection always uses l = 10 and the start
    angles are the P_10 roots for every l.
    """
    d = derived(star)
    B0, R_cm, phiG, phiC = star.b_pole, d["stellar_radius"], d["phiG"], d["phiC"]
    th10 = root_angles(max_l)
    theta_mean10 = sum(th10) / len(th10)
    _, _, B_star10 = field(max_l, B0, 1.0, theta_mean10)
    P_star10 = star.K * B_star10 ** 2

    # rm per start angle (independent of l because of QUIRK-5)
    rms = []
    for th in th10:
        def f(rm, th=th):
            _, _, B = field(max_l, B0, rm, th)
            P_mag = B ** 2 / (8 * math.pi)
            theta0 = math.asin((1 / rm) ** 0.5)
            js = (rm / R_cm) * math.sin(theta0) - math.sin(th)
            P_gas = P_star10 * math.exp(phiG * ((rm / R_cm) - 1) + phiC * js)
            return P_gas / P_mag - 1
        try:
            rms.append(bisect(f, 1, 4))
        except ValueError:
            rms.append(None)

    pressures_per_l = []
    for L in range(1, max_l + 1):
        gas = []
        for q in range(L):
            th, rm = th10[q], rms[q]
            if rm is None:
                continue
            st, nd = _full_line(L, B0, 2.0, th, ds)
            foots = [st[4], nd[4]]
            press = _pressures_B(star, L, B0, phiG, phiC, R_cm, th, foots, r_lim=rm)
            st, nd = _full_line(L, B0, rm, th, ds, press)
            st_gas = st[2] + ([st[3]] if st[3] is not None else [])
            nd_gas = nd[2] + ([nd[3]] if nd[3] is not None else [])
            P_gas = st_gas + nd_gas[::-1]
            PGas = P_gas[1:-1]
            if PGas:
                p = sum(PGas) / len(PGas)
                gas += [p, p]
        pressures_per_l.append(sum(gas))

    V = volumes if volumes is not None else V_THESIS
    lam, k, T = star.lam, K_B, star.t_corona
    logLx = []
    for i in range(max_l):
        VperL = int(V[i]) * MIUMH ** (-1) * R_cm ** 3                 # QUIRK-6
        EM = (1 / 4 * (k * T) ** 2) * pressures_per_l[i] ** 2 * VperL  # QUIRK-6
        Lx = EM * lam
        logLx.append(math.log10(Lx) if Lx > 0 else None)
    return dict(pressure_sum=pressures_per_l, logLx=logLx, rm_l10=rms,
                volumes=list(V), derived=d)
