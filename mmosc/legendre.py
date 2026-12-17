"""Legendre polynomials P_l and derivatives P_l', pure Python (no SciPy).

The thesis used scipy.special.eval_legendre / lpmv / legendre+np.roots.
These replacements agree to ~1e-15 and let the package run in Pyodide
with nothing but the standard library (and NumPy for the vector versions).
"""
import math


def p_dp(l, x):
    """Return (P_l(x), P_l'(x)) by the three-term recurrence."""
    if l == 0:
        return 1.0, 0.0
    p0, p1 = 1.0, x
    d0, d1 = 0.0, 1.0
    for n in range(1, l):
        p2 = ((2 * n + 1) * x * p1 - n * p0) / (n + 1)
        d2 = d0 + (2 * n + 1) * p1          # P'_{n+1} = P'_{n-1} + (2n+1) P_n
        p0, p1, d0, d1 = p1, p2, d1, d2
    return p1, d1


def p_dp_vec(l, x):
    """Vectorised (NumPy) version of p_dp."""
    import numpy as np
    x = np.asarray(x, dtype=float)
    if l == 0:
        return np.ones_like(x), np.zeros_like(x)
    p0, p1 = np.ones_like(x), x.copy()
    d0, d1 = np.zeros_like(x), np.ones_like(x)
    for n in range(1, l):
        p2 = ((2 * n + 1) * x * p1 - n * p0) / (n + 1)
        d2 = d0 + (2 * n + 1) * p1
        p0, p1, d0, d1 = p1, p2, d1, d2
    return p1, d1


def _newton_roots(f_df, l, guesses):
    roots = []
    for x in guesses:
        for _ in range(100):
            f, df = f_df(x)
            dx = f / df
            x -= dx
            if abs(dx) < 1e-16:
                break
        roots.append(x)
    return roots


def root_angles(l):
    """Colatitudes theta (ascending) where P_l(cos theta) = 0.

    These are the loop-apex angles (B_r = 0). Equivalent to the thesis'
    np.sort(list(map(acos, np.roots(scipy.special.legendre(l))))).
    """
    guesses = [math.cos(math.pi * (i + 0.75) / (l + 0.5)) for i in range(l)]
    xs = _newton_roots(lambda x: p_dp(l, x), l, guesses)
    return sorted(math.acos(max(-1.0, min(1.0, x))) for x in xs)


def derivative_root_angles(l):
    """Colatitudes (ascending) where P_l'(cos theta) = 0 (B_theta = 0).

    Together with the poles these bound the l loop "lobes".
    Roots of P_l' interlace those of P_l, so bracket + bisect between them.
    """
    if l < 2:
        return []
    xr = sorted(math.cos(t) for t in root_angles(l))       # ascending x
    out = []
    for a, b in zip(xr[:-1], xr[1:]):
        fa = p_dp(l, a)[1]
        for _ in range(200):
            m = 0.5 * (a + b)
            fm = p_dp(l, m)[1]
            if (fm > 0) == (fa > 0):
                a, fa = m, fm
            else:
                b = m
            if b - a < 1e-16:
                break
        out.append(math.acos(0.5 * (a + b)))
    return sorted(out)
