"""The extended (3D, multi-component) model.

It traces field lines numerically and integrates flux tubes, a method
independent of corrected.py's flux-function grid, so agreement in the
aligned single-multipole case checks both.
"""
import math
import numpy as np
import pytest
from mmosc import corrected, extended as E
from mmosc.stars import THESIS_STAR as S


def solve(star=S, comps=({"l": 1},), **kw):
    comps = [E.Component(**{"b": star.b_pole, **c}) for c in comps]
    return E.Model(star, E.Config(components=comps, **kw)).solve()


@pytest.mark.parametrize("l", [1, 2, 3, 5, 10])
def test_aligned_matches_corrected(l):
    I = corrected.Model(S, l).integrals()
    R = solve(comps=[{"l": l}])
    assert abs(R["logLx"] - I["logLx"]) < 0.01
    assert abs(R["volume"] - I["volume"]) / I["volume"] < 0.02


def test_outer_loop_reaches_corrected_rm():
    for l in (1, 3):
        rm = corrected.Model(S, l).rm.max()
        assert abs(solve(comps=[{"l": l}])["r_max"] - rm) < 0.03


def test_field_matches_thesis_components():
    f = E.Field([E.Component(l=3, b=1000.0)])
    r, th = 1.7, 0.6
    x, z = r * math.sin(th), r * math.cos(th)
    Bx, By, Bz = f(np.array([x]), np.array([0.0]), np.array([z]))
    Br = (Bx * x + Bz * z) / r
    Bt = (Bx * math.cos(th) - Bz * math.sin(th))
    mu = math.cos(th)
    P = 0.5 * (5 * mu ** 3 - 3 * mu)
    dP = 0.5 * (15 * mu ** 2 - 3)
    assert Br[0] == pytest.approx(1000 * r ** -5 * P, rel=1e-12)            # eq. (14)
    assert Bt[0] == pytest.approx(1000 / 4 * r ** -5 * math.sin(th) * dP, rel=1e-12)  # eq. (15)


def test_tilted_field_is_rotated_field():
    a = E.Field([E.Component(l=2, b=1.0, tilt=90.0)])     # axis along +x
    b = E.Field([E.Component(l=2, b=1.0)])
    p = np.array([0.3, 1.2, -0.7])
    Bx, By, Bz = a(p[[2]], p[[1]], -p[[0]])               # rotate the point, not the field
    Cx, Cy, Cz = b(p[[0]], p[[1]], p[[2]])
    # rotation about y by +90 deg maps z->x: (x, y, z) -> (z, y, -x)
    assert np.allclose([Bx[0], By[0], Bz[0]], [Cz[0], Cy[0], -Cx[0]], rtol=1e-12)


def test_source_surface_field_is_radial_there():
    f = E.Field([E.Component(l=1, b=1.0), E.Component(l=3, b=0.5, tilt=30)], r_ss=2.5)
    rng = np.random.default_rng(1)
    v = rng.normal(size=(3, 50))
    v *= 2.5 / np.linalg.norm(v, axis=0)
    B = np.array(f(*v))
    Br = (B * v).sum(axis=0) / 2.5
    Bt = np.linalg.norm(np.cross(B.T, v.T / 2.5), axis=1)      # |B x r_hat|
    assert np.max(Bt) < 1e-12 * np.max(np.abs(Br))
    # polar normalisation is kept: B_r(R*, pole) = b
    g = E.Field([E.Component(l=2, b=7.0)], r_ss=3.0)
    assert g.br_surface(np.zeros(1), np.zeros(1), np.ones(1))[0] == pytest.approx(7.0)


def test_tilt_does_not_matter_without_rotation():
    slow = S.with_(p_rot=1e5)
    base = solve(slow, [{"l": 1}])
    for tilt in (30, 75):
        R = solve(slow, [{"l": 1, "tilt": tilt}])
        assert abs(R["logLx"] - base["logLx"]) < 0.02


def test_source_surface_opens_flux_and_cuts_emission():
    free = solve(comps=[{"l": 1}])
    out = [solve(comps=[{"l": 1}], r_ss=r) for r in (5.0, 3.0, 2.0)]
    assert free["flux"]["open"] == 0.0
    opens = [o["flux"]["open"] for o in out]
    lx = [o["Lx"] for o in out]
    assert opens == sorted(opens) and opens[-1] > 0.5
    assert lx == sorted(lx, reverse=True) and lx[0] < free["Lx"]
    assert all(o["r_max"] < r for o, r in zip(out, (5.0, 3.0, 2.0)))


def test_fast_rotation_strips_the_corona():
    # break-up for the thesis star is 0.463 d; stay above it
    vols = [solve(S.with_(p_rot=p), [{"l": 1}])["volume"] for p in (5.0, 1.0, 0.6)]
    assert vols[0] > vols[1] > vols[2]
    assert vols[2] < 0.75 * vols[0]


def test_break_up_warning():
    m = E.Model(S.with_(p_rot=0.4), E.default_config(S, 1))
    assert m.d["p_break_d"] == pytest.approx(0.463, abs=0.002)   # 2 pi sqrt(R^3 / GM)
    assert any("break-up" in w for w in m.warnings())


def test_light_curve():
    flat = solve(comps=[{"l": 1}])
    lc = flat["lightcurve"]
    assert lc["modulation"] == 0.0
    assert max(lc["Lx"]) <= flat["Lx"] * (1 + 1e-9)
    tilted = solve(comps=[{"l": 1, "tilt": 60}], inclination=70)
    lc = tilted["lightcurve"]
    assert 0.02 < lc["modulation"] < 0.6
    assert max(lc["Lx"]) <= tilted["Lx"] * (1 + 1e-9)
    # seen pole-on, a rotating star shows no modulation whatever its field
    pole_on = solve(comps=[{"l": 1, "tilt": 60}], inclination=0)
    assert pole_on["lightcurve"]["modulation"] < 1e-9


def test_rtv_loss_function():
    assert E.lambda_rtv(1e7) == pytest.approx(4.01e-23, rel=0.01)   # the thesis value
    for T in (2e4, 1e5, 1e6, 1e7, 3e7, 1e8):                         # continuity
        assert E.lambda_rtv(T * 0.999) == pytest.approx(E.lambda_rtv(T * 1.001), rel=0.05)
