"""Stellar parameters and presets.

Fixed physical constants live in `constants`; everything a user may change
per star lives in `Star`. Presets are illustrative typical values, not fits
to specific stars (except the thesis T Tauri set, which is exact).
"""
from dataclasses import dataclass, asdict, replace


class constants:
    G = 6.674e-8            # cm^3 g^-1 s^-2
    k_B = 1.380649e-16      # erg K^-1
    m_H = 1.6735575e-24     # g
    sigma_SB = 5.670374e-5  # erg cm^-2 s^-1 K^-4
    M_sun = 1.989e33        # g   (thesis value)
    R_sun = 6.957e10        # cm  (thesis value)
    L_sun = 3.828e33        # erg s^-1
    day = 86400.0           # s


@dataclass(frozen=True)
class Star:
    name: str = "T Tauri (thesis)"
    mass: float = 0.5           # M_sun
    radius: float = 2.0         # R_sun
    t_eff: float = 4000.0       # K, photosphere (only for L_bol)
    t_corona: float = 1.0e7     # K, isothermal corona
    p_rot: float = 5.0          # days
    b_pole: float = 1000.0      # G, field strength at the pole, r = R*
    K: float = 1.0e-5           # footpoint pressure p0 = K B^2
    mu: float = 0.6             # mean molecular weight
    lam: float = 4.01e-23       # radiative loss Lambda(T), erg cm^3 s^-1
    dynamo: bool = True         # convective dynamo expected?
    note: str = ""

    def to_dict(self):
        return asdict(self)

    def with_(self, **kw):
        return replace(self, **kw)


THESIS_STAR = Star(
    note="Exact parameter set of the 2022 thesis (section 7.3).")

PRESETS = {
    "ttauri": THESIS_STAR,
    "sun": Star(
        name="Sun (G2V)", mass=1.0, radius=1.0, t_eff=5772, t_corona=2.0e6,
        p_rot=25.4, b_pole=5.0, K=3e-3, lam=1.0e-22,
        note="Quiet-Sun-like corona, ~1 Rsun, slow rotator, weak large-scale field."),
    "young_sun": Star(
        name="Young Sun (G, ~100 Myr)", mass=1.0, radius=0.9, t_eff=5700,
        t_corona=6.0e6, p_rot=1.0, b_pole=200.0, K=1e-4, lam=2.5e-23,
        note="Rapidly rotating zero-age main-sequence solar analogue."),
    "f_star": Star(
        name="F star (F5V)", mass=1.3, radius=1.4, t_eff=6500, t_corona=3.0e6,
        p_rot=3.0, b_pole=10.0, K=1e-3, lam=4.0e-23,
        note="Thin convective envelope, weaker dynamo."),
    "k_dwarf": Star(
        name="K dwarf (K2V)", mass=0.8, radius=0.75, t_eff=5000,
        t_corona=3.0e6, p_rot=12.0, b_pole=50.0, K=1e-4, lam=4.0e-23,
        note="Moderately active main-sequence K star."),
    "m_dwarf": Star(
        name="Active M dwarf (M4V)", mass=0.2, radius=0.25, t_eff=3200,
        t_corona=5.0e6, p_rot=1.0, b_pole=1000.0, K=1e-5, lam=2.5e-23,
        note="Fully convective, strong kG large-scale dipolar fields are common."),
    "a_star": Star(
        name="A star (A0V)", mass=2.5, radius=2.0, t_eff=9600,
        t_corona=1.0e6, p_rot=1.0, b_pole=1.0, K=1e-3, lam=1.0e-22,
        dynamo=False,
        note="Radiative envelope: no convective dynamo, so this model does not "
             "really apply (see thesis conclusion on 2-7 Msun stars)."),
}
