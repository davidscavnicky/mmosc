"""The thesis2022 engine must reproduce the published numbers exactly."""
import math
import pytest
from mmosc import thesis2022 as t
from mmosc.legendre import root_angles, p_dp

# Table 4.1
TABLE_4_1 = {
    1: [3.416],
    2: [2.786, 2.786],
    3: [2.248, 2.291, 2.248],
    4: [1.953, 1.994, 1.994, 1.953],
    5: [1.768, 1.806, 1.807, 1.806, 1.768],
    6: [1.643, 1.677, 1.679, 1.679, 1.677, 1.643],
    7: [1.552, 1.583, 1.585, 1.585, 1.585, 1.583, 1.552],
    8: [1.484, 1.512, 1.513, 1.514, 1.514, 1.513, 1.512, 1.484],
    9: [1.431, 1.456, 1.457, 1.457, 1.458, 1.457, 1.457, 1.456, 1.431],
    10: [1.388, 1.411, 1.412, 1.412, 1.413, 1.413, 1.412, 1.412, 1.411, 1.388],
}
# Table 6.1, gas pressure column
TABLE_6_1_GAS = [399.705, 7451.685, 10733.555, 9576.888, 9289.418, 8145.325,
                 6719.182, 6119.5, 6185.448, 6805.532]
# Fig 8.1 (read from the original script's output, matches the plot)
FIG_8_1 = [29.859, 32.213, 32.285, 32.022, 31.858, 31.655, 31.401, 31.24,
           31.188, 31.198]


@pytest.mark.parametrize("l", range(1, 11))
def test_table_4_1(l):
    rms = [lp["rm"] for lp in t.appendix_a(l=l)["loops"]]
    # The table is truncated to 3 d.p. in places, rounded in others.
    for got, want in zip(rms, TABLE_4_1[l]):
        assert abs(got - want) < 1.0e-3


def test_table_6_1_and_fig_8_1():
    b = t.appendix_b()
    for got, want in zip(b["pressure_sum"], TABLE_6_1_GAS):
        assert abs(got - want) < 1.0e-3            # rounding of the table
    for got, want in zip(b["logLx"], FIG_8_1):
        assert abs(got - want) < 1.0e-3


def test_volumes_match_table_7_1_within_euler_error():
    # Table 7.1 = sum of loop volumes per l (supervisor's code).
    table = [73.409, 47.8754, 27.3317, 18.70, 13.99, 11.00, 9.013, 7.67, 6.63, 5.85]
    for l, want in enumerate(table, start=1):
        got = sum(lp["volume"] for lp in t.appendix_a(l=l)["loops"])
        assert abs(got - want) / want < 0.02


def test_dipole_euler_matches_analytic_r_equals_rm_sin2():
    a = t.appendix_a(l=1)["loops"][0]
    rm = a["rm"]
    err = max(abs(r - rm * math.sin(th) ** 2) for r, th in zip(a["r"], a["theta"]))
    assert err < 5e-3                               # Euler, h = 1e-2


def test_legendre():
    for l in range(1, 11):
        for th in root_angles(l):
            assert abs(p_dp(l, math.cos(th))[0]) < 1e-12
    assert abs(p_dp(3, 0.3)[0] - 0.5 * (5 * 0.027 - 0.9)) < 1e-15
