#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Apr 21 12:43:36 2022

@author: davidscavnicky

Faithful Python 3.12 port of Appendix A of
"Multipolar models of stellar coronae" (MA40001, 2021-2022).

The logic is kept line-for-line as printed in the thesis. Every change
made only so it runs on Python 3.12 / NumPy 2.x / SciPy 1.18 is marked
with "# PORT:". Nothing marked "# PORT:" changes the numbers.

Usage:  python appendix_a_multipoles.py [l] [--pressures] [--outdir DIR]
"""

# FULL Script printing maximum radial extends calculated with bisection method
import sys, os                                   # PORT: CLI args instead of editing "l = 1"
import numpy as np
import scipy as sci
import scipy.special, scipy.optimize, scipy.constants  # PORT: explicit submodule imports
import matplotlib
matplotlib.use("Agg")                            # PORT: headless backend (was interactive pylab)
import matplotlib.pyplot as plt                  # PORT: was "import pylab as plt" (pylab deprecated)
import math
from matplotlib.ticker import FormatStrFormatter
import seaborn as sns
sns.color_palette("mako")


def CoronalPressures(rm, B_dip, phiG, phiC, K, l, stellar_radius, limits, Pfoots):
    r_lim = limits[0]
    r_theta = limits[1]
    # average value of footpoints for a dipole if take
    # np.mean(footpoints) == Pi/2 .: ftheta = 0 in Magnetic moments (0)
    if l != 1:
        theta_star = np.mean(Pfoots)
    else:
        theta_star = Pfoots[0]
    # PORT: NumPy >= 2.x refuses math.sqrt() on a 1-element array (NumPy 1.x
    #       silently unwrapped it). For l = 1 Pfoots[0] is array([pi/2]) on the
    #       first call. Unwrap it explicitly; the value is identical.
    theta_star = np.squeeze(theta_star)[()]

    #<----- corresponds to gas pressure
    B_r, B_theta, B_star = MagneticMoments(r_lim, theta_star, B_dip, l)
    #-----> to magnetic pressure
    B_r, B_theta, B = MagneticMoments(rm, r_theta, B_dip, l)

    P_mag = B**2/(8*np.pi)
    P_star = K*B_star**2
    # the Phi_c term omitted
    P_gas = P_star*np.exp(phiG*((Xi(rm, stellar_radius)) - 1) + 0)
    return P_mag, P_gas

def facos(x):
    return math.acos(x)

def PMag(B):
    return B**2/(8*np.pi)

def Xi(r, Rmax):
    return r/Rmax

# Bisection
# ------------------------
def frm(rm):

    function = _frm(
        rm, B_dip, phiG, phiC, K, l, stellar_radius, limits, footpoints)
    return function

def _frm(rm, B_dip, phiG, phiC, K, l, stellar_radius, limits, footpoints):

    P_mag, P_gas = CoronalPressures(
        rm, B_dip, phiG, phiC, K, l, stellar_radius, limits, footpoints)

    beta = P_gas/P_mag
    value = beta - 1
    return value

def MagneticMoments(rm, Initial_theta, B_dip, l):
    # CHANGE OF POLE
    ftheta = np.cos(Initial_theta)
    B_r = B_dip*(1/rm)**(l+2)*sci.special.eval_legendre(l, ftheta)
    # P_l1 = np.cos(sci.special.legendre(l))
    P_l1 = -1*sci.special.lpmv(1, l, ftheta)
    B_theta = B_dip/(l+1)*(1/rm)**(l+2)*P_l1
    B = math.sqrt(B_r**2+B_theta**2)
    return B_r, B_theta, B;

def Method(ds, B_r, B_theta, B, r):
    dr = ds*B_r/B
    dtheta = ds*B_theta/(r*B)
    return dr, dtheta;

def Updater(r, dr, R_star, theta, dtheta):
    R = r + R_star*dr
    Theta = theta + R_star*dtheta
    return R, Theta;

def _LOOPER(B_dip, r, R_star, ds, Initial_theta, l, Pfoots):
    Rs = np.array(r)
    Thetas = np.array(Initial_theta)
    P_magArray = []
    P_gasArray = P_magArray
    while r > 1:
    # Calculations
        B_r, B_theta, B = MagneticMoments(r, Initial_theta, B_dip, l)

        P_mag, P_gas = CoronalPressures(
            r, B_dip, phiG, phiC, K, l, stellar_radius, limits, Pfoots)

        P_magArray = np.append(P_magArray, P_mag)
        P_gasArray = np.append(P_magArray, P_gas)
        dr, dtheta = Method(ds, B_r, B_theta, B, r)

    # Update r
        Updated_R, Updated_Theta = Updater(
            r, dr, R_star, Initial_theta, dtheta)

    # New_position = [Updated_R, Updated_Theta] def()???

        Rs = np.append(Rs, Updated_R)
        Thetas = np.append(Thetas, Updated_Theta)
    # update r and theta in order to loop over
        r, Initial_theta = Updated_R, Updated_Theta

    else:
        # substraction of the last position that broke the loop
        One_sided_positions = [Thetas[:-1], Rs[:-1]]
        P = [P_magArray, P_gasArray[:-1]]
        footpoints = [Initial_theta];
        print('...')
    return P, footpoints, One_sided_positions

def LOOPER(B_dip, r, R_star, ds, Initial_theta, l, Pfoots):
    Org_theta = Initial_theta
    Org_r = r

    # +R_star decides direction -+ dr, dtheta
    st_P, st_foots, st_sided_positions = _LOOPER(
        B_dip, r, +R_star, ds, Initial_theta, l, Pfoots)
    # footpoints = Initial_theta

    # resetting initials
    Initial_theta = Org_theta
    r = Org_r

    # -R_star decides direction -+ dr, dtheta
    # PORT: line was cut off at the page margin in the PDF; the hidden tail is
    #       ", l, Pfoots)" exactly as in the +R_star call above and in Appendix B.
    nd_P, nd_foots, nd_sided_positions = _LOOPER(B_dip, r, -R_star, ds, Initial_theta, l, Pfoots)

    P_mag = np.append(st_P[0][::-1], nd_P[0])

    second_part = np.sort(nd_P[1])[::-1]
    P_gas = np.append(st_P[1], second_part)

    footpoints = [st_foots, nd_foots]

    T = np.append(nd_sided_positions[0], st_sided_positions[0])
    R = np.append(np.sort(st_sided_positions[1]), nd_sided_positions[1])

    T = np.sort(T)
    PositionsFieldLine = T, R
    Pressures = P_mag, P_gas
    return Pressures, footpoints, PositionsFieldLine

# constants
# ------------------------
solar_mass = 1.989E33
solar_radius = 6.957E10
stellar_mass = solar_mass/2
stellar_radius = 2*solar_radius
# unit gram
miumh = sci.constants.physical_constants[
    'atomic mass unit-kilogram relationship'][0] * 10**-3
coronal_temp = 1E7

# 5 days
P_rot = 432000

# proportionality constant
K = 1E-5
k = 1.38E-16
Cs = math.sqrt(k*coronal_temp/(1E-24))
omega = (2*np.pi)/P_rot
phiG = (sci.constants.G * stellar_mass) / (stellar_radius * Cs**2)
phiC = 0.5*((omega*stellar_radius)/Cs)**2
# ------------------------

# lagrange polynomial array for arr_Poly
max_l = 10
num_l = max_l + 1
arr_Poly = []
# i = 0, l = 1, i = 9, l =10
for i in range(1, num_l):
    LPoly = sci.special.legendre(i)
    # print(LPoly)
    LPolyR = np.roots(LPoly)
    # LPolyf = f(LPolyR)
    LPolyf = list(map(facos, LPolyR))
    # print(LPolyf)
    arr_Poly.insert(i, LPolyf)
# ------------------------

# CHANGE l number here to change the plot!!!
l = 1
# PORT: CLI overrides so all ten plots can be produced without editing the file
_args = [a for a in sys.argv[1:] if not a.startswith("--")]
if _args:
    l = int(_args[0])
_outdir = sys.argv[sys.argv.index("--outdir") + 1] if "--outdir" in sys.argv else "."
if "--outdir" in sys.argv:
    _args = [a for a in _args if a != _outdir]
_pressures = "--pressures" in sys.argv

step = 1e-2;
ds = step;
R_star = 1
Rmax = 2*R_star

Initial_theta = np.sort(arr_Poly[l-1])
## (r, theta, fi(constant)) -{POLAR}
# averaged strength of the magnetic field
# around equator is of order of few KG
B_dip = 1000;

footpoints = [Initial_theta, Initial_theta]
Bfield = []
roots = []
Pfoots = footpoints

_names = {1: "Dipole", 2: "Quadrupole", 3: "Octupole", 4: "Hexadecapole"}  # PORT: thesis edited the title by hand

if not _pressures:
    ## uncomment/comment out this part for schematic illustations of mulitpoles
    ## ------------------------------------------------------------------------
    fig, ax = plt.subplots()
    circle1 = plt.Circle(
        (0.0, 0.0), 2, transform=ax.transData._b, color="grey", alpha=0.1)  # PORT: ".b" in PDF is "._b"
    circle = plt.Circle(
        (0.0, 0.0), 1, transform=ax.transData._b, color="goldenrod", alpha=0.35)
    ax.add_artist(circle)
    ax.add_artist(circle1)

    for q in range(l):
        global limits
        limits = [R_star, Initial_theta[q]]

        # footpoints values for bisection, value 2 (Rmax) is a trial
        Root = Rmax
        P, foot, FieldLine = LOOPER(
            B_dip, Root, R_star, ds, Initial_theta[q], l, Pfoots)

        # correct footpoints (theta values)
        footpoints = []
        footpoints = np.append(foot, footpoints)

        # finding root BISECTION
        # limits of B in bisection methods
        Root = sci.optimize.bisect(frm, 1, 4)
        limits = [Root, Initial_theta[q]]
        print(Root)
        roots = np.append(Root, roots)

        Ploop, foot, FieldLine = LOOPER(
            B_dip, Root, R_star, ds, Initial_theta[q], l, footpoints)

        z = FieldLine[1]*np.cos(FieldLine[0]);
        x = FieldLine[1]*np.sin(FieldLine[0]);
        # projecting by assymetry
        X = -x
        palette = sns.color_palette("mako")
        ax.plot(X, z, x, z)
    ax.set_title(_names.get(l, f"l = {l}"), fontsize=17)
    plt.gca().set_aspect('equal')
    plt.xlabel('x', fontsize=14)
    plt.ylabel('z', loc='center', fontsize=14, rotation=0)
    resolution_value = 400
    plt.savefig(os.path.join(_outdir, f'multipole_l{l}.png'), format='png', dpi=resolution_value)
    # plt.show()                                   # PORT: headless
    print(roots)

else:
    ## uncomment this part for magnetic vs gas pressure plots of specific l
    ## ------------------------------------------------------------------------
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, sharex=True, sharey=True)
    fig.suptitle('Pressure gradients along dipole loop', fontsize=14)
    for q in range(l):
        # global limits      # PORT: module-level no-op; a 2nd copy in the same file is a SyntaxError
        limits = [R_star, Initial_theta[q]]

        # footpoints values for bisection, value 2 (Rmax) is a trial
        Root = Rmax
        P, foot, FieldLine = LOOPER(
            B_dip, Root, R_star, ds, Initial_theta[q], l, Pfoots)

        # correct footpoints (theta values)
        footpoints = []
        footpoints = np.append(foot, footpoints)

        # finding root BISECTION
        # limits of B in bisection methods
        Root = sci.optimize.bisect(frm, 1, 4)
        limits = [Root, Initial_theta[q]]
        print(Root)
        roots = np.append(Root, roots)
        Ploop, foot, FieldLine = LOOPER(
            B_dip, Root, R_star, ds, Initial_theta[q], l, footpoints)

        z = FieldLine[1]*np.cos(FieldLine[0]);
        x = FieldLine[1]*np.sin(FieldLine[0]);
        R = FieldLine[1]
        Pmag = Ploop[0]
        PGas = Ploop[1]
    # print(roots)
    ax1.plot(R, Pmag, label="Magnetic pressure", color='b', )
    ax2.plot(R, PGas, label="Gas pressure", color='r')
    ax3.plot(R, Pmag, label="Magnetic pressure", color='b', linestyle=":")
    ax3.plot(R, PGas, label="Gas pressure", color='r', linestyle=":")
    ax1.legend()
    ax2.legend()
    ax1.set_xlim(min(R)-0.1, max(R)+0.1)
    ax1.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    ax1.ticklabel_format(axis="x", style="plain")
    ax1.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    plt.xlabel('$r/R_*$', fontsize=11)
    fig.text(
        0.04, 0.5, '$dyne/cm^2$', va='center', rotation='vertical', fontsize=11)
    resolution_value = 400
    plt.savefig(
        os.path.join(_outdir, f'PressureGradients_l{l}.png'), format='png', dpi=resolution_value)
    # plt.show()                                   # PORT: headless
