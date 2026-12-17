#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Feb 28 13:25:29 2022

@author: davidscavnicky

Faithful Python 3.12 port of Appendix B of
"Multipolar models of stellar coronae" (MA40001, 2021-2022).
Every change made only so it runs on Python 3.12 / NumPy 2.x / SciPy 1.18
is marked "# PORT:". Nothing marked "# PORT:" changes the numbers.

Usage:  python appendix_b_xray.py [--outdir DIR]
"""
import sys, os                                   # PORT: --outdir
import numpy as np
import scipy as sci
import scipy.special, scipy.optimize, scipy.constants  # PORT: explicit submodule imports
import matplotlib
matplotlib.use("Agg")                            # PORT: headless backend
import matplotlib.pyplot as plt                  # PORT: was "import pylab as plt"
import math
import seaborn as sns
sns.color_palette("rocket")

# FULL Script printing averaged gas pressures per specific l number
# afterwards calculates Lx with predefined Volume array.

def CoronalPressures(rm, B_dip, phiG, phiC, K, l, stellar_radius, limits, Pfoots):
    r_lim = limits[0]
    r_theta = limits[1]
    theta0 = np.arcsin((1/rm)**(1/2))
    # average value of footpoints for a dipole if take
    # np.mean(footpoints) == Pi/2 .: ftheta = 0 in Magnetic moments (0)
    if l != 1:
        theta_star = np.mean(Pfoots)
    else:
        theta_star = Pfoots[0]

    #<----- corresponds to gas pressure
    B_r, B_theta, B_star = MagneticMoments(r_lim, theta_star, B_dip, l)
    #-----> to magnetic pressure
    B_r, B_theta, B = MagneticMoments(rm, r_theta, B_dip, l)

    P_mag = B**2/(8*np.pi)
    P_star = K*B_star**2
    ## uncomment/comment out to not include/include the Phi_c term
    ## in gas pressure numerical calculations
    # P_gas = P_star*np.exp(phiG*((Xi(rm, stellar_radius)) - 1) + 0)
    P_gas = P_star*np.exp(phiG*((Xi(rm, stellar_radius)) - 1)
                          + phiC*js(rm, stellar_radius, theta0, r_theta))
    return P_mag, P_gas

def js(rm, stellar_radius, theta, r_thetaLimit):
    value = Xi(rm, stellar_radius)*np.sin(theta) \
        - Xi(stellar_radius, stellar_radius)*np.sin(r_thetaLimit)
    return value

def facos(x):
    return math.acos(x)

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
# ------------------------

def MagneticMoments(rm, Initial_theta, B_dip, l):
    # CHANGE OF POLE
    ftheta = np.cos(Initial_theta)
    B_r = B_dip*(1/rm)**(l+2)*sci.special.eval_legendre(l, ftheta)
    # P_l1 = np.cos(sci.special.legendre(l))
    P_l1 = -1*sci.special.lpmv(1, l, ftheta)
    B_theta = B_dip/(l+1)*(1/rm)**(l+2)*P_l1
    B = np.sqrt(B_r**2+B_theta**2)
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
        P = [P_magArray, P_gasArray]
        footpoints = [Initial_theta];
        print('...')
    return P, footpoints, One_sided_positions

def LOOPER(B_dip, r, R_star, ds, Initial_theta, l, Pfoots):
    Org_theta = Initial_theta
    Org_r = r

    # +R_star decides direction -+ dr, dtheta
    st_P, st_foots, st_sided_positions = _LOOPER(
        B_dip, r, +R_star, ds, Initial_theta, l, Pfoots)

    # resetting initials
    Initial_theta = Org_theta
    r = Org_r

    # -R_star decides direction -+ dr, dtheta
    nd_P, nd_foots, nd_sided_positions = _LOOPER(
        B_dip, r, -R_star, ds, Initial_theta, l, Pfoots)

    P_mag = np.sort(np.append(st_P[0], nd_P[0]))
    P_gas = np.append(st_P[1], nd_P[1][::-1])

    footpoints = [st_foots, nd_foots]

    T = np.append(nd_sided_positions[0], st_sided_positions[0])
    R = np.append(np.sort(st_sided_positions[1]), nd_sided_positions[1])

    T = np.sort(T)
    PositionsFieldLine = T, R
    Pressures = P_mag, P_gas
    return Pressures, footpoints, PositionsFieldLine

def Lx(p, lambd, k, T, V):
    EM = (1/4*(k*T)**2) * p**2 * V
    Lx = EM*lambd
    return Lx
# ------------------------

# constants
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
G = 6.67E-8
phiG = (sci.constants.G * stellar_mass) / (stellar_radius * Cs**2)
phiC = 0.5*((omega*stellar_radius)/Cs)**2
# ------------------------

# lagrange polynomial array for arr_Poly
max_l = 10
num_l = max_l + 1
arr_Poly = []
# (i = 0, l = 1)(i = 9, l =10)
for i in range(1, num_l):
    LPoly = sci.special.legendre(i)
    # print(LPoly)
    LPolyR = np.roots(LPoly)
    # LPolyf = f(LPolyR)
    LPolyf = list(map(facos, LPolyR))
    # print(LPolyf)
    arr_Poly.insert(i, LPolyf)
# ------------------------

# returns averaged gas pressure per spefific number l
def main(l, R_star, Initial_theta, Gas, averagePerL, Pfoots, B_dip, ds, Rmax):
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
        # print(Root)
        # roots = np.append(Root, roots)
        Ploop, foot, FieldLine = LOOPER(
            B_dip, Root, R_star, ds, Initial_theta[q], l, footpoints)

        ## CHANGE HERE TO SEE MAGNETIC PRESSURE
        # Pmag = Ploop[0]
        Pgas = Ploop[1]
        # by assymetry I assume the same loops and
        # pressures are calculated on ohter side
        PGas = Pgas[1:-1]
        pressure = np.average(PGas)
        pressureArray = [pressure, pressure]
        Gas = np.append(Gas, pressureArray)
    else:
        averagePerLoops = np.sum(Gas)
        print(averagePerLoops)
        averagePerL = np.append(averagePerL, averagePerLoops)
    return averagePerL

# CHANGE l number here to change the plot!
l = 10
step = 1E-2;
ds = step;
R_star = 1
Rmax = 2*R_star
# PORT: arr_Poly is ragged (lengths 1..10). NumPy >= 1.24 refuses to build a
#       ragged array implicitly; dtype=object reproduces the old behaviour.
#       ("initials" is never used afterwards.)
initials = np.sort(np.array(arr_Poly, dtype=object))
# averaged strength of the magnetic field
# around equator is of order of few KG
B_dip = 1000
Bfield = []
roots = []
Gas = []
averagePerL = []
Initial_theta = np.sort(arr_Poly[l-1])
footpoints = [Initial_theta, Initial_theta]
Pfoots = footpoints
PgasL = []
# looping over main() in order to retreive gas per specific l number
for L in range(l):
    Gas = []
    # Initial_theta = arr_Poly[L]
    averagel = main(
        L+1, R_star, Initial_theta, Gas, averagePerL, Pfoots, B_dip, ds, Rmax)
    # print(averagel)
    PgasL = np.append(PgasL, averagel)

lamb = 4.01E-23
V = [73.4090*2, 47.8754*2, 27.3317*2, 18.70*2,
     13.99*2, 11.00*2, 9.013*2, 7.67*2, 6.63*2, 5.85*2]
lvalue = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
Lx_array = np.zeros(10)
LogLx = np.zeros(10)
VperL = np.zeros(10)
# to calculate x-ray luminosity per l
for i in range(len(V)):
    # specific volume [M-1 L3 T0]
    VperL[i] = int(V[i]) * miumh**(-1) * stellar_radius**3
    Lx_array[i] = Lx(PgasL[i], lamb, k, coronal_temp, VperL[i])
    LogLx[i] = math.log(Lx_array[i], 10)

print("log10 Lx per l:", np.round(LogLx, 3))   # PORT: print so the curve can be checked without the PNG

_outdir = sys.argv[sys.argv.index("--outdir") + 1] if "--outdir" in sys.argv else "."  # PORT
fig, ax = plt.subplots()
line, = ax.plot(lvalue, LogLx, color='blue', lw=2)
plt.grid(alpha=0.3)
plt.xlabel("${l}$", fontsize=11)
plt.ylabel("log $L_x$ $(erg/s$)", fontsize=11)
plt.title("X-ray luminosity contained within the closed loops", fontsize=14)
ax.set_xticks(lvalue)
resolution_value = 300
plt.savefig(os.path.join(_outdir, 'XrayVsL.png'), format='png', dpi=resolution_value)
