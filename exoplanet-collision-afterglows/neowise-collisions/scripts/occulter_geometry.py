"""Bound the 2017 occulter of 6733428488637673984 from Gaia's ingress transits and the infrared excess (exploratory).

Star from Gaia DR3 (vet log). An opaque edge over a uniform disc removes at most 2v/(pi R) of its light per unit
time, so the steepest Gaia drop sets a speed floor. Usage: occulter_geometry.py RESULTS_DIR"""

import csv
import math
import statistics as st
import sys
from pathlib import Path

SID = "6733428488637673984"
PLX_MAS, TEFF, LOGG, MASS = 2.347, 6007.0, 4.278, 1.071  # Gaia DR3, from the vet log
QUIET = (56900.0, 57700.0)
INGRESS = (57832.0, 57834.0)  # the two transits 4.2 h apart on 20-21 March
DEEP_DAYS = 57915.0 - 57845.0  # every survey below 0.5%
EDGE_DAYS = (6.0, 11.0)  # ASAS-SN's last-normal to below-80% gaps, per camera
T_DUST, F_W2_MJY = 345.0, 1.08  # dust_photosphere.log: subtracted fit and its W2 excess
G_CGS, MSUN, RSUN, AU, PC = 6.674e-8, 1.989e33, 6.957e10, 1.496e13, 3.086e18
H, K, C = 6.626e-27, 1.381e-16, 2.998e10
U_LD = 0.6  # linear limb darkening in G at 6,000 K, log g 4.3; it steepens a central crossing by (2 - 0.43u)/(2 - 2u/3)


def main() -> None:
    """Print the star, the ingress speed floor, the orbit it allows, the cloud's size and the emitting area."""
    res = Path(sys.argv[1])
    g = list(csv.DictReader((res / f"gaia-dr4-2026-12-02/gaia_dr4_epoch_{SID}.csv").open()))
    pts = sorted((float(r["g_obs_time"]) + 55197.0, float(r["g_flux"])) for r in g if r["g_flux"] and r["g_obs_time"])
    level = st.median(f for t, f in pts if QUIET[0] < t < QUIET[1])
    ing = [(t, f / level) for t, f in pts if INGRESS[0] < t < INGRESS[1]]
    r_cm = math.sqrt(G_CGS * MASS * MSUN / 10**LOGG)
    lum = (r_cm / RSUN) ** 2 * (TEFF / 5772.0) ** 4
    print(f"star: R {r_cm / RSUN:.2f} Rsun, L {lum:.2f} Lsun, distance {1000 / PLX_MAS:.0f} pc")
    (t1, f1), (t2, f2) = ing[0], ing[-1]
    rate = (f1 - f2) / (t2 - t1)
    v_min = math.pi * r_cm * rate / 2 / 86400 / 1e5
    print(f"ingress: {f1:.3f} -> {f2:.3f} of normal in {(t2 - t1) * 24:.1f} h, {rate:.2f} of the star per day")
    print(f"speed floor (sharp edge, uniform disc): {v_min:.1f} km/s")
    v_ld = v_min * (2 - 2 * U_LD / 3) / (2 - (2 - math.pi / 2) * U_LD)
    print(f"with limb darkening u = {U_LD}: {v_ld:.1f} km/s")
    for name, v in (("uniform", v_min), ("limb-darkened", v_ld)):
        a_max = G_CGS * MASS * MSUN / (v * 1e5) ** 2 / AU
        print(f"a circular orbit that fast ({name}): a <= {a_max:.2f} AU, P <= {math.sqrt(a_max**3 / MASS):.2f} yr")
    chord = v_min * DEEP_DAYS * 86400 / 1.496e8
    edge = v_min * EDGE_DAYS[0] * 86400 / 1.496e8
    print(f"deep part {DEEP_DAYS:.0f} d: at the floor speed, an opaque chord of >= {chord:.2f} AU;")
    print(f"edges {EDGE_DAYS[0]:.0f}-{EDGE_DAYS[1]:.0f} d, >= {edge:.3f} AU wide")
    r_bb = (278.3 / T_DUST) ** 2 * math.sqrt(lum)
    v_bb = math.sqrt(G_CGS * MASS * MSUN / (r_bb * AU)) / 1e5
    print(
        f"{T_DUST:.0f} K blackbody grains sit at {r_bb:.2f} AU (circular speed {v_bb:.0f} km/s, P {math.sqrt(r_bb**3 / MASS):.2f} yr)"
    )
    nu = C / 4.6e-4
    b_nu = 2 * H * nu**3 / C**2 / math.expm1(H * nu / (K * T_DUST))
    d_cm = 1000 / PLX_MAS * PC
    area = F_W2_MJY * 1e-26 * d_cm**2 / b_nu
    print(f"W2 excess {F_W2_MJY} mJy at {T_DUST:.0f} K needs {area / AU**2:.3f} AU^2 of blackbody, "
          f"{area / (math.pi * r_cm**2):.0f} times the star's disc")  # fmt: skip


if __name__ == "__main__":
    main()
