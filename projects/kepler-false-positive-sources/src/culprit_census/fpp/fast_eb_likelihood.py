"""Exact speed-up of TRICERATOPS 1.0.21's serial lnL_EB, checked in probe.md: its secondary-eclipse rejection
depends only on a 25-point model, so check it before the costly primary-eclipse model and return the same inf without
computing the primary; otherwise defer to the original. Mirrors likelihoods.simulate_EB_transit."""

import inspect

import numpy as np
import scipy.integrate

# triceratops imports the alias SciPy removed
setattr(scipy.integrate, "trapz", scipy.integrate.trapezoid)  # noqa: B010 the removed name is unknown to ty
from triceratops import likelihoods, marginal_likelihoods  # noqa: E402 - must follow the scipy alias above

_EB = likelihoods.lnL_EB
_SIGNATURE = inspect.signature(_EB)


def _secdepth(R_EB, *, EB_fluxratio, P_orb, inc, a, R_s, u1, u2, ecc, argp, companion_fluxratio, companion_is_host):
    F_comp = companion_fluxratio / (1 - companion_fluxratio)
    F_EB = EB_fluxratio / (1 - EB_fluxratio)
    k = R_EB / R_s
    if abs(k - 1.0) < 1e-6:
        k *= 0.999
    likelihoods.tm_sec.set_data(np.linspace(-0.05, 0.05, 25))
    sec_flux = likelihoods.tm_sec.evaluate_ps(
        k=1 / k,
        ldc=np.array([float(u1), float(u2)]),  # evaluate_ps applies asarray to it anyway
        t0=0.0,
        p=P_orb,
        a=a / (R_s * likelihoods.Rsun),
        i=inc * (likelihoods.pi / 180.0),
        e=ecc,
        w=(90 - argp + 180) * (likelihoods.pi / 180.0),
    )
    sec_flux = np.min(sec_flux)
    if companion_is_host:
        sec_flux = (sec_flux + F_comp / F_EB) / (1 + F_comp / F_EB)
        F_dilute = 1 / (F_comp + F_EB)
    else:
        sec_flux = (sec_flux + 1 / F_EB) / (1 + 1 / F_EB)
        F_dilute = F_comp / (1 + F_EB)
    return 1 - (sec_flux + F_dilute) / (1 + F_dilute)


def _eb(*args, **kwargs):
    b = _SIGNATURE.bind(*args, **kwargs)
    b.apply_defaults()
    p = {k: v for k, v in b.arguments.items() if k not in ("time", "flux", "sigma", "exptime", "nsamples")}
    if not _secdepth(**p) < 1.5 * b.arguments["sigma"]:
        return np.inf
    return _EB(*args, **kwargs)


def install() -> None:
    """Route marginal_likelihoods' serial lnL_EB calls through the early rejection."""
    setattr(marginal_likelihoods, "lnL_EB", _eb)  # noqa: B010 ty rejects it
