"""A synthetic spectral camera: Bayer R, G, B curves, the Monochrome's bare
silicon curve, smooth reflectances and a few lights. Nothing is downloaded;
every curve is an approximation, checked against the GR IV only through
its daylight white balance (tests/test_sensor.py).

Everything is sampled at WL, 400-700 nm in 10 nm steps."""
from __future__ import annotations

import numpy as np

WL = np.arange(400, 701, 10).astype(float)

# Dye centres and widths (nm), the spec's starting values. Moving the R and B
# centres by up to +-20 nm could not bring the daylight white balance near
# the GR IV's (R/G stayed >= 0.59 against 0.40), so the R and B dyes get a
# peak transmittance instead, calibrated so that daylight lands exactly on
# the GR IV samples' median AsShotNeutral (0.396, 1, 0.579). The curve
# shapes are therefore unverified; only their daylight balance is the GR IV's.
DYES = {"R": (600.0, 35.0), "G": (535.0, 40.0), "B": (460.0, 30.0)}
GR_IV_NEUTRAL = np.array([0.396, 1.0, 0.579])


def _gauss(c, s, wl=WL):
    return np.exp(-0.5 * ((wl - c) / s) ** 2)


def silicon() -> np.ndarray:
    return np.interp(WL, [400, 600, 700], [0.45, 0.65, 0.55])


def ir_cut() -> np.ndarray:
    return 1 / (1 + np.exp((WL - 680) / 8))


def _shapes() -> np.ndarray:
    return np.stack([_gauss(*DYES[c]) * silicon() * ir_cut() for c in "RGB"])


def _amplitudes() -> np.ndarray:
    """Peak transmittance per dye, so 6500 K daylight gives GR_IV_NEUTRAL."""
    raw = _shapes() @ blackbody(6500)
    a = GR_IV_NEUTRAL / (raw / raw[1])
    return a / a.max()


def cfa_curves() -> np.ndarray:
    return _shapes() * _amplitudes()[:, None]


def mono_curve() -> np.ndarray:
    return silicon() * ir_cut()


def basis() -> np.ndarray:
    """(8, 31) raised cosines that sum to 1 at every wavelength, so weights in
    [0, 1] give a reflectance in [0, 1]."""
    centres = np.linspace(400, 700, 8)
    step = centres[1] - centres[0]
    d = np.abs(WL[None, :] - centres[:, None]) / step
    return np.where(d < 1, 0.5 + 0.5 * np.cos(np.pi * d), 0.0)


def _norm(x):
    return x / x.max()


def blackbody(T: float) -> np.ndarray:
    lam = WL * 1e-9
    h, c, k = 6.626e-34, 2.998e8, 1.381e-23
    return _norm(1 / (lam ** 5 * (np.exp(h * c / (lam * k * T)) - 1)))


def _narrow(centre: float, fwhm: float) -> np.ndarray:
    """A narrow line on a 1 nm grid, box-averaged into the 10 nm bands."""
    fine = np.arange(395, 706, 1.0)
    g = _gauss(centre, fwhm / 2.3548, fine)
    out = np.array([g[(fine >= w - 5) & (fine < w + 5)].mean() for w in WL])
    return _norm(out)


def sodium() -> np.ndarray:
    return _narrow(589, 5)


def led_white() -> np.ndarray:
    return _norm(_gauss(450, 10) + 0.6 * _gauss(570, 60))


def led_red() -> np.ndarray:
    return _narrow(630, 20)


LIGHTS = {"d65": blackbody(6500), "tungsten": blackbody(2856), "sodium": sodium(),
          "led_white": led_white(), "led_red": led_red()}


def _raw(refl, light):
    curves = np.vstack([cfa_curves(), mono_curve()])  # (4, 31)
    return (np.asarray(refl) * light) @ curves.T


def response(refl, light) -> np.ndarray:
    """(..., 4): R, G, B and Monochrome, scaled so a perfect white under this
    light gives max(R, G, B) = 1. The Monochrome channel uses the same scale,
    so it reads how many more photons a bare site collects."""
    white = _raw(np.ones(WL.size), light)
    return _raw(refl, light) / white[:3].max()


def neutral(light) -> np.ndarray:
    w = response(np.ones(WL.size), light)[:3]
    return w / w.max()


def photon_ratio(light) -> float:
    """Photons a Monochrome site collects over the colour sensor's fullest
    channel, under this light."""
    return float(response(np.ones(WL.size), light)[3])
