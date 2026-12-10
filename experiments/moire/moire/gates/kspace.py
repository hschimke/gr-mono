"""Gate 2: Green-quincunx orientation accuracy and oriented-slit carrier SNR."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import convolve, gaussian_filter

from ..carrier import wb_domain
from ..cases import case
from ..cfa import carriers, colour_map
from ..diffusion import BINOMIAL3
from ..scenes import SCENES
from . import GateResult

ANGLE_MAX_DEG = 10.0
SNR_GAIN_MIN = 1.25


def green_quincunx_orientation(v: np.ndarray, pattern: np.ndarray,
                               smooth: float = 1.5) -> tuple[np.ndarray, np.ndarray]:
    """Estimate edge normal angle theta in [-pi/2, pi/2) and coherence [0, 1]
    strictly from Green sites via diagonal differences on the quincunx lattice."""
    is_g = colour_map(pattern, v.shape) == 1
    g = np.where(is_g, v, 0.0)
    k_d1 = np.array([[0, 0, 1], [0, 0, 0], [-1, 0, 0]], float) * 0.5
    k_d2 = np.array([[1, 0, 0], [0, 0, 0], [0, 0, -1]], float) * 0.5
    d1 = np.where(is_g, convolve(g, k_d1, mode="mirror"), 0.0)
    d2 = np.where(is_g, convolve(g, k_d2, mode="mirror"), 0.0)
    # scipy convolve flips kernels: d1 = g[y+1,x-1] - g[y-1,x+1] = gy - gx,
    # d2 = g[y+1,x+1] - g[y-1,x-1] = gy + gx
    gx = 0.5 * (d2 - d1)
    gy = 0.5 * (d2 + d1)
    w = gaussian_filter(is_g.astype(float), smooth) + 1e-12
    jxx = gaussian_filter(gx * gx, smooth) / w
    jyy = gaussian_filter(gy * gy, smooth) / w
    jxy = gaussian_filter(gx * gy, smooth) / w
    theta = 0.5 * np.arctan2(2.0 * jxy, jxx - jyy)
    tr = jxx + jyy + 1e-12
    diff = np.hypot(jxx - jyy, 2.0 * jxy)
    coh = np.clip(diff / tr, 0.0, 1.0)
    return theta, coh


def _oriented_kernel(angle_rad: float, sig_perp: float = 0.65, sig_par: float = 2.0, r: int = 4) -> np.ndarray:
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1].astype(float)
    ca, sa = np.cos(angle_rad), np.sin(angle_rad)
    u_perp = xx * ca + yy * sa
    u_par = -xx * sa + yy * ca
    k = np.exp(-0.5 * ((u_perp / sig_perp) ** 2 + (u_par / sig_par) ** 2))
    return k / k.sum()


def _slit_lowpass(a: np.ndarray, theta: np.ndarray, k_bank: int = 8) -> np.ndarray:
    angles = np.linspace(-np.pi / 2, np.pi / 2, k_bank, endpoint=False)
    res = np.zeros_like(a)
    wsum = np.zeros_like(a)
    for ang in angles:
        k = _oriented_kernel(ang)
        filt = convolve(a, k, mode="mirror")
        d = np.cos(theta - ang) ** 2
        w = np.maximum(2.0 * d - 1.0, 0.0) ** 2
        res += w * filt
        wsum += w
    return res / np.maximum(wsum, 1e-12)


def gate() -> GateResult:
    n = 256
    c = case("colour_edges", 0, None, n)
    rgb_full = SCENES["colour_edges"](0)
    o = (rgb_full.shape[0] - n) // 2
    rgb = rgb_full[o:o + n, o:o + n]
    u = wb_domain(c.cfa)
    theta, _ = green_quincunx_orientation(u, c.cfa.pattern)

    gy, gx = np.gradient(rgb.mean(axis=2))
    gmag = np.hypot(gy, gx)
    errs = []
    for q, ang_deg in ((0, 0.0), (1, 7.0), (2, 30.0)):
        qy, qx = divmod(q, 2)
        sl = (slice(qy * n // 2 + 8, (qy + 1) * n // 2 - 8),
              slice(qx * n // 2 + 8, (qx + 1) * n // 2 - 8))
        m = gmag[sl] > np.percentile(gmag[sl], 96)
        if m.any():
            true_rad = np.deg2rad(ang_deg)
            diff = np.abs(np.angle(np.exp(2j * (theta[sl][m] - true_rad))) / 2)
            errs.append(np.rad2deg(diff))
    med_err = float(np.median(np.concatenate(errs))) if errs else 90.0

    snr_gains = []
    for name in ("colour_edges", "text_on_colour"):
        cc = case(name, 0, None, n)
        rgbf = SCENES[name](0)
        off = (rgbf.shape[0] - n) // 2
        rgbc = rgbf[off:off + n, off:off + n]
        g_wb = cc.cfa.neutral.max() / cc.cfa.neutral
        ur, ug, ub = rgbc[..., 0] * g_wb[0], rgbc[..., 1] * g_wb[1], rgbc[..., 2] * g_wb[2]
        true_c1 = (ur - 2 * ug + ub) / 4.0
        u_sc = wb_domain(cc.cfa)
        s1, _ = carriers(cc.cfa.pattern, u_sc.shape)
        th, _ = green_quincunx_orientation(u_sc, cc.cfa.pattern)
        prod = u_sc * s1
        iso_c1 = convolve(convolve(prod, BINOMIAL3[None, :], mode="mirror"), BINOMIAL3[:, None], mode="mirror")
        slit_c1 = _slit_lowpass(prod, th)
        err_iso = float(np.mean((iso_c1 - true_c1) ** 2))
        err_slit = float(np.mean((slit_c1 - true_c1) ** 2))
        snr_gains.append(err_iso / max(err_slit, 1e-12))

    mean_gain = float(np.mean(snr_gains))
    alive = med_err <= ANGLE_MAX_DEG and mean_gain >= SNR_GAIN_MIN
    return GateResult(
        idea="2_kspace",
        alive=alive,
        value=mean_gain,
        threshold=SNR_GAIN_MIN,
        detail={"med_angle_err_deg": round(med_err, 3), "snr_gains": snr_gains},
    )
