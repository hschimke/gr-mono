from __future__ import annotations

import numpy as np

from moire.gates import fisherrao, isophote, kspace, photon


def test_gamma_poisson_limits():
    # High SNR / strong p_c -> approaches N_obs / p_c
    n_obs = np.array([1000.0])
    p_c = np.array([0.5])
    mu = np.array([1800.0])
    var = np.array([500.0 ** 2])
    est_hi = photon.gamma_poisson_estimate(n_obs, p_c, mu, var, read_var=9.0)
    assert abs(est_hi[0] - 2000.0) / 2000.0 < 0.02
    # Weak channel p_c -> 0 -> stays near N_obs + mu, no explosion
    est_lo = photon.gamma_poisson_estimate(np.array([1.0]), np.array([0.001]),
                                           np.array([200.0]), np.array([20.0 ** 2]), read_var=9.0)
    assert np.isfinite(est_lo[0]) and 150.0 < est_lo[0] < 260.0


def test_green_quincunx_orientation_recovers_vertical_and_tilted_edge():
    yy, xx = np.mgrid[0:64, 0:64]
    pat = np.array([[0, 1], [1, 2]])
    for ang_deg in (0.0, 30.0):
        rad = np.deg2rad(ang_deg)
        dist = (xx - 32) * np.cos(rad) + (yy - 32) * np.sin(rad)
        v = np.where(dist >= 0, 0.8, 0.2).astype(float)
        theta, coh = kspace.green_quincunx_orientation(v, pat)
        band = (np.abs(dist) <= 2.0) & (yy > 8) & (yy < 56) & (xx > 8) & (xx < 56)
        err = np.abs(np.angle(np.exp(2j * (theta[band] - rad))) / 2)
        assert np.rad2deg(np.median(err)) < 5.0
        assert np.median(coh[band]) > 0.7


def test_spherical_diffuse_preserves_unit_norm_and_nonnegativity():
    rng = np.random.default_rng(0)
    q = np.abs(rng.normal(size=(3, 32, 32))) + 0.05
    q /= np.linalg.norm(q, axis=0, keepdims=True)
    out = fisherrao.spherical_diffuse(q, iters=5, kappa=0.1)
    assert np.all(out >= 0.0)
    np.testing.assert_allclose(np.linalg.norm(out, axis=0), 1.0, atol=1e-6)


def test_jacobian_s2_ratio_is_zero_on_collinear_colour_step():
    rgb = np.zeros((48, 48, 3))
    rgb[:, :24] = [0.8, 0.2, 0.1]
    rgb[:, 24:] = [0.1, 0.3, 0.9]
    ratio = isophote.jacobian_s2_ratio(rgb)
    assert float(np.percentile(ratio, 95)) < 1e-6
