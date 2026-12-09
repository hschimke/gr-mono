"""D: remove the Bayer grid the way audio restoration removes mains hum.

Read each row (then each column) of photosites as a recording. The grid is a
tone at exactly Nyquist whose loudness follows the local colour. A Kalman
smoother tracks it sample by sample: in log units each site obeys
    y_x = l_x + k_x * sigma_x,   sigma = +1 on R/B sites, -1 on G,
with l = (log X + log G)/2 the brightness and k = (log X - log G)/2 the colour
(X is R or B, whichever the line carries). l may change quickly, k slowly,
except at flagged jumps where its uncertainty is reset so the tracker
re-locks within a site or two. Logs make constant hue exactly constant k,
and turn the per-site noise into per-site trust: a dim, noisy site is
filled from its neighbours rather than amplified.

Jump flags come from a forward and a backward filtering pass, so the final
linear smoother is symmetric. Rows and columns are fused per site; their
disagreement on the colour is the moire detector: where they disagree the
output falls back toward merge 4 instead of guessing.
"""
from __future__ import annotations

import numpy as np

from .baselines import merge4_up
from .cfa import B, G, R, Cfa, colour_map, m_white
from .compose import apply_clip_rule, wb_gains
from .noise import site_variance

Q_L = 0.05        # brightness step variance per site (log units^2)
Q_K = 1e-5        # colour drift variance per site
JUMP_TAU = 16.0   # normalised innovation^2 that flags a colour jump
JUMP_VAR = 0.5    # colour variance added at a flagged jump
FALLBACK_VAR = 4e-3  # colour uncertainty (log^2) at which we're half merge 4
FLOOR = 1e-4      # log floor in normalised units
BIG = 1e6         # observation variance for unusable sites
P0 = 1e3         # diffuse prior, zero mean, so both directions start alike


def _filter(y, r, sig, qk_extra, detect: bool):
    """Forward Kalman filter over axis 1, vectorised over rows.
    Returns filtered/predicted states and covariances, and jump flags."""
    n, T = y.shape
    l = np.zeros(n)
    k = np.zeros(n)
    Pll = np.full(n, P0); Plk = np.zeros(n); Pkk = np.full(n, P0)
    out = {name: np.empty((n, T)) for name in
           ("l", "k", "Pll", "Plk", "Pkk", "lp", "kp", "Pllp", "Plkp", "Pkkp")}
    flags = np.zeros((n, T), bool)
    for t in range(T):
        if t > 0:
            Pll = Pll + Q_L
            Pkk = Pkk + Q_K + qk_extra[:, t]
        out["lp"][:, t], out["kp"][:, t] = l, k
        out["Pllp"][:, t], out["Plkp"][:, t], out["Pkkp"][:, t] = Pll, Plk, Pkk
        s = sig[:, t]
        nu = y[:, t] - (l + s * k)
        S = Pll + 2 * s * Plk + s * s * Pkk + r[:, t]
        if detect and t > 0:
            jump = nu * nu / S > JUMP_TAU
            flags[:, t] = jump
            Pkk = Pkk + jump * JUMP_VAR
            S = S + jump * JUMP_VAR
        Kl = (Pll + s * Plk) / S
        Kk = (Plk + s * Pkk) / S
        l = l + Kl * nu
        k = k + Kk * nu
        Pll, Plk, Pkk = Pll - Kl * Kl * S, Plk - Kl * Kk * S, Pkk - Kk * Kk * S
        out["l"][:, t], out["k"][:, t] = l, k
        out["Pll"][:, t], out["Plk"][:, t], out["Pkk"][:, t] = Pll, Plk, Pkk
    return out, flags


def _rts(f):
    """Rauch-Tung-Striebel smoother for the random-walk model (F = I)."""
    n, T = f["l"].shape
    l, k = f["l"][:, -1].copy(), f["k"][:, -1].copy()
    Pll, Plk, Pkk = f["Pll"][:, -1].copy(), f["Plk"][:, -1].copy(), f["Pkk"][:, -1].copy()
    res = {name: np.empty((n, T)) for name in ("l", "k", "Pll", "Plk", "Pkk")}
    res["l"][:, -1], res["k"][:, -1] = l, k
    res["Pll"][:, -1], res["Plk"][:, -1], res["Pkk"][:, -1] = Pll, Plk, Pkk
    for t in range(T - 2, -1, -1):
        a, b, c = f["Pll"][:, t], f["Plk"][:, t], f["Pkk"][:, t]
        pa, pb, pc = f["Pllp"][:, t + 1], f["Plkp"][:, t + 1], f["Pkkp"][:, t + 1]
        det = pa * pc - pb * pb
        ia, ib, ic = pc / det, -pb / det, pa / det
        # A = P_f @ inv(P_pred)
        A11, A12 = a * ia + b * ib, a * ib + b * ic
        A21, A22 = b * ia + c * ib, b * ib + c * ic
        dl, dk = l - f["lp"][:, t + 1], k - f["kp"][:, t + 1]
        l = f["l"][:, t] + A11 * dl + A12 * dk
        k = f["k"][:, t] + A21 * dl + A22 * dk
        da, db, dc = Pll - pa, Plk - pb, Pkk - pc
        # P_s = P_f + A dP A^T
        M11, M12 = A11 * da + A12 * db, A11 * db + A12 * dc
        M21, M22 = A21 * da + A22 * db, A21 * db + A22 * dc
        Pll = a + M11 * A11 + M12 * A12
        Plk = b + M11 * A21 + M12 * A22
        Pkk = c + M21 * A21 + M22 * A22
        res["l"][:, t], res["k"][:, t] = l, k
        res["Pll"][:, t], res["Plk"][:, t], res["Pkk"][:, t] = Pll, Plk, Pkk
    return res


def track_rows(y, r, sig):
    """Smooth every row of y (log values) with variances r and carrier sig.
    Returns dict of smoothed l, k and covariances."""
    zero = np.zeros_like(y)
    _, fwd = _filter(y, r, sig, zero, detect=True)
    _, bwd = _filter(y[:, ::-1], r[:, ::-1], sig[:, ::-1], zero, detect=True)
    bwd = bwd[:, ::-1]
    # Forward flag at t: transition t-1 -> t. Backward flag at t: t -> t+1.
    trans = fwd.copy()
    trans[:, 1:] |= bwd[:, :-1]
    f, _ = _filter(y, r, sig, trans * JUMP_VAR, detect=False)
    return _rts(f)


def _logs(cfa: Cfa):
    c = colour_map(cfa.pattern, cfa.v.shape)
    g = wb_gains(cfa)[c]
    u = cfa.v * g
    var_u = site_variance(cfa) * g * g
    uu = np.maximum(u, FLOOR)
    y = np.log(uu)
    r = var_u / (uu * uu) + (u < FLOOR) * BIG
    r = np.where(cfa.clipped, BIG, r)
    return c, y, r


def _pass(c, y, r):
    """One direction (rows). Per site: log G, k for the line's X colour,
    their variances, and which colour X is."""
    sig = np.where(c == G, -1.0, 1.0)
    s = track_rows(y, r, sig)
    logG = s["l"] - s["k"]
    varG = s["Pll"] - 2 * s["Plk"] + s["Pkk"]
    # The line's non-green colour: any non-G entry of the row.
    X = np.where(c[:, :1] != G, c[:, :1], c[:, 1:2])[:, 0]
    return logG, varG, s["k"], s["Pkk"], X


def _neighbour_k(k, var, X, want):
    """k for colour `want` at every site of a pass: its own line if that line
    carries `want`, else the mean of the lines either side."""
    n = k.shape[0]
    own = X == want
    out_k = np.empty_like(k); out_v = np.empty_like(var)
    for i in range(n):
        if own[i]:
            out_k[i], out_v[i] = k[i], var[i]
        else:
            nb = [j for j in (i - 1, i + 1) if 0 <= j < n and own[j]]
            out_k[i] = np.mean([k[j] for j in nb], 0)
            out_v[i] = np.sum([var[j] for j in nb], 0) / len(nb) ** 2
    return out_k, out_v


def _fuse(a, va, b, vb):
    w = 1 / va + 1 / vb
    mean = (a / va + b / vb) / w
    # Spread between the two estimates counts as uncertainty: rows and
    # columns that disagree on the colour are looking at moire.
    return mean, 1 / w + (a - b) ** 2 / 4


def dehum_channels(cfa: Cfa):
    """Log R, G, B at every site (white-balanced domain) and the colour
    uncertainty."""
    c, y, r = _logs(cfa)
    rows = _pass(c, y, r)
    cols = [a.T if a.ndim == 2 else a for a in _pass(c.T, y.T, r.T)]
    logG, varG = _fuse(rows[0], rows[1], cols[0], cols[1])
    ks, vs = {}, {}
    for col in (R, B):
        kr, vr = _neighbour_k(rows[2], rows[3], rows[4], col)
        kc, vc = _neighbour_k(cols[2].T, cols[3].T, cols[4], col)
        ks[col], vs[col] = _fuse(kr, vr, kc.T, vc.T)
    logs = np.stack([logG + 2 * ks[R], logG, logG + 2 * ks[B]])
    return logs, np.maximum(vs[R], vs[B]), varG


def dehum_carriers(cfa: Cfa):
    logs, var, _ = dehum_channels(cfa)
    Ru, Gu, Bu = np.exp(logs)
    return (Ru - 2 * Gu + Bu) / 4, (Ru - Bu) / 2, var


def dehum_method(cfa: Cfa, fallback_var: float | None = None) -> np.ndarray:
    fallback_var = FALLBACK_VAR if fallback_var is None else fallback_var
    logs, var, _ = dehum_channels(cfa)
    g = wb_gains(cfa)
    w = cfa.weights / g
    m = np.tensordot(w, np.exp(logs), 1) / (cfa.weights.sum() * m_white(cfa))
    t = var / (var + fallback_var)
    out = (1 - t) * m + t * merge4_up(cfa)
    return apply_clip_rule(cfa, out)
