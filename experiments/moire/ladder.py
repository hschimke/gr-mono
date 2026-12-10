"""The evaluation ladder: every idea climbs T0 -> T1 -> T2 under wall-clock
budgets, and is judged by bars set before it runs.

    uv run python ladder.py <idea> <t0|t1|t2|tune> [json params or settings]

Every call appends one row to results/ladder.csv. Outputs, baselines and
truths are all clamped at 1 before scoring, as grmono writes them."""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

from moire import budget, invariants, metrics
from moire.cases import BASELINES, SENTINELS, T1_SCENES_ALL, CASES, baseline, case, warm
from moire.cfa import load_dump
from moire.ideas import Idea, load_all

HERE = Path(__file__).parent
CSV = HERE / "results" / "ladder.csv"
BUDGET = {"t0": 10, "t1": 60, "t2": 300}
T1 = dict(seeds=(0,), isos=(None, 400), n=128)
T2 = dict(seeds=(2, 3, 4), isos=(None, 4000, 400), n=256)
HIGHER_BETTER = {"psnr_masked"}
SENTINEL_DB = -0.1


def _clamp(a):
    return np.minimum(a, 1.0)


def _extra(name: str, out, c) -> float:
    metric, _, mask = name.partition(":")
    fn = getattr(metrics, metric)
    t = _clamp(c.truth) if c.clamp else c.truth
    if metric == "noise_curve_error":
        return fn(out, t, c.mono_noisy) if c.mono_noisy is not None else float("nan")
    if mask:
        m = c.masks.get(mask)
        return fn(out, t, m) if m is not None else float("nan")
    return fn(out, t)


def score_case(idea: Idea, params: dict, name: str, seed: int, iso, n: int) -> dict:
    c = case(name, seed, iso, n)
    raw_out = idea.method(c.cfa, **params)
    out = _clamp(raw_out) if c.clamp else raw_out
    t = _clamp(c.truth) if c.clamp else c.truth
    bases = {b: (_clamp(baseline(b, name, seed, iso, n)) if c.clamp else baseline(b, name, seed, iso, n))
             for b in BASELINES}
    psnr_of = {b: metrics.psnr(o, t) for b, o in bases.items()}
    fd_of = {b: metrics.false_detail(o, t) for b, o in bases.items()}
    r = {"psnr": metrics.psnr(out, t), "fd": metrics.false_detail(out, t),
         "psnr_of": psnr_of, "fd_of": fd_of, "extra_of": {}}
    for e in idea.extra:
        r[e] = _extra(e, out, c)
        r["extra_of"][e] = {b: _extra(e, o, c) for b, o in bases.items()}
    return r


def _mean(xs):
    xs = [x for x in xs if np.isfinite(x)]
    return float(np.mean(xs)) if xs else float("nan")


def _judged(idea: Idea, scenes) -> list:
    """Scenes whose false detail counts. An idea that changes tone on purpose
    is judged only where the truth is the spectral Monochrome: against an
    equal-weight truth its intended contrast change reads as false detail."""
    if not idea.changes_tone:
        return list(scenes)
    from moire.spectral.scenes import SPECTRAL_SCENES
    return [s for s in scenes if s in SPECTRAL_SCENES]


def _sentinels(idea: Idea) -> tuple[str, ...]:
    return idea.sentinels if idea.sentinels is not None else SENTINELS


def _ref(idea: Idea, params: dict) -> str:
    """What the idea replaces: its base, unless a setting picks another."""
    b = params.get("base", idea.base)
    return b if b in BASELINES else idea.base


def _summarise(idea: Idea, per_case: dict, ref_base: str) -> dict:
    """per_case[(scene, iso)] -> per-scene means, plus best-baseline numbers."""
    res: dict = dict(per_case)
    for scene in {s for s, _ in per_case}:
        rows = [v for (s, _), v in per_case.items() if s == scene]
        agg = {k: _mean([r[k] for r in rows]) for k in ("psnr", "fd", *idea.extra)}
        agg["psnr_of"] = {b: _mean([r["psnr_of"][b] for r in rows]) for b in BASELINES}
        agg["fd_of"] = {b: _mean([r["fd_of"][b] for r in rows]) for b in BASELINES}
        agg["best_base_name"] = max(agg["psnr_of"], key=agg["psnr_of"].get)
        agg["best_base"] = agg["psnr_of"][agg["best_base_name"]]
        agg["fd_B"] = agg["fd_of"]["B_diffusion"]
        # No more invented detail than what the idea replaces: its own base.
        ref = agg["fd_of"][ref_base]
        agg["fd_ref"] = ref
        agg["ref_base"] = ref_base
        agg["admissible"] = agg["fd"] <= max(1.1 * ref, ref + 0.01)
        agg["fd_ratio"] = agg["fd"] / max(1.1 * ref, ref + 0.01)
        for e in idea.extra:
            vals = {b: _mean([r["extra_of"][e][b] for r in rows]) for b in BASELINES}
            agg[f"{e}_of"] = vals
            pick = max if e.partition(":")[0] in HIGHER_BETTER else min
            fin = {b: v for b, v in vals.items() if np.isfinite(v)}
            agg[f"{e}_base"] = pick(fin.values()) if fin else float("nan")
        res[scene] = agg
    return res


def _judge(idea: Idea, res: dict, scenes, ref_base: str) -> tuple[bool, str, float, float]:
    reasons = []
    ok_bar, why = idea.bar(res)
    if not ok_bar:
        reasons.append(f"bar: {why}")
    # Do no harm: a sentinel may not fall more than 0.1 dB below what the idea
    # replaces, its own base.
    worst_sent = min(res[s]["psnr"] - res[s]["psnr_of"][ref_base] for s in _sentinels(idea) if s in res)
    if worst_sent < SENTINEL_DB:
        reasons.append(f"sentinel {worst_sent:+.2f} dB")
    judged = _judged(idea, scenes)
    worst_fd = max(res[s]["fd_ratio"] for s in judged)
    if worst_fd > 1:
        bad = [s for s in judged if not res[s]["admissible"]]
        reasons.append(f"false detail over bound on {bad}")
    return not reasons, "; ".join(reasons) or why, worst_sent, worst_fd


def _row(idea_name, tier, params, ok, reason, ws, wf, secs) -> None:
    CSV.parent.mkdir(parents=True, exist_ok=True)
    with open(CSV, "a", newline="") as f:
        csv.writer(f).writerow([time.strftime("%Y-%m-%dT%H:%M:%S"), idea_name, tier, json.dumps(params),
                                int(ok), reason, f"{ws:.3f}", f"{wf:.3f}", f"{secs:.1f}"])


def _table(res: dict, scenes, idea: Idea) -> None:
    cols = ["psnr", "best_base", "best_base_name", "fd", "fd_ref", "fd_B", *idea.extra]
    print(f"{'scene':<20}" + "".join(f"{c[:16]:>18}" for c in cols))
    for s in scenes:
        r = res[s]
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:>18}" if isinstance(v, str) else f"{v:>18.4g}")
        print(f"{s:<20}" + "".join(cells))
        for e in idea.extra:
            print(f"{'':<20}{e} best base {r[e + '_base']:.4g}")


def _evaluate(idea: Idea, params: dict, scenes, seeds, isos, n) -> dict:
    warm(scenes, seeds, isos, n)
    merged = {(s, iso): _avg_rows([score_case(idea, params, s, sd, iso, n) for sd in seeds], idea)
              for s in scenes for iso in isos}
    return _summarise(idea, merged, _ref(idea, params))


def _avg_rows(rows, idea):
    out = {k: _mean([r[k] for r in rows]) for k in ("psnr", "fd", *idea.extra)}
    out["psnr_of"] = {b: _mean([r["psnr_of"][b] for r in rows]) for b in BASELINES}
    out["fd_of"] = {b: _mean([r["fd_of"][b] for r in rows]) for b in BASELINES}
    out["extra_of"] = {e: {b: _mean([r["extra_of"][e][b] for r in rows]) for b in BASELINES} for e in idea.extra}
    return out


def _tier(tier: str, idea: Idea, params: dict, work) -> dict:
    limit = BUDGET[tier.split("-")[0]]
    res, secs, timed_out = budget.run(work, limit)
    if timed_out:
        _row(idea.name, tier, params, False, f"timeout after {limit} s", float("nan"), float("nan"), secs)
        return {"pass": False, "reason": "timeout", "seconds": secs, "score": float("-inf")}
    res["seconds"] = secs
    _row(idea.name, tier, params, res["pass"], res["reason"], res.get("worst_sentinel", float("nan")),
         res.get("worst_fd", float("nan")), secs)
    return res


def t0(idea: Idea, params: dict = {}) -> dict:
    def work():
        fails = {k: v for k, v in invariants.check(lambda cfa: idea.method(cfa, **params),
                                                    changes_tone=idea.changes_tone,
                                                    hdr_clip=idea.hdr_clip).items() if v}
        c = case("texture", 0, None, 256)
        t = time.time(); idea.method(c.cfa, **params); dt = time.time() - t
        if dt > 1.0:
            fails["cost"] = f"{dt:.2f} s per 256²"
        return {"pass": not fails, "reason": json.dumps(fails) if fails else f"ok, {dt:.2f} s per 256²",
                "cost": dt}
    return _tier("t0", idea, params, work)


def t1(idea: Idea, params: dict = {}, home_only: bool = False, quiet: bool = False) -> dict:
    scenes = list(dict.fromkeys(idea.home if home_only else (*idea.home, *_sentinels(idea))))

    def work():
        res = _evaluate(idea, params, scenes, **T1)
        ok, reason, ws, wf = (_judge(idea, res, scenes, _ref(idea, params)) if not home_only
                              else (*idea.bar(res), 0.0, 0.0))
        score = _mean([res[s]["psnr"] - res[s]["best_base"] for s in idea.home if res[s]["admissible"]])
        if not quiet:
            _table(res, scenes, idea)
        return {"pass": ok, "reason": reason, "worst_sentinel": ws, "worst_fd": wf,
                "score": score if np.isfinite(score) else float("-inf"), "results": _strip(res, scenes)}
    return _tier("t1" if not home_only else "t1-home", idea, params, work)


def _strip(res, scenes):
    return {s: {k: v for k, v in res[s].items()} for s in scenes}


def real_panel(idea: Idea, params: dict) -> dict:
    from moire.rust import rust_modes
    crops = sorted((HERE / "data" / "crops").glob("*/*_v.npy"))
    cfas = [load_dump(p.parent, p.name.removesuffix("_v.npy")) for p in crops]
    bases = rust_modes(cfas)
    out = {}
    for p, cfa, b in zip(crops, cfas, bases):
        o = _clamp(idea.method(cfa, **params))
        bo = b.get(idea.base, b["rust_pixel_local"])
        name = p.parent.name.split("_", 1)[1]
        out[name] = {"carrier_energy": metrics.carrier_energy(o), "carrier_energy_base": metrics.carrier_energy(bo),
                     "flat_noise": metrics.flat_noise(o), "flat_noise_base": metrics.flat_noise(bo)}
    return out


def t2(idea: Idea, params: dict = {}) -> dict:
    scenes = list(CASES)

    def work():
        res = _evaluate(idea, params, scenes, **T2)
        ok, reason, ws, wf = _judge(idea, res, scenes, _ref(idea, params))
        _table(res, scenes, idea)
        real = real_panel(idea, params) if idea.real else {}
        if real:
            for k, v in real.items():
                print(f"real {k:<12} carrier {v['carrier_energy']:.4g} (base {v['carrier_energy_base']:.4g})"
                      f"  noise {v['flat_noise']:.4g} (base {v['flat_noise_base']:.4g})")
            if idea.real_bar is not None:
                rok, rwhy = idea.real_bar(real)
                ok, reason = ok and rok, f"{reason}; real: {rwhy}"
        return {"pass": ok, "reason": reason, "worst_sentinel": ws, "worst_fd": wf, "real": real,
                "results": _strip(res, scenes)}
    return _tier("t2", idea, params, work)


def _beyond(values, winner):
    """One grid step past the edge the winner sits on, or None."""
    vs = sorted(set(values))
    if len(vs) < 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in vs):
        return None
    if winner == vs[-1]:
        a, b = vs[-2], vs[-1]
    elif winner == vs[0]:
        a, b = vs[1], vs[0]
    else:
        return None
    nxt = b * b / a if a > 0 and b > 0 else b + (b - a)
    return type(b)(nxt) if isinstance(b, int) and float(nxt).is_integer() else nxt


def tune(idea: Idea, settings: list[dict]) -> dict:
    """Successive halving on T1: <= 6 settings on the home scenes, the best 2
    on full T1, then <= 4 settings past any grid edge the winner sits on."""
    settings = settings[:6]
    home = [(t1(idea, s, home_only=True), s) for s in settings]
    home.sort(key=lambda rs: rs[0].get("score", float("-inf")), reverse=True)
    full = [(t1(idea, s), s) for _, s in home[:2]]
    best_r, best = max(full, key=lambda rs: (rs[0]["pass"], rs[0].get("score", float("-inf"))))
    ext = []
    for key in best:
        nxt = _beyond([s[key] for s in settings if key in s], best[key])
        if nxt is not None:
            ext.append({**best, key: nxt})
    for s in ext[:4]:
        r = t1(idea, s)
        if (r["pass"], r.get("score", float("-inf"))) > (best_r["pass"], best_r.get("score", float("-inf"))):
            best_r, best = r, s
    print("TUNED", idea.name, json.dumps(best), "pass" if best_r["pass"] else "fail", best_r.get("reason", ""))
    return best


def main(argv) -> None:
    ideas = load_all()
    name, tier = argv[0], argv[1]
    arg = json.loads(argv[2]) if len(argv) > 2 else ({} if tier != "tune" else [])
    idea = ideas[name]
    fn = {"t0": t0, "t1": t1, "t2": t2, "tune": tune}[tier]
    r = fn(idea, arg)
    if tier != "tune":
        print(f"{name} {tier}: {'PASS' if r['pass'] else 'FAIL'} ({r['reason']}) in {r['seconds']:.1f} s")


if __name__ == "__main__":
    main(sys.argv[1:])
