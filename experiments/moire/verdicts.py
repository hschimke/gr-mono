"""One verdict per idea from results/gates.csv and results/ladder.csv.

    uv run python verdicts.py        # prints a markdown table

An idea that reached the ladder takes its verdict from its last T1/T2 row;
one that didn't, from its gate."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
# Ladder idea -> the gate that let it through, when the names differ.
GATE_OF = {
    "spectral": "spectral_tone",
    "hdr_clip": "9a_hdr_clip",
    "diffraction": "9b_diffraction",
    "photon": "1_photon",
    "kspace": "2_kspace",
    "selfboot": "3_selfboot",
    "fisherrao": "4_fisherrao",
    "hankel": "5_hankel",
    "isophote": "6_isophote",
    "mdl": "7_mdl",
    "uot": "8_uot",
}


def _rows(path: Path) -> list[list[str]]:
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return [r for r in csv.reader(f) if r]


def table(results: Path = RESULTS) -> list[dict]:
    gates = {r[1]: r for r in _rows(Path(results) / "gates.csv")}   # last row per gate wins
    ladder: dict[str, list[list[str]]] = {}
    for r in _rows(Path(results) / "ladder.csv"):
        ladder.setdefault(r[1], []).append(r)
    out = []
    for idea, rows in ladder.items():
        g = gates.get(GATE_OF.get(idea, idea))
        decisive = [r for r in rows if r[2] in ("t1", "t2")]
        if not decisive:
            verdict, why = "climbing", rows[-1][5]
        else:
            last = decisive[-1]
            passed = last[4] == "1"
            verdict = ("promoted" if passed else "parked at T2") if last[2] == "t2" else \
                      ("climbing" if passed else "parked at T1")
            why = last[5]
        out.append({"idea": idea, "verdict": verdict, "deciding": why,
                    "gate": f"{g[1]} {g[3]} (≥/≤ {g[4]})" if g else "",
                    "seconds": round(sum(float(r[-1]) for r in rows if r[-1] not in ("", "nan")), 1)})
    shown = {GATE_OF.get(i, i) for i in ladder}
    for name, g in gates.items():
        if name in shown:
            continue
        alive = g[2] == "1"
        out.append({"idea": name, "verdict": "alive at gate" if alive else "killed at gate",
                    "deciding": f"{g[3]} vs threshold {g[4]}", "gate": f"{name} {g[3]} (≥/≤ {g[4]})",
                    "seconds": None})
    return out


def markdown(rows: list[dict]) -> str:
    lines = ["| Idea | Verdict | Deciding result | Ladder seconds |", "|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['idea']} | {r['verdict']} | {r['deciding']} | {r['seconds'] if r['seconds'] is not None else '–'} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(markdown(table(Path(sys.argv[1]) if len(sys.argv) > 1 else RESULTS)))
