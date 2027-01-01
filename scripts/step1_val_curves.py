"""Step 1: compare validation curves of none vs gate variants from existing logs (csi300)."""
import pathlib
import re

import numpy as np

root = pathlib.Path(__file__).resolve().parent.parent
logs = root / "logs"


def parse_curve(blob: str) -> dict:
    out = {}
    for line in re.split(r"[\r\n]+", blob):
        m = re.search(r"Epoch=(\d+)/100", line)
        if not m:
            continue
        ma = re.search(r"Val AR=(-?[0-9.]+)", line)
        if ma:
            out[int(m.group(1))] = float(ma.group(1))
    return out


def get_none_curve(seed: int):
    # seed 0 comes from the S1 log; seeds 1-4 from the S3 driver log sections
    cands = []
    for fname in ["s1_teacher.log", "s2_teacher.log", "s3_teacher.log", "s3_teacher_run1.log", "s3_teacher2.log"]:
        p = logs / fname
        if not p.exists():
            continue
        t = p.read_text(encoding="utf-8", errors="replace")
        # S3 driver sections
        for m in re.finditer(rf"===== [0-9: -]+ none seed{seed} csi300 =====(.*?)(?====== |\Z)", t, re.S):
            cands.append(parse_curve(m.group(1)))
        # teacher_main banners
        m = re.search(rf"Training teacher 'none' on csi300, seed {seed}(.*?)(?=Training teacher '|\Z)", t, re.S)
        if m:
            cands.append(parse_curve(m.group(1)))
    cands = [c for c in cands if len(c) >= 90]
    return max(cands, key=len) if cands else {}


variants = {
    "same": "cs_gate",
    "rand": "cs_gate_rand",
    "const": "cs_gate_const",
    "roll": "cs_gate_placebo",
}
curves = {"none": {}}
for s in range(5):
    curves["none"][s] = get_none_curve(s)
for k, pref in variants.items():
    curves[k] = {}
    for s in range(5):
        t = (logs / f"{pref}_csi300_s{s}.log").read_text(encoding="utf-8", errors="replace")
        curves[k][s] = parse_curve(t)

print("coverage (epochs parsed):")
for k in curves:
    print(" ", k, [len(curves[k][s]) for s in range(5)])


def summarize(c: dict) -> dict:
    eps = sorted(c)
    vals = np.array([c[e] for e in eps])
    final = c.get(100, vals[-1])
    best_i = int(vals.argmax())
    return {
        "final": final,
        "best": float(vals[best_i]),
        "best_ep": eps[best_i],
        "e60": c.get(60, np.nan),
        "last10": float(vals[-10:].mean()),
        "mean_all": float(vals.mean()),
    }


print("\nfinal Val AR (epoch 100) / max Val AR (epoch):")
for k in curves:
    row = []
    for s in range(5):
        sm = summarize(curves[k][s])
        row.append(f"s{s}: {sm['final']:.3f}/{sm['best']:.3f}({sm['best_ep']})")
    print(f"  {k:5s}", " | ".join(row))

print("\npaired diff vs none (mean over seeds):")
names = ["final", "best", "e60", "last10", "mean_all"]
for k in ["same", "rand", "const", "roll"]:
    diffs = []
    for s in range(5):
        a = summarize(curves[k][s])
        b = summarize(curves["none"][s])
        diffs.append([a[n] - b[n] for n in names])
    d = np.array(diffs)
    print(f"  {k:5s}", " ".join(f"{n}={d[:,i].mean():+.3f}" for i, n in enumerate(names)))
