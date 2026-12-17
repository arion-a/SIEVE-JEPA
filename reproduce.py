"""One command: rerun the CPU experiments of the report and compare them with the stored reference results.
python reproduce.py [--only 2x2 sweep speed] [--quick]      (npm run reproduce)"""
import argparse, json, subprocess, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT, REF = ROOT / "results" / "reproduce", ROOT / "reference"
JOBS = {  # name: (script, extra args, reference file, grouping keys, scored columns)
    "2x2": ("footprint_vs_speed.py", ["--seeds", "0", "1", "2"], "footprint_vs_speed.json", ("footprint", "speeds"), ("unrotated", "random", "dsreg", "jd")),
    "sweep": ("lagband_sweep.py", [], "lagband_sweep.json", ("alpha", "K", "T"), ("raw", "random", "jd", "band")),
    "speed": ("lagband_synthetic.py", [], "lagband_synthetic.json", ("alpha", "setting"), ("predicted", "shuffled", "random", "variance", "leak")),
}


def table(rows, keys, cols):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    return {k: {c: float(np.mean([x[c] for x in v])) for c in cols} for k, v in g.items()}


def compare(name, new, ref, keys, cols):
    a, b = table(new, keys, cols), table(ref, keys, cols)
    worst = 0.0
    print(f"\n{name}: mean over seeds, new | reference")
    for k in sorted(b):
        d = {c: a[k][c] - b[k][c] for c in cols}
        worst = max(worst, max(abs(v) for v in d.values()))
        print("  " + " ".join(map(str, k)).ljust(26) + "  ".join(f"{c} {a[k][c]:.2f}|{b[k][c]:.2f}" for c in cols))
    print(f"  largest difference: {worst:.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=list(JOBS), choices=list(JOBS))
    ap.add_argument("--quick", action="store_true", help="2x2 only, one seed, short fit (about a minute): checks the pipeline, not the numbers")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in ([ "2x2"] if a.quick else a.only):
        script, extra, ref, keys, cols = JOBS[name]
        out = OUT / ref
        if a.quick:
            extra = ["--seeds", "0", "--steps", "200", "--restarts", "2", "--anchors", "128"]
        subprocess.run([sys.executable, str(ROOT / "src" / script), *extra, "--out", str(out)], check=True)
        compare(name, json.loads(out.read_text()), json.loads((REF / ref).read_text()), keys, cols)


if __name__ == "__main__":
    main()
