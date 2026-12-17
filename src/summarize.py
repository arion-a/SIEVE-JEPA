"""Markdown tables from run_discrete.py JSONs. python src/summarize.py <results_dir> [pairs=120000]
Per encoder x factor, mean/median over seeds and draws, whitened embeddings:
  r_hat  = automatic rank (mirror rule on the operator's spectrum, no labels); recovery (frac of ceiling, leakage) is read at r_hat.
  B = matched-pairs operator S_k, A = ladder operator dM_k.  L-1 = rank bound of S_k.  n/a = factor not readable (ceiling < 0.10)."""
import glob, json, sys
from collections import defaultdict
import numpy as np

NAMES = {"random": "random CNN", "ae": "autoencoder", "vae": "beta-VAE", "lejepa": "LeJEPA", "dino": "DINOv2", "vjepa": "V-JEPA 2.1"}


def cells(d, n):
    v = d["variants"]["white"]
    for run, per in v["runs"].items():
        if run.startswith(f"n{n}_"):
            for f, x in per.items():
                yield f, x, v["ceiling"]["test"][f], v["exact"][f]


def fmt(xs, p=2):
    xs = [x for x in xs if x is not None]
    return f"{np.mean(xs):.{p}f}" if xs else "n/a"


def main(root, n=120000):
    by = defaultdict(lambda: defaultdict(list))
    order = None
    for p in sorted(glob.glob(f"{root}/*_seed*.json")):
        d = json.load(open(p))
        order = order or list(d["variants"]["white"]["exact"])
        for f, x, ceil, ex in cells(d, n):
            c = by[(d["encoder"], f)]
            c["ceil"].append(ceil); c["Lm1"].append(ex["L_minus_1"]); c["Bnz"].append(ex["B_nonzero"]); c["Anz"].append(ex["A_nonzero"])
            for k in "BA":
                c[f"r{k}"].append(x[k]["r_mirror"])
                m = x[k]["at_mirror"]
                c[f"frac{k}"].append(m["frac"]); c[f"leak{k}"].append(m["leak"] if m["frac"] is not None else None)
            c["lab_r"].append(x["B"]["label_rule"]["selected_r"]); c["lab_frac"].append(x["B"]["label_rule"]["frac_sel"])
    encs = [e for e in NAMES if any(k[0] == e for k in by)]
    print(f"## Matched-pairs automatic rank, whitened, {n} pairs per type (mean over seeds and draws; r_hat median)\n")
    print("| encoder | factor | ceiling | L-1 | exact rank B | exact rank A | r_hat B | r_hat A | frac@r_hat B | leak B | frac@r_hat A | leak A | label-rule r (B) | frac (B) |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for e in encs:
        for f in order:
            c = by[(e, f)]
            med = lambda xs: f"{np.median(xs):.0f}"
            print(f"| {NAMES[e]} | {f} | {fmt(c['ceil'])} | {c['Lm1'][0]} | {med(c['Bnz'])} | {med(c['Anz'])} | {med(c['rB'])} | {med(c['rA'])} | "
                  f"{fmt(c['fracB'])} | {fmt(c['leakB'])} | {fmt(c['fracA'])} | {fmt(c['leakA'])} | {fmt([x for x in c['lab_r'] if x])} | {fmt(c['lab_frac'])} |")
    print("\n## Mean over readable factors (frac@r_hat)\n\n| encoder | B frac | B leak | A frac | A leak | share r_hat B within +-1 of L-1 |\n|---|---|---|---|---|---|")
    for e in encs:
        cs = [by[(e, f)] for f in order]
        ok = [f for f, c in zip(order, cs) if c["fracB"] and c["fracB"][0] is not None]
        g = lambda key: fmt([np.mean([x for x in by[(e, f)][key] if x is not None]) for f in ok])
        near = np.mean([abs(r - c["Lm1"][0]) <= 1 for c in cs for r in c["rB"]])
        print(f"| {NAMES[e]} | {g('fracB')} | {g('leakB')} | {g('fracA')} | {g('leakA')} | {near:.2f} |")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 120000)
