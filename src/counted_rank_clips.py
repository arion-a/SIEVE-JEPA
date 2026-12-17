"""sieve_matched_pairs on the moving-disc LeJEPA encoders with the block width (a) supplied (true widths 2,2,1,1,1) and (b) counted from the spectrum (mirror rule).  Same pairs, same scoring as head_to_head.py.
python src/counted_rank_clips.py --ckpts checkpoints/lejepa_seed0_steps20000.pt checkpoints/lejepa_plain_seed{0,1,2}_steps20000.pt --out results/counted_rank_clips.json"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import torch

sys.dont_write_bytecode = True
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402
import head_to_head as H
import lagband as L
import clips_continuous as C
import regression_baseline as DC
import matched_pairs_core as core
import sieve_core as sc
from compare_dsreg_clips import moment as pair_moment, share_pairs
from world import sample_latents

CPU = torch.device("cpu")


def run(path, a):
    emb, mean, W, kind, tseed, steps = L.load_encoder(path, "cpu")
    h = torch.no_grad()(lambda z, bs=2000: torch.cat([(emb(C.observe(z[i:i + bs])) - mean) @ W for i in range(0, len(z), bs)]))
    with torch.no_grad():
        ev = DC.eval_set(h, a.probe, tseed)
        Hn, Zn, sp = ev["Hn"], ev["Zn"], ev["sp"]
        ceil = sc._r2(Hn, Zn, H.GC, sp["train"], sp["test"], [Hn.shape[1]])[0]
        za, zb = sample_latents(a.pairs, C.N_LATENT, CPU), sample_latents(a.pairs, C.N_LATENT, CPU)
        Ha = h(za)
        M_full = pair_moment(Ha, h(zb))
        S = [core.isolate(M_full, pair_moment(Ha, h(share_pairs(za, zb, idx)))) for idx in H.GC]
    eig = [core.eig_desc(s) for s in S]
    counted = [core.mirror_rank(w) for w, _ in eig]
    out = dict(ckpt=Path(path).name, true_widths=H.WIDTHS, counted_widths=counted)
    for name, ms in (("supplied", H.WIDTHS), ("counted", [max(1, c) for c in counted])):
        out[name] = H.summarise(H.subspace_blocks(Hn, [V[:, :m] for (_, V), m in zip(eig, ms)]), Zn, sp, ceil)
    print(out["ckpt"], "counted widths", counted, "| supplied frac %.2f leak %.2f | counted frac %.2f leak %.2f" % (out["supplied"]["frac"], out["supplied"]["leak"], out["counted"]["frac"], out["counted"]["leak"]), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--probe", type=int, default=5000)
    ap.add_argument("--pairs", type=int, default=30000)
    ap.add_argument("--out", default=str(paths.RESULTS / "counted_rank_clips.json"))
    a = ap.parse_args()
    rows = [run(p, a) for p in a.ckpts]
    for arm in ("supplied", "counted"):
        print(arm, "mean frac %.2f leak %.2f" % (np.mean([r[arm]["frac"] for r in rows]), np.mean([r[arm]["leak"] for r in rows])))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(rows=rows, args=vars(a))))


if __name__ == "__main__":
    main()
