"""Scores trained encoders (bandloss checkpoints, or any lejepa checkpoint) on held-out sequences of one speed setting.
Per encoder:  dense R2 of the latents from h (information kept) | latent MCC raw (coordinates as trained) | latent MCC after the best POST-HOC rotation
(joint diagonalisation of the lag-difference matrices, chosen WITHOUT latents: this is the strong classical readout the training signals must beat)
| lag-band readout (fraction of ceiling, leakage, nulls) from lagband.py.
Pilot gate (fixed before running): a trained variant counts as an improvement over the control only if its MCC after the same post-hoc rotation beats the
control's by >= 0.10, or its dense R2 beats the control's by >= 0.10.
python src/bandloss_eval.py --ckpts checkpoints/lejepa_seed0_steps20000.pt checkpoints/*.pt --setting base"""
import argparse, json, sys
from argparse import Namespace
from pathlib import Path
import numpy as np
import torch

sys.dont_write_bytecode = True
import sys as _s; from pathlib import Path as _P; _s.path.insert(0, str(_P(__file__).resolve().parents[1])); import paths  # noqa: E402  (all project folders on sys.path)
import clips_dynamic as D
import lagband as L
from metrics import dense_r2, latent_mcc

GATE = 0.10


def joint_rotation(Ms, restarts=8, iters=600):
    """Orthogonal R minimising the off-diagonal energy of R M R^T summed over the matrices Ms; the restart with the lowest objective wins (no latents used)."""
    d, best = Ms[0].shape[0], None
    for _ in range(restarts):
        A = torch.nn.Parameter(0.5 * torch.randn(d, d, dtype=torch.double))
        opt = torch.optim.Adam([A], lr=0.05)
        for _ in range(iters):
            R = torch.matrix_exp(A - A.T)
            obj = sum(((R @ M @ R.T) - torch.diag(torch.diag(R @ M @ R.T))).square().sum() / torch.trace(M).square() for M in Ms)
            opt.zero_grad()
            obj.backward()
            opt.step()
        if best is None or obj.item() < best[0]:
            best = (obj.item(), torch.matrix_exp(A - A.T).detach())
    return best[1]


def score(path, setting, seqs, T, seed, device="cpu"):
    emb, mean, W, kind, tseed, steps = L.load_encoder(path, device)
    z = D.simulate(setting, seqs, T, 300 + seed)
    H = ((L.embed(emb, z, 0.0, 7 + seed, device) - mean) @ W).double().numpy()
    zf, hf = (torch.tensor(x[:, ::8].reshape(-1, x.shape[-1])) for x in (z.double().numpy(), H))
    R = joint_rotation([torch.tensor(L.lag_moment(H, t)) for t in D.LAGS])
    lag = L.run(Namespace(encoder=path, device=device, setting=setting, sigma=0.0, seqs=seqs, seqs_test=max(16, seqs // 3), T=T, res=0), seed)
    ok = [f for f in L.NAMES if lag["factors"][f]["predicted"]["frac"] is not None]
    m = lambda arm, key="frac": float(np.mean([lag["factors"][f][arm][key] for f in ok]))
    return dict(ckpt=Path(path).name, variant=torch.load(path, map_location="cpu").get("variant", "reference"), setting=setting, r2=dense_r2(zf, hf), mcc_raw=latent_mcc(zf, hf), mcc_rotated=latent_mcc(zf, hf @ R.T),
                lagband=dict(predicted=m("predicted"), shuffled=m("shuffled"), random=m("random"), variance=m("variance"), leak=m("predicted", "leak"), ceiling=lag["ceiling"],
                             per_factor={f: lag["factors"][f]["predicted"]["frac"] for f in ok}))


def gate(rows, control="plain"):
    """Per variant: improvement over the control on MCC after rotation and on dense R2 (differences), and whether the pre-fixed gate is met."""
    ref = next(r for r in rows if r["variant"] == control)
    return {r["ckpt"]: dict(d_mcc_rotated=r["mcc_rotated"] - ref["mcc_rotated"], d_r2=r["r2"] - ref["r2"], passes=bool(r["mcc_rotated"] - ref["mcc_rotated"] >= GATE or r["r2"] - ref["r2"] >= GATE))
            for r in rows if r["variant"] not in (control, "reference")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--setting", default="base", choices=list(D.SETTINGS))
    ap.add_argument("--seqs", type=int, default=48)
    ap.add_argument("--T", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=str(paths.RESULTS / "bandloss_pilot.json"))
    a = ap.parse_args()
    torch.manual_seed(0)
    rows = [score(p, a.setting, a.seqs, a.T, a.seed, a.device) for p in a.ckpts]
    for r in rows:
        print(f"{r['variant']:9s} {r['ckpt']:36s} R2 {r['r2']:.3f}  MCC raw {r['mcc_raw']:.3f}  rotated {r['mcc_rotated']:.3f}  lag-band {r['lagband']['predicted']:.2f} (nulls {r['lagband']['shuffled']:.2f}/{r['lagband']['random']:.2f}/{r['lagband']['variance']:.2f}) leak {r['lagband']['leak']:.2f}")
    g = gate(rows) if any(r["variant"] == "plain" for r in rows) else {}
    print("gate (>= %.2f over plain):" % GATE, json.dumps(g, indent=1))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(dict(rows=rows, gate=g, gate_threshold=GATE)))


if __name__ == "__main__":
    main()
