"""Frozen pretrained encoders for the continuous clips.  build(name, device) -> emb: (B, 3*T, S, S) CPU clips -> (B, D) CPU float32 embeddings (the GPU, if any, is used only inside emb).
  dino_s | dino_b : DINOv2 ViT-S/14 or ViT-B/14 on every frame (bilinear upsample 24 -> 112 px, ImageNet statistics); embedding = [mean over frames of CLS, CLS(last frame) - CLS(first frame)]
  vjepa           : V-JEPA 2.1 ViT-L/384 on the real 6-frame video (frames upsampled to RES px), mean over patch tokens; bf16 autocast on CUDA (adds ~1e-2 relative noise)
fit_whitening(emb) -> (mean, W): PCA-whitening to the top R directions, fitted on iid latent draws (the same recipe for every pretrained encoder)."""
import os
import torch
import torch.nn.functional as F
import clips_continuous as C

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
DINO = dict(dino_s="dinov2_vits14", dino_b="dinov2_vitb14")
RES = dict(dino=112, vjepa=int(os.environ.get("VJEPA_RES", 384)))      # the clips are 24 px: VJEPA_RES=112 gives ~150 tokens per clip instead of ~1700 at 384 (the 384 default is the checkpoint's native size)
R = 64


def frames(x):
    """(B, 3T, S, S) -> (B, T, 3, S, S)."""
    return x.view(len(x), C.T, 3, x.shape[-1], x.shape[-1])


def prepare(v, res, device):
    """(n, 3, S, S) frames in [0, 1] -> ImageNet-normalised (n, 3, res, res) on device."""
    m, s = (torch.tensor(t, device=device).view(1, 3, 1, 1) for t in (MEAN, STD))
    return (F.interpolate(v.to(device), size=res, mode="bilinear", align_corners=False) - m) / s


def build(name, device, bs=64):
    device = torch.device(device)
    if name in DINO:
        model = torch.hub.load("facebookresearch/dinov2", DINO[name]).to(device).eval()

        @torch.no_grad()
        def emb(x):
            out = []
            for i in range(0, len(x), bs):
                f = frames(x[i:i + bs])
                cls = model(prepare(f.flatten(0, 1), RES["dino"], device)).float().view(len(f), C.T, -1)
                out.append(torch.cat([cls.mean(1), cls[:, -1] - cls[:, 0]], 1).cpu())
            return torch.cat(out)
        return emb
    if name == "vjepa":
        out = torch.hub.load("facebookresearch/vjepa2", "vjepa2_1_vit_large_384")
        model = (out[0] if isinstance(out, tuple) else out).to(device).eval()

        @torch.no_grad()
        def emb(x):
            res = []
            for i in range(0, len(x), bs):
                f = frames(x[i:i + bs])
                v = prepare(f.flatten(0, 1), RES["vjepa"], device).view(len(f), C.T, 3, RES["vjepa"], RES["vjepa"]).transpose(1, 2)   # (B, 3, T, H, W)
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    tok = model(v)
                tok = tok[0] if isinstance(tok, (tuple, list)) else tok
                res.append(tok.float().mean(1).cpu())
            return torch.cat(res)
        return emb
    raise ValueError(f"unknown pretrained encoder {name!r}; choose from {list(DINO) + ['vjepa']}")


def fit_whitening(emb, device="cpu", n=8000, r=R, seed=0, bs=500, observe=C.observe):
    """Clips are rendered on `device`.  (mean (D,), W (D, r)): h = (e - mean) @ W has identity covariance on iid latents (top-r PCA directions, each divided by its std)."""
    z = torch.randn(n, C.N_LATENT, generator=torch.Generator().manual_seed(seed))
    E = torch.cat([emb(observe(z[i:i + bs].to(device))) for i in range(0, n, bs)]).double()
    mean = E.mean(0)
    w, V = torch.linalg.eigh(torch.cov((E - mean).T))
    w, V = w.flip(0)[:r], V.flip(1)[:, :r]
    return mean.float(), (V / w.clamp_min(1e-12).sqrt()).float()
