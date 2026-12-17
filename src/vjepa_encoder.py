"""Frozen V-JEPA 2.1 encoder as an embedding function (torch.hub, facebookresearch/vjepa2). Images are fed as static clips:
the 96x96 frame is upsampled to the model resolution and repeated T times; the embedding is the mean over all patch tokens."""
import torch
import torch.nn.functional as F

MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)  # ImageNet statistics (assumption: the V-JEPA preprocessor uses these; verified on the pod)


def vjepa_fn(device, entry="vjepa2_1_vit_large_384", res=384, frames=2):
    out = torch.hub.load("facebookresearch/vjepa2", entry)
    enc = (out[0] if isinstance(out, tuple) else out).to(device).eval()
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def fn(x, bs=64):
        outs = []
        for s in range(0, len(x), bs):
            v = F.interpolate(x[s:s + bs], size=res, mode="bilinear", align_corners=False)
            v = ((v - mean) / std).unsqueeze(2).repeat(1, 1, frames, 1, 1)  # (B, 3, T, H, W)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):  # fp32 weights, bf16 compute (a pure .half() model mixes dtypes inside the RoPE attention)
                tok = enc(v)
            tok = tok[0] if isinstance(tok, (tuple, list)) else tok
            outs.append(tok.float().mean(1))
        return torch.cat(outs)
    return fn
