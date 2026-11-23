import numpy as np
import torch
import torch.nn.functional as F
from config import GRADCAM_TOP_K, PATCH_SIZE
from model import VIT_GRID
from preprocessing import patch_transforms

# ── Explainability: attention map + Grad-CAM ──────────────────────────────────
def vit_gradcam_bag(model, bag, clinical, task='subtype', class_idx=None, layer='norm1'):
    """
    Class-specific Grad-CAM for the ViT-MIL model (copied from 04_gradcam_vit.ipynb).
    bag      : (N,3,224,224) normalised patches (or (1,N,3,224,224))
    clinical : (5,) or (1,5) normalised clinical vector
    task     : 'ER' | 'PR' | 'HER2' | 'subtype'
    class_idx: target class (None -> model's predicted class for that task)
    Returns: dict(cams=(N,14,14) numpy in [0,1], attn=(N,) numpy, probs=(C,) numpy, class_idx=int, outputs=dict)

    Target layer = blocks[-1].norm1 (the input to the last block's attention). Hooking the OUTPUT of the last
    block gives all-zero gradients on patch tokens, because the head reads only the CLS token after that block.
    """
    model.eval()
    blk = model.feature_extractor.blocks[-1]
    target = blk.norm1 if layer == 'norm1' else blk
    acts, grads = {}, {}
    counter = {'i': 0}

    def fwd_hook(mod, inp, out):
        i = counter['i']; counter['i'] += 1
        acts[i] = out.detach()
        out.register_hook(lambda g, i=i: grads.__setitem__(i, g.detach()))

    h = target.register_forward_hook(fwd_hook)
    try:
        bag = bag.to(next(model.parameters()).device)
        clinical = clinical.to(bag.device)
        if clinical.dim() == 1: clinical = clinical.unsqueeze(0)
        with torch.enable_grad():
            outputs, attn = model(bag, clinical)           # fp32, no autocast
            logits = outputs[task].float()
            if class_idx is None: class_idx = int(logits.argmax(1))
            model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()
    finally:
        h.remove()

    cams = []
    for i in range(counter['i']):                           # sub-batches in order
        a, g = acts[i], grads[i]                            # (B, 197, C)
        w = g[:, 1:, :].mean(dim=1, keepdim=True)           # channel weights from patch tokens
        cam = F.relu((w * a[:, 1:, :]).sum(-1))             # (B, 196)
        cams.append(cam)
    cams = torch.cat(cams, 0).reshape(-1, VIT_GRID, VIT_GRID).cpu().numpy()
    mx = cams.reshape(len(cams), -1).max(1)[:, None, None]
    cams_n = np.where(mx > 0, cams / np.maximum(mx, 1e-12), 0.0)    # per-patch normalisation for display
    return dict(cams=cams_n, cams_raw=cams, attn=attn.detach().cpu().numpy().ravel(),
                probs=torch.softmax(logits.detach(), 1).cpu().numpy()[0], class_idx=class_idx,
                outputs={k: v.detach() for k, v in outputs.items()})

def _vit_gradcam_top(model, patches, feats, clin_t, top, target_idx):
    """Same Grad-CAM as vit_gradcam_bag (blocks[-1].norm1, gradient of the bag-level subtype logit), but only
    the `top` patches are re-run through the ViT with gradients. The other patches use their features from
    extract_features as constants: each patch goes through the ViT on its own, so the logit and the
    gradients for the top patches are the same. Returns raw CAMs (len(top),14,14), in `top` order."""
    acts = []
    def fwd_hook(mod, inp, out):
        out.retain_grad()
        acts.append(out)
    h = model.feature_extractor.blocks[-1].norm1.register_forward_hook(fwd_hook)
    try:
        with torch.enable_grad():
            # Parameters are frozen, so the input carries the gradient path to the hooked layer
            x = torch.stack([patch_transforms(patches[i][0]) for i in top]).requires_grad_(True)
            bag_feats = feats.clone()
            bag_feats[torch.from_numpy(top)] = model.embed_patches(x)
            outputs, _ = model.predict_from_features(bag_feats, clin_t)
            outputs["subtype"].float()[0, target_idx].backward()
    finally:
        h.remove()
    cams = []
    for a in acts:                                          # sub-batches in order, (B, 197, C)
        g, a = a.grad, a.detach()
        w = g[:, 1:, :].mean(dim=1, keepdim=True)           # channel weights from patch tokens
        cams.append(F.relu((w * a[:, 1:, :]).sum(-1)))      # (B, 196)
    return torch.cat(cams, 0).reshape(-1, VIT_GRID, VIT_GRID).cpu().numpy()

def vit_gradcam_patches(model, patches, clin_t, attn, target_idx, k=GRADCAM_TOP_K, feats=None):
    """ViT Grad-CAM for the predicted subtype on the whole bag, returned for the top-k
    attention patches at patch resolution. Display only: near-white pixels (all RGB > 235)
    are masked out and each CAM is normalised over tissue pixels only.
    With `feats` (from extract_features) only the top-k patches are re-run with gradients (same result,
    faster); without it, the whole bag is (vit_gradcam_bag).
    Returns (top, cams (k,H,W) in [0,1], tissue masks (k,H,W) bool)."""
    import cv2
    top = np.argsort(attn)[::-1][:min(k, len(patches))].copy()
    if feats is not None:
        raw = _vit_gradcam_top(model, patches, feats, clin_t, top, target_idx)
    else:
        # Parameters are frozen, so the input carries the gradient path to the hooked layer
        bag = torch.stack([patch_transforms(p) for p, _, _ in patches]).requires_grad_(True)
        raw = vit_gradcam_bag(model, bag, clin_t, task='subtype', class_idx=target_idx)["cams_raw"][top]
    cams, masks = [], []
    for j, i in enumerate(top):
        patch  = patches[i][0]
        cam    = cv2.resize(raw[j].astype(np.float32), patch.shape[1::-1],
                            interpolation=cv2.INTER_CUBIC).clip(0, None)
        tissue = ~(patch > 235).all(axis=2)
        peak   = cam[tissue].max() if tissue.any() else 0.0
        cams.append(np.where(tissue, cam / peak, 0.0) if peak > 0 else np.zeros_like(cam))
        masks.append(tissue)
    return top, np.stack(cams).astype(np.float32), np.stack(masks)

def _overlay(image, heat, mask=None, alpha=0.45):
    import cv2
    heat_u8  = np.uint8(np.clip(heat, 0, 1) * 255)
    heat_rgb = cv2.cvtColor(cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET), cv2.COLOR_BGR2RGB)
    blended  = cv2.addWeighted(image, 1 - alpha, heat_rgb, alpha, 0)
    if mask is None:
        return blended
    return np.where(mask[..., None], blended, image)

def build_explanations(display_img, scale, patches, attn, top, cams, masks=None):
    """Project patch-level attention and Grad-CAM back onto the display image.
    `masks` (optional, per top patch): only these pixels get the Grad-CAM colour."""
    import cv2
    h, w   = display_img.shape[:2]
    ps     = max(1, int(round(PATCH_SIZE * scale)))
    attn_m = np.zeros((h, w), np.float32)
    cov    = np.zeros((h, w), bool)
    a_norm = (attn - attn.min()) / (attn.max() - attn.min() + 1e-12)
    for (_, y, x), a in zip(patches, a_norm):
        ys, xs = int(y * scale), int(x * scale)
        attn_m[ys:ys + ps, xs:xs + ps] = a
        cov[ys:ys + ps, xs:xs + ps]    = True

    cam_m   = np.zeros((h, w), np.float32)
    cam_cov = np.zeros((h, w), bool)
    for j, (idx, cam) in enumerate(zip(top, cams)):
        _, y, x = patches[idx]
        ys, xs  = int(y * scale), int(x * scale)
        tile    = cv2.resize(cam.astype(np.float32), (ps, ps), interpolation=cv2.INTER_LINEAR)
        hh, ww  = cam_m[ys:ys + ps, xs:xs + ps].shape
        cam_m[ys:ys + hh, xs:xs + ww]   = tile[:hh, :ww]
        if masks is None:
            cam_cov[ys:ys + hh, xs:xs + ww] = True
        else:
            m = cv2.resize(masks[j].astype(np.uint8), (ps, ps), interpolation=cv2.INTER_NEAREST) > 0
            cam_cov[ys:ys + hh, xs:xs + ww] = m[:hh, :ww]

    gallery = []
    for j, (idx, cam) in enumerate(zip(top, cams)):
        patch = patches[idx][0]
        tile  = cv2.resize(cam.astype(np.float32), patch.shape[1::-1], interpolation=cv2.INTER_LINEAR)
        gallery.append({"patch": patch,
                        "overlay": _overlay(patch, tile, None if masks is None else masks[j]),
                        "attn": float(attn[idx]), "rank": len(gallery) + 1})

    return _overlay(display_img, attn_m, cov), _overlay(display_img, cam_m, cam_cov), gallery
