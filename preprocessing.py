import io, logging
import numpy as np
from PIL import Image
from config import (
    CLINICAL_FEATURES, DISPLAY_MAX_W, get_setting, LUMINAL_UNDETERMINED, MAX_DECODE_PIXELS, MAX_PATCHES, NO_TISSUE_MSG, PATCH_SIZE, TILE_MIN_TILES,
    TILE_REFUSE_BELOW, TILE_SAT_THRESHOLD, TILE_TISSUE_FRAC, TILE_TISSUE_FRAC_RELAXED, TOO_LITTLE_TISSUE_MSG
)
# torch (and model.py, which needs it) is imported where it is used, so the login page and the report helpers that
# import this module do not wait for PyTorch to load (several seconds on a small server).

# ── Preprocessing ──────────────────────────────────────────────────────────────
def _make_patch_transform(mean, std):
    """Same as torchvision T.Compose([ToPILImage(), Resize((224, 224)), ToTensor(), Normalize(mean, std)])
    (bit-identical, checked on 60 patches), without importing torchvision at start-up."""
    import torch
    m = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    s = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)
    def transform(arr):
        img = Image.fromarray(arr).resize((224, 224), Image.BILINEAR)
        t = torch.from_numpy(np.array(img, dtype=np.uint8)).permute(2, 0, 1).contiguous().float().div(255)
        return t.sub(m).div(s)
    return transform

_TRANSFORM = []

def patch_transforms(arr):
    """The ViT patch transform (built on first use; same values as before)."""
    if not _TRANSFORM:
        from model import VIT_MEAN, VIT_STD
        _TRANSFORM.append(_make_patch_transform(list(VIT_MEAN), list(VIT_STD)))
    return _TRANSFORM[0](arr)

vit_transforms = patch_transforms

def receptor_surrogate_subtype(er, pr, her2, ki67=None):
    """Surrogate subtype from receptor status, using the SAME rule that produced the
    training labels (01_data_prep refine_subtype_with_ki67): any HER2+ -> HER2(+);
    ER-/PR-/HER2- -> Triple Negative; otherwise Ki-67 <= 20% -> Luminal A, else B.
    Used only as a consistency check against the model's own subtype head."""
    if her2 == "Positive":
        return "HER2(+)"
    if er != "Positive" and pr != "Positive":
        return "Triple Negative"
    if ki67 is None:
        return LUMINAL_UNDETERMINED
    return "Luminal B" if ki67 > 20 else "Luminal A"

def lymph_display(status):
    """Lymph-node status as shown on screen and in the PDF: "Not provided" when it was not entered."""
    return "Not provided" if status in (None, "", "Unknown") or status != status else str(status)

def lymph_status(n_nodes):
    if n_nodes is None:
        return "Unknown"
    return "N0" if n_nodes == 0 else "N+(1-2)" if n_nodes <= 2 else "N+(>2)"

# 4-feature clinical tensor (age, tumour size, grade, lymph nodes). Ki-67 is not a model input.
def build_clinical_tensor(clin, stats):
    """Build the 4-d z-scored clinical vector exactly as in training.
    Units follow the training data: tumour size in cm,
    lymph nodes as the number of metastatic nodes. Unknown values are imputed
    with the training mean (z = 0)."""
    raw = {
        "age":          clin.get("age"),
        "tumour_size":  clin["tumour_size_mm"] / 10.0 if clin.get("tumour_size_mm") is not None else None,
        "hist_grade":   clin.get("hist_grade"),
        "lymph_nodes":  clin.get("lymph_nodes"),
    }
    vec = []
    for k in CLINICAL_FEATURES:
        mean, std = stats[k]
        v = raw[k]
        vec.append(0.0 if v is None else (float(v) - mean) / (std + 1e-8))
    import torch
    return torch.tensor([vec], dtype=torch.float32)

def max_slide_mp():
    """Optional upload limit in megapixels from the MAX_SLIDE_MP setting (environment or st.secrets).
    Unset, empty or not a positive number -> None (no limit; behaviour unchanged)."""
    raw = get_setting("MAX_SLIDE_MP")
    try:
        v = float(raw) if raw not in (None, "") else None
    except ValueError:
        logging.getLogger("ummc.slide").warning("MAX_SLIDE_MP=%r is not a number; no upload limit applied", raw)
        return None
    return v if v is not None and v > 0 else None

class SlideError(ValueError):
    """A problem with the uploaded image whose message is safe and meant to be shown to the user."""

def load_slide(file_bytes):
    """Decode with PIL (no OpenCV 2^30-pixel cap) at native resolution, so patches
    match the training scale. Tissue detection and display use a thumbnail, so the
    full-resolution image is never copied — only the chosen tiles are cropped.

    Images above MAX_DECODE_PIXELS (RAM safety) are JPEG-draft decoded at 1/2,
    1/4 or 1/8 scale; `downscale` records the factor so the UI can warn."""
    import cv2
    try:
        full = Image.open(io.BytesIO(file_bytes))   # reads the header only; pixels are decoded later
        w0, h0 = full.size
        max_mp = max_slide_mp()
        if max_mp is not None and w0 * h0 / 1e6 > max_mp:
            raise SlideError(f"This image is too large for this server. Please crop the tumour region to "
                             f"under {max_mp:g} megapixels.")
        downscale = 1
        while w0 * h0 / downscale ** 2 > MAX_DECODE_PIXELS and downscale < 8:
            downscale *= 2
        if downscale > 1:
            if full.format != "JPEG":
                raise SlideError(
                    f"Image is {w0:,}x{h0:,} px ({w0*h0/1e6:,.0f} megapixels) — too large to "
                    f"load. Crop the tumour region or save it as JPEG.")
            full.draft("RGB", (w0 // downscale, h0 // downscale))
        full = full.convert("RGB")
    except (OSError, Image.DecompressionBombError) as e:
        # Technical detail (e.g. "<_io.BytesIO object at 0x...>") goes to the log only
        logging.getLogger("ummc.slide").warning("Image decode failed: %s: %s", type(e).__name__, e)
        raise SlideError("This file could not be read as an image. Please upload a valid JPG or PNG file.")

    w, h   = full.size
    factor = max(1, int(np.ceil(w / DISPLAY_MAX_W)))
    thumb  = np.asarray(full.reduce(factor) if factor > 1 else full)
    if thumb.shape[1] > DISPLAY_MAX_W:
        thumb = cv2.resize(thumb, (DISPLAY_MAX_W, int(thumb.shape[0] * DISPLAY_MAX_W / thumb.shape[1])),
                           interpolation=cv2.INTER_AREA)
    gray      = cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    density   = round((cv2.countNonZero(thresh) / thresh.size) * 100, 2)
    return {"full": full, "thumb": np.ascontiguousarray(thumb), "scale": thumb.shape[1] / w,
            "density": density, "downscale": downscale, "orig_size": (w0, h0)}

def extract_tissue_patches(slide, size=PATCH_SIZE):
    """Non-overlapping size x size tiles at native resolution, mostly-white tiles
    dropped (white fraction estimated per tile on the thumbnail), then tiles without
    enough saturated (stained) pixels dropped (exact, per tile at full resolution).
    Returns [(patch_rgb, y, x)] in full-resolution coordinates. Records
    tiles_before / tiles_after / low_tissue in `slide`."""
    import cv2
    full, thumb, s = slide["full"], slide["thumb"], slide["scale"]
    w, h = full.size
    if h < size or w < size:   # small image: pad to one tile, then apply the SAME tissue checks
        padded = Image.new("RGB", (max(w, size), max(h, size)), (255, 255, 255))
        padded.paste(full)
        tile = np.asarray(padded)[:size, :size].copy()
        white_frac  = float(np.mean(cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY) > 220))
        tissue_frac = float(np.mean(cv2.cvtColor(tile, cv2.COLOR_RGB2HSV)[..., 1] > TILE_SAT_THRESHOLD))
        is_tissue = white_frac <= 0.5 and tissue_frac >= TILE_TISSUE_FRAC_RELAXED   # 1 tile -> low-tissue rule
        slide.update(tiles_before=1, tiles_after=int(is_tissue), low_tissue=True)
        if not is_tissue:
            raise SlideError(NO_TISSUE_MSG)
        raise SlideError(TOO_LITTLE_TISSUE_MSG)   # one tile is always below TILE_REFUSE_BELOW

    n_rows, n_cols = h // size, w // size
    white = (cv2.cvtColor(thumb, cv2.COLOR_RGB2GRAY) > 220).astype(np.float32)
    white = white[:max(1, round(n_rows * size * s)), :max(1, round(n_cols * size * s))]
    tile_white = cv2.resize(white, (n_cols, n_rows), interpolation=cv2.INTER_AREA)
    candidates = tile_white <= 0.5

    # Saturated-pixel fraction per tile, one row of tiles at a time (HSV is per pixel,
    # so a strip gives the same result as converting each tile separately)
    tissue_frac = np.zeros((n_rows, n_cols), np.float32)
    for r in np.nonzero(candidates.any(axis=1))[0]:
        strip = np.asarray(full.crop((0, r * size, n_cols * size, (r + 1) * size)))
        sat   = cv2.cvtColor(strip, cv2.COLOR_RGB2HSV)[..., 1] > TILE_SAT_THRESHOLD
        tissue_frac[r] = sat.reshape(size, n_cols, size).mean(axis=(0, 2))
    keep_mask  = candidates & (tissue_frac >= TILE_TISSUE_FRAC)
    low_tissue = int(keep_mask.sum()) < TILE_MIN_TILES
    if low_tissue:
        keep_mask = candidates & (tissue_frac >= TILE_TISSUE_FRAC_RELAXED)
    slide.update(tiles_before=int(candidates.sum()), tiles_after=int(keep_mask.sum()),
                 low_tissue=low_tissue)

    coords = [(r * size, c * size) for r, c in zip(*np.nonzero(keep_mask))]
    if not coords:
        raise SlideError(NO_TISSUE_MSG)
    if len(coords) > MAX_PATCHES:   # deterministic, spatially even subsample
        keep   = np.linspace(0, len(coords) - 1, MAX_PATCHES).round().astype(int)
        coords = [coords[i] for i in keep]

    patches = []
    for y, x in coords:   # exact white check at full resolution on the chosen tiles
        patch = np.asarray(full.crop((x, y, x + size, y + size)))
        if np.mean(cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) > 220) <= 0.5:
            patches.append((patch, y, x))
    if not patches:
        raise SlideError(NO_TISSUE_MSG)
    if len(patches) < TILE_REFUSE_BELOW:          # 1-4 tissue tiles: refuse, no prediction
        slide.update(tiles_after=len(patches), low_tissue=True)
        raise SlideError(TOO_LITTLE_TISSUE_MSG)
    if len(patches) < TILE_MIN_TILES:             # 5-19: predict, but warn and flag
        slide["low_tissue"] = True
    return patches
