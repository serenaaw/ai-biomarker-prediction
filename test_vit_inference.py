"""End-to-end CPU check of both backbones on one slide, using the app's own functions.

Usage:  .venv\\Scripts\\python test_vit_inference.py [slide.jpg ...]

Each backbone runs in its own process with MODEL_BACKBONE set, exactly as the app
reads it at startup. Prints tile counts before/after the tissue filter, ER/PR/HER2,
the four subtype probabilities and timings, and saves the top-5 attention patches
(H&E row above, Grad-CAM row below) to test_outputs/.
"""
import os
import subprocess
import sys
import time

HERE           = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SLIDES = [os.path.join(HERE, "..", "7.jpg"), os.path.join(HERE, "..", "68.jpg")]
OUT_DIR        = os.path.join(HERE, "test_outputs")
# Example clinical inputs (same units as the app form)
CLIN = {"age": 52, "tumour_size_mm": 25, "hist_grade": 2, "lymph_nodes": 0, "ki67": 18}


def run(backbone, slide_path):
    os.environ["MODEL_BACKBONE"] = backbone
    os.chdir(HERE)
    sys.path.insert(0, HERE)
    import logging
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    import numpy as np
    import torch
    import app

    t0 = time.perf_counter()
    model, err = app.load_model()
    if err:
        sys.exit(f"Model load failed: {err}")
    stats   = app.load_clinical_stats()
    t_load  = time.perf_counter() - t0

    t0 = time.perf_counter()
    with open(slide_path, "rb") as f:
        slide = app.load_slide(f.read())
    patches = app.extract_tissue_patches(slide)
    slide.pop("full").close()
    t_slide = time.perf_counter() - t0

    t0 = time.perf_counter()
    feats = app.extract_features(model, patches)
    res   = app.run_inference(model, feats, CLIN, stats)
    t_inf = time.perf_counter() - t0

    t0 = time.perf_counter()
    if backbone == "vit":
        top, cams, masks = app.vit_gradcam_patches(model, patches, res["clin_t"], res["attn"], res["subtype_idx"])
    else:
        top, cams = app.gradcam_patches(model, patches, feats, res["clin_t"], res["attn"], res["subtype_idx"])
        masks = None
    _, _, gallery = app.build_explanations(slide["thumb"], slide["scale"], patches, res["attn"], top, cams, masks)
    t_cam = time.perf_counter() - t0

    print(f"=== {app.BACKBONE_NAME}  (MODEL_BACKBONE={app.MODEL_BACKBONE}) ===")
    print(f"Slide: {os.path.basename(slide_path)}  |  patches: {len(patches)} (max {app.MAX_PATCHES})"
          f"  |  CPU threads: {torch.get_num_threads()}")
    print(f"Tiles: {slide['tiles_before']} before tissue filter -> {slide['tiles_after']} after"
          f" (saturation > {app.TILE_SAT_THRESHOLD} on >= "
          f"{app.TILE_TISSUE_FRAC_RELAXED if slide['low_tissue'] else app.TILE_TISSUE_FRAC:.0%} of pixels)"
          f"{'  |  ' + app.LOW_TISSUE_WARNING if slide['low_tissue'] else ''}")
    print(f"ER   : {res['er']:<8} ({res['er_c']}%)")
    print(f"PR   : {res['pr']:<8} ({res['pr_c']}%)")
    print(f"HER2 : {res['her2']:<8} ({res['her2_c']}%)")
    print("Subtype probabilities:")
    for k, v in res["subtype_probs"].items():
        print(f"    {k:<16} {v:6.2f}%{'   <- predicted' if k == res['subtype'] else ''}")
    print(f"{app.validation_note()}")
    print(f"Grad-CAM: {len(gallery)} top patches, max {float(cams.max()):.3f}, "
          f"gradients {'non-zero' if cams.max() > 0 else 'ALL ZERO'}")
    if masks is not None:
        print(f"Tissue mask: {100 * float(np.mean(masks)):.1f}% of top-patch pixels kept (rest near-white)")
    print(f"Time: model load {t_load:.1f}s | slide decode+tiling {t_slide:.1f}s | "
          f"features+prediction {t_inf:.1f}s | Grad-CAM {t_cam:.1f}s")
    print(f"      full run (decode -> prediction -> Grad-CAM): {t_slide + t_inf + t_cam:.1f}s")

    from PIL import Image
    os.makedirs(OUT_DIR, exist_ok=True)
    top5 = gallery[:5]
    out  = os.path.join(OUT_DIR, f"{os.path.splitext(os.path.basename(slide_path))[0]}_{backbone}_top5.png")
    Image.fromarray(np.vstack([np.hstack([g["patch"] for g in top5]),
                               np.hstack([g["overlay"] for g in top5])])).save(out)
    print(f"Top-5 attention patches (attn {', '.join(f'{g['attn']:.3f}' for g in top5)}) -> {out}\n")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--backbone":
        run(sys.argv[2], sys.argv[3])
    else:
        slides = [os.path.abspath(p) for p in (sys.argv[1:] or DEFAULT_SLIDES)]
        for slide in slides:
            if not os.path.exists(slide):
                sys.exit(f"Slide not found: {slide}")
        for slide in slides:
            for b in ("resnet18", "vit"):
                env = {**os.environ, "MODEL_BACKBONE": b, "PYTHONIOENCODING": "utf-8"}
                subprocess.run([sys.executable, __file__, "--backbone", b, slide], env=env, check=True)
