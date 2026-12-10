import streamlit as st
import os, json, logging
import torch
import torch.nn as nn
import importlib.util, threading, time
from config import CLINICAL_EMBED_DIM, CLINICAL_FEATURES, NUM_CLINICAL_FEATURES, VIT_CKPT_PATH
from perf import record, timed

def available_cpus():
    """CPU cores this process may really use: the container's CPU quota (cgroup v2 / v1) or the CPU affinity, if
    either is smaller than the machine's core count. A small cloud container (e.g. 2 cores) often reports the host's
    cores; running that many PyTorch threads on 2 cores makes every step slower."""
    n = os.cpu_count() or 1
    try:
        n = min(n, len(os.sched_getaffinity(0)))
    except (AttributeError, OSError):
        pass
    for quota_file, period_file in (("/sys/fs/cgroup/cpu.max", None),
                                    ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us")):
        try:
            with open(quota_file) as f:
                parts = f.read().split()
            if period_file:
                with open(period_file) as f:
                    parts = [parts[0], f.read().strip()]
            if parts[0] not in ("max", "-1") and int(parts[1]) > 0:
                n = min(n, max(1, int(int(parts[0]) / int(parts[1]))))
            break
        except (OSError, ValueError, IndexError):
            continue
    return n

def _cgroup_quota_text():
    """The raw cgroup CPU quota as read (for the start-up log line), or 'none found'."""
    for f in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        try:
            with open(f) as fh:
                return f"{f}={fh.read().strip()}"
        except OSError:
            continue
    return "none found"

def _set_torch_threads():
    """Never more PyTorch threads than usable cores (only ever lowered, so a normal PC keeps PyTorch's own default).
    TORCH_THREADS (environment or Streamlit secret) sets the count explicitly, for hosts whose container does not show
    its CPU limit (the host's cores are then reported). One log line says what was found and used."""
    from config import get_setting
    default = torch.get_num_threads()
    raw = (get_setting("TORCH_THREADS") or "").strip()
    try:
        wanted = int(raw) if raw else None
    except ValueError:
        wanted = None
    if wanted and wanted >= 1:
        torch.set_num_threads(min(wanted, os.cpu_count() or wanted))
    elif available_cpus() < default:
        torch.set_num_threads(available_cpus())
    from perf import log as _perf_log
    _perf_log.info("CPU: os.cpu_count=%s usable=%s cgroup quota %s TORCH_THREADS=%s -> torch threads %s",
                   os.cpu_count(), available_cpus(), _cgroup_quota_text(), raw or "unset", torch.get_num_threads())

_set_torch_threads()

# ── Model Architecture ─────────────────────────────────────────────────────────
# ViT config (must match training) — from 04_gradcam_vit.ipynb
VIT_MODEL_NAME = 'vit_small_patch16_224.augreg_in21k_ft_in1k'; VIT_DIM = 384

VIT_MEAN, VIT_STD = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)   # timm pretrained_cfg for this model
VIT_GRID = 14   # 224 / 16

class ViTAttentionMIL(nn.Module):
    """ViT-S/16 + attention-MIL + clinical fusion + 4 task heads (same design as the ResNet-18/50 models compared on the About page).
    Copied from 04_gradcam_vit.ipynb; embed_patches/predict_from_features split forward() for the app."""
    def __init__(self, num_classes_er=2, num_classes_pr=2, num_classes_her2=2,
                 num_classes_subtype=4, sub_batch_size=8, pretrained=True):
        super().__init__()
        import timm   # imported here, not at start-up
        # 1. ViT feature extractor: num_classes=0 -> returns the pooled CLS embedding (384-d)
        self.feature_extractor = timm.create_model(VIT_MODEL_NAME, pretrained=pretrained, num_classes=0)
        # 2. Attention aggregator
        self.attention = nn.Sequential(nn.Linear(VIT_DIM, 128), nn.Tanh(), nn.Linear(128, 1))
        # 3. Clinical encoder
        self.clinical_encoder = nn.Sequential(
            nn.Linear(NUM_CLINICAL_FEATURES, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, CLINICAL_EMBED_DIM), nn.ReLU())
        # 4. Fusion
        fused_dim = VIT_DIM + CLINICAL_EMBED_DIM   # 448
        self.fusion = nn.Sequential(nn.Linear(fused_dim, 256), nn.ReLU(), nn.Dropout(0.3))
        # 5. Heads
        self.er_head      = nn.Linear(256, num_classes_er)
        self.pr_head      = nn.Linear(256, num_classes_pr)
        self.her2_head    = nn.Linear(256, num_classes_her2)
        self.subtype_head = nn.Linear(256, num_classes_subtype)
        self.sub_batch_size = sub_batch_size   # LayerNorm (no BatchNorm) -> sub-batch size does not change results

    def forward(self, x, clinical):
        # (1,N,3,224,224) or (N,3,224,224) -> (N,3,224,224). reshape keeps the patch dimension
        # when N == 1 (squeeze(0) dropped it and broke 1-patch bags).
        x = x.reshape(-1, *x.shape[-3:])
        feats = torch.cat([self.feature_extractor(x[i:i+self.sub_batch_size])
                           for i in range(0, x.size(0), self.sub_batch_size)], dim=0)   # (N, 384)
        attn = torch.softmax(self.attention(feats).T, dim=1)          # (1, N)
        patient_embedding = torch.mm(attn, feats)                      # (1, 384)
        if clinical.dim() == 1:
            clinical = clinical.unsqueeze(0)
        clin = self.clinical_encoder(clinical)                         # (1, 64)
        fused = self.fusion(torch.cat([patient_embedding, clin], dim=1))   # (1, 448) -> (1, 256)
        outputs = {'ER': self.er_head(fused), 'PR': self.pr_head(fused),
                   'HER2': self.her2_head(fused), 'subtype': self.subtype_head(fused)}
        return outputs, attn

    def embed_patches(self, x):
        """(N,3,224,224) -> (N,384): the feature half of forward()."""
        return torch.cat([self.feature_extractor(x[i:i+self.sub_batch_size])
                          for i in range(0, x.size(0), self.sub_batch_size)], dim=0)

    def predict_from_features(self, feats, clinical):
        """The pooling/fusion/heads half of forward()."""
        attn = torch.softmax(self.attention(feats).T, dim=1)
        patient_embedding = torch.mm(attn, feats)
        if clinical.dim() == 1:
            clinical = clinical.unsqueeze(0)
        clin = self.clinical_encoder(clinical)
        fused = self.fusion(torch.cat([patient_embedding, clin], dim=1))
        return {'ER': self.er_head(fused), 'PR': self.pr_head(fused),
                'HER2': self.her2_head(fused), 'subtype': self.subtype_head(fused)}, attn

# ── Load resources once ────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    """Returns (model, error_message). Never falls back to a fake model."""
    path = VIT_CKPT_PATH
    if not os.path.exists(path):
        return None, f"Checkpoint '{path}' not found."
    try:
        if importlib.util.find_spec("timm") is None:
            return None, "The ViT backbone needs the 'timm' package (pip install timm)."
        t0 = time.perf_counter()
        model = ViTAttentionMIL(sub_batch_size=8, pretrained=False)
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("model_state_dict", state.get("state_dict", state))
        model.load_state_dict(state, strict=True)
        model.eval()
        model.requires_grad_(False)   # Grad-CAM only needs activation gradients
        record("model load", time.perf_counter() - t0, f"once per server process; {torch.get_num_threads()} threads")
        return model, None
    except Exception as e:
        # Full detail to the log; a short reason to the user
        logging.getLogger("ummc.startup").error("Model load failed (%s): %s: %s", path, type(e).__name__, e)
        return None, f"Checkpoint '{path}' could not be loaded (damaged or does not match this model)."

# The warm-up pass must never run at the same time as a real analysis (Grad-CAM puts hooks on the
# shared model). An analysis sets _ANALYSIS_STARTED and waits for _WARM_UP_LOCK; the warm-up is skipped
# if an analysis has already started.
_WARM_UP_LOCK = threading.Lock()
_ANALYSIS_STARTED = threading.Event()

def _warm_up_model(model):
    """One dummy forward pass (zeros, output discarded) so the first real analysis does not pay the
    one-off PyTorch start-up cost. Changes no weights or results; never raises."""
    with _WARM_UP_LOCK:
        if _ANALYSIS_STARTED.is_set():
            return
        try:
            with timed("model warm-up pass"), torch.inference_mode():
                feats = model.embed_patches(torch.zeros(8, 3, 224, 224))
                model.predict_from_features(feats, torch.zeros(1, NUM_CLINICAL_FEATURES))
        except Exception as e:
            logging.getLogger("ummc.startup").warning("Model warm-up skipped: %s: %s", type(e).__name__, e)

PRELOAD = {"done": False, "error": None}   # filled by the preload thread; read without waiting (preload_error)

def preload_error():
    """The model load error found by the background preload, or None (no error, or not finished yet). Never waits."""
    return PRELOAD["error"] if PRELOAD["done"] else None

def _preload_and_warm():
    """Preload thread: load the model (cached), one warm-up pass, then import the page libraries.
    Errors only go to the log."""
    try:
        model, err = load_model()
        PRELOAD.update(done=True, error=err)
        if model is not None:
            _warm_up_model(model)
    except Exception as e:
        PRELOAD.update(done=True, error="The AI model could not be loaded (details are in the app log).")
        logging.getLogger("ummc.startup").warning("Model preload failed: %s: %s", type(e).__name__, e)
    try:   # import the page libraries now, so the first Home / About / analysis does not wait for them
        import pandas, cv2, plotly.express, plotly.graph_objects, altair   # noqa: F401
    except Exception as e:
        logging.getLogger("ummc.startup").warning("Library preload failed: %s: %s", type(e).__name__, e)

def wait_for_warm_up():
    """Called just before an analysis: stops a warm-up from starting, waits for one already running."""
    _ANALYSIS_STARTED.set()
    with _WARM_UP_LOCK:
        pass

@st.cache_resource
def start_model_preload():
    """Starts loading (and warming up) the active model in a background thread, once per server,
    while the login page is shown. load_model is cached and thread-safe, so the portal's own load_model() call
    simply waits for (or reuses) this result; nothing is loaded twice."""
    t = threading.Thread(target=_preload_and_warm, name="model-preload", daemon=True)
    t.start()
    return t

CLINICAL_STATS_PATH = "train_clinical_stats.json"

@st.cache_resource
def load_clinical_stats():
    """Training-set means/SDs. Raises if the file is missing or invalid (failures are not cached,
    so restoring the file works without a restart)."""
    with open(CLINICAL_STATS_PATH) as f:
        stats = json.load(f)
    missing = [k for k in CLINICAL_FEATURES if k not in stats]
    if missing:
        raise ValueError(f"missing entries {missing}")
    return stats

def clinical_stats_or_error():
    """(stats, None) or (None, short user-facing reason). Never raises."""
    try:
        return load_clinical_stats(), None
    except FileNotFoundError:
        return None, f"'{CLINICAL_STATS_PATH}' not found."
    except Exception as e:
        logging.getLogger("ummc.startup").warning("Clinical stats could not be loaded: %s: %s", type(e).__name__, e)
        return None, f"'{CLINICAL_STATS_PATH}' could not be read."
