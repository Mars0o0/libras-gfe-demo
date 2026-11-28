"""predict_gfe: photo -> annotated image, top expression, 9 scores, zone importance.
Shared by the Gradio page and the Streamlit backup. Owner: Member A.
v2: runs the exported neural model (models/model_weights.npz + model_config.json) with NumPy only.
The public names and outputs are the same as before, so the app code does not change."""
import os
import sys
import json
import numpy as np
import joblib
from scipy.special import erf          # installed with scikit-learn (needed for the GELU activation)

_here = os.path.dirname(os.path.abspath(__file__))
if _here not in sys.path:
    sys.path.append(_here)
_BASE = os.path.abspath(os.path.join(_here, ".."))
_M = lambda name: os.path.join(_BASE, "models", name)

import cv_pipeline                                        # B's photo -> points -> vector code

# ---- load the model files once, at import ----
_scaler = joblib.load(_M("final_scaler.pkl"))
_W = dict(np.load(_M("model_weights.npz")))
with open(_M("model_config.json")) as f:
    _cfg = json.load(f)
with open(_M("zone_weights.json")) as f:
    _zw = json.load(f)
with open(_M("label_names.json")) as f:
    _names = json.load(f)

assert _cfg["features"] in ("coords200", "top80_rf"), f"inference.py does not build features '{_cfg['features']}' yet"
assert _scaler.n_features_in_ == (200 if _cfg["features"] == "coords200" else 80), "scaler and model_config disagree"
assert len(_names) == 9, "label_names.json must hold the 9 expressions"
if _cfg["features"] == "top80_rf":
    _t = _cfg.get("top80")
    assert isinstance(_t, list) and len(_t) == 80 and len(set(_t)) == 80 and all(type(i) is int and 0 <= i < 200 for i in _t), \
        "model_config.json: top80 must be 80 different whole numbers from 0 to 199"
ZONE_WEIGHTS = _zw["overall"]                             # model-level bars, the same for every photo

_act = (lambda z: np.maximum(z, 0)) if _cfg["act"] == "relu" else (lambda z: 0.5 * z * (1 + erf(z / np.sqrt(2))))
_lin = lambda z, k: z @ _W[k + ".weight"].T + _W[k + ".bias"]

def _forward(x):
    """Scaled features (N, d) -> raw scores (N, 9). Same maths as notebook 02's NumPy check (Cell 38)."""
    if _cfg["model"] == "mlp":
        n = len(_cfg["hidden"])
        for i in range(n):
            x = _act(_lin(x, f"net.{3 * i}"))
        return _lin(x, f"net.{3 * n}")
    H = np.stack([_act(_lin(_act(_lin(x[:, c], f"branches.{i}.0")), f"branches.{i}.3"))
                  for i, c in enumerate(_cfg["zone_columns"].values())], 1)
    s = _lin(H, "score")[..., 0]; a = np.exp(s - s.max(1, keepdims=True)); a /= a.sum(1, keepdims=True)
    return _lin((a[..., None] * H).sum(1), "head.1")

def _softmax(s):
    e = np.exp(s - s.max())
    return e / e.sum()

def scores_for_normalized(v200):
    """One already-normalized row (200,) -> raw scores (9,).
    The parity check and predict_gfe both go through this exact code."""
    v = np.asarray(v200, dtype=np.float64).reshape(1, 200)
    if _cfg["features"] == "top80_rf":
        v = v[:, _cfg["top80"]]
    return _forward(_scaler.transform(v))[0]

def predict_gfe(img, use_clahe=False):
    """img: RGB uint8 array. use_clahe: optional CLAHE contrast fix in the CV step only
    (passed to cv_pipeline.get_points; the model is unaffected). Returns (annotated image, message text,
    relative-score dict for the 9 expressions, zone-importance dict)."""
    pts = cv_pipeline.get_points(img, use_clahe=use_clahe)                     # (100, 2) pixel coords, or None
    if pts is None:
        return img, "No face detected. Try a clearer, front-facing photo.", {}, ZONE_WEIGHTS

    v = cv_pipeline.get_vector(pts)                       # (1, 200), ALREADY normalized by normalize_row
    if v is None or not np.isfinite(v).all():
        return img, "Face found, but the landmarks could not be processed.", {}, ZONE_WEIGHTS

    # sanity guard: after normalization the mouth (points 48-67) must sit BELOW the
    # nose tip (y > 0 in image coords). If not, the landmark map is wrong (e.g. left/right swap).
    if v.reshape(100, 2)[48:68, 1].mean() <= 0:
        return img, "Face found, but the landmark layout looks wrong (possible left/right swap in the map).", {}, ZONE_WEIGHTS

    raw = scores_for_normalized(v[0])                     # 9 raw scores
    rel = _softmax(raw)                                   # DISPLAY ONLY, labelled 'relative'
    top = _names[int(np.argmax(raw))]
    scores = {n: float(p) for n, p in zip(_names, rel)}

    annotated = cv_pipeline.draw_overlay(img, pts, ZONE_WEIGHTS)
    if annotated is None:
        annotated = img
    msg = f"**Top expression: {top}**  (raw score {raw.max():.2f})\n\nBars show *relative* scores (softmax of the model's raw scores), not probabilities. Demo only."
    return annotated, msg, scores, ZONE_WEIGHTS
