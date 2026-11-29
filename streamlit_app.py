"""Libras GFE Classifier: the Streamlit demo (design V7).

Seven pages: Home, The Study, Demo, Take Action, Explore the Face, How It Works, About.
The model code is NOT here. It comes from the frozen Phase 2 files:
    src/      cv_pipeline.py, inference.py, ... (photo -> 100 points -> MLP -> 9 scores)
    models/   model_weights.npz, final_scaler.pkl, zone_weights.json, face_landmarker.task, ...
This file only draws the pages and calls inference.predict_gfe().
"""
from __future__ import annotations

import base64
import hashlib
import html
import io
import json
import os
import re
import sys
import threading

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

DESIGN_V7 = True  # Phase 3 Cell 10 looks for this marker: no old-wording text patches needed

# ---------------------------------------------------------------- paths and settings
BASE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(BASE, "src")
MODELS = os.path.join(BASE, "models")
ASSETS = os.path.join(BASE, "assets")
EXAMPLES = os.path.join(BASE, "examples")
MAX_SIDE = 1280  # same resize as the Phase 2 batch tests and the Gradio check
PHOTO_TYPES = ("jpg", "jpeg", "png")

# ---------------------------------------------------------------- facts shown on the pages (edit here)
MACRO_F1 = 0.714  # test macro-F1 of the MLP (A+B mixed, 80/10/10)

# key, display name, definition, active frames in the dataset
EXPRESSIONS = [
    ("affirmative", "Affirmative", "Marks a statement as true or positive.", 942),
    ("conditional", "Conditional", "Marks the “if” part of a sentence.", 1137),
    ("doubt_question", "Doubt question", "A question that expresses uncertainty.", 1271),
    ("emphasis", "Emphasis", "Stresses a word or idea.", 861),
    ("negative", "Negative", "Marks negation in a sentence.", 1240),
    ("relative", "Relative", "Adds detail about a noun.", 1194),
    ("topics", "Topics", "Sets the topic before the comment.", 827),
    ("wh_question", "WH question", "Who, what, where, when and why questions.", 1158),
    ("yn_question", "Yes/no question", "Questions answered with yes or no.", 1247),
]
NAME = {k: n for k, n, _, _ in EXPRESSIONS}

# Test F1 per class, from per_class_f1.csv (as in design V7).
# NOTE: the MLP values average to 0.695, not 0.714. Re-copy them from the final run if they are stale.
F1_MLP = {"affirmative": 0.575, "conditional": 0.639, "doubt_question": 0.833, "emphasis": 0.809,
          "negative": 0.727, "relative": 0.360, "topics": 0.475, "wh_question": 0.987, "yn_question": 0.846}
F1_BASELINE = {"affirmative": 0.422, "conditional": 0.701, "doubt_question": 0.816, "emphasis": 0.759,
               "negative": 0.681, "relative": 0.360, "topics": 0.279, "wh_question": 0.987, "yn_question": 0.721}

ZONE_ORDER = ["eyebrows", "eyes", "nose", "mouth", "face_contour"]
ZONE_NAME = {"eyebrows": "Eyebrows", "eyes": "Eyes", "nose": "Nose", "mouth": "Mouth", "face_contour": "Face contour"}
ZONE_TEXT = {
    "eyebrows": ("Brow height and shape.", "30 of the 100 points, including the line just above the brows."),
    "eyes": ("Openness and lid outline.", "18 points. The eyes are levelled, and eye distance is the unit of scale."),
    "nose": ("Bridge and tip. The anchor for normalization.", "13 points. The nose tip is placed at the origin."),
    "mouth": ("Lip opening, corners and shape.", "20 points around the lips."),
    "face_contour": ("Jaw outline. It also moves when the head turns.",
                     "19 points. Changes with head pose, so use a front-facing photo."),
}
# same colours and rule as src/overlay_view.py: top third red, middle amber, bottom third green
RANK_RED, RANK_AMBER, RANK_GREEN = (230, 50, 50), (245, 170, 30), (60, 180, 90)
SCORE_HUES = ["#FF9A3D", "#F2C16B", "#6EE7B7", "#3CC7C0", "#4FB0FF", "#6F8DFF", "#A08BFF", "#E879B0", "#FF4D63"]
TEAM = [  # alphabetical by surname: name, role, email, photo in assets/
    ("Marrah Princess C. Librea", "Designer 1 / Assistant Developer", "mpclibrea01202401033@usep.edu.ph", "team_librea.jpg"),
    ("Cristine Jean M. Mahilum", "Lead Developer", "cjmmahilum01202400399@usep.edu.ph", "team_mahilum.jpg"),
    ("Dianne Mye G. Mahinay", "Designer 2", "dmgmahinay01202401032@usep.edu.ph", "team_mahinay.jpg"),
]

LEARN = [  # Take Action: one place to learn, one local community, one global (title, text, url)
    ("Learn Filipino Sign Language", "FSL courses from the School of Deaf Education and Applied Studies, De La Salle-College of Saint Benilde.",
     "https://sdeas.benilde.edu.ph/filipinosignlanguagelearningprogram"),
    ("Philippine Federation of the Deaf", "The national Deaf organization in the Philippines.", "https://pfdeaf.org"),
    ("World Federation of the Deaf", "The global federation of national Deaf organizations.", "https://wfdeaf.org"),
]

PAGES: dict = {}  # filled by build_pages()


# ---------------------------------------------------------------- data
def rank_colours(weights: dict) -> dict:
    """Same rule as overlay_view._rank_colours: rank, not size, decides the colour."""
    zones = sorted(weights, key=weights.get, reverse=True)
    out = {}
    for k, z in enumerate(zones):
        frac = (k + 0.5) / len(zones)
        out[z] = RANK_RED if frac < 1 / 3 else (RANK_AMBER if frac < 2 / 3 else RANK_GREEN)
    return out


def hexrgb(rgb) -> str:
    return "#%02X%02X%02X" % tuple(rgb)


@st.cache_data(show_spinner=False)
def load_zone_weights() -> dict:
    """models/zone_weights.json: 'overall' (model-level) and, if usable, 'per_expression'."""
    fallback = {z: 1.0 / len(ZONE_ORDER) for z in ZONE_ORDER}
    try:
        with open(os.path.join(MODELS, "zone_weights.json"), encoding="utf-8") as f:
            raw = json.load(f)
        overall = {z: float(raw["overall"][z]) for z in ZONE_ORDER}
    except Exception as e:  # keep the static pages alive; the Demo page reports the real error
        return {"overall": fallback, "per": {}, "ok": False, "error": repr(e)}
    per = {}
    pe = raw.get("per_expression")
    if isinstance(pe, dict):
        for key in NAME:
            d = pe.get(key)
            if isinstance(d, dict) and all(z in d for z in ZONE_ORDER):
                v = {z: max(float(d[z]), 0.0) for z in ZONE_ORDER}  # ablation drops can be negative
                if sum(v.values()) > 0:
                    per[key] = v
    return {"overall": overall, "per": per, "ok": True, "error": ""}


@st.cache_data(show_spinner=False)
def asset_uri(name: str) -> str:
    path = os.path.join(ASSETS, name)
    if not os.path.exists(path):
        return ""
    mime = "image/png" if name.endswith(".png") else "image/jpeg"
    with open(path, "rb") as f:
        return f"data:{mime};base64," + base64.b64encode(f.read()).decode()


@st.cache_data(show_spinner=False)
def layer_uri(zone: str, rgb: tuple) -> str:
    """Region layer from the design, recoloured to the CURRENT importance rank."""
    path = os.path.join(ASSETS, f"layer_{zone}.png")
    if not os.path.exists(path):
        return ""
    a = np.array(Image.open(path).convert("RGBA"))
    a[a[..., 3] > 0, :3] = rgb
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def rgb_uri(rgb: np.ndarray, quality: int = 88) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def thumb_uri(rgb: np.ndarray, side: int = 520) -> str:
    s = side / max(rgb.shape[:2])
    small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else rgb
    return rgb_uri(np.ascontiguousarray(small), 80)


@st.cache_resource(show_spinner="Loading the face model. The first load takes a moment.")
def load_engine():
    """Imports the frozen src/ code once per server (MLP, scaler and MediaPipe load here)."""
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    import cv_pipeline  # noqa: E402
    import inference  # noqa: E402
    return inference, cv_pipeline


_PREDICT_LOCK = threading.Lock()  # one shared MediaPipe landmarker: one photo at a time


def decode_photo(data: bytes):
    """Bytes -> RGB uint8 array, upright and at most MAX_SIDE. None if it is not a readable image."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im)  # phone photos; cv2.imread did this in Phase 2
            rgb = np.asarray(im.convert("RGB"))
    except Exception:
        return None
    s = MAX_SIDE / max(rgb.shape[:2])
    if s < 1:
        rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb)


def run_model(rgb: np.ndarray, use_clahe: bool) -> dict:
    try:
        inference, _ = load_engine()
        with _PREDICT_LOCK:
            annotated, msg, scores, zones = inference.predict_gfe(rgb, use_clahe=use_clahe)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    m = re.search(r"raw score\s*\(?\s*([-+]?\d+(?:\.\d+)?)", msg or "")
    return {
        "scores": {k: float(v) for k, v in (scores or {}).items()},
        "zones": {k: float(v) for k, v in (zones or {}).items()},
        "msg": msg or "",
        "raw": float(m.group(1)) if m else None,
        "img": rgb_uri(annotated) if annotated is not None else "",
        "clahe": use_clahe,
    }


def clean_example(rgb: np.ndarray) -> np.ndarray:
    """The public test photos carry a white tag (WHQ, YNQ, ...) in the top-left corner. Paint it out.
    Only near-white pixels in that corner are touched; a photo without a tag comes back unchanged."""
    h, w = rgb.shape[:2]
    bh, bw = max(1, int(h * 0.18)), max(1, int(w * 0.30))
    box = rgb[:bh, :bw].astype(np.int16)
    white = (box.min(axis=2) > 185) & ((box.max(axis=2) - box.min(axis=2)) < 60)
    if not 0.0005 < white.mean() < 0.12:
        return rgb
    mask = np.zeros((h, w), np.uint8)
    mask[:bh, :bw] = white.astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((5, 5), np.uint8), iterations=2)
    return cv2.inpaint(rgb, mask, 5, cv2.INPAINT_TELEA)


@st.cache_data(show_spinner=False)
def example_bytes(name: str) -> bytes:
    """Example photo, label removed, as JPEG bytes (what the Demo page classifies and shows)."""
    with open(os.path.join(EXAMPLES, os.path.basename(name)), "rb") as fh:
        rgb = decode_photo(fh.read())
    if rgb is None:
        return b""
    buf = io.BytesIO()
    Image.fromarray(clean_example(rgb)).save(buf, "JPEG", quality=92)
    return buf.getvalue()


def example_photos() -> list:
    if not os.path.isdir(EXAMPLES):
        return []
    return sorted(f for f in os.listdir(EXAMPLES) if f.lower().endswith(tuple("." + t for t in PHOTO_TYPES)))[:3]


# ---------------------------------------------------------------- html helpers
E = html.escape


def pct(v: float) -> str:
    return "<0.1%" if v < 0.001 else f"{100 * v:.1f}%"


def bar_rows(rows, cls="rb", scale=None) -> str:
    """rows: (label, value 0..1, colour, is_top). Width is value/scale."""
    scale = scale or max([r[1] for r in rows] + [1e-9])
    out = []
    for label, v, colour, top in rows:
        w = max(0.4, min(100.0, 100 * v / scale))
        out.append(f'<div class="{cls}{" top" if top else ""}"><span>{E(label)}</span>'
                   f'<span class="t"><span class="f" style="width:{w:.1f}%;background:{colour}"></span></span>'
                   f'<span class="v">{pct(v)}</span></div>')
    return "".join(out)


def zone_bar_rows(weights: dict, cls="rb") -> str:
    tot = sum(weights.values()) or 1.0
    share = {z: weights[z] / tot for z in weights}
    cols = rank_colours(weights)
    order = sorted(share, key=share.get, reverse=True)
    return bar_rows([(ZONE_NAME.get(z, z), share[z], hexrgb(cols[z]), False) for z in order], cls, scale=0.40)


def cta(page_key: str, label: str, style: str, slot: str) -> None:
    """A page link that looks like the design's buttons: orange, ghost, royal, dark, light or link."""
    with st.container(key=f"cta_{style}_{slot}"):
        st.page_link(PAGES[page_key], label=label)


# ---------------------------------------------------------------- styles
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Mono&display=swap');
:root{
  --midnight:#060C26; --deep:#0B1646; --indigo:#14257A; --royal:#2C4FE0; --bright:#4A6BFF;
  --paper:#B9C5E2; --paper2:#C8D2EB; --orange:#FF9A3D; --coral:#FF4D63; --ink:#0B1437; --white:#FFFFFF;
  --head:#EEF2FF; --body:#B9C4E4; --mute:#8E9BC6; --line:rgba(200,214,255,.14);
  --sans:"Plus Jakarta Sans",system-ui,-apple-system,"Segoe UI",sans-serif; --mono:"Space Mono",ui-monospace,monospace;
  --ease:cubic-bezier(.2,.7,.2,1); --gutter:2rem; --maxw:1240px;
  --edge:max(var(--gutter), calc(50vw - var(--maxw) / 2 + var(--gutter)));
}
/* ---------- Streamlit chrome ---------- */
.stApp{background:var(--midnight);color:var(--body)}
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stDecoration"]{display:none!important}
[data-testid="stMain"]{overflow-x:hidden}
[data-testid="stMainBlockContainer"]{max-width:var(--maxw);padding:0 var(--gutter) 0}
.stApp p,.stApp li,.stApp span,.stApp div,.stApp a,.stApp button,.stApp label{font-family:var(--sans)}
.stApp [data-testid="stIconMaterial"]{font-family:"Material Symbols Rounded"!important}
.stApp a{text-decoration:none}
body::after{content:"";position:fixed;inset:0;pointer-events:none;z-index:50;opacity:.06;background:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='180' height='180'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='3' stitchTiles='stitch'/%3E%3CfeColorMatrix values='0 0 0 0 1  0 0 0 0 1  0 0 0 0 1  0 0 0 .6 0'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url%28%23n%29'/%3E%3C/svg%3E");background-size:180px 180px}

/* ---------- type ---------- */
.gx h1,.gx h2,.gx h3,.gx h4{color:var(--head);margin:0;font-weight:800;letter-spacing:-.02em;font-family:var(--sans);padding:0}
.gx h2{font-size:clamp(34px,4.2vw,52px);line-height:1.05}
.gx h3{font-size:22px;line-height:1.25;font-weight:700;letter-spacing:-.01em}
.gx p{margin:0}
.gx{color:var(--body);font-size:16px;line-height:1.6}
.muted{color:var(--mute)}
.lede{font-size:18px;color:var(--body);max-width:56ch}
.sec{padding:64px 0 0}
.eyebrow{font-family:var(--mono)!important;font-size:18px;color:var(--orange);display:block;margin-bottom:18px}
.page-in{animation:rise .6s var(--ease) both}
@keyframes rise{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
.wrap{max-width:var(--maxw);margin:0 auto;padding:0 var(--gutter)}
.bleed{margin-left:calc(50% - 50vw);margin-right:calc(50% - 50vw)}

/* ---------- header ---------- */
[data-testid="stLayoutWrapper"]:has(> .st-key-hdr){position:sticky;top:0;z-index:990}
.st-key-hdr{margin-left:calc(50% - 50vw);width:100vw!important;min-width:100vw;max-width:none;padding:0 var(--edge);gap:0;background:rgba(6,12,38,.94);backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px)}
.st-key-topbar{padding:18px 0 16px;max-height:320px;overflow:hidden;border-bottom:1px solid var(--line);transition:max-height .5s var(--ease),padding .5s var(--ease),opacity .4s var(--ease),transform .5s var(--ease)}
.st-key-hdr:has(#hdr-collapse:checked) .st-key-topbar{max-height:0;padding-top:0;padding-bottom:0;opacity:0;transform:translateY(-18px);pointer-events:none;border-bottom-color:transparent}
.hdr-toggle{display:flex;align-items:center;justify-content:center;width:100%;height:28px;cursor:pointer}
.hdr-toggle .chip{display:grid;place-items:center;width:52px;height:22px;border-radius:999px;background:var(--deep);box-shadow:inset 0 0 0 1px var(--line);color:var(--mute);transition:color .2s var(--ease),box-shadow .2s var(--ease),background-color .2s var(--ease)}
.hdr-toggle:hover .chip{color:var(--head);box-shadow:inset 0 0 0 1px rgba(255,154,61,.55);background:var(--indigo)}
#hdr-collapse:focus-visible + .hdr-toggle .chip{box-shadow:inset 0 0 0 2px var(--orange)}
.hdr-toggle .chev i{display:block;width:7px;height:7px;border-left:2px solid currentColor;border-top:2px solid currentColor;transform:translateY(2px) rotate(45deg);transition:transform .35s var(--ease)}
#hdr-collapse:checked + .hdr-toggle .chev i{transform:translateY(-2px) rotate(225deg)}
.hdr-toggle .chev{display:block;line-height:0;animation:bobUp 2.4s var(--ease) infinite}
#hdr-collapse:checked + .hdr-toggle .chev{animation-name:bobDown}
.hdr-toggle:hover .chev{animation-duration:1s}
@keyframes bobUp{0%,100%{transform:translateY(1px)}50%{transform:translateY(-2px)}}
@keyframes bobDown{0%,100%{transform:translateY(-1px)}50%{transform:translateY(2px)}}
.vh{position:absolute!important;width:1px;height:1px;margin:-1px;padding:0;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap;border:0}
.st-key-ring a{width:96px;height:96px;border-radius:50%;border:2px solid var(--white);display:flex!important;flex-direction:column;align-items:center;justify-content:center;gap:4px;background:transparent!important;padding:0!important}
.st-key-ring a p,.st-key-ring a span{font-size:18px!important;font-weight:700!important;color:var(--head)!important;line-height:1}
.st-key-ring a::after{content:"GFE LAB";font-family:var(--mono);font-size:10px;letter-spacing:.3em;color:var(--head)}
[class*="st-key-nav_"]{position:relative;padding-top:20px;gap:4px}
[class*="st-key-nav_"]::before{content:"";position:absolute;left:0;top:0;width:44px;height:3px;border-radius:2px;background:rgba(200,214,255,.22)}
[class*="st-key-nav_"][class*="__on"]::before{background:var(--orange)}
[class*="st-key-nav_"] a{padding:0!important;background:transparent!important;min-height:0}
[class*="st-key-nav_"] a p,[class*="st-key-nav_"] a span{font-size:13px!important;font-weight:700!important;letter-spacing:.12em;text-transform:uppercase;color:var(--head)!important}
.navd{display:block;font-size:14px;line-height:1.4;color:var(--mute)}
[class*="__on"] .navd{color:var(--body)}
.st-key-more{align-items:flex-end}
.st-key-more button{background:transparent!important;border:0!important;box-shadow:none!important;color:var(--mute)!important;font-weight:600;white-space:nowrap;padding:8px 0!important}
.st-key-more button p{white-space:nowrap}
.st-key-more button:hover{color:var(--head)!important}
[data-testid="stPopoverBody"] a{border-radius:10px}
@media(max-width:640px){
  .navd{display:none}.st-key-ring a{width:64px;height:64px}.st-key-ring a p,.st-key-ring a span{font-size:13px!important}.st-key-ring a::after{font-size:8px}
  .st-key-topbar{padding:12px 0}
  .st-key-topbar [data-testid="stHorizontalBlock"]{row-gap:14px;column-gap:16px!important}
  .st-key-topbar [data-testid="stColumn"]{min-width:calc(50% - 8px)!important;width:calc(50% - 8px)!important;flex:1 1 calc(50% - 8px)!important;order:2}
  .st-key-topbar [data-testid="stColumn"]:first-child,.st-key-topbar [data-testid="stColumn"]:last-child{order:1}
  [class*="st-key-nav_"]{padding-top:12px}
}
.st-key-demo_examples [data-testid="stHorizontalBlock"]{flex-wrap:nowrap}
.st-key-demo_examples [data-testid="stColumn"]{min-width:0!important;flex:1 1 0!important}

/* ---------- link buttons (st.page_link) ---------- */
[class*="st-key-cta_"]{width:auto!important;flex:0 0 auto!important}
[data-testid="stLayoutWrapper"]:has(> [class*="st-key-cta_"]){flex:0 0 auto!important;width:auto!important}
[class*="st-key-cta_"] a{display:inline-flex!important;align-items:center;gap:10px;border-radius:999px;padding:13px 26px!important;font-weight:600;transition:background-color .2s var(--ease),transform .2s var(--ease);width:auto}
[class*="st-key-cta_"] a p,[class*="st-key-cta_"] a span{font-size:15px!important;font-weight:600!important;color:inherit!important}
[class*="st-key-cta_"] a:active{transform:scale(.98)}
[class*="st-key-cta_orange"] a{background:var(--orange)!important;color:var(--midnight)!important}
[class*="st-key-cta_orange"] a:hover{background:#FFB068!important}
[class*="st-key-cta_royal"] a{background:var(--royal)!important;color:var(--white)!important}
[class*="st-key-cta_royal"] a:hover{background:var(--bright)!important}
[class*="st-key-cta_ghost"] a{background:transparent!important;color:var(--head)!important;box-shadow:inset 0 0 0 1px var(--line)}
[class*="st-key-cta_ghost"] a:hover{background:rgba(200,214,255,.08)!important}
[class*="st-key-cta_dark"] a{background:var(--midnight)!important;color:var(--white)!important}
[class*="st-key-cta_dark"] a:hover{background:var(--indigo)!important}
[class*="st-key-cta_light"] a{background:transparent!important;color:var(--midnight)!important;box-shadow:inset 0 0 0 2px var(--midnight)}
[class*="st-key-cta_link"] a{padding:0!important;border-radius:0;background:transparent!important;color:var(--orange)!important;border-bottom:1px solid rgba(255,154,61,.4)}

/* ---------- widgets ---------- */
.stApp button[kind="primary"]{background:var(--orange);color:var(--midnight);border:0;border-radius:999px;padding:12px 28px;font-weight:700}
.stApp button[kind="primary"]:hover{background:#FFB068;color:var(--midnight)}
.stApp button[kind="primary"]:disabled{background:var(--indigo);color:var(--mute)}
.stApp button[kind="secondary"]{background:transparent;color:var(--head);border:0;box-shadow:inset 0 0 0 1px var(--line);border-radius:999px;padding:12px 24px;font-weight:600}
.stApp button[kind="secondary"]:hover{background:rgba(200,214,255,.08);color:var(--head)}
[data-testid="stFileUploaderDropzone"]{border:2px dashed var(--orange);border-radius:18px;background:rgba(6,12,38,.4);min-height:150px;padding:24px}
[data-testid="stFileUploaderDropzoneInstructions"] span{color:var(--head)}
[data-testid="stWidgetLabel"] p{color:var(--body);font-size:14px}

/* ---------- home hero ---------- */
.st-key-hero{position:relative;isolation:isolate;overflow:hidden;min-height:min(86vh,780px);justify-content:center;padding:64px 0 48px;margin-left:calc(50% - 50vw);width:100vw!important;min-width:100vw;max-width:none;gap:24px}
.st-key-hero::before{content:"";position:absolute;inset:-24px;z-index:-2;background:var(--hero-img) 50% 30%/cover no-repeat;filter:blur(9px) brightness(.5) saturate(.85)}
.st-key-hero::after{content:"";position:absolute;inset:0;z-index:-1;pointer-events:none;background:radial-gradient(ellipse at 50% 45%,rgba(0,24,46,0) 45%,rgba(0,24,46,.55) 100%),linear-gradient(180deg,rgba(6,12,38,0) 75%,var(--midnight) 100%)}
.hero2-row{display:grid;grid-template-columns:1fr auto 1fr;align-items:center;gap:clamp(16px,3vw,44px);padding:0 4vw;width:100%}
.gx .hl{font-size:clamp(44px,6vw,92px);line-height:.95;letter-spacing:-.035em;font-weight:800;animation:reveal 1.2s var(--ease) both}
.gx .hl span{display:block}
.gx .hl-l{justify-self:end;text-align:right;color:var(--orange);animation-delay:.2s}
.gx .hl-r{justify-self:start;text-align:left;color:var(--coral);animation-delay:.6s}
@keyframes reveal{from{clip-path:inset(-40% 100% -40% -20%);transform:translateY(8px)}to{clip-path:inset(-40% -20% -40% -20%);transform:none}}
.lens{position:relative;width:min(30vw,420px);aspect-ratio:1/1;background:rgba(0,24,46,.25);animation:fadeIn .8s var(--ease) .7s both}
@keyframes fadeIn{from{opacity:0}to{opacity:1}}
.lens-in{position:absolute;inset:0;overflow:hidden}
.zoom{position:absolute;inset:0;transform-origin:50% 42%;animation:zoomIn 2.2s var(--ease) .9s both}
@keyframes zoomIn{from{transform:scale(1)}to{transform:scale(1.6)}}
.lens-in img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}
.lens-in .lay{opacity:0;animation:fadeIn .55s var(--ease) both}
.lens-in .ld{opacity:0;animation:dotsIn .6s var(--ease) 3.1s both}
@keyframes dotsIn{from{opacity:0}to{opacity:.45}}
.lens::before{content:"";position:absolute;inset:0;z-index:2;pointer-events:none;opacity:.85;background:linear-gradient(var(--head),var(--head)) left top/18px 2px no-repeat,linear-gradient(var(--head),var(--head)) left top/2px 18px no-repeat,linear-gradient(var(--head),var(--head)) right top/18px 2px no-repeat,linear-gradient(var(--head),var(--head)) right top/2px 18px no-repeat,linear-gradient(var(--head),var(--head)) left bottom/18px 2px no-repeat,linear-gradient(var(--head),var(--head)) left bottom/2px 18px no-repeat,linear-gradient(var(--head),var(--head)) right bottom/18px 2px no-repeat,linear-gradient(var(--head),var(--head)) right bottom/2px 18px no-repeat}
.lens::after{content:"";position:absolute;left:50%;top:50%;width:14px;height:14px;margin:-7px 0 0 -7px;z-index:2;pointer-events:none;opacity:.6;background:linear-gradient(var(--head),var(--head)) center/1px 14px no-repeat,linear-gradient(var(--head),var(--head)) center/14px 1px no-repeat}
.hero2-foot{display:grid;justify-items:center;gap:14px;padding:0 6vw;text-align:center}
.hero2-foot .cap{max-width:62ch;font-size:16px;color:var(--body);text-shadow:0 1px 14px rgba(0,24,46,.9)}
.hero2-foot .key{display:flex;flex-wrap:wrap;justify-content:center;gap:8px 20px;font-family:var(--mono);font-size:12px;color:var(--head);animation:fadeIn .8s var(--ease) 3.2s both}
.key i{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:8px;vertical-align:middle}
.st-key-hero_actions{justify-content:center;animation:fadeIn .8s var(--ease) 3.3s both}
@media(max-width:920px){.hero2-row{grid-template-columns:1fr;justify-items:center}.gx .hl-l,.gx .hl-r{justify-self:center;text-align:center}.lens{width:72vw}.gx .hl span{display:inline}}

/* ---------- page header with a face ---------- */
.phead{position:relative;min-height:420px;display:flex;align-items:center;overflow:hidden;background-image:radial-gradient(rgba(200,214,255,.11) 1px,transparent 1.3px),linear-gradient(180deg,var(--midnight) 0%,#14257A 30%,#060C26 100%);background-size:22px 22px,auto}
.phead .art{position:absolute;top:0;bottom:0;width:62%;background-repeat:no-repeat;background-size:cover;pointer-events:none;-webkit-mask-image:linear-gradient(90deg,transparent 0%,#000 46%);mask-image:linear-gradient(90deg,transparent 0%,#000 46%)}
.phead .art::after{content:"";position:absolute;inset:0;background:linear-gradient(160deg,rgba(44,79,224,.38) 0%,rgba(20,37,122,.5) 45%,rgba(6,12,38,.35) 100%)}
.phead .art::before{content:"";position:absolute;left:0;right:0;bottom:0;height:62%;z-index:1;background:linear-gradient(180deg,rgba(6,12,38,0) 0%,rgba(6,12,38,.45) 50%,var(--midnight) 100%)}
.phead.study .art{right:0;background-position:right center}
.phead.about .art{left:0;width:58%;background-position:left center;-webkit-mask-image:linear-gradient(270deg,transparent 0%,#000 46%);mask-image:linear-gradient(270deg,transparent 0%,#000 46%)}
.phead .wrap{width:100%;position:relative;z-index:1}
.phead .in{padding:64px 0;max-width:620px}
.phead.about .in{margin-left:auto}
.gx .phead h1{font-size:clamp(44px,6vw,84px);line-height:.98;letter-spacing:-.03em}
.phead h1 em{font-style:normal;color:var(--orange)}
@media(max-width:920px){.phead .art{width:100%;opacity:.55}}

/* ---------- panels and cards ---------- */
.panel{background:var(--paper);color:var(--ink);border-radius:28px;padding:40px 48px;background-image:repeating-linear-gradient(135deg,rgba(11,22,70,.035) 0 1px,transparent 1px 14px)}
.gx .panel h2,.gx .panel h3{color:var(--ink)}
.panel p{color:#2A3560}
.panel .eyebrow{color:#B5501B}
.four{display:grid;grid-template-columns:repeat(4,1fr);gap:16px;margin-top:40px}
.four>div{background:var(--deep);border-radius:18px;padding:22px}
.gx .four h3{font-size:18px;margin-bottom:6px}
.four p{font-size:14px;color:var(--mute)}
.list-stat{display:grid;grid-template-columns:repeat(4,1fr);margin-top:44px;border-top:1px solid rgba(14,22,70,.14)}
.list-stat>div{padding:26px 24px 0 0}
.list-stat>div+div{padding-left:24px;border-left:1px solid rgba(14,22,70,.14)}
.list-stat b{display:block;font-size:44px;font-weight:800;color:var(--ink);line-height:1;letter-spacing:-.02em}
.list-stat span{display:block;margin-top:10px;font-size:14px;color:#2A3560}
.two-white{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:40px}
.two-white>div{background:var(--paper2);border-radius:20px;padding:28px}
.gx .two-white h3{color:var(--ink);margin-bottom:14px;font-size:20px}
.two-white ul{margin:0;padding-left:18px;color:#2A3560;font-size:15px}
.two-white li{margin-bottom:8px;color:#2A3560}
.f1{display:grid;gap:12px;margin-top:20px}
.f1 .r{display:grid;grid-template-columns:160px 1fr 56px;gap:14px;align-items:center;font-size:15px;color:#2A3560}
.f1 .t{position:relative;display:block;height:12px;border-radius:99px;background:rgba(14,22,70,.12)}
.f1 .m{position:absolute;left:0;top:0;bottom:0;border-radius:99px;background:var(--royal);display:block;transform-origin:left center;animation:grow .7s var(--ease) both}
.f1 .l{position:absolute;top:-5px;bottom:-5px;width:2px;background:var(--ink);display:block}
.f1 .v{text-align:right;font-variant-numeric:tabular-nums;font-weight:700;color:var(--ink)}
.f1-key{font-size:14px;color:#2A3560;margin-top:8px}
.f1-key .k1,.f1-key .k2{display:inline-block;width:14px;height:8px;border-radius:99px;vertical-align:middle;margin-right:6px}
.f1-key .k1{background:var(--royal)}
.f1-key .k2{background:var(--ink);width:3px;height:14px;margin-left:16px;border-radius:0}
@keyframes grow{from{transform:scaleX(0)}to{transform:scaleX(1)}}

/* ---------- study: expressions ---------- */
.st-key-darkband{margin-left:calc(50% - 50vw);width:100vw!important;min-width:100vw;max-width:none;padding:64px var(--edge);margin-top:56px;background-image:radial-gradient(rgba(200,214,255,.11) 1px,transparent 1.3px),linear-gradient(180deg,var(--midnight) 0%,#14257A 30%,#060C26 100%);background-size:22px 22px,auto}
.cx-top{display:grid;grid-template-columns:1fr 240px;gap:24px;align-items:start}
.count{font-family:var(--mono)!important;font-size:13px;color:#B5501B}
.gx .card-name{font-size:clamp(34px,4vw,52px);line-height:1;color:var(--ink);margin-top:14px;letter-spacing:-.03em}
.def{font-size:20px;color:#2A3560;margin-top:16px;max-width:30ch}
.face-stage{margin:0;aspect-ratio:1/1}
.face-stage img{width:100%;height:100%;object-fit:contain;mix-blend-mode:multiply;opacity:.9}
.where{font-size:14px;color:#2A3560;margin-top:16px}
.br-list{display:grid;gap:8px;margin-top:14px;max-width:560px}
.br{display:grid;grid-template-columns:120px 1fr 44px;gap:12px;align-items:center;font-size:13px;color:#2A3560}
.br i{display:block;height:8px;background:rgba(11,22,70,.12);border-radius:4px;overflow:hidden}
.br b{display:block;height:100%;background:#14257A;border-radius:4px;transform-origin:left center;animation:grow .7s var(--ease) both}
.br.top b{background:#B5501B}
.br.top span{color:var(--ink);font-weight:700}
.br em{font-style:normal;font-family:var(--mono);font-size:12px;text-align:right;color:#2A3560}
.fr{font-size:14px;color:#4B5680;margin-top:16px}
.all-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}
.all-grid div{background:var(--indigo);border-radius:14px;padding:16px}
.all-grid b{display:block;color:var(--head)}
.all-grid span{font-size:14px}
@media(max-width:920px){.cx-top{grid-template-columns:1fr}.all-grid{grid-template-columns:1fr 1fr}}

/* ---------- explore the face ---------- */
.face-banner{margin:40px 0 0}
.fb-frame{position:relative;border-radius:24px;overflow:hidden;box-shadow:inset 0 0 0 1px var(--line)}
.fb-frame img{display:block;width:100%;height:auto;max-height:440px;object-fit:cover}
.fb-frame::after{content:"";position:absolute;inset:0;pointer-events:none;background:linear-gradient(180deg,rgba(6,12,38,0) 60%,rgba(6,12,38,.7) 100%)}
.fb-tag{position:absolute;left:32px;bottom:26px;z-index:2;font-family:var(--mono)!important;font-size:14px;color:var(--head)}
.fb-facts{display:grid;grid-template-columns:repeat(3,1fr);gap:18px;margin-top:22px}
.fb-facts div{border-top:1px solid var(--line);padding-top:14px;font-size:15px;color:var(--mute)}
.fb-facts b{display:block;font-family:var(--mono);font-size:26px;font-weight:500;color:var(--head);margin-bottom:4px}
.stage{position:relative;aspect-ratio:900/611;border-radius:22px;overflow:hidden;background:var(--deep);box-shadow:inset 0 0 0 1px var(--line)}
.stage img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;transition:opacity .35s var(--ease),filter .35s var(--ease)}
.stage .dots{opacity:.9}
.detail{margin-top:20px;background:var(--deep);border-radius:22px;padding:30px}
.gx .detail h3{font-size:34px;line-height:1.1}
.detail p{margin-top:12px}
.detail .note2{margin-top:16px;font-size:14px;color:var(--mute)}
.feat{background:var(--deep);border-radius:22px;padding:30px;margin-top:18px}
.feat .rb .t{background:var(--indigo)}
.feat .rb .v{color:var(--head)}
.feat p{font-size:14px;color:var(--mute);margin-top:18px}

/* ---------- how it works ---------- */
.steps{display:grid;grid-template-columns:repeat(5,1fr);gap:16px;margin-top:48px;position:relative}
.steps::before{content:"";position:absolute;left:24px;right:24px;top:22px;height:1px;background:var(--line)}
.step{position:relative;background:var(--deep);border-radius:20px;padding:22px 18px 24px}
.step .n{width:44px;height:44px;border-radius:50%;background:var(--royal);color:var(--white);display:grid;place-items:center;font-weight:800;font-size:16px;position:relative;z-index:1}
.gx .step h3{font-size:18px;margin:20px 0 8px}
.step p{font-size:14px;color:var(--mute)}
.model-card{margin-top:56px;background:var(--paper);color:var(--ink);border-radius:26px;padding:40px 44px}
.gx .model-card h3{color:var(--ink);font-size:28px}
.mtable{width:100%;border-collapse:collapse;margin-top:14px;font-size:15px}
.mtable td{padding:14px 0;border:0;border-bottom:1px solid rgba(14,22,70,.14);vertical-align:top;background:transparent}
.mtable td:first-child{width:170px;font-weight:700;color:var(--ink)}
.mtable td:last-child{color:#2A3560}
.note-bar{border-left:4px solid var(--orange);padding:6px 0 6px 18px;margin-top:26px;color:var(--ink);font-weight:600}

/* ---------- demo ---------- */
.tracker{display:flex;gap:10px;margin-top:36px;flex-wrap:wrap}
.tracker span{display:inline-flex;align-items:center;gap:10px;padding:10px 18px;border-radius:999px;background:var(--indigo);color:var(--mute);font-size:14px;font-weight:600;transition:background-color .3s var(--ease),color .3s var(--ease)}
.tracker span b{width:24px;height:24px;border-radius:50%;background:rgba(200,214,255,.14);display:grid;place-items:center;font-size:12px;color:var(--head)}
.tracker span.done{background:var(--royal);color:var(--white)}
.tracker span.done b{background:rgba(255,255,255,.2);color:var(--white)}
.tracker span.now{background:var(--orange);color:var(--midnight)}
.tracker span.now b{background:rgba(6,12,38,.15);color:var(--midnight)}
.st-key-demo_left{background:var(--deep);border-radius:24px;padding:28px}
.st-key-demo_right{background:var(--indigo);border-radius:24px;padding:28px;min-height:520px}
.chips{display:flex;flex-wrap:wrap;gap:8px}
.chips span{font-size:13px;padding:6px 12px;border-radius:999px;background:var(--indigo);color:var(--body)}
.compare{display:grid;grid-template-columns:1fr 1fr;gap:12px}
.cmp{margin:0;border-radius:14px;overflow:hidden;background:var(--indigo);box-shadow:inset 0 0 0 1px var(--line);opacity:.55;transition:opacity .25s var(--ease)}
.cmp img{display:block;width:100%;aspect-ratio:4/3;object-fit:cover}
.cmp figcaption{padding:8px 12px;font-size:13px;font-weight:600;color:var(--mute)}
.cmp.on{opacity:1;box-shadow:inset 0 0 0 2px var(--orange)}
.cmp.on figcaption{color:var(--head)}
.ex-cap{font-size:12px;color:var(--mute);line-height:1.35;margin-top:4px}
.hint{font-size:14px;color:var(--mute)}
.msg{font-size:15px;color:var(--head)}
.msg.err{color:#FFB3BC}
.result-head{font-family:var(--mono)!important;font-size:12px;color:var(--orange)}
.pred{font-size:clamp(40px,4.6vw,60px);line-height:1;font-weight:800;color:var(--head);margin-top:12px;letter-spacing:-.03em}
.pred-sub{font-size:14px;color:var(--mute);margin-top:10px}
.res-img{margin-top:20px;border-radius:16px;overflow:hidden;background:var(--deep)}
.res-img img{display:block;width:100%;height:auto;max-height:520px;object-fit:contain}
.result-bars{display:grid;gap:9px;margin-top:20px}
.rb{display:grid;grid-template-columns:130px 1fr 58px;gap:12px;align-items:center;font-size:14px;color:var(--body)}
.rb .t{display:block;height:8px;border-radius:99px;background:rgba(6,12,38,.35);overflow:hidden}
.rb .f{display:block;height:100%;border-radius:99px;transform-origin:left center;animation:grow .7s var(--ease) both}
.rb .v{text-align:right;font-variant-numeric:tabular-nums}
.rb.top{color:var(--head);font-weight:700}
.regions-result{margin-top:20px;border-top:1px solid var(--line);padding-top:16px}
.gx .regions-result h4{margin:0 0 4px;font-size:14px;font-weight:700}
.regions-result p{font-size:12px;color:var(--mute);margin-top:8px}
.empty{display:grid;gap:10px;margin-top:60px;justify-items:start}
.gx .empty h3{font-size:26px}
.ldots{display:flex;gap:8px;margin-top:14px}
.ldots i{width:9px;height:9px;border-radius:50%;background:var(--mute);animation:blink 1.4s infinite both}
.ldots i:nth-child(2){animation-delay:.2s}.ldots i:nth-child(3){animation-delay:.4s}
@keyframes blink{0%,80%,100%{opacity:.3}40%{opacity:1}}
.foot-note{margin-top:22px;font-size:14px;color:var(--mute)}

/* ---------- take action ---------- */
.faceCard{position:relative;border-radius:26px;overflow:hidden;background:var(--deep)}
.faceCard img{display:block;width:100%;height:100%;object-fit:cover;object-position:20% 50%;min-height:300px;max-height:420px}
.faceCard::after{content:"";position:absolute;right:0;top:0;width:76px;height:76px;background:var(--orange);border-bottom-left-radius:28px}
.help{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:44px}
.help>div{background:var(--deep);border-radius:20px;padding:26px}
.help .mono{font-family:var(--mono)!important;font-size:12px;color:var(--orange)}
.gx .help h3{margin:12px 0 8px;font-size:20px}
.help p{font-size:15px;color:var(--mute)}
.learn{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:8px}
.learn a{display:block;background:var(--paper2);color:var(--ink)!important;border-radius:20px;padding:26px;transition:background-color .2s var(--ease)}
.learn a:hover{background:var(--paper)}
.learn b{display:block;font-size:18px;margin-bottom:8px;color:var(--ink)}
.learn span{font-size:14px;color:#2A3560}
.st-key-band{margin-top:64px;background:var(--orange);border-radius:28px;padding:48px}
.gx .band h2{color:var(--midnight);font-size:clamp(34px,4.6vw,56px)}
.band p{margin-top:14px;font-size:17px;max-width:56ch;color:#2A1A08}
.st-key-action_row button[kind="secondary"],.st-key-action_row [data-testid="stPopover"] button{background:transparent;color:var(--head);border:0;box-shadow:inset 0 0 0 1px var(--line);border-radius:999px}

/* ---------- about ---------- */
.team{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:44px}
.team>div{background:var(--deep);border-radius:20px;padding:26px}
.member .photo{width:112px;aspect-ratio:1/1;border-radius:16px;border:1.5px dashed rgba(200,214,255,.3);background:var(--indigo);display:grid;place-items:center;font-family:var(--mono);font-size:13px;color:var(--mute);margin-bottom:22px}
.meta{margin:0}
.meta>div{display:grid;grid-template-columns:64px 1fr;gap:12px;padding:12px 0;border-top:1px solid var(--line)}
.meta dt{font-family:var(--mono)!important;font-size:13px;color:var(--orange);padding-top:2px}
.meta dd{margin:0;font-size:15px;color:var(--mute)}
.about-grid{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-top:16px}
.about-grid>div{background:var(--deep);border-radius:20px;padding:28px}
.gx .about-grid h3{font-size:20px;margin-bottom:10px}
.about-grid p{font-size:15px;color:var(--body)}
.about-grid a{color:var(--orange)}

/* ---------- footer ---------- */
.foot{margin-top:64px;border-top:1px solid var(--line);padding:28px 0 40px;font-size:14px;color:var(--mute);display:flex;justify-content:space-between;gap:20px;flex-wrap:wrap}

@media(max-width:920px){
  :root{--gutter:1.1rem}
  .four{grid-template-columns:1fr 1fr}.list-stat{grid-template-columns:1fr 1fr}.list-stat>div+div{padding-left:0;border-left:0}
  .steps{grid-template-columns:1fr}.steps::before{display:none}
  .help,.about-grid,.two-white,.learn,.team,.fb-facts{grid-template-columns:1fr}
  .panel,.model-card{padding:32px 24px}.st-key-band{padding:32px 24px}
  .rb,.f1 .r{grid-template-columns:100px 1fr 52px}
}
@media(prefers-reduced-motion:reduce){
  *,*::before,*::after{animation:none!important;transition:none!important}
  .zoom{transform:scale(1.6)}.lens-in .lay{opacity:1}.lens-in .ld{opacity:.45}.gx .hl{clip-path:none}
  body::after{display:none}
}
/* ---------- study carousel (radio buttons, no reruns) ---------- */
.car{position:relative;margin-top:36px}
.car-grid{display:grid;grid-template-columns:1.25fr .75fr;gap:40px;align-items:start}
.card-exp{display:none;flex-direction:column;background:var(--paper2);color:var(--ink);border-radius:26px;padding:40px;min-height:400px;box-shadow:inset 0 1px 0 rgba(200,214,255,.25);animation:cardIn .35s var(--ease) both}
@keyframes cardIn{from{opacity:0;transform:translateY(6px)}to{opacity:1;transform:none}}
.ctrl{display:flex;gap:10px;margin-top:22px;flex-wrap:wrap}
.cbtn{width:46px;height:46px;border-radius:50%;border:1px solid rgba(14,22,70,.2);color:var(--ink);cursor:pointer;display:grid;place-items:center;transition:background-color .2s var(--ease)}
.cbtn:hover{background:var(--paper)}
.arw{font-size:18px;line-height:1;font-family:system-ui,sans-serif}
.cbtn.all{width:auto;border-radius:999px;padding:0 18px;font-size:14px;font-weight:600}
.thumbs{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;align-content:start}
.th{display:block;background:var(--deep);color:var(--body);border:1px solid transparent;border-radius:14px;padding:14px 12px;font-size:14px;line-height:1.35;cursor:pointer;min-height:74px;transition:background-color .2s var(--ease),border-color .2s var(--ease),color .2s var(--ease);-webkit-tap-highlight-color:transparent}
.th:hover{background:var(--indigo)}
.th small{display:block;font-family:var(--mono);font-size:11px;color:var(--mute);margin-bottom:4px}
.car-hint{margin-top:20px;font-size:14px;color:var(--mute)}
.modal{position:fixed;inset:0;z-index:1000;display:none;place-items:center;padding:16px}
.modal .backdrop{position:absolute;inset:0;background:rgba(6,12,38,.8);cursor:pointer}
.modal .dlg{position:relative;background:var(--deep);border-radius:24px;padding:36px;max-width:920px;width:100%;max-height:90vh;overflow:auto;animation:cardIn .3s var(--ease) both}
.gx .modal .dlg h3{margin-bottom:18px}
.close-btn{display:inline-flex;margin-top:24px;border-radius:999px;padding:12px 24px;font-weight:600;color:var(--head);box-shadow:inset 0 0 0 1px var(--line);cursor:pointer}
.close-btn:hover{background:rgba(200,214,255,.08)}
#allnine:checked ~ .modal{display:grid}
.cbtn,.pill,.th,.close-btn{-webkit-tap-highlight-color:transparent;user-select:none}

/* ---------- explore the face (radio buttons, no reruns) ---------- */
.ex-grid{display:grid;grid-template-columns:1fr 1fr;gap:48px;align-items:start;margin-top:36px}
.pills{display:flex;flex-wrap:wrap;gap:10px}
.pill{border-radius:999px;padding:11px 18px;font-size:14px;font-weight:600;cursor:pointer;background:var(--indigo);color:var(--body);display:inline-flex;align-items:center;gap:8px;transition:background-color .2s var(--ease),color .2s var(--ease)}
.pill::before{content:"";width:10px;height:10px;border-radius:50%;background:var(--c)}
.pill.p-all{background:transparent;box-shadow:inset 0 0 0 1px var(--line)}
.pill.p-all::before{display:none}
.det{display:none;animation:cardIn .3s var(--ease) both}
.feat .rb{transition:opacity .3s var(--ease)}
.stage .lay{opacity:1}

/* ---------- face banner corners (design 23) ---------- */
.fb-frame::before{content:"";position:absolute;inset:16px;z-index:1;pointer-events:none;opacity:.8;background:linear-gradient(var(--head),var(--head)) left top/22px 1.5px no-repeat,linear-gradient(var(--head),var(--head)) left top/1.5px 22px no-repeat,linear-gradient(var(--head),var(--head)) right top/22px 1.5px no-repeat,linear-gradient(var(--head),var(--head)) right top/1.5px 22px no-repeat,linear-gradient(var(--head),var(--head)) left bottom/22px 1.5px no-repeat,linear-gradient(var(--head),var(--head)) left bottom/1.5px 22px no-repeat,linear-gradient(var(--head),var(--head)) right bottom/22px 1.5px no-repeat,linear-gradient(var(--head),var(--head)) right bottom/1.5px 22px no-repeat}

/* ---------- team photos, example photos ---------- */
.member img.pic{display:block;width:112px;height:112px;border-radius:16px;object-fit:cover;margin-bottom:22px;box-shadow:0 0 0 1px var(--line)}
.meta dd{overflow-wrap:anywhere}
.meta dd a{color:var(--body)}
.meta dd a:hover{color:var(--orange)}
.ex-img{display:block;width:100%;aspect-ratio:4/3;object-fit:cover;border-radius:12px}
@media(max-width:920px){.car-grid,.ex-grid{grid-template-columns:1fr}.thumbs{order:-1}}
@media(max-width:640px){.card-exp{padding:28px 22px}.thumbs{gap:8px}.th{padding:12px 10px;font-size:13px}}
#exp-0:checked ~ .car-grid .c0{display:flex}
#exp-0:checked ~ .car-grid .th0{background:var(--indigo);color:var(--head);border-color:var(--orange)}
#exp-0:focus-visible ~ .car-grid .th0{outline:3px solid var(--orange);outline-offset:2px}
#exp-1:checked ~ .car-grid .c1{display:flex}
#exp-1:checked ~ .car-grid .th1{background:var(--indigo);color:var(--head);border-color:var(--orange)}
#exp-1:focus-visible ~ .car-grid .th1{outline:3px solid var(--orange);outline-offset:2px}
#exp-2:checked ~ .car-grid .c2{display:flex}
#exp-2:checked ~ .car-grid .th2{background:var(--indigo);color:var(--head);border-color:var(--orange)}
#exp-2:focus-visible ~ .car-grid .th2{outline:3px solid var(--orange);outline-offset:2px}
#exp-3:checked ~ .car-grid .c3{display:flex}
#exp-3:checked ~ .car-grid .th3{background:var(--indigo);color:var(--head);border-color:var(--orange)}
#exp-3:focus-visible ~ .car-grid .th3{outline:3px solid var(--orange);outline-offset:2px}
#exp-4:checked ~ .car-grid .c4{display:flex}
#exp-4:checked ~ .car-grid .th4{background:var(--indigo);color:var(--head);border-color:var(--orange)}
#exp-4:focus-visible ~ .car-grid .th4{outline:3px solid var(--orange);outline-offset:2px}
#exp-5:checked ~ .car-grid .c5{display:flex}
#exp-5:checked ~ .car-grid .th5{background:var(--indigo);color:var(--head);border-color:var(--orange)}
#exp-5:focus-visible ~ .car-grid .th5{outline:3px solid var(--orange);outline-offset:2px}
#exp-6:checked ~ .car-grid .c6{display:flex}
#exp-6:checked ~ .car-grid .th6{background:var(--indigo);color:var(--head);border-color:var(--orange)}
#exp-6:focus-visible ~ .car-grid .th6{outline:3px solid var(--orange);outline-offset:2px}
#exp-7:checked ~ .car-grid .c7{display:flex}
#exp-7:checked ~ .car-grid .th7{background:var(--indigo);color:var(--head);border-color:var(--orange)}
#exp-7:focus-visible ~ .car-grid .th7{outline:3px solid var(--orange);outline-offset:2px}
#exp-8:checked ~ .car-grid .c8{display:flex}
#exp-8:checked ~ .car-grid .th8{background:var(--indigo);color:var(--head);border-color:var(--orange)}
#exp-8:focus-visible ~ .car-grid .th8{outline:3px solid var(--orange);outline-offset:2px}
#reg-all:checked ~ .ex-grid .p-all{background:var(--head);color:var(--midnight);box-shadow:none}
#reg-all:checked ~ .ex-grid .det-all{display:block}
#reg-all:focus-visible ~ .ex-grid .p-all{outline:3px solid var(--orange);outline-offset:2px}
#reg-eyebrows:checked ~ .ex-grid .p-eyebrows{background:var(--head);color:var(--midnight);box-shadow:none}
#reg-eyebrows:checked ~ .ex-grid .det-eyebrows{display:block}
#reg-eyebrows:focus-visible ~ .ex-grid .p-eyebrows{outline:3px solid var(--orange);outline-offset:2px}
#reg-eyebrows:checked ~ .ex-grid .stage .base{filter:brightness(.38) saturate(.5)}
#reg-eyebrows:checked ~ .ex-grid .stage .lay{opacity:.1}
#reg-eyebrows:checked ~ .ex-grid .stage .lay-eyebrows{opacity:1}
#reg-eyebrows:checked ~ .ex-grid .stage .dots{opacity:.12}
#reg-eyebrows:checked ~ .ex-grid .feat .rb{opacity:.3}
#reg-eyebrows:checked ~ .ex-grid .feat .rb-eyebrows{opacity:1}
#reg-eyes:checked ~ .ex-grid .p-eyes{background:var(--head);color:var(--midnight);box-shadow:none}
#reg-eyes:checked ~ .ex-grid .det-eyes{display:block}
#reg-eyes:focus-visible ~ .ex-grid .p-eyes{outline:3px solid var(--orange);outline-offset:2px}
#reg-eyes:checked ~ .ex-grid .stage .base{filter:brightness(.38) saturate(.5)}
#reg-eyes:checked ~ .ex-grid .stage .lay{opacity:.1}
#reg-eyes:checked ~ .ex-grid .stage .lay-eyes{opacity:1}
#reg-eyes:checked ~ .ex-grid .stage .dots{opacity:.12}
#reg-eyes:checked ~ .ex-grid .feat .rb{opacity:.3}
#reg-eyes:checked ~ .ex-grid .feat .rb-eyes{opacity:1}
#reg-nose:checked ~ .ex-grid .p-nose{background:var(--head);color:var(--midnight);box-shadow:none}
#reg-nose:checked ~ .ex-grid .det-nose{display:block}
#reg-nose:focus-visible ~ .ex-grid .p-nose{outline:3px solid var(--orange);outline-offset:2px}
#reg-nose:checked ~ .ex-grid .stage .base{filter:brightness(.38) saturate(.5)}
#reg-nose:checked ~ .ex-grid .stage .lay{opacity:.1}
#reg-nose:checked ~ .ex-grid .stage .lay-nose{opacity:1}
#reg-nose:checked ~ .ex-grid .stage .dots{opacity:.12}
#reg-nose:checked ~ .ex-grid .feat .rb{opacity:.3}
#reg-nose:checked ~ .ex-grid .feat .rb-nose{opacity:1}
#reg-mouth:checked ~ .ex-grid .p-mouth{background:var(--head);color:var(--midnight);box-shadow:none}
#reg-mouth:checked ~ .ex-grid .det-mouth{display:block}
#reg-mouth:focus-visible ~ .ex-grid .p-mouth{outline:3px solid var(--orange);outline-offset:2px}
#reg-mouth:checked ~ .ex-grid .stage .base{filter:brightness(.38) saturate(.5)}
#reg-mouth:checked ~ .ex-grid .stage .lay{opacity:.1}
#reg-mouth:checked ~ .ex-grid .stage .lay-mouth{opacity:1}
#reg-mouth:checked ~ .ex-grid .stage .dots{opacity:.12}
#reg-mouth:checked ~ .ex-grid .feat .rb{opacity:.3}
#reg-mouth:checked ~ .ex-grid .feat .rb-mouth{opacity:1}
#reg-face_contour:checked ~ .ex-grid .p-face_contour{background:var(--head);color:var(--midnight);box-shadow:none}
#reg-face_contour:checked ~ .ex-grid .det-face_contour{display:block}
#reg-face_contour:focus-visible ~ .ex-grid .p-face_contour{outline:3px solid var(--orange);outline-offset:2px}
#reg-face_contour:checked ~ .ex-grid .stage .base{filter:brightness(.38) saturate(.5)}
#reg-face_contour:checked ~ .ex-grid .stage .lay{opacity:.1}
#reg-face_contour:checked ~ .ex-grid .stage .lay-face_contour{opacity:1}
#reg-face_contour:checked ~ .ex-grid .stage .dots{opacity:.12}
#reg-face_contour:checked ~ .ex-grid .feat .rb{opacity:.3}
#reg-face_contour:checked ~ .ex-grid .feat .rb-face_contour{opacity:1}
</style>
"""


def gx(markup: str) -> None:
    """Draw a block of design HTML (sanitized by Streamlit; no scripts)."""
    st.html(f'<div class="gx">{markup}</div>')


# ---------------------------------------------------------------- pages
def page_home() -> None:
    zw = load_zone_weights()
    ranks = rank_colours(zw["overall"])
    base = asset_uri("hero_face.jpg")
    st.html(f"<style>.st-key-hero{{--hero-img:url('{base}')}}</style>")
    delays = {"eyebrows": 1.9, "eyes": 2.15, "nose": 2.4, "mouth": 2.65, "face_contour": 2.9}
    layers = "".join(f'<img class="lay" alt="" src="{layer_uri(z, ranks[z])}" style="animation-delay:{d}s">'
                     for z, d in delays.items())
    order = sorted(zw["overall"], key=zw["overall"].get, reverse=True)
    key = "".join(f'<span><i style="background:{hexrgb(ranks[z])}"></i>{E(ZONE_NAME[z])}</span>' for z in order)
    with st.container(key="hero"):
        gx(f"""
<div class="hero2-row">
  <h1 class="hl hl-l"><span>The</span> <span>Language</span></h1>
  <div class="lens" aria-hidden="true"><div class="lens-in"><div class="zoom">
    <img class="lb" alt="" src="{base}">{layers}<img class="ld" alt="" src="{asset_uri('layer_dots.png')}">
  </div></div></div>
  <h1 class="hl hl-r"><span>Beyond</span> <span>Words</span></h1>
</div>
<div class="hero2-foot">
  <p class="cap">Your face carries grammar: in the Libras dataset, these are classified as Grammatical Facial
  Expressions (GFE). This demo reads a face photo and shows which regions of the face the model relies on.</p>
  <p class="key" aria-label="Regions, most important first">{key}</p>
</div>""")
        with st.container(key="hero_actions", horizontal=True, horizontal_alignment="center"):
            cta("study", "Explore →", "orange", "home_explore")
            cta("demo", "Try the demo", "ghost", "home_demo")


def page_study() -> None:
    zw = load_zone_weights()
    gx(f"""
<div class="phead study bleed page-in"><div class="art" aria-hidden="true" style="background-image:url('{asset_uri('study_header.jpg')}')"></div>
<div class="wrap"><div class="in"><span class="eyebrow">The Study</span><h1>Which Facial <em>Regions Matter?</em></h1></div></div></div>
<div class="sec">
  <span class="eyebrow">Overview</span>
  <h2>In Libras, the face marks grammar.</h2>
  <p class="lede" style="margin-top:20px">This study asks which parts of the face a model needs to tell nine
  grammatical facial expressions apart.</p>
  <div class="four">
    <div><h3>Classify</h3><p>Predict one of nine expressions from one frame.</p></div>
    <div><h3>Compare</h3><p>Set the MLP against a simple baseline.</p></div>
    <div><h3>Explain</h3><p>Show which face regions the model relies on.</p></div>
    <div><h3>Deploy</h3><p>Run the same model in a public web demo.</p></div>
  </div>
</div>
<div class="panel" style="margin-top:64px">
  <span class="eyebrow">Dataset</span>
  <h2>Two signers, one dataset.</h2>
  <div class="list-stat">
    <div><b>2</b><span>signers</span></div><div><b>9</b><span>expression categories</span></div>
    <div><b>27,936</b><span>frames in total</span></div><div><b>100</b><span>face points per frame</span></div>
  </div>
  <p style="margin-top:28px;max-width:70ch">Each frame lists 100 points with an x and y position. Depth is
  dropped. 9,877 frames show an expression in progress, and those are the frames the model learns from.</p>
</div>""")

    # ---- nine expressions: pure HTML/CSS (radio buttons), so switching never reruns the app
    with st.container(key="darkband"):
        gx('<span class="eyebrow">Expressions</span><h2>Nine expressions and their definitions.</h2>' + carousel_html(zw))

    # ---- the model and its scores
    f1_rows = "".join(
        f'<div class="r"><span>{E(NAME[k])}</span><span class="t"><span class="m" style="width:{100 * F1_MLP[k]:.1f}%"></span>'
        f'<span class="l" style="left:{100 * F1_BASELINE[k]:.1f}%"></span></span><span class="v">{F1_MLP[k]:.3f}</span></div>'
        for k in NAME)
    gx("""<div class="sec"><span class="eyebrow">The model</span>
<h2>A small neural network, scored against a baseline.</h2>
<p class="lede" style="margin-top:20px">The model is a multilayer perceptron (MLP). Its input is the 100
normalized points, and its output is one raw score per expression.</p></div>""")
    cta("how", "Read how it works →", "link", "study_how")
    gx(f"""<div class="panel" style="margin-top:20px;background-color:var(--paper2)">
<h3>Test F1 for each expression</h3>
<p class="f1-key"><span class="k1"></span> MLP (demo model) <span class="k2"></span> Baseline (logistic regression)</p>
<div class="f1">{f1_rows}</div>
<p class="f1-key" style="margin-top:18px">Test macro-F1 of the MLP: <b>{MACRO_F1:.3f}</b> on a mixed split of both
signers (80/10/10). Relative and topics are the weakest classes. Source: per_class_f1.csv.</p></div>
<div class="sec"><span class="eyebrow">Research scope</span><h2>What this study does, and what it does not.</h2>
<div class="two-white">
  <div><h3>Does</h3><ul><li>Classifies a GFE from the landmarks of a single frame.</li>
  <li>Trains and tests on data pooled from both signers (80/10/10).</li><li>Reports which regions are linked to predictions.</li></ul></div>
  <div><h3>Does not</h3><ul><li>Translate sentences or recognize hand signs.</li><li>Test on new signers
  (it is not signer-independent).</li><li>Run on live video or act as a reliable real-world recognizer.</li></ul></div>
</div></div>""")
    cta("demo", "Try the Demo", "orange", "study_demo")


ARROW_L = '<span aria-hidden="true" class="arw">\u2190</span>'   # st.html drops <svg>, so plain arrows
ARROW_R = '<span aria-hidden="true" class="arw">\u2192</span>'


def carousel_html(zw: dict) -> str:
    """Nine cards + nine tabs + an 'all nine' window. Radio inputs pick the card; CSS does the rest."""
    n = len(EXPRESSIONS)
    radios = "".join(f'<input class="vh" type="radio" name="exp" id="exp-{i}" aria-label="{E(nm)}"{" checked" if i == 0 else ""}>'
                     for i, (_, nm, _, _) in enumerate(EXPRESSIONS))
    cards, tabs = [], []
    for i, (key, name, definition, frames) in enumerate(EXPRESSIONS):
        w = zw["per"].get(key, zw["overall"])
        tot = sum(w.values()) or 1.0
        mx = max(w.values()) or 1.0
        order = sorted(ZONE_ORDER, key=lambda z: w[z], reverse=True)
        bars = "".join(f'<div class="br{" top" if z == order[0] else ""}"><span>{ZONE_NAME[z]}</span>'
                       f'<i><b style="width:{100 * w[z] / mx:.0f}%"></b></i><em>{100 * w[z] / tot:.0f}%</em></div>'
                       for z in order)
        source = "for this expression" if key in zw["per"] else "model-level, the same for every expression"
        cards.append(f"""<div class="card-exp c{i}">
<div class="cx-top">
  <div><span class="count">{i + 1} / {n}</span><h3 class="card-name">{E(name)}</h3><p class="def">{E(definition)}</p></div>
  <figure class="face-stage"><img alt="{E(name)}, one raw active frame from the dataset" src="{asset_uri(f'exp_{key}.jpg')}"></figure>
</div>
<p class="where">Most weight on {ZONE_NAME[order[0]].lower()} ({100 * w[order[0]] / tot:.0f}% of the five regions,
{source}). An estimate from the model, not a causal effect.</p>
<div class="br-list" aria-label="Share of zone importance across the five regions">{bars}</div>
<p class="fr">{frames:,} active frames of this expression. The figure is one example frame from signer B.</p>
<div class="ctrl"><label class="cbtn" for="exp-{(i - 1) % n}" title="Previous expression">{ARROW_L}</label>
<label class="cbtn" for="exp-{(i + 1) % n}" title="Next expression">{ARROW_R}</label>
<label class="cbtn all" for="allnine">See all nine</label></div></div>""")
        tabs.append(f'<label class="th th{i}" for="exp-{i}"><small>{i + 1:02d}</small>{E(name)}</label>')
    grid = "".join(f"<div><b>{E(nm)}</b><span>{E(d)}</span></div>" for _, nm, d, _ in EXPRESSIONS)
    return f"""<div class="car">{radios}<input class="vh" type="checkbox" id="allnine" aria-label="Show all nine expressions">
<div class="car-grid"><div class="cards" aria-live="polite">{"".join(cards)}</div>
<div class="thumbs" aria-label="Expressions">{"".join(tabs)}</div></div>
<div class="modal" role="dialog" aria-label="All nine expressions"><label class="backdrop" for="allnine"></label>
<div class="dlg"><h3>All nine expressions</h3><div class="all-grid">{grid}</div><label class="close-btn" for="allnine">Close</label></div></div>
<p class="car-hint">Pick an expression, or use the arrows on the card. With a keyboard: Tab to the list, then the arrow keys.</p></div>"""


def page_face() -> None:
    zw = load_zone_weights()
    w = zw["overall"]
    ranks = rank_colours(w)
    tot = sum(w.values()) or 1.0
    order = sorted(ZONE_ORDER, key=w.get, reverse=True)
    opts = ["all"] + order
    radios = "".join(f'<input class="vh" type="radio" name="reg" id="reg-{o}" aria-label="{"All regions" if o == "all" else ZONE_NAME[o]}"'
                     f'{" checked" if o == "all" else ""}>' for o in opts)
    pills = "".join(f'<label class="pill p-{o}" for="reg-{o}" style="--c:{hexrgb(ranks[o]) if o != "all" else "transparent"}">'
                    f'{"All regions" if o == "all" else ZONE_NAME[o]}</label>' for o in opts)
    dets = ['<div class="det det-all"><h3>Five regions</h3><p>Pick a region to see it alone. The other regions dim.</p>'
            '<p class="note2">Colours show each region\'s rank: red is the top third, amber the middle, green the bottom.</p></div>']
    for k, z in enumerate(order):
        desc, note = ZONE_TEXT[z]
        dets.append(f'<div class="det det-{z}"><h3>{ZONE_NAME[z]}</h3><p>{E(desc)}</p>'
                    f'<p class="note2">{E(note)} Rank {k + 1} of 5 in zone importance.</p></div>')
    rows = "".join(f'<div class="rb rb-{z}"><span>{ZONE_NAME[z]}</span><span class="t"><span class="f" '
                   f'style="width:{100 * (w[z] / tot) / 0.40:.1f}%;background:{hexrgb(ranks[z])}"></span></span>'
                   f'<span class="v">{100 * w[z] / tot:.1f}%</span></div>' for z in order)
    lays = "".join(f'<img class="lay lay-{z}" alt="" src="{layer_uri(z, ranks[z])}">' for z in ZONE_ORDER)
    gx(f"""
<figure class="face-banner page-in"><div class="fb-frame"><img alt="A face with the landmark mesh drawn over it" src="{asset_uri('face_banner.jpg')}">
<span class="fb-tag">Landmark map, one frame</span></div>
<div class="fb-facts"><div><b>100</b>face points per frame</div><div><b>9</b>expression classes</div><div><b>0</b>photos stored by the demo</div></div></figure>
<div class="sec"><span class="eyebrow">Explore the face</span>
<h2>Five regions. <span style="color:var(--orange)">Each one matters differently.</span></h2></div>
<div class="explore">{radios}<div class="ex-grid">
  <div class="stage"><img class="base" alt="Example face photo, front-facing" src="{asset_uri('hero_face.jpg')}">{lays}
  <img class="dots" alt="" src="{asset_uri('layer_dots.png')}"></div>
  <div><div class="pills" role="group" aria-label="Face regions">{pills}</div>
    <div class="detail" aria-live="polite">{"".join(dets)}</div>
    <div class="feat"><h3 style="font-size:20px">Zone importance</h3><div class="result-bars">{rows}</div>
    <p>How much the validation macro-F1 drops when the region is left out and the MLP is retrained (ablation),
    shown as a share of the five. It describes the model, not one face, and it is an estimate, not a causal effect.</p></div>
  </div>
</div></div>""")
    cta("demo", "Try the Demo", "orange", "face_demo")


def page_how() -> None:
    gx(f"""<div class="sec page-in"><span class="eyebrow">How it works</span><h2>From photo to prediction.</h2>
<div class="steps">
  <div class="step"><span class="n">1</span><h3>Image upload</h3><p>A JPG or PNG, front-facing. Large photos are scaled to 1280 px.</p></div>
  <div class="step"><span class="n">2</span><h3>Landmark detection</h3><p>MediaPipe Face Landmarker finds the face points.</p></div>
  <div class="step"><span class="n">3</span><h3>Preprocessing</h3><p>A fixed map picks the 100 points of the Kinect layout, then normalizes them into the point template.</p></div>
  <div class="step"><span class="n">4</span><h3>MLP classification</h3><p>The 200 numbers are standardized and passed through the MLP, which gives nine raw scores.</p></div>
  <div class="step"><span class="n">5</span><h3>Prediction</h3><p>The highest score is the closest pattern.</p></div>
</div>
<div class="model-card"><h3>Model information</h3>
<table class="mtable">
<tr><td>Model</td><td>Multilayer perceptron (MLP)</td></tr>
<tr><td>Training data</td><td>Kinect face points from the UCI dataset, signers A and B pooled (80/10/10 split)</td></tr>
<tr><td>Input</td><td>100 face points (x, y): MediaPipe landmarks mapped to the Kinect layout and normalized</td></tr>
<tr><td>Template</td><td>Nose tip at the origin, eye line levelled, eye distance as the unit</td></tr>
<tr><td>Output</td><td>Nine raw scores, one per GFE category</td></tr>
<tr><td>Test macro-F1</td><td>{MACRO_F1:.3f} on the mixed split. Not signer-independent and not evaluated on photos.</td></tr>
</table>
<p class="note-bar">Raw decision scores, not probabilities. The demo bars are a softmax of these scores, for display only.</p>
</div></div>""")
    cta("demo", "Try the Demo", "orange", "how_demo")


def page_demo() -> None:
    ss = st.session_state
    ss.setdefault("demo_nonce", 0)
    ss.setdefault("demo_source", None)
    ss.setdefault("demo_result", None)
    ss.setdefault("demo_clahe", False)
    ss.setdefault("demo_cam_on", False)
    n = ss.demo_nonce

    def on_upload():
        ss.demo_source = "upload"

    def on_camera():
        ss.demo_source = "camera"

    def on_example(name):
        ss.demo_source = ("example", name)

    def on_reset():
        ss.demo_nonce += 1
        ss.demo_source = None
        ss.demo_result = None
        ss.demo_clahe = False
        ss.demo_cam_on = False
        ss.pop("demo_photo", None)

    gx("""<div class="sec page-in"><span class="eyebrow">Research demo</span>
<h2>Try the <span style="color:var(--orange)">classifier.</span></h2>
<p class="lede" style="margin-top:16px">Upload a photo, see which regions matter. Photos aren't saved.</p></div>""")
    tracker_slot = st.empty()

    # ---- the current photo
    src, data, label = ss.demo_source, None, ""
    if src == "upload":
        f = ss.get(f"demo_up_{n}")
        if f is not None:
            data, label = f.getvalue(), f.name
    elif src == "camera":
        f = ss.get(f"demo_cam_{n}")
        if f is not None:
            data, label = f.getvalue(), "camera photo"
    elif isinstance(src, tuple) and src[0] == "example":
        if os.path.exists(os.path.join(EXAMPLES, os.path.basename(src[1]))):
            data, label = example_bytes(src[1]), "example photo"
    photo = None
    if data:
        h = hashlib.sha1(data).hexdigest()[:12]
        photo = ss.get("demo_photo")
        if not photo or photo["key"] != h:
            rgb = decode_photo(data)
            photo = {"key": h, "rgb": rgb, "label": label, "clahe": None, "dark": False, "thumbs": None}
            if rgb is not None:
                photo["dark"] = float(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].mean()) < 90
            ss.demo_photo = photo
    result = ss.demo_result if (photo and ss.demo_result and ss.demo_result.get("key") == photo["key"]) else None

    left, right = st.columns([1, 1.2], gap="medium")
    with left:
        with st.container(key="demo_left"):
            gx('<div class="chips"><span>Face the camera</span><span>Even light</span><span>Whole head in frame</span></div>')
            st.file_uploader("Drop a photo here (JPG or PNG, up to 10 MB)", type=list(PHOTO_TYPES),
                             key=f"demo_up_{n}", on_change=on_upload, max_upload_size=10)
            exs = example_photos()
            if exs:
                gx('<p class="hint">Or try an example photo:</p>')
                with st.container(key="demo_examples"):
                    cols = st.columns(len(exs), gap="small")
                for c, name in zip(cols, exs):
                    with c:
                        gx(f'<img class="ex-img" alt="Example face photo" src="data:image/jpeg;base64,'
                           f'{base64.b64encode(example_bytes(name)).decode()}">')
                        st.button("Try", key=f"demo_ex_{name}", on_click=on_example, args=(name,),
                                  width="stretch")
            if st.toggle("Use the camera", key="demo_cam_on"):
                st.camera_input("Take a photo", key=f"demo_cam_{n}", on_change=on_camera)

            if photo and photo["rgb"] is None:
                gx('<p class="msg err">That file could not be read as an image. Use a JPG or PNG.</p>')
            elif photo:
                if photo["clahe"] is None:
                    try:
                        _, cvp = load_engine()
                        photo["clahe"] = cvp.enhance(photo["rgb"])
                    except Exception:
                        photo["clahe"] = False
                if photo["thumbs"] is None:  # small previews, made once per photo
                    photo["thumbs"] = [thumb_uri(photo["rgb"])] + (
                        [thumb_uri(photo["clahe"])] if photo["clahe"] is not False else [])
                on = bool(ss.demo_clahe)
                clahe_fig = (f'<figure class="cmp{" on" if on else ""}"><img alt="Same photo after CLAHE contrast" '
                             f'src="{photo["thumbs"][1]}"><figcaption>CLAHE contrast</figcaption></figure>'
                             if len(photo["thumbs"]) > 1 else "")
                gx(f'<div class="compare"><figure class="cmp{"" if on else " on"}"><img alt="Original photo" '
                   f'src="{photo["thumbs"][0]}"><figcaption>Original</figcaption></figure>{clahe_fig}</div>')
            with st.container(horizontal=True, vertical_alignment="center", key="demo_actions"):
                st.toggle("CLAHE", key="demo_clahe", disabled=not (photo and photo["rgb"] is not None),
                          help="Contrast fix (CLAHE) in the landmark step only. Off by default.")
                clicked = st.button("Classify", type="primary", key="demo_classify",
                                    disabled=not (photo and photo["rgb"] is not None))
                st.button("Reset", key="demo_reset", on_click=on_reset)
            tip_slot = st.empty()  # filled after the right column, once the result is known
            gx('<p class="hint">Photo looks too dark? Turn on CLAHE, compare the two, then classify the one you prefer.</p>')

    with right:
        with st.container(key="demo_right"):
            if clicked and photo and photo["rgb"] is not None:
                with st.spinner("Scanning the face..."):
                    result = run_model(photo["rgb"], bool(ss.demo_clahe))
                result["key"] = photo["key"]
                ss.demo_result = result
            gx('<span class="result-head">Predicted expression</span>')
            if not result:
                gx("""<div class="empty"><h3>Your result shows up here</h3>
<p class="muted">Upload a photo (or pick an example) and press Classify.</p>
<div class="ldots" aria-hidden="true"><i></i><i></i><i></i></div></div>""")
            else:
                draw_result(result, bool(ss.demo_clahe))
    gx(f"""<p class="foot-note">Research prototype, not a Libras translator. Demonstration only: the model was trained on
landmark data from two signers and tested on a mixed split of that data (macro-F1 {MACRO_F1:.3f}). It is not
signer-independent, was not evaluated on photos, and often misses on real photos. 2D only.</p>""")
    if photo and photo["rgb"] is not None and not result:
        tip = ("This photo looks dark. Turn on CLAHE to compare the two versions."
               if photo["dark"] else "Photo ready. Press Classify, or turn on CLAHE to compare.")
        tip_slot.html(f'<p class="msg">{tip}</p>')
    step = 1 if not photo else (3 if result else 2)
    tracker_slot.html('<div class="tracker" aria-label="Steps">' + "".join(
        f'<span class="{"done" if k < step else ("now" if k == step else "")}"><b>{k}</b>{t}</span>'
        for k, t in [(1, "Upload"), (2, "Scan"), (3, "Reveal")]) + "</div>")
    cta("action", "Take Action", "royal", "demo_action")


def draw_result(res: dict, clahe_now: bool) -> None:
    if res.get("error"):
        gx(f"""<p class="pred" style="font-size:34px">Something went wrong</p>
<p class="pred-sub">The model could not read this photo ({E(res['error'][:160])}). Try another photo.</p>""")
        return
    scores = res["scores"]
    if not scores:
        why = ("Try a clear, front-facing photo with some background around the head, one face per photo."
               if "no face" in res["msg"].lower() else re.sub(r"[*_]", "", res["msg"]))
        gx(f'<p class="pred" style="font-size:40px">No face found</p><p class="pred-sub">{E(why)}</p>')
        if res["img"]:
            gx(f'<div class="res-img"><img alt="Your photo" style="max-height:320px" src="{res["img"]}"></div>')
        return
    order = sorted(scores, key=scores.get, reverse=True)
    top = order[0]
    used = "CLAHE contrast" if res["clahe"] else "original"
    raw = f"Raw score {res['raw']:.2f}. " if res["raw"] is not None else ""
    stale = ("" if res["clahe"] == clahe_now else
             " <b>The CLAHE switch changed: press Classify again to use the other version.</b>")
    rows = bar_rows([(NAME.get(k, k), scores[k], SCORE_HUES[i % len(SCORE_HUES)], i == 0)
                     for i, k in enumerate(order)], "rb", scale=1.0)
    zones = res["zones"] or load_zone_weights()["overall"]
    gx(f"""<p class="pred">{E(NAME.get(top, top))}</p>
<p class="pred-sub">{raw}Classified from the {used} photo. Bars are relative scores (a softmax of the raw scores), not probabilities.{stale}</p>
<div class="res-img"><img alt="Photo with the five face regions shaded by importance rank" src="{res['img']}"></div>
<div class="result-bars">{rows}</div>
<div class="regions-result"><h4>Zone importance</h4>
<p style="margin:0 0 10px">Overlay colours: red is the top third, amber the middle, green the bottom third.</p>
<div class="result-bars" style="margin-top:0">{zone_bar_rows(zones)}</div>
<p>Model-level (ablation on the validation set), the same for every photo. It describes the model, not your face.</p></div>""")


def page_action() -> None:
    ss = st.session_state
    gx('<div class="sec page-in"><span class="eyebrow">Take action</span><h2>Every Voice <span style="color:var(--orange)">Belongs Here</span></h2></div>')
    left, right = st.columns([1.2, 1], gap="large", vertical_alignment="center")
    with left:
        gx("""<p class="lede">Many Deaf people share ideas, jokes and everyday life through sign language, yet much of
the world is still built without them in mind. This study is one small step toward technology that listens with its
eyes, face included. You can be part of the story too.</p>""")
        with st.container(horizontal=True, key="action_row"):
            if st.button("Add my voice", type="primary", key="add_voice"):
                ss.voice = True
            with st.popover("Share with a friend"):
                url = ""
                try:
                    url = str(st.context.url or "")
                except Exception:
                    pass
                url = re.sub(r"/[^/?#]*([?#].*)?$", "/demo", url) if url.startswith("http") else ""
                if url:
                    st.code(url, language=None)
                    st.caption("Copy the link with the button on the right.")
                else:
                    st.caption("Copy this page's address from your browser and share the Demo page.")
        if ss.get("voice"):
            gx('<p class="msg">Thank you. Your voice and active participation in this project will help make room '
               'for people in the signing community.</p>')
    with right:
        gx(f'<div class="faceCard"><img alt="Portrait photo used as a stock image with a landmark overlay for illustration" src="{asset_uri("portrait_side.jpg")}"></div>')
    gx("""<div class="help">
<div><span class="mono">01</span><h3>Say Hello</h3><p>Start with a greeting in sign language, or ask a friend in the community how they like to communicate.</p></div>
<div><span class="mono">02</span><h3>Listen</h3><p>Let Deaf signers lead. Watch, ask and learn before you decide anything for them.</p></div>
<div><span class="mono">03</span><h3>Make Space</h3><p>Ask for captions, interpreters or visual alerts at the events you help run.</p></div>
<div><span class="mono">04</span><h3>Share the Story</h3><p>Pass this study on to a classmate or teacher, and say what you learned.</p></div>
</div>
<div class="sec"><span class="eyebrow">Learn and support</span>
<div class="learn">""" + "".join(f'<a href="{u}" target="_blank" rel="noopener"><b>{E(h)}</b><span>{E(d)}</span></a>' for h, d, u in LEARN) + """</div></div>""")
    with st.container(key="band"):
        gx("""<div class="band"><h2>Everyone belongs in the conversation.</h2>
<p>Thanks for stopping by. Explore the demo, share what you learned, and help us make room for every voice.</p></div>""")
        with st.container(horizontal=True):
            cta("demo", "Try the Demo", "dark", "band_demo")
            cta("study", "Back to The Study", "light", "band_study")


def page_about() -> None:
    def photo(k, nm, pic):
        uri = asset_uri(pic)
        if uri:
            return f'<img class="pic" alt="Photo of {E(nm)}" src="{uri}">'
        return f'<div class="photo" role="img" aria-label="Photo of team member {k + 1}">Photo</div>'

    team = "".join(f"""<div class="member">{photo(k, nm, pic)}
<dl class="meta"><div><dt>Name</dt><dd>{E(nm)}</dd></div><div><dt>Role</dt><dd>{E(rl)}</dd></div>
<div><dt>Email</dt><dd><a href="mailto:{E(em)}">{E(em).replace("@", "<wbr>@")}</a></dd></div></dl></div>"""
                   for k, (nm, rl, em, pic) in enumerate(TEAM))
    gx(f"""
<div class="phead about bleed page-in"><div class="art" aria-hidden="true" style="background-image:url('{asset_uri('portrait_side.jpg')}')"></div>
<div class="wrap"><div class="in"><span class="eyebrow">About</span><h1>The people <em>and the data.</em></h1></div></div></div>
<div class="sec"><span class="eyebrow">Research team</span><h2>Three members, one study.</h2>
<div class="team">{team}</div>
<div class="about-grid">
  <div><h3>Acknowledgments</h3><p>Freitas, F., Barbosa, F. and Peres, S. (2014). Grammatical Facial Expressions.
  UCI Machine Learning Repository. Licensed CC BY 4.0.
  <a href="https://doi.org/10.24432/C59S3R" target="_blank" rel="noopener">doi.org/10.24432/C59S3R</a></p></div>
  <div><h3>Technologies</h3><p>Python, MediaPipe, NumPy, scikit-learn and Streamlit.</p></div>
  <div style="grid-column:1 / -1"><h3>Disclaimer</h3><p>This is a research prototype, not a complete Libras
  translator. Predictions are model outputs, not definitive linguistic interpretations. The demo does not store photos.</p></div>
</div></div>""")
    cta("demo", "Try the Demo", "orange", "about_demo")


# ---------------------------------------------------------------- navigation
NAV_MAIN = [("home", "Home", "Where the face speaks grammar."),
            ("study", "The Study", "Nine expressions and how the model reads them."),
            ("demo", "Demo", "Upload a photo and see which regions matter."),
            ("action", "Take Action", "Learn, share and support the signing community.")]
NAV_MORE = [("face", "Explore the Face"), ("how", "How It Works"), ("about", "About")]
PAGE_FUNCS = {"home": page_home, "study": page_study, "face": page_face, "how": page_how,
              "demo": page_demo, "action": page_action, "about": page_about}
TITLES = {"home": "Libras GFE Classifier", "study": "The Study", "face": "Explore the Face",
          "how": "How It Works", "demo": "Demo", "action": "Take Action", "about": "About"}


def build_pages() -> dict:
    if not PAGES:
        for k, fn in PAGE_FUNCS.items():
            if k == "home":
                PAGES[k] = st.Page(fn, title=TITLES[k], default=True)
            else:
                PAGES[k] = st.Page(fn, title=f"{TITLES[k]} | Libras GFE", url_path=k)
    return PAGES


CHEVRON = '<i aria-hidden="true"></i>'  # drawn with CSS borders (st.html drops <svg>)


def draw_header(current: str) -> None:
    with st.container(key="hdr"):
        with st.container(key="topbar"):
            cols = st.columns([0.75, 1, 1, 1, 1, 0.75], gap="medium", vertical_alignment="top")
            with cols[0]:
                with st.container(key="ring"):
                    st.page_link(PAGES["home"], label="Libras")
            for col, (k, label, desc) in zip(cols[1:5], NAV_MAIN):
                with col:
                    with st.container(key=f"nav_{k}{'__on' if k == current else ''}"):
                        st.page_link(PAGES[k], label=label)
                        st.html(f'<span class="navd">{E(desc)}</span>')
            with cols[5]:
                with st.container(key="more"):
                    more_label = next((t for k, t in NAV_MORE if k == current), "More pages")
                    with st.popover(more_label):
                        for k, label in NAV_MORE:
                            st.page_link(PAGES[k], label=label)
        # the arrow: a checkbox + label, so collapsing is instant and needs no rerun
        st.html(f'<input class="vh" type="checkbox" id="hdr-collapse" aria-label="Collapse the header">'
                f'<label class="hdr-toggle" for="hdr-collapse" title="Collapse or expand the header">'
                f'<span class="chip"><span class="chev">{CHEVRON}</span></span></label>')


def draw_footer() -> None:
    st.html("""<div class="foot"><span>Libras GFE Classifier, a machine learning course project. Demonstration only.</span>
<span>Portraits are stock images with a landmark overlay added for illustration.</span></div>""")


def render(page_key: str) -> None:
    """Draw one page without the navigation (used by the Phase 3 notebook tests)."""
    build_pages()
    st.html(CSS)
    PAGE_FUNCS[page_key]()


def main() -> None:
    st.set_page_config(page_title="Libras GFE Classifier", page_icon=":material/sign_language:",
                       layout="wide", initial_sidebar_state="collapsed")
    st.html(CSS)
    pages = build_pages()
    nav = st.navigation(list(pages.values()), position="hidden")
    current = next((k for k, p in pages.items() if p.url_path == nav.url_path), "home")
    draw_header(current)
    nav.run()
    draw_footer()


if __name__ == "__main__":
    main()
