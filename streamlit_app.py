"""
LeafCheck (Streamlit version): plant disease diagnosis with an efficient Vision Transformer.

Loads the fine-tuned DeiT-Small baseline and the attention-guided token-pruned model (Phase 3),
classifies an uploaded or captured leaf photo, and compares the two models live.

Files expected next to this script:
    pruned_vit_plant.pt   (checkpoint saved by the Phase 3 notebook)
    baseline.pt           (baseline state dict saved by the Phase 3 notebook)
    examples/             (optional: a few sample leaf images)

Run locally:  streamlit run streamlit_app.py
"""
import copy
import hashlib
import html
import math
import os
import re
import threading
import time

import numpy as np
import streamlit as st
import timm
import torch
import torch.nn as nn
from PIL import Image, ImageDraw, ImageFont

st.set_page_config(page_title="LeafCheck | Plant disease diagnosis", layout="wide",
                   initial_sidebar_state="collapsed")

HERE = os.path.dirname(os.path.abspath(__file__))
PRUNED_CKPT = os.path.join(HERE, "pruned_vit_plant.pt")
BASELINE_CKPT = os.path.join(HERE, "baseline.pt")
EXAMPLE_DIR = os.path.join(HERE, "examples")
IMG_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Test-set results of the saved models (Phase 3 notebook, second run). Shown in the "About" section only.
ABOUT = dict(
    base_acc="99.75", base_f1="99.71", base_gmacs="4.599", base_ms="123.2",
    prune_acc="99.60", prune_f1="99.55", prune_gmacs="2.994", prune_ms="93.6",
)


# ----------------------------------------------------------------------------------------------
# Model: attention-guided token pruning with token fusion (same class as in the Phase 3 notebook)
# ----------------------------------------------------------------------------------------------
class PrunedViT(nn.Module):
    def __init__(self, base, prune_layers=(3, 6, 9), keep_ratio=0.7, criterion="attn", fuse=True):
        super().__init__()
        self.base = base
        self.prune_layers = set(prune_layers)
        self.keep_ratio, self.criterion, self.fuse = keep_ratio, criterion, fuse
        self.track = False
        self.stage_kept = []
        self.token_counts, self.score_counts = [], []

    def _cls_attention(self, blk, x):
        a = blk.attn
        B, N, C = x.shape
        h = blk.norm1(x)
        qkv = a.qkv(h).reshape(B, N, 3, a.num_heads, C // a.num_heads).permute(2, 0, 3, 1, 4)
        q, k = qkv[0], qkv[1]
        if hasattr(a, "q_norm"):
            q = a.q_norm(q)
        if hasattr(a, "k_norm"):
            k = a.k_norm(k)
        att = (q[:, :, :1] @ k.transpose(-2, -1)) * (C // a.num_heads) ** -0.5
        return att.float().softmax(-1).mean(1)[:, 0]

    def _prune(self, x, scores, orig):
        B, N1, D = x.shape
        cls, patches = x[:, :1], x[:, 1:]
        s = scores[:, 1:]
        n = patches.shape[1]
        k = max(1, math.ceil(self.keep_ratio * n))
        if k >= n:
            return x, orig
        if self.criterion == "attn":
            rank = s
        elif self.criterion == "random":
            rank = torch.rand_like(s)
        elif self.criterion == "norm":
            rank = patches.float().norm(dim=-1)
        else:
            raise ValueError(self.criterion)
        idx = rank.topk(k, dim=1).indices.sort(dim=1).values
        kept = patches.gather(1, idx.unsqueeze(-1).expand(-1, -1, D))
        parts = [cls, kept]
        new_orig = orig.gather(1, idx)
        if self.fuse:
            mask = torch.ones_like(s)
            mask.scatter_(1, idx, 0.0)
            w = s * mask
            fused = (w.unsqueeze(-1) * patches.float()).sum(1, keepdim=True) \
                / (w.sum(1, keepdim=True).unsqueeze(-1) + 1e-6)
            parts.append(fused.to(x.dtype))
            new_orig = torch.cat([new_orig, torch.full((B, 1), -1, device=x.device, dtype=new_orig.dtype)], 1)
        return torch.cat(parts, 1), new_orig

    def forward(self, img):
        b = self.base
        x = b.patch_embed(img)
        x = b._pos_embed(x)
        x = b.patch_drop(x)
        x = b.norm_pre(x)
        B = x.shape[0]
        orig = torch.arange(x.shape[1] - 1, device=x.device).unsqueeze(0).expand(B, -1)
        self.token_counts, self.score_counts, self.stage_kept = [], [], []
        for i, blk in enumerate(b.blocks, start=1):
            self.token_counts.append(x.shape[1])
            if i in self.prune_layers:
                scores = self._cls_attention(blk, x)
                self.score_counts.append(x.shape[1])
                x = blk(x)
                x, orig = self._prune(x, scores, orig)
                if self.track:
                    self.stage_kept.append(orig.detach().cpu())
            else:
                x = blk(x)
        x = b.norm(x)
        return b.forward_head(x)

    @torch.no_grad()
    def macs(self):
        was_training = self.training
        dev = next(self.parameters()).device
        self.eval()
        self(torch.zeros(1, 3, IMG_SIZE, IMG_SIZE, device=dev))
        if was_training:
            self.train()
        b = self.base
        D = b.embed_dim
        r = b.blocks[0].mlp.fc1.out_features / D
        P = b.patch_embed.patch_size[0]
        Np = b.patch_embed.num_patches
        total = Np * 3 * P * P * D
        for N in self.token_counts:
            total += (4 + 2 * r) * N * D * D + 2 * N * N * D
        for N in self.score_counts:
            total += N * D * D + D * D + N * D
        total += D * b.num_classes
        return total


def _load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        return torch.load(path, map_location="cpu", weights_only=False)


@st.cache_resource(show_spinner="Loading models...")
def load_models():
    torch.set_num_threads(1)          # simulate a low-end, single-core device for the speed comparison
    ck = _load(PRUNED_CKPT)
    classes = list(ck["classes"])
    cfg = ck["cfg"]
    name = ck.get("model_name", "deit_small_patch16_224")
    pruned = PrunedViT(timm.create_model(name, pretrained=False, num_classes=len(classes)),
                       cfg["prune_layers"], cfg["keep_ratio"], cfg["criterion"], cfg["fuse"])
    pruned.load_state_dict(ck["state_dict"])
    pruned.eval()
    baseline = timm.create_model(name, pretrained=False, num_classes=len(classes))
    baseline.load_state_dict(_load(BASELINE_CKPT))
    baseline.eval()
    return dict(
        pruned=pruned, baseline=baseline, classes=classes,
        default_keep=float(cfg["keep_ratio"]),
        base_macs=PrunedViT(copy.deepcopy(baseline), prune_layers=()).macs(),
        grid=pruned.base.patch_embed.grid_size[0],
        n_patches=pruned.base.patch_embed.num_patches,
        macs_cache={}, lock=threading.Lock())


M = load_models()
pruned, baseline, CLASSES = M["pruned"], M["baseline"], M["classes"]
BASE_MACS, DEFAULT_KEEP, GRID, N_PATCHES = M["base_macs"], M["default_keep"], M["grid"], M["n_patches"]
LOCK, _MACS_CACHE = M["lock"], M["macs_cache"]


def pruned_macs(ratio):
    key = round(float(ratio), 3)
    if key not in _MACS_CACHE:
        pruned.keep_ratio = key
        _MACS_CACHE[key] = pruned.macs()
    return _MACS_CACHE[key]


# ----------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------
def split_label(raw):
    s = str(raw)
    if "___" in s:
        crop, cond = s.split("___", 1)
    else:
        parts = s.split("_", 1)
        crop, cond = (parts[0], parts[1]) if len(parts) == 2 else ("", s)

    def clean(t):
        t = re.sub(r"\s+", " ", t.replace("_", " ")).strip()
        return t[:1].upper() + t[1:]
    return clean(crop), clean(cond)


SUPPORTED_CROPS = sorted({split_label(c)[0] for c in CLASSES if split_label(c)[0]})


def preprocess(img):
    img = img.convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    a = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(a.transpose(2, 0, 1)).unsqueeze(0), img


def bench_pair(a, b, x, runs=7):
    # Time two models alternately so slow drifts in CPU speed affect both equally
    a(x)
    b(x)
    ta, tb = [], []
    for _ in range(runs):
        t = time.perf_counter()
        a(x)
        ta.append((time.perf_counter() - t) * 1000)
        t = time.perf_counter()
        b(x)
        tb.append((time.perf_counter() - t) * 1000)
    return float(np.median(ta)), float(np.median(tb))


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def kept_overlay(shown, final_kept):
    side = 448
    base = shown.resize((side, side), Image.BILINEAR)
    arr = np.asarray(base).astype(np.float32)
    keep = np.zeros(GRID * GRID, dtype=bool)
    keep[final_kept] = True
    cell = side // GRID
    mask = np.kron(keep.reshape(GRID, GRID), np.ones((cell, cell))).astype(bool)
    shade = np.array([22, 32, 27], dtype=np.float32)
    dimmed = arr.copy()
    dimmed[~mask] = dimmed[~mask] * 0.15 + shade * 0.85
    right = Image.fromarray(dimmed.astype(np.uint8))

    pad, strip = 16, 44
    canvas = Image.new("RGB", (side * 2 + pad * 3, side + strip + pad * 2), (255, 255, 255))
    canvas.paste(base, (pad, pad))
    canvas.paste(right, (side + pad * 2, pad))
    d = ImageDraw.Draw(canvas)
    f = _font(20)
    d.text((pad, side + pad + 12), "Your photo", fill=(31, 42, 36), font=f)
    d.text((side + pad * 2, side + pad + 12),
           f"Patches kept by the model: {len(final_kept)} of {N_PATCHES}", fill=(31, 42, 36), font=f)
    return canvas


def e(s):
    return html.escape(str(s))


HEADER = """
<div class="topbar">
  <div class="topbar-in">
    <div>
      <div class="brand">LeafCheck</div>
      <div class="tagline">Plant disease diagnosis with an efficient Vision Transformer</div>
    </div>
    <div class="topbar-meta">Attention-guided token pruning &middot; DeiT-Small &middot; PlantVillage</div>
  </div>
</div>
"""

EMPTY_RESULT = """
<div class="card empty">
  <div class="eyebrow">Diagnosis</div>
  <p class="empty-title">No photo yet</p>
  <p class="empty-text">Add a photo of a single leaf and press <b>Diagnose leaf</b>. Best results come from daylight,
  a plain background and the leaf filling most of the frame.</p>
</div>
"""

EMPTY_EFF = """
<div class="card empty">
  <div class="eyebrow">Efficiency</div>
  <p class="empty-text">Speed and compute of the full model and the pruned model appear here after a diagnosis.</p>
</div>
"""


def result_card(probs, same_prediction):
    order = np.argsort(-probs)[:3]
    top = int(order[0])
    p = float(probs[top])
    crop, cond = split_label(CLASSES[top])
    healthy = cond.lower().startswith("healthy")

    if p < 0.50:
        chip, chip_cls = "Low confidence", "chip-warn"
        note = ("The model is not confident about this photo. Retake it with a single leaf, good daylight "
                "and a plain background. If the plant is not one of the supported crops, the result is not reliable.")
    elif healthy:
        chip, chip_cls = "Looks healthy", "chip-ok"
        note = "No disease was detected on this leaf. Keep monitoring the plant regularly."
    else:
        chip, chip_cls = "Disease detected", "chip-bad"
        note = ("A possible condition was detected. Confirm it with a local agricultural extension officer "
                "or a laboratory test before choosing a treatment.")
        if p < 0.80:
            chip, chip_cls = "Possible disease", "chip-warn"

    bars = ""
    for rank, i in enumerate(order):
        c, d = split_label(CLASSES[int(i)])
        name = f"{c}: {d}" if c else d
        pct = float(probs[int(i)]) * 100
        bars += (f'<div class="bar-row"><div class="bar-name{" first" if rank == 0 else ""}">{e(name)}</div>'
                 f'<div class="bar-track"><div class="bar-fill{" first" if rank == 0 else ""}" style="width:{max(pct, 0.6):.1f}%"></div></div>'
                 f'<div class="bar-pct">{pct:.1f}%</div></div>')

    agree = ("Both the full model and the pruned model give the same answer." if same_prediction
             else "The full model gives a different answer for this photo, so treat the result with care.")
    agree_cls = "agree-ok" if same_prediction else "agree-diff"

    return f"""
<div class="card result">
  <div class="eyebrow">Diagnosis</div>
  <div class="res-head">
    <div>
      <div class="crop">{e(crop) if crop else "Plant"}</div>
      <div class="cond">{e(cond)}</div>
    </div>
    <div class="conf"><div class="conf-num">{p * 100:.1f}<span>%</span></div><div class="conf-lab">confidence</div></div>
  </div>
  <div class="chip {chip_cls}">{chip}</div>
  <div class="bars-title">Most likely conditions</div>
  {bars}
  <div class="note">{e(note)}</div>
  <div class="agree {agree_cls}">{agree}</div>
</div>
"""


def efficiency_card(macs_b, macs_p, ms_b, ms_p, tok_b, tok_p):
    gm_b, gm_p = macs_b / 1e9, macs_p / 1e9
    c_saved = (1 - macs_p / macs_b) * 100
    l_saved = (1 - ms_p / ms_b) * 100
    l_txt = f"{abs(l_saved):.0f}% faster" if l_saved >= 0 else f"{abs(l_saved):.0f}% slower"
    l_cls = "good" if l_saved >= 0 else "bad"
    t_saved = (1 - tok_p / tok_b) * 100
    c_txt = f"{abs(c_saved):.0f}% less" if c_saved >= 0.5 else (f"{abs(c_saved):.0f}% more" if c_saved <= -0.5 else "no change")
    c_cls = "good" if c_saved >= 0.5 else ("bad" if c_saved <= -0.5 else "")
    t_txt = f"{t_saved:.0f}% fewer" if t_saved >= 0.5 else "no change"
    t_cls = "good" if t_saved >= 0.5 else ""
    return f"""
<div class="card eff">
  <div class="eyebrow">Efficiency, measured on this server</div>
  <table class="cmp">
    <thead><tr><th></th><th>Full model</th><th>Pruned model</th><th>Difference</th></tr></thead>
    <tbody>
      <tr><td class="m">Compute per photo</td><td>{gm_b:.2f} GMACs</td><td class="us">{gm_p:.2f} GMACs</td><td class="{c_cls}">{c_txt}</td></tr>
      <tr><td class="m">Time per photo</td><td>{ms_b:.0f} ms</td><td class="us">{ms_p:.0f} ms</td><td class="{l_cls}">{l_txt}</td></tr>
      <tr><td class="m">Patches in last layers</td><td>{tok_b}</td><td class="us">{tok_p}</td><td class="{t_cls}">{t_txt}</td></tr>
    </tbody>
  </table>
  <div class="fine">Time is measured just now with one CPU thread and one photo at a time. This imitates a low-end
  device, it is not a phone, and it varies a little from one run to the next. Compute is calculated from the number of
  patches each layer processes.</div>
</div>
"""


def about_html():
    crops = ", ".join(e(c) for c in SUPPORTED_CROPS)
    return f"""
<div class="about">
  <p><b>What this does.</b> A Vision Transformer normally sends every image patch through every layer, which is
  expensive for cheap devices. This model ranks patches by how much the classifier token attends to them, keeps the
  most informative ones, and merges the rest into one summary token. It was then fine-tuned with the full model as a
  teacher.</p>
  <table class="cmp small">
    <thead><tr><th>Saved models (test set)</th><th>Accuracy</th><th>Macro F1</th><th>Compute</th><th>CPU time, 1 thread</th></tr></thead>
    <tbody>
      <tr><td class="m">Full model</td><td>{ABOUT['base_acc']}%</td><td>{ABOUT['base_f1']}%</td><td>{ABOUT['base_gmacs']} GMACs</td><td>{ABOUT['base_ms']} ms</td></tr>
      <tr><td class="m">Pruned model</td><td>{ABOUT['prune_acc']}%</td><td>{ABOUT['prune_f1']}%</td><td>{ABOUT['prune_gmacs']} GMACs</td><td>{ABOUT['prune_ms']} ms</td></tr>
    </tbody>
  </table>
  <p class="fine">Measured on the PlantVillage test split (8,036 images) with a cloud CPU restricted to one thread.</p>
  <p><b>Limits to keep in mind.</b></p>
  <ul>
    <li>Trained on PlantVillage, where leaves are photographed on plain backgrounds. Accuracy on field photos with
    clutter is likely to be lower and was not measured.</li>
    <li>Supported crops: {crops}. Other plants are not covered.</li>
    <li>The speed comparison uses a single CPU thread to imitate a low-end device. It was not run on a phone.</li>
    <li>This is a decision-support demo, not a replacement for expert diagnosis.</li>
  </ul>
</div>
"""


# ----------------------------------------------------------------------------------------------
# Diagnosis
# ----------------------------------------------------------------------------------------------
def flat(h):
    # Streamlit renders HTML through a markdown parser: keep it on one line so indentation is never read as code
    return re.sub(r"\s+", " ", re.sub(r">\s+<", "><", h)).strip()


def run_diagnosis(img, keep_ratio):
    keep_ratio = float(keep_ratio)
    x, shown = preprocess(img)
    with LOCK, torch.inference_mode():
        pruned.keep_ratio = keep_ratio
        pruned.track = False
        ms_p, ms_b = bench_pair(pruned, baseline, x)
        pruned.track = True
        logits_p = pruned(x)
        kept = [k[0].numpy() for k in pruned.stage_kept]
        counts = list(pruned.token_counts)
        pruned.track = False
        logits_b = baseline(x)
        macs_p = pruned_macs(keep_ratio)
    probs = torch.softmax(logits_p[0].float(), dim=-1).numpy()
    same = int(logits_p.argmax()) == int(logits_b.argmax())
    final_kept = kept[-1][kept[-1] >= 0]
    return dict(result=flat(result_card(probs, same)),
                eff=flat(efficiency_card(BASE_MACS, macs_p, ms_b, ms_p, counts[0], counts[-1])),
                overlay=kept_overlay(shown, final_kept))


# ----------------------------------------------------------------------------------------------
# Look and feel
# ----------------------------------------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@400;600&family=Source+Serif+4:wght@500;600&display=swap');
:root { --paper:#F4F1EA; --ink:#1F2A24; --muted:#5B665F; --line:#E2DDD0; --green:#2E5A3C; --deep:#1F3D2B;
        --ok-bg:#E3EEE5; --ok:#2E5A3C; --bad-bg:#F6E3DF; --bad:#9B3B2E; --warn-bg:#F6EBD2; --warn:#8A5F12;
        --serif:'Source Serif 4', Georgia, 'Times New Roman', serif; }
html, body, .stApp, [data-testid="stAppViewContainer"] { background: var(--paper) !important; color: var(--ink);
        font-family: 'Source Sans 3', system-ui, 'Segoe UI', sans-serif; }
header[data-testid="stHeader"], #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] { display:none !important; visibility:hidden; }
.block-container { max-width: 1120px !important; padding: 1.2rem 1rem 3rem !important; }
body { overflow-x: hidden; }

.topbar { background: var(--deep); margin: 0 0 24px; padding: 22px 24px; border-radius: 10px; border-bottom: 3px solid #6A9876; }
.topbar-in { display:flex; justify-content:space-between; align-items:flex-end; gap:16px; flex-wrap:wrap; }
.brand { font-family: var(--serif); font-size: 30px; font-weight: 600; color:#F4F1EA; letter-spacing:.2px; line-height:1.1; }
.tagline { color:#C9D8CC; font-size:15px; margin-top:4px; }
.topbar-meta { color:#9DB8A3; font-size:13px; letter-spacing:.3px; }

.step { font-family: var(--serif); font-size: 18px; font-weight:600; color: var(--deep); margin: 0 0 10px; }
.eyebrow { font-size: 12px; font-weight:600; letter-spacing:1.2px; text-transform:uppercase; color: var(--muted); margin-bottom: 12px; }
.card { background:#fff; border:1px solid var(--line); border-radius:10px; padding:22px 24px; color:var(--ink); margin-bottom:16px; }
.card.empty { background:#FBFAF6; border-style:dashed; }
.empty-title { font-family: var(--serif); font-size:20px; margin:0 0 6px; color:var(--deep); }
.empty-text { margin:0; color:var(--muted); line-height:1.55; font-size:15px; }

.res-head { display:flex; justify-content:space-between; align-items:flex-start; gap:16px; }
.crop { font-size:14px; color:var(--muted); letter-spacing:.3px; margin-bottom:2px; }
.cond { font-family: var(--serif); font-size: 30px; font-weight:600; color: var(--deep); line-height:1.15; }
.conf { text-align:right; flex-shrink:0; }
.conf-num { font-family: var(--serif); font-size:34px; font-weight:600; color: var(--deep); line-height:1; }
.conf-num span { font-size:18px; margin-left:2px; color:var(--muted); }
.conf-lab { font-size:12px; color:var(--muted); letter-spacing:.8px; text-transform:uppercase; margin-top:4px; }
.chip { display:inline-block; margin:14px 0 4px; padding:4px 12px; border-radius:999px; font-size:13px; font-weight:600; }
.chip-ok { background:var(--ok-bg); color:var(--ok); }
.chip-bad { background:var(--bad-bg); color:var(--bad); }
.chip-warn { background:var(--warn-bg); color:var(--warn); }
.bars-title { font-size:12px; font-weight:600; letter-spacing:1px; text-transform:uppercase; color:var(--muted); margin:18px 0 8px; }
.bar-row { display:grid; grid-template-columns: minmax(0,1.5fr) minmax(0,1fr) 56px; align-items:center; gap:12px; padding:5px 0; }
.bar-name { font-size:14px; line-height:1.3; color:var(--muted); overflow-wrap:anywhere; }
.bar-name.first { color:var(--ink); font-weight:600; }
.bar-track { height:8px; background:#EFEBE0; border-radius:4px; overflow:hidden; }
.bar-fill { height:100%; background:#A9BFAE; border-radius:4px; }
.bar-fill.first { background: var(--green); }
.bar-pct { font-size:13px; text-align:right; color:var(--muted); font-variant-numeric: tabular-nums; }
.note { margin-top:18px; padding:12px 14px; background:#F8F6EF; border-left:3px solid var(--green); border-radius:0 6px 6px 0; font-size:14px; line-height:1.55; color:var(--ink); }
.agree { margin-top:12px; font-size:13px; }
.agree-ok { color: var(--ok); }
.agree-diff { color: var(--bad); font-weight:600; }

table.cmp { width:100%; border-collapse:collapse; border:0 !important; font-size:15px; font-variant-numeric: tabular-nums; background:transparent; margin:0; }
table.cmp thead, table.cmp tbody, table.cmp tr { border:0 !important; background:transparent !important; }
table.cmp th, table.cmp td { border:0 !important; background:transparent !important; }
table.cmp th { text-align:right; font-size:12px; font-weight:600; letter-spacing:.8px; text-transform:uppercase; color:var(--muted); padding:0 0 10px 12px; border-bottom:1px solid var(--line) !important; }
table.cmp th:first-child { text-align:left; padding-left:0; }
table.cmp td { text-align:right; padding:11px 0 11px 12px; border-bottom:1px solid #EFEBE0 !important; color:var(--ink); }
table.cmp tr:last-child td { border-bottom:0 !important; }
table.cmp td.m { text-align:left; padding-left:0; color:var(--muted); }
table.cmp td.us { font-weight:600; color:var(--deep); }
table.cmp td.good { color:var(--ok); font-weight:600; }
table.cmp td.bad { color:var(--bad); font-weight:600; }
table.cmp.small { font-size:14px; margin:12px 0 4px; }
.fine { font-size:12.5px; line-height:1.55; color:var(--muted); margin-top:12px; }
.about { color:var(--ink); font-size:15px; line-height:1.6; padding:4px 2px; }
.about p { margin:0 0 10px; }
.about ul { margin:6px 0 0 18px; padding:0; }
.about li { margin-bottom:6px; }

/* Streamlit widgets */
[data-testid="stFileUploader"] section { background:#fff; border:1px dashed #CFC9B9; border-radius:10px; }
[data-testid="stTabs"] button[role="tab"] { font-weight:600; color: var(--muted); }
[data-testid="stTabs"] button[aria-selected="true"] { color: var(--deep); }
.stButton > button { border-radius:8px; font-weight:600; letter-spacing:.2px; min-height:2.8rem; }
.stButton > button[kind="primary"] { background: var(--green); border-color: var(--green); color:#fff; }
.stButton > button[kind="primary"]:hover { background:#244A31; border-color:#244A31; }
.stButton > button:disabled { opacity:.45; cursor:not-allowed; }
.stButton > button[kind="secondary"] { background:#fff; color: var(--deep); border:1px solid #CFC9B9; }
[data-testid="stExpander"] { background:#fff; border:1px solid var(--line); border-radius:10px; }
[data-testid="stExpander"] details { border:0; }
[data-testid="stImage"] img { border-radius:8px; }
@media (max-width: 720px) { .cond { font-size:24px; } .topbar-meta { display:none; } .card { padding:18px 16px; }
        .bar-row { grid-template-columns: minmax(0,1fr) minmax(0,.8fr) 50px; } }
"""


def show(h):
    st.markdown(flat(h), unsafe_allow_html=True)


def sample_files():
    if not os.path.isdir(EXAMPLE_DIR):
        return []
    return sorted(f for f in os.listdir(EXAMPLE_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png")))[:12]


def acquire_image():
    # Returns (PIL image or None, an id of the chosen photo used to detect changes)
    nonce = st.session_state.setdefault("nonce", 0)
    tab_up, tab_cam = st.tabs(["Upload a photo", "Use the camera"])
    with tab_up:
        up = st.file_uploader("Leaf photo", type=["jpg", "jpeg", "png", "webp"], key=f"up{nonce}",
                              label_visibility="collapsed")
    with tab_cam:
        cam = st.camera_input("Take a photo of the leaf", key=f"cam{nonce}", label_visibility="collapsed")
    files = sample_files()
    sample = None
    if files:
        choice = st.selectbox("Or try a sample leaf", ["None"] + files, key=f"sample{nonce}")
        if choice != "None":
            sample = os.path.join(EXAMPLE_DIR, choice)
    chosen = cam or up
    if chosen is not None:
        return Image.open(chosen), hashlib.md5(chosen.getvalue()).hexdigest()
    if sample:
        return Image.open(sample), os.path.basename(sample)
    return None, None


def main():
    st.markdown(CSS.join(["<style>", "</style>"]), unsafe_allow_html=True)
    show(HEADER)
    left, right = st.columns([5, 6], gap="large")
    with left:
        st.markdown('<div class="step">1. Add a leaf photo</div>', unsafe_allow_html=True)
        img, src_name = acquire_image()
        if img is not None:
            st.image(img, width="stretch")
        with st.expander("Advanced settings"):
            keep = st.slider("Share of patches kept at each pruning step", 0.5, 1.0, DEFAULT_KEEP, 0.05,
                             help=f"The model was trained with {DEFAULT_KEEP:.2f}. Other values work without "
                                  "retraining but may be less accurate. 1.00 turns pruning off.")
        b1, b2 = st.columns([3, 1])
        go = b1.button("Diagnose leaf", type="primary", width="stretch", disabled=img is None)
        if b2.button("Clear", width="stretch"):
            st.session_state["nonce"] = st.session_state.get("nonce", 0) + 1
            st.session_state.pop("out", None)
            st.rerun()
    if go and img is not None:
        with st.spinner("Analysing the leaf..."):
            st.session_state["out"] = dict(run_diagnosis(img, keep), src=src_name)
    out = st.session_state.get("out")
    if out and out.get("src") != src_name:      # a new photo was added: do not show the old result
        out = None
    with right:
        st.markdown('<div class="step">2. Result</div>', unsafe_allow_html=True)
        show(out["result"] if out else EMPTY_RESULT)
        show(out["eff"] if out else EMPTY_EFF)
    st.markdown('<div class="step" style="margin-top:18px">What the pruned model looked at</div>',
                unsafe_allow_html=True)
    if out:
        st.image(out["overlay"], width="stretch")
    else:
        show('<div class="card empty"><p class="empty-text">After a diagnosis, this shows your photo next to the '
             'patches the pruned model kept. Darkened areas were removed to save computation.</p></div>')
    with st.expander("About this model"):
        show(about_html())


main()