"""
Kaggle unified script: SPARCS selection uses 5-seed mean + Figure 11 + Figure 12
==========================================================================
Selection: SPARCS per-tile metrics are computed from the 5-seed mean (aligned with the Table 4
           protocol) rather than a single seed-42 snapshot. Stratification key is the GT fragment
           count (objective). Per-bin random_state = SEED + int(s) (independent, reproducible).
           Grad-CAM uses seed 42 for display (single-seed snapshot, consistent with Figure 12).
           The Figure 11 metadata box shows the 5-seed mean IoU (aligned with Table 4).

Workflow:
  Part 1a: 5 seed x 78 tiles x 2 models = 780 inference passes -> per-tile IoU mean
  Part 1b: GT fragments (one pass) -> stratified-random selection of 5 tiles
  Part 2:  seed 42 Grad-CAM + Figure 11 plotting
  Part 3:  L8 Biome Figure 12

Kaggle setup:
  Add Data: anonymous/two-png + anonymous/l8-new + anonymous/l8-pro + anonymous/allcheckpoints
  GPU T4, 12-15 minutes
"""

import subprocess, sys, os, time, re
from collections import defaultdict
try: import segmentation_models_pytorch
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch"])

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# ========== Paths ==========
SPARCS_IMG  = "/kaggle/input/datasets/anonymous/two-png/images/images/test"
SPARCS_MASK = "/kaggle/input/datasets/anonymous/two-png/masks/masks/test"
L8_NEW_IMG  = "/kaggle/input/datasets/anonymous/l8-new/images/test"
L8_NEW_MASK = "/kaggle/input/datasets/anonymous/l8-new/masks/test"
L8_OLD_IMG  = "/kaggle/input/datasets/anonymous/l8-pro/images/test"
L8_OLD_MASK = "/kaggle/input/datasets/anonymous/l8-pro/masks/test"
CKPT_DIR    = "/kaggle/input/datasets/anonymous/allcheckpoints/08_placeholder_for_checkpoints"
OUTPUT_DIR  = "/kaggle/working"
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
SEEDS = [42, 178, 1999, 2026, 6]
# Grad-CAM single-seed for display (consistent with Figure 12)
# stratified-random sampling seed (each bin uses SELECTION_SEED + int(s))
N_STRATA = 5
IMG_SIZE = 384
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Device: {DEVICE}, SEEDS = {SEEDS}", flush=True)


# ================== Model architecture ==================
class ChannelAttention(nn.Module):
    def __init__(self, ch, r=16):
        super().__init__()
        m = max(ch // r, 1)
        self.mlp = nn.Sequential(nn.Conv2d(ch, m, 1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(m, ch, 1, bias=False))
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        return x * self.sigmoid(self.mlp(x.mean(dim=(2,3), keepdim=True)) + self.mlp(x.amax(dim=(2,3), keepdim=True)))

class MultiScaleSpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv3 = nn.Conv2d(2, 1, 3, padding=1, bias=False)
        self.conv5 = nn.Conv2d(2, 1, 5, padding=2, bias=False)
        self.conv7 = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.scale_weight = nn.Parameter(torch.ones(3) / 3.0)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True); mx, _ = x.max(dim=1, keepdim=True)
        feat = torch.cat([avg, mx], dim=1)
        w = F.softmax(self.scale_weight, dim=0)
        return x * self.sigmoid(w[0]*self.conv3(feat) + w[1]*self.conv5(feat) + w[2]*self.conv7(feat))

class MSCBAM(nn.Module):
    def __init__(self, ch):
        super().__init__(); self.ca = ChannelAttention(ch); self.sa = MultiScaleSpatialAttention()
    def forward(self, x): return self.sa(self.ca(x))

class DecoderBlock(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch+skip_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=True)
        return self.conv(torch.cat([skip, x], dim=1))

class CloudSegModel(nn.Module):
    def __init__(self, use_cbam=False):
        super().__init__()
        self.use_cbam = use_cbam
        bb = models.resnet34(weights=None)
        self.enc0 = nn.Sequential(bb.conv1, bb.bn1, bb.relu); self.pool = bb.maxpool
        self.enc1 = bb.layer1; self.enc2 = bb.layer2; self.enc3 = bb.layer3; self.enc4 = bb.layer4
        if use_cbam:
            self.cbam_e0=MSCBAM(64); self.cbam_e1=MSCBAM(64); self.cbam_e2=MSCBAM(128)
            self.cbam_e3=MSCBAM(256); self.cbam_e4=MSCBAM(512)
        self.dec1 = DecoderBlock(512, 256, 256); self.dec2 = DecoderBlock(256, 128, 128)
        self.dec3 = DecoderBlock(128, 64, 64); self.dec4 = DecoderBlock(64, 64, 32)
        self.outc = nn.Conv2d(32, 1, 1)
    def forward(self, x):
        orig = x.shape[-2:]
        e0 = self.enc0(x); e0 = self.cbam_e0(e0) if self.use_cbam else e0
        e1 = self.enc1(self.pool(e0)); e1 = self.cbam_e1(e1) if self.use_cbam else e1
        e2 = self.enc2(e1); e2 = self.cbam_e2(e2) if self.use_cbam else e2
        e3 = self.enc3(e2); e3 = self.cbam_e3(e3) if self.use_cbam else e3
        e4 = self.enc4(e3); e4 = self.cbam_e4(e4) if self.use_cbam else e4
        d = self.dec1(e4, e3); d = self.dec2(d, e2); d = self.dec3(d, e1); d = self.dec4(d, e0)
        d = F.interpolate(d, size=orig, mode='bilinear', align_corners=True)
        return self.outc(d)


TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.act = None; self.grad = None
        self._h1 = target_layer.register_forward_hook(lambda m,i,o: setattr(self, 'act', o.detach()))
        self._h2 = target_layer.register_full_backward_hook(lambda m,gi,go: setattr(self, 'grad', go[0].detach()))
    def __call__(self, x):
        self.model.zero_grad()
        logits = self.model(x)
        logits.sum().backward()
        weights = self.grad.mean(dim=(2,3), keepdim=True)
        cam = F.relu((weights * self.act).sum(dim=1).squeeze(0))
        cam = F.interpolate(cam.unsqueeze(0).unsqueeze(0), size=x.shape[-2:], mode='bilinear', align_corners=False).squeeze().cpu().numpy()
        if cam.max() > cam.min(): cam = (cam - cam.min()) / (cam.max() - cam.min())
        else: cam = np.zeros_like(cam)
        return cam
    def remove(self): self._h1.remove(); self._h2.remove()


def load_ckpt(model, path):
    sd = torch.load(path, map_location='cpu', weights_only=True)
    for k in ['state_dict','model','model_state_dict']:
        if isinstance(sd, dict) and k in sd: sd = sd[k]; break
    sd = {k.replace('module.',''): v for k, v in sd.items()}
    result = model.load_state_dict(sd, strict=False)
    unexpected = [k for k in result.unexpected_keys if not k.startswith('aux_head')]
    if unexpected: print(f"    [WARN] unexpected keys: {unexpected}", flush=True)
    return model


def load_image_and_mask(img_dir, mask_dir, name):
    img_pil = Image.open(f'{img_dir}/{name}').convert('RGB').resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    msk_pil = Image.open(f'{mask_dir}/{name}').convert('L').resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
    rgb = np.array(img_pil)
    y = (np.array(msk_pil) > 127).astype(np.float32)
    return TRANSFORM(img_pil), y, rgb


def make_gradcam_overlay(rgb, cam, alpha=0.5):
    cmap = plt.get_cmap('jet')
    cam_rgb = (cmap(cam)[:,:,:3] * 255).astype(np.uint8)
    return (rgb * (1 - alpha) + cam_rgb * alpha).astype(np.uint8)

def make_diff_map(cam_ms, cam_base):
    diff = cam_ms - cam_base
    vmax = max(abs(diff.min()), abs(diff.max()), 0.1)
    return (diff + vmax) / (2 * vmax), vmax

def iou_cloud(tp, fp, fn):
    d = tp + fp + fn
    return tp / d if d else np.nan

DIV_CMAP = LinearSegmentedColormap.from_list('div', ['blue', 'white', 'red'], N=256)


# PART 1a: SPARCS 5-seed x 78 tiles x 2 models inference -> per-tile IoU mean
print(f"\n{'#'*60}\n# PART 1a: SPARCS 5-seed full inference (780 forward passes)\n{'#'*60}", flush=True)
t0 = time.time()

tile_names = sorted([f for f in os.listdir(SPARCS_IMG) if f.endswith('.png')])
print(f"SPARCS tiles: {len(tile_names)}", flush=True)

# Cache GT once (seed-independent)
gt_cache = {}
for name in tile_names:
    _, y, _ = load_image_and_mask(SPARCS_IMG, SPARCS_MASK, name)
    gt_cache[name] = y.astype(bool)

# per-tile IoU collection: {name: {'iou_base_by_seed': {seed: iou}, 'iou_ms_by_seed': {seed: iou}}}
per_tile = {name: {'iou_base': {}, 'iou_ms': {}, 'fp_base': {}, 'fp_ms': {}} for name in tile_names}

for seed in SEEDS:
    print(f"  Seed {seed}...", flush=True)
    baseline_s = load_ckpt(CloudSegModel(use_cbam=False), f'{CKPT_DIR}/Exp1_seed{seed}_best.pth').to(DEVICE); baseline_s.eval()
    mscbam_s   = load_ckpt(CloudSegModel(use_cbam=True),  f'{CKPT_DIR}/Exp9_seed{seed}_best.pth').to(DEVICE); mscbam_s.eval()
    with torch.no_grad():
        for name in tile_names:
            x, _, _ = load_image_and_mask(SPARCS_IMG, SPARCS_MASK, name)
            xb = x.unsqueeze(0).to(DEVICE)
            gt = gt_cache[name]
            pb = (torch.sigmoid(baseline_s(xb)) > 0.5).squeeze().cpu().numpy().astype(bool)
            tp_b = int((pb & gt).sum()); fp_b = int((pb & ~gt).sum()); fn_b = int((~pb & gt).sum())
            per_tile[name]['iou_base'][seed] = iou_cloud(tp_b, fp_b, fn_b)
            per_tile[name]['fp_base'][seed] = fp_b
            pm = (torch.sigmoid(mscbam_s(xb)) > 0.5).squeeze().cpu().numpy().astype(bool)
            tp_m = int((pm & gt).sum()); fp_m = int((pm & ~gt).sum()); fn_m = int((~pm & gt).sum())
            per_tile[name]['iou_ms'][seed] = iou_cloud(tp_m, fp_m, fn_m)
            per_tile[name]['fp_ms'][seed] = fp_m
    del baseline_s, mscbam_s; torch.cuda.empty_cache()
print(f"  [OK] 5-seed inference done [{time.time()-t0:.0f}s]", flush=True)


# PART 1b: fragments + stratified-random selection
print(f"\n{'#'*60}\n# PART 1b: fragments + stratified-random selection\n{'#'*60}", flush=True)

records = []
for name in tile_names:
    gt = gt_cache[name]
    n_frag = int(ndimage.label(gt)[1])
    iou_b_list = list(per_tile[name]['iou_base'].values())
    iou_m_list = list(per_tile[name]['iou_ms'].values())
    fp_b_list = list(per_tile[name]['fp_base'].values())
    fp_m_list = list(per_tile[name]['fp_ms'].values())
    records.append({
        'tile': name, 'fragments': n_frag,
        'gt_cloud_pixels': int(gt.sum()),
        'iou_baseline_mean': np.mean(iou_b_list), 'iou_baseline_std': np.std(iou_b_list, ddof=1),
        'iou_mscbam_mean':   np.mean(iou_m_list), 'iou_mscbam_std':   np.std(iou_m_list, ddof=1),
        'delta_mean': np.mean(iou_b_list) - np.mean(iou_m_list),
        'fp_baseline_mean': np.mean(fp_b_list),
        'fp_mscbam_mean':   np.mean(fp_m_list),
        'delta_fp_mean':    np.mean(fp_m_list) - np.mean(fp_b_list),   # positive = MS-CBAM produces more FP
    })

df = pd.DataFrame(records)
df.to_csv(f'{OUTPUT_DIR}/sparcs_per_tile_5seed_analysis.csv', index=False)
print(f"  fragments: min={df.fragments.min()}, max={df.fragments.max()}, "
      f"median={df.fragments.median():.0f}", flush=True)
print(f"  cloudy tiles (fragments >= 1): {(df.fragments >= 1).sum()} / {len(df)}", flush=True)

df_cloudy = df[df.fragments >= 1].reset_index(drop=True)
df_cloudy['stratum'] = pd.qcut(df_cloudy['fragments'], q=N_STRATA, labels=False, duplicates='drop')
n_strata_actual = df_cloudy['stratum'].nunique()
if n_strata_actual < N_STRATA:
    print(f"  [WARN] got only {n_strata_actual}/{N_STRATA} strata (duplicate fragment values caused qcut to merge)", flush=True)

picks = []
for s in sorted(df_cloudy['stratum'].dropna().unique()):
    pool = df_cloudy[df_cloudy['stratum'] == s]
    picks.append(pool.sample(n=1, random_state=SELECTION_SEED + int(s)).iloc[0])   # independent seed per bin

sel_df = pd.DataFrame(picks).sort_values('fragments').reset_index(drop=True)
sel_df.to_csv(f'{OUTPUT_DIR}/figure11_selected_scenes.csv', index=False)

print(f"\n[OK] Stratified-random 5 scenes (selection seed offset = SEED+stratum_id):", flush=True)
print(sel_df[['tile','fragments','iou_baseline_mean','iou_mscbam_mean',
              'delta_mean','gt_cloud_pixels']].to_string(index=False), flush=True)

# ============ Sanity check: do the 5 selected scenes exhibit FP-driven false positives? ============
print(f"\n[Sanity check: FP analysis for selected 5 scenes]", flush=True)
print(f"  {'Scene':<15s} {'fragments':>10s} {'FP_baseline':>13s} {'FP_MS-CBAM':>13s} {'deltaFP (MS-base)':>16s}", flush=True)
n_higher = 0
for i, r in enumerate(sel_df.itertuples()):
    marker = '[OK]' if r.delta_fp_mean > 0 else '[X]'
    if r.delta_fp_mean > 0: n_higher += 1
    print(f"  Scene {i+1:<9d} {r.fragments:>10d} {r.fp_baseline_mean:>13,.0f} {r.fp_mscbam_mean:>13,.0f} {r.delta_fp_mean:>+15,.0f} {marker}", flush=True)
print(f"\n  -> scenes where MS-CBAM produces more FP: {n_higher} / {len(sel_df)}", flush=True)
if n_higher >= 4:
    print(f"  [OK] the 5 selected scenes should visually show MS-CBAM false positives concentrated on non-cloud surfaces", flush=True)
elif n_higher >= 3:
    print(f"  [~ ] most of the 5 scenes exhibit FP-driven behaviour, a few may be less obvious", flush=True)
else:
    print(f"  [WARN] FP not obvious in the 5 scenes; selection may lean on fragment distribution rather than FP severity", flush=True)

# Reference: distribution across all 78 tiles
n_all_higher = int((df['delta_fp_mean'] > 0).sum())
print(f"  Reference: tiles across all 78 where MS-CBAM produces more FP: {n_all_higher} / 78 "
      f"({n_all_higher/78*100:.0f}%)", flush=True)

selected_sparcs = sel_df.to_dict('records')


# PART 2: Grad-CAM (seed 42) + Plot Figure 11
print(f"\n{'#'*60}\n# PART 2: Figure 11 Grad-CAM (seed={GRADCAM_SEED} snapshot)\n{'#'*60}", flush=True)
t0 = time.time()

baseline = load_ckpt(CloudSegModel(use_cbam=False), f'{CKPT_DIR}/Exp1_seed{GRADCAM_SEED}_best.pth').to(DEVICE); baseline.eval()
mscbam   = load_ckpt(CloudSegModel(use_cbam=True),  f'{CKPT_DIR}/Exp9_seed{GRADCAM_SEED}_best.pth').to(DEVICE); mscbam.eval()

gc_base = GradCAM(baseline, baseline.enc4)
gc_ms = GradCAM(mscbam, mscbam.cbam_e4)
sparcs_base_cams, sparcs_ms_cams, sparcs_rgbs, sparcs_gts = [], [], [], []
for t in selected_sparcs:
    x, y, rgb = load_image_and_mask(SPARCS_IMG, SPARCS_MASK, t['tile'])
    xb = x.unsqueeze(0).to(DEVICE)
    sparcs_base_cams.append(gc_base(xb)); sparcs_ms_cams.append(gc_ms(xb))
    sparcs_rgbs.append(rgb); sparcs_gts.append(y)
gc_base.remove(); gc_ms.remove()

n = len(selected_sparcs)
fig, axes = plt.subplots(n, 5, figsize=(24, 4.8 * n))
if n == 1: axes = axes[None, :]
col_titles = ['RGB', 'GT', 'Baseline (enc4)', 'MS-CBAM (cbam_e4)', 'MS − Baseline']
for i in range(n):
    t = selected_sparcs[i]
    m_ = re.search(r'(LC\d{14})', t['tile']); sid = m_.group(1) if m_ else t['tile'][:16]
    # Metadata: fragments (selection key) + 5-seed mean IoU (aligned with Table 4)
    meta_text = (f"Scene {i+1}: {sid}\n"
                 f"fragments = {t['fragments']}  (stratum {i+1}/{n})\n"
                 f"5-seed mean IoU: base={t['iou_baseline_mean']:.3f}, ms={t['iou_mscbam_mean']:.3f}\n"
                 f"delta={t['delta_mean']:+.3f}  GT = {t['gt_cloud_pixels']:,} px")
    axes[i,0].imshow(sparcs_rgbs[i])
    axes[i,0].text(10, 10, meta_text, fontsize=18, color='yellow',
                   va='top', ha='left', fontweight='bold',
                   bbox=dict(facecolor='black', alpha=0.7, pad=6, edgecolor='none'))
    axes[i,1].imshow(sparcs_gts[i], cmap='gray', vmin=0, vmax=1)
    axes[i,2].imshow(make_gradcam_overlay(sparcs_rgbs[i], sparcs_base_cams[i]))
    axes[i,3].imshow(make_gradcam_overlay(sparcs_rgbs[i], sparcs_ms_cams[i]))
    dn, vm = make_diff_map(sparcs_ms_cams[i], sparcs_base_cams[i])
    axes[i,4].imshow(dn, cmap=DIV_CMAP, vmin=0, vmax=1)
    axes[i,4].text(10, 10, f"+/-{vm:.2f}", fontsize=18, color='black',
                   va='top', ha='left', fontweight='bold',
                   bbox=dict(facecolor='white', alpha=0.9, pad=6, edgecolor='gray'))
    for j in range(5):
        axes[i,j].set_xticks([]); axes[i,j].set_yticks([])
        if i == 0:
            axes[i,j].set_title(col_titles[j], fontsize=24, pad=18, fontweight='bold')
fig.suptitle(f'SPARCS Grad-CAM - Baseline (Exp 1) vs MS-CBAM (Exp 9), seed={GRADCAM_SEED} '
             f'(selection: 5-seed mean IoU, stratified by fragments)',
             fontsize=24, fontweight='bold', y=0.995)
plt.subplots_adjust(left=0.008, right=0.995, top=0.955, bottom=0.008, wspace=0.06, hspace=0.05)
plt.savefig(f'{OUTPUT_DIR}/figure11_sparcs_gradcam_cbam_e4_vs_enc4.png',
            dpi=150, bbox_inches='tight', facecolor='white')
plt.close()
print(f"[OK] Figure 11 saved [{time.time()-t0:.0f}s]", flush=True)


# PART 3: L8 Biome Figure 12 (hard-coded 8 tiles)
print(f"\n{'#'*60}\n# PART 3: Figure 12 L8 Biome\n{'#'*60}", flush=True)
t0 = time.time()

SELECTED_L8_TILES = [
    ("Barren",      "gt_patch_016_007_by_384_LC81390292014135LGN00.png", "old", 0.9040, 0.8823, 0.0217, 76964),
    ("Forest",      "gt_patch_016_005_by_384_LC80070662014234LGN00.png", "new", 0.9103, 0.8978, 0.0124, 7160),
    ("Grass_Crops", "gt_patch_017_008_by_384_LC81750512013208LGN00.png", "new", 0.7912, 0.7602, 0.0310, 87925),
    ("Shrubland",   "gt_patch_013_017_by_384_LC81600462013215LGN00.png", "new", 0.9467, 0.9249, 0.0218, 109358),
    ("Snow_Ice",    "gt_patch_012_019_by_384_LC82171112014297LGN00.png", "old", 0.6639, 0.6408, 0.0231, 86032),
    ("Urban",       "gt_patch_008_019_by_384_LC81970242013218LGN00.png", "new", 0.8462, 0.8302, 0.0160, 29305),
    ("Water",       "gt_patch_011_018_by_384_LC80430122014214LGN00.png", "old", 0.6838, 0.6692, 0.0147, 98523),
    ("Wetlands",    "gt_patch_009_013_by_384_LC81750732014035LGN00.png", "old", 0.6270, 0.6039, 0.0231, 16785),
]


def plot_figure_12(tiles, ms_layer_name, base_layer_name, out_path):
    gc_base_l8 = GradCAM(baseline, getattr(baseline, base_layer_name))
    gc_ms_l8 = GradCAM(mscbam, getattr(mscbam, ms_layer_name))
    n = len(tiles)
    fig, axes = plt.subplots(n, 5, figsize=(24, 4.8 * n))
    col_titles = ['RGB', 'GT', f'Baseline ({base_layer_name})',
                  f'MS-CBAM ({ms_layer_name})', 'MS − Baseline']
    for row, (biome, tile_id, subset, b_iou, m_iou, penalty, gt_pix) in enumerate(tiles):
        img_dir = L8_NEW_IMG if subset == 'new' else L8_OLD_IMG
        mask_dir = L8_NEW_MASK if subset == 'new' else L8_OLD_MASK
        img_pil = Image.open(f'{img_dir}/{tile_id}').convert("RGB")
        msk_pil = Image.open(f'{mask_dir}/{tile_id}').convert("L")
        img_rgb = np.array(img_pil)
        mask = (np.array(msk_pil) > 127).astype(np.float32)
        x = TRANSFORM(img_pil).unsqueeze(0).to(DEVICE)
        cam_b = gc_base_l8(x); cam_m = gc_ms_l8(x)
        overlay_b = make_gradcam_overlay(img_rgb, cam_b)
        overlay_m = make_gradcam_overlay(img_rgb, cam_m)
        dn, vm = make_diff_map(cam_m, cam_b)
        m_ = re.search(r'(LC\d{14})', tile_id); sid = m_.group(1) if m_ else tile_id[:16]
        meta_text = (f"{sid}\ndelta = {penalty:+.3f}\n"
                     f"base={b_iou:.3f}, ms={m_iou:.3f}\nGT = {gt_pix:,} px")
        axes[row, 0].imshow(img_rgb)
        axes[row, 0].text(10, 10, meta_text, fontsize=18, color='yellow', va='top', ha='left', fontweight='bold',
                          bbox=dict(facecolor='black', alpha=0.7, pad=6, edgecolor='none'))
        axes[row, 0].set_ylabel(biome, fontsize=24, fontweight='bold', rotation=90, ha='center', va='center', labelpad=18)
        axes[row, 1].imshow(mask, cmap='gray', vmin=0, vmax=1)
        axes[row, 2].imshow(overlay_b); axes[row, 3].imshow(overlay_m)
        axes[row, 4].imshow(dn, cmap=DIV_CMAP, vmin=0, vmax=1)
        axes[row, 4].text(10, 10, f"+/-{vm:.2f}", fontsize=18, color='black', va='top', ha='left', fontweight='bold',
                          bbox=dict(facecolor='white', alpha=0.9, pad=6, edgecolor='gray'))
        for j in range(5):
            axes[row, j].set_xticks([]); axes[row, j].set_yticks([])
            if row == 0:
                axes[row, j].set_title(col_titles[j], fontsize=24, pad=18, fontweight='bold')
    fig.suptitle(f'L8 Biome Grad-CAM - Baseline (Exp 1) vs MS-CBAM (Exp 9), seed={GRADCAM_SEED}',
                 fontsize=28, fontweight='bold', y=0.995)
    plt.subplots_adjust(left=0.035, right=0.995, top=0.965, bottom=0.005, wspace=0.06, hspace=0.05)
    fig.savefig(out_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig); gc_base_l8.remove(); gc_ms_l8.remove()
    print(f"  [OK] {out_path}", flush=True)


for suffix, ms_l, base_l in [
    ("cbam_e4_vs_enc4", "cbam_e4", "enc4"),
    ("dec1_vs_dec1", "dec1", "dec1"),
    ("dec4_vs_dec4", "dec4", "dec4"),
]:
    plot_figure_12(SELECTED_L8_TILES, ms_l, base_l, f"{OUTPUT_DIR}/L8_gradcam_v2_{suffix}.png")

pd.DataFrame([{'biome':b,'tile_id':t,'subset':s,'baseline_iou':bi,'mscbam_iou':mi,'penalty':p,'gt_cloud_pixels':g}
              for b,t,s,bi,mi,p,g in SELECTED_L8_TILES]).to_csv(f'{OUTPUT_DIR}/gradcam_selected_tiles_v2.csv', index=False)
print(f"[OK] Figure 12 complete [{time.time()-t0:.0f}s]", flush=True)


# ==========================================================================
print(f"\n{'='*60}\n[OK] all complete\n{'='*60}", flush=True)
for f in sorted(os.listdir(OUTPUT_DIR)):
    if any(k in f for k in ['figure11', 'L8_gradcam', 'sparcs_', 'gradcam_selected']):
        sz = os.path.getsize(f'{OUTPUT_DIR}/{f}')
        s = f"{sz/1024/1024:.1f} MB" if sz > 1024*1024 else f"{sz/1024:.1f} KB"
        print(f"  {f}  ({s})", flush=True)
