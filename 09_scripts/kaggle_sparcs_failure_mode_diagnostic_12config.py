"""
SPARCS failure-mode diagnostic (full 12-config × 5-seed)
==============================================================
Covers FP vs FN diagnostics for all 12 ablation configurations on SPARCS. CloudSegModel
supports cbam_type='ms_cbam' or 'original_cbam' (OriginalCBAM uses single-scale Conv2d(2,1,7),
needed for Exp 2/10/11/12). CONFIGS_EXP_IDS covers the full 12 configurations, and the
cross-seed verdict is printed grouped into attention-free (Exp 3/4/7), MS-CBAM (Exp 5/6/8/9),
and Original-CBAM (Exp 2/10/11/12) series.

Kaggle setup:
  Add Data: anonymous/two-png + anonymous/allcheckpoints
  GPU T4
  Estimated: 12 x 5 = 60 inference runs, ~10-15s each -> ~10-15 minutes total
"""

import subprocess, sys, os, re
try: import segmentation_models_pytorch
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch"])

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

# CONFIG
THRESH = 0.5
SEEDS  = [42, 178, 1999, 2026, 6]

# (exp_id, use_cbam, cbam_type_or_None, group)
# group ∈ {'baseline', 'attn_free', 'ms_cbam', 'original_cbam'}
CONFIGS = {
    "Exp 1  Baseline":              (1,  False, None,            'baseline'),
    "Exp 2  CBAM(orig) only":       (2,  True,  'original_cbam', 'original_cbam'),
    "Exp 3  +Aux":                  (3,  False, None,            'attn_free'),
    "Exp 4  +DiceCE":               (4,  False, None,            'attn_free'),
    "Exp 5  MS-CBAM+Aux":           (5,  True,  'ms_cbam',       'ms_cbam'),
    "Exp 6  MS-CBAM+DiceCE":        (6,  True,  'ms_cbam',       'ms_cbam'),
    "Exp 7  +Aux+DiceCE":           (7,  False, None,            'attn_free'),
    "Exp 8  Full MS-CBAM":          (8,  True,  'ms_cbam',       'ms_cbam'),
    "Exp 9  MS-CBAM only":          (9,  True,  'ms_cbam',       'ms_cbam'),
    "Exp 10 Full CBAM(orig)":       (10, True,  'original_cbam', 'original_cbam'),
    "Exp 11 CBAM(orig)+Aux":        (11, True,  'original_cbam', 'original_cbam'),
    "Exp 12 CBAM(orig)+DiceCE":     (12, True,  'original_cbam', 'original_cbam'),
}

SPARCS_IMG  = "/kaggle/input/datasets/anonymous/two-png/images/images/test"
SPARCS_MASK = "/kaggle/input/datasets/anonymous/two-png/masks/masks/test"
CKPT_DIR    = "/kaggle/input/datasets/anonymous/allcheckpoints/08_placeholder_for_checkpoints"
OUTPUT_DIR  = "/kaggle/working"
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
IMG_SIZE = 384
os.makedirs(OUTPUT_DIR, exist_ok=True)
print(f"Device: {DEVICE}, {len(CONFIGS)} configs × {len(SEEDS)} seeds = {len(CONFIGS)*len(SEEDS)} runs", flush=True)


# Model architecture (includes OriginalCBAM)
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

class OriginalSpatialAttention(nn.Module):
    """Original CBAM spatial: single-scale 7x7 conv."""
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, 7, padding=3, bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True); mx, _ = x.max(dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))

class MSCBAM(nn.Module):
    def __init__(self, ch):
        super().__init__(); self.ca = ChannelAttention(ch); self.sa = MultiScaleSpatialAttention()
    def forward(self, x): return self.sa(self.ca(x))

class OriginalCBAM(nn.Module):
    def __init__(self, ch):
        super().__init__(); self.ca = ChannelAttention(ch); self.sa = OriginalSpatialAttention()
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
    def __init__(self, use_cbam=False, cbam_type='ms_cbam'):
        super().__init__()
        self.use_cbam = use_cbam
        bb = models.resnet34(weights=None)
        self.enc0 = nn.Sequential(bb.conv1, bb.bn1, bb.relu); self.pool = bb.maxpool
        self.enc1 = bb.layer1; self.enc2 = bb.layer2; self.enc3 = bb.layer3; self.enc4 = bb.layer4
        if use_cbam:
            CBAM = MSCBAM if cbam_type == 'ms_cbam' else OriginalCBAM
            self.cbam_e0=CBAM(64); self.cbam_e1=CBAM(64); self.cbam_e2=CBAM(128)
            self.cbam_e3=CBAM(256); self.cbam_e4=CBAM(512)
        self.dec1 = DecoderBlock(512, 256, 256); self.dec2 = DecoderBlock(256, 128, 128)
        self.dec3 = DecoderBlock(128, 64, 64); self.dec4 = DecoderBlock(64, 64, 32)
        self.outc = nn.Conv2d(32, 1, 1)
    def forward(self, x):
        orig = x.shape[-2:]
        e0 = self.enc0(x)
        if self.use_cbam: e0 = self.cbam_e0(e0)
        e1 = self.enc1(self.pool(e0))
        if self.use_cbam: e1 = self.cbam_e1(e1)
        e2 = self.enc2(e1)
        if self.use_cbam: e2 = self.cbam_e2(e2)
        e3 = self.enc3(e2)
        if self.use_cbam: e3 = self.cbam_e3(e3)
        e4 = self.enc4(e3)
        if self.use_cbam: e4 = self.cbam_e4(e4)
        d = self.dec1(e4, e3); d = self.dec2(d, e2); d = self.dec3(d, e1); d = self.dec4(d, e0)
        d = F.interpolate(d, size=orig, mode='bilinear', align_corners=True)
        return self.outc(d)


TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])
])


def load_ckpt(model, path):
    sd = torch.load(path, map_location='cpu', weights_only=True)
    for k in ['state_dict','model','model_state_dict']:
        if isinstance(sd, dict) and k in sd: sd = sd[k]; break
    sd = {k.replace('module.',''): v for k, v in sd.items()}
    result = model.load_state_dict(sd, strict=False)
    unexpected = [k for k in result.unexpected_keys if not k.startswith('aux_head')]
    if unexpected:
        print(f"      [WARN] unexpected non-aux_head keys: {unexpected}", flush=True)
    if result.missing_keys:
        print(f"      [WARN] missing keys: {result.missing_keys}", flush=True)
    return model


def sparcs_loader():
    tile_names = sorted([f for f in os.listdir(SPARCS_IMG) if f.endswith('.png')])
    for name in tile_names:
        img_pil = Image.open(f'{SPARCS_IMG}/{name}').convert('RGB').resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        msk_pil = Image.open(f'{SPARCS_MASK}/{name}').convert('L').resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
        x = TRANSFORM(img_pil).unsqueeze(0)
        y = (np.array(msk_pil) > 127).astype(np.uint8)
        yield x, y, name


# INFERENCE + CONFUSION
def run_inference(model, thresh=THRESH):
    model.eval()
    preds, gts, names = [], [], []
    with torch.no_grad():
        for x, y, name in sparcs_loader():
            logits = model(x.to(DEVICE))
            p = (torch.sigmoid(logits) > thresh).long().cpu().numpy().squeeze()
            preds.append(p.astype(np.uint8))
            gts.append(y)
            names.append(name)
    return preds, gts, names


def confusion(preds, gts):
    TP = FP = FN = TN = 0
    per_tile = []
    for p, g in zip(preds, gts):
        p = p.astype(bool); g = g.astype(bool)
        tp = int(np.sum(p & g)); fp = int(np.sum(p & ~g))
        fn = int(np.sum(~p & g)); tn = int(np.sum(~p & ~g))
        TP += tp; FP += fp; FN += fn; TN += tn
        per_tile.append((tp, fp, fn, tn))
    return (TP, FP, FN, TN), per_tile


def metrics(TP, FP, FN, TN):
    prec = TP / (TP + FP) if (TP + FP) else float("nan")
    rec  = TP / (TP + FN) if (TP + FN) else float("nan")
    iou_cloud = TP / (TP + FP + FN) if (TP + FP + FN) else float("nan")
    f1   = 2 * prec * rec / (prec + rec) if (prec + rec) else float("nan")
    return prec, rec, iou_cloud, f1


def count_blowups(per_tile, factor=5):
    return sum(1 for (tp, fp, fn, tn) in per_tile if fp > factor * (tp + fn + 1))


def classify_verdict(dP, dR):
    """FP-driven / FN-driven / MIXED / NEGLIGIBLE."""
    if abs(dP) < 0.005 and abs(dR) < 0.005:
        return "NEGLIGIBLE"
    if -dP > -dR * 1.5 and dP < 0:
        return "FP-driven"
    if -dR > -dP * 1.5 and dR < 0:
        return "FN-driven"
    if dP < 0 and dR < 0:
        return "MIXED (both down)"
    if dP > 0 and dR < 0:
        return "TRADE (P up R down)"     # precision gained at the cost of recall
    if dP < 0 and dR > 0:
        return "TRADE (P down R up)"     # recall gained at the cost of precision
    return "AMBIG"


# MAIN
def main():
    all_rows = []
    all_per_tile = []

    for seed in SEEDS:
        print(f"\n{'='*100}\nSeed {seed}\n{'='*100}", flush=True)
        seed_rows = {}
        header = f"{'Config':30s} {'P':>7s} {'R':>7s} {'IoU_c':>7s} {'F1':>7s} " \
                 f"{'FP':>12s} {'FN':>12s} {'blowups':>8s}"
        print(header, flush=True); print('-'*len(header), flush=True)

        for cname, (exp_id, use_cbam, cbam_type, group) in CONFIGS.items():
            ckpt = f'{CKPT_DIR}/Exp{exp_id}_seed{seed}_best.pth'
            if not os.path.exists(ckpt):
                print(f"  [SKIP] {cname} seed={seed}: {ckpt} not found", flush=True); continue
            model_kwargs = {'use_cbam': use_cbam}
            if use_cbam: model_kwargs['cbam_type'] = cbam_type
            model = load_ckpt(CloudSegModel(**model_kwargs), ckpt).to(DEVICE)
            preds, gts, names = run_inference(model)
            (TP, FP, FN, TN), per_tile = confusion(preds, gts)
            prec, rec, iou_c, f1 = metrics(TP, FP, FN, TN)
            blowups = count_blowups(per_tile)
            row = dict(seed=seed, config=cname, exp_id=exp_id, group=group,
                       precision=prec, recall=rec, iou_cloud=iou_c, f1=f1,
                       TP=TP, FP=FP, FN=FN, TN=TN, blowups=blowups)
            seed_rows[cname] = row
            all_rows.append(row)
            for (tp, fp, fn, tn), tname in zip(per_tile, names):
                all_per_tile.append(dict(seed=seed, config=cname, exp_id=exp_id, tile=tname,
                                         TP=tp, FP=fp, FN=fn, TN=tn))
            print(f"{cname:30s} {prec:7.4f} {rec:7.4f} {iou_c:7.4f} {f1:7.4f} "
                  f"{FP:>12,} {FN:>12,} {blowups:>6}/78", flush=True)
            del model; torch.cuda.empty_cache()

        # Per-seed verdict
        base_name = "Exp 1  Baseline"
        if base_name in seed_rows:
            base = seed_rows[base_name]
            print(f"\n  --- Verdict for seed {seed} (each vs baseline) ---", flush=True)
            for cname, r in seed_rows.items():
                if cname == base_name: continue
                dP = r["precision"] - base["precision"]; dR = r["recall"] - base["recall"]
                dFP = r["FP"] - base["FP"]; dFN = r["FN"] - base["FN"]
                v = classify_verdict(dP, dR)
                print(f"    {cname:30s} deltaP={dP:+.4f} deltaR={dR:+.4f} "
                      f"deltaFP={dFP:+,d} deltaFN={dFN:+,d}  => {v}", flush=True)

    # Summary CSV
    df_agg = pd.DataFrame(all_rows)
    df_agg.to_csv(f'{OUTPUT_DIR}/sparcs_failure_mode_12config_per_seed.csv', index=False)

    df_pt = pd.DataFrame(all_per_tile)
    df_pt.to_csv(f'{OUTPUT_DIR}/sparcs_failure_mode_12config_per_tile.csv', index=False)

    # Cross-seed mean + grouped verdict
    print(f"\n\n{'='*100}\nAcross-{len(SEEDS)}-seed mean +/- SD (one row per config)\n{'='*100}", flush=True)
    summary = df_agg.groupby(['exp_id','config','group']).agg(
        P_mean=('precision','mean'), P_std=('precision','std'),
        R_mean=('recall','mean'),    R_std=('recall','std'),
        IoUc_mean=('iou_cloud','mean'), IoUc_std=('iou_cloud','std'),
        FP_mean=('FP','mean'),       FN_mean=('FN','mean'),
        blowups_mean=('blowups','mean'),
    ).reset_index().sort_values('exp_id')
    # Compact print
    with pd.option_context('display.max_columns', None, 'display.width', 200,
                            'display.float_format', '{:.4f}'.format):
        print(summary.to_string(index=False), flush=True)
    summary.to_csv(f'{OUTPUT_DIR}/sparcs_failure_mode_12config_5seed_summary.csv', index=False)

    # Cross-seed verdict table (each config vs baseline)
    print(f"\n\n{'='*100}\nCross-seed mean verdict (each config vs Exp 1 baseline)\n{'='*100}", flush=True)
    base_m = df_agg[df_agg.exp_id == 1][['precision','recall','FP','FN']].mean()
    print(f"Baseline (Exp 1) 5-seed mean: P={base_m.precision:.4f} R={base_m.recall:.4f} "
          f"FP={base_m.FP:,.0f} FN={base_m.FN:,.0f}\n", flush=True)

    verdict_rows = []
    header2 = f"{'Config':30s} {'group':>15s} {'deltaP':>8s} {'deltaR':>8s} {'deltaFP':>12s} {'deltaFN':>12s} {'verdict':>20s}"
    print(header2, flush=True); print('-'*len(header2), flush=True)
    for exp_id in sorted(df_agg.exp_id.unique()):
        if exp_id == 1: continue
        rows = df_agg[df_agg.exp_id == exp_id]
        cname = rows.iloc[0]['config']; group = rows.iloc[0]['group']
        m = rows[['precision','recall','FP','FN']].mean()
        dP = m.precision - base_m.precision; dR = m.recall - base_m.recall
        dFP = m.FP - base_m.FP; dFN = m.FN - base_m.FN
        v = classify_verdict(dP, dR)
        print(f"{cname:30s} {group:>15s} {dP:+8.4f} {dR:+8.4f} {dFP:+12,.0f} {dFN:+12,.0f} {v:>20s}", flush=True)
        verdict_rows.append(dict(exp_id=exp_id, config=cname, group=group,
                                 dP=dP, dR=dR, dFP=dFP, dFN=dFN, verdict=v))
    pd.DataFrame(verdict_rows).to_csv(f'{OUTPUT_DIR}/sparcs_failure_mode_12config_verdict.csv', index=False)

    # Grouped view
    print(f"\n\n{'='*100}\nGrouped statistics: 3 groups (attn_free / ms_cbam / original_cbam)\n{'='*100}", flush=True)
    for group_name in ['attn_free', 'ms_cbam', 'original_cbam']:
        gv = [v for v in verdict_rows if v['group'] == group_name]
        if not gv: continue
        vs = [v['verdict'] for v in gv]
        vs_counts = pd.Series(vs).value_counts().to_dict()
        print(f"\n  [{group_name}]{len(gv)} configs:", flush=True)
        for name, ct in vs_counts.items():
            print(f"    {name}: {ct}", flush=True)
        # Group-level mean delta_P / delta_R
        mdP = np.mean([v['dP'] for v in gv]); mdR = np.mean([v['dR'] for v in gv])
        mdFP = np.mean([v['dFP'] for v in gv]); mdFN = np.mean([v['dFN'] for v in gv])
        print(f"    group mean: dP={mdP:+.4f}  dR={mdR:+.4f}  dFP={mdFP:+,.0f}  dFN={mdFN:+,.0f}", flush=True)

    print(f"\n[OK] complete. Outputs:", flush=True)
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if 'failure_mode_12config' in f:
            sz = os.path.getsize(f'{OUTPUT_DIR}/{f}')
            print(f"   {f}  ({sz/1024:.1f} KB)", flush=True)
    print(f"\nNote: reported metric is IoU_cloud (cloud class only, not Table 4 mIoU = (cloud+background)/2)", flush=True)
    print(f"    verdict categories: FP-driven / FN-driven / MIXED / TRADE / NEGLIGIBLE", flush=True)


if __name__ == "__main__":
    main()
