"""
L8 Biome failure-mode diagnostic (full 12-config, per-biome breakdown)
============================================================================
Counterpart to the SPARCS diagnostic; performs FP/FN decomposition on the 26,829 L8 Biome tiles.

Coverage:
  - 12 configs x N seeds (default 1 seed = 42 for a fast run; set SEEDS to 5-seed for a more robust but slower run)
  - Pooled (across all 26,829 tiles) + per-biome (8 biomes x 12 scenes)
  - Verdict: FP-driven / FN-driven / MIXED / TRADE / NEGLIGIBLE

Time budget (T4 GPU, batch=16):
  1 seed x 12 configs ~= 30-40 minutes
  5 seed x 12 configs ~= 2.5-3 hours (fits inside the Kaggle 12h limit; a seed-42 pilot is recommended first)

Kaggle setup:
  Add Data:
    anonymous/l8-new       (L8 Biome new 48 scenes, 13,384 tiles)
    anonymous/l8-pro    (L8 Biome old 48 scenes, 13,445 tiles)
    anonymous/allcheckpoints (60 ablation ckpts)
  GPU T4 or P100

Outputs:
  l8_failure_mode_12config_per_seed.csv          (12 × N seeds pooled)
  l8_failure_mode_12config_per_biome_per_seed.csv (12 × 8 biomes × N seeds)
  l8_failure_mode_12config_summary.csv           (pooled mean +/- SD)
  l8_failure_mode_12config_biome_summary.csv     (per-biome mean +/- SD)
  l8_failure_mode_12config_verdict.csv           (per-config verdict)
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
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from PIL import Image

# CONFIG
THRESH = 0.5
SEEDS  = [42, 178, 1999, 2026, 6]     # Full 5-seed set (Table 4 protocol, ~2.5-3 hr on T4)
BATCH  = 16       # T4 vRAM fits batch 16; batched inference is the main speed-up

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

L8_NEW_IMG  = "/kaggle/input/datasets/anonymous/l8-new/images/test"
L8_NEW_MASK = "/kaggle/input/datasets/anonymous/l8-new/masks/test"
L8_OLD_IMG  = "/kaggle/input/datasets/anonymous/l8-pro/images/test"
L8_OLD_MASK = "/kaggle/input/datasets/anonymous/l8-pro/masks/test"
CKPT_DIR    = "/kaggle/input/datasets/anonymous/allcheckpoints/08_placeholder_for_checkpoints"
OUTPUT_DIR  = "/kaggle/working"
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
IMG_SIZE = 384
os.makedirs(OUTPUT_DIR, exist_ok=True)


# Foga 8 biomes x 12 scenes = 96 scenes
FOGA_BIOMES = {
    "Barren":      ["LC80420082013220LGN00","LC80500092014231LGN00","LC80530022014156LGN00","LC81330312013202LGN00","LC81360302014162LGN00","LC81390292014135LGN00","LC81550082014263LGN00","LC81570452014213LGN00","LC81640502013179LGN01","LC81750432013144LGN00","LC81930452013126LGN01","LC81990402014267LGN00"],
    "Forest":      ["LC80070662014234LGN00","LC80160502014041LGN00","LC80200462014005LGN00","LC80500172014247LGN00","LC81170272014189LGN00","LC81310182013108LGN01","LC81330182013186LGN00","LC81720192013331LGN00","LC81750622013304LGN00","LC81800662014230LGN00","LC82290572014141LGN00","LC82310592014139LGN00"],
    "Grass_Crops": ["LC80290292014132LGN00","LC80290372013257LGN00","LC80980712014024LGN00","LC81220312014208LGN00","LC81220422014096LGN00","LC81320352013243LGN00","LC81440462014250LGN00","LC81490432014141LGN00","LC81510262014139LGN00","LC81750512013208LGN00","LC81820302014180LGN00","LC82020522013141LGN01"],
    "Shrubland":   ["LC80010732013109LGN00","LC80320382013278LGN00","LC80350192014190LGN00","LC80630152013207LGN00","LC80670172014206LGN00","LC80750172013163LGN00","LC80760182013170LGN00","LC80980762014216LGN00","LC81020802014100LGN00","LC81490122013218LGN00","LC81590362014051LGN00","LC81600462013215LGN00"],
    "Snow_Ice":    ["LC80010112014080LGN00","LC80060102014147LGN00","LC80211222013361LGN00","LC80250022014232LGN00","LC80441162013330LGN00","LC80841202014309LGN00","LC81001082014022LGN00","LC81321192014054LGN00","LC82001192013335LGN00","LC82171112014297LGN00","LC82271192014287LGN00","LC82320072014226LGN00"],
    "Urban":       ["LC80150312014226LGN00","LC80170312013157LGN00","LC80410372013357LGN00","LC80460282014171LGN00","LC80640452014041LGN00","LC81180382014244LGN00","LC81620432014072LGN00","LC81660432014020LGN00","LC81770262013254LGN00","LC81920192013103LGN01","LC81940222013245LGN00","LC81970242013218LGN00"],
    "Water":       ["LC80120552013202LGN00","LC80180082014215LGN00","LC80210072014236LGN00","LC80430122014214LGN00","LC80650182013237LGN00","LC81040622014066LGN00","LC81130632014241LGN00","LC81240462014238LGN00","LC81620582014104LGN00","LC81660032014196LGN00","LC81910182013240LGN00","LC82150712013152LGN00"],
    "Wetlands":    ["LC80310202013223LGN00","LC80340192014167LGN00","LC81010142014189LGN00","LC81020152014036LGN00","LC81030162014107LGN00","LC81070152013260LGN00","LC81080162013171LGN00","LC81080182014238LGN00","LC81460162014168LGN00","LC81500152013225LGN00","LC81580172013201LGN00","LC81750732014035LGN00"],
}
SCENE_TO_BIOME = {s: b for b, ss in FOGA_BIOMES.items() for s in ss}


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
            self.cbam_e0=CBAM(64); self.cbam_e1=CBAM(64); self.cbam_e2=CBAM(128); self.cbam_e3=CBAM(256); self.cbam_e4=CBAM(512)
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


def load_ckpt(model, path):
    sd = torch.load(path, map_location='cpu', weights_only=True)
    for k in ['state_dict','model','model_state_dict']:
        if isinstance(sd, dict) and k in sd: sd = sd[k]; break
    sd = {k.replace('module.',''): v for k, v in sd.items()}
    result = model.load_state_dict(sd, strict=False)
    unexpected = [k for k in result.unexpected_keys if not k.startswith('aux_head')]
    if unexpected: print(f"      [WARN] unexpected keys: {unexpected}", flush=True)
    if result.missing_keys: print(f"      [WARN] missing keys: {result.missing_keys}", flush=True)
    return model


# Dataset: L8 Biome (combined new + old); extract scene id + biome
class L8BiomeDataset(Dataset):
    def __init__(self):
        self.entries = []  # (img_path, mask_path, tile_name, biome)
        for subset_img, subset_mask in [(L8_NEW_IMG, L8_NEW_MASK), (L8_OLD_IMG, L8_OLD_MASK)]:
            if not os.path.exists(subset_img): continue
            for f in sorted(os.listdir(subset_img)):
                if not f.endswith('.png'): continue
                m = re.search(r'(LC\d{14}LGN\d{2})', f)
                if not m: continue
                scene_id = m.group(1)
                biome = SCENE_TO_BIOME.get(scene_id, 'Unknown')
                self.entries.append((f'{subset_img}/{f}', f'{subset_mask}/{f}', f, biome))
    def __len__(self): return len(self.entries)
    def __getitem__(self, idx):
        img_path, mask_path, name, biome = self.entries[idx]
        img_pil = Image.open(img_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
        msk_pil = Image.open(mask_path).convert('L').resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
        x = TRANSFORM(img_pil)
        y = torch.from_numpy((np.array(msk_pil) > 127).astype(np.uint8))
        return x, y, name, biome


# INFERENCE with per-biome aggregation
def run_and_aggregate(model, dataloader):
    """Return dict: pooled (TP,FP,FN,TN) + per-biome dict {biome: (TP,FP,FN,TN)}."""
    model.eval()
    TP=FP=FN=TN=0
    biome_stats = {b: [0,0,0,0] for b in FOGA_BIOMES.keys()}
    biome_stats['Unknown'] = [0,0,0,0]
    with torch.no_grad():
        for xb, yb, names, biomes in dataloader:
            xb = xb.to(DEVICE, non_blocking=True)
            logits = model(xb)
            pb = (torch.sigmoid(logits) > THRESH).long().cpu().numpy().squeeze(1)  # (B, H, W)
            ygt = yb.numpy()
            for i in range(pb.shape[0]):
                p = pb[i].astype(bool); g = ygt[i].astype(bool)
                tp = int(np.sum(p & g)); fp = int(np.sum(p & ~g))
                fn = int(np.sum(~p & g)); tn = int(np.sum(~p & ~g))
                TP += tp; FP += fp; FN += fn; TN += tn
                b = biomes[i]
                biome_stats[b][0] += tp; biome_stats[b][1] += fp
                biome_stats[b][2] += fn; biome_stats[b][3] += tn
    return (TP, FP, FN, TN), biome_stats


def metrics(TP, FP, FN, TN):
    prec = TP / (TP+FP) if (TP+FP) else float('nan')
    rec  = TP / (TP+FN) if (TP+FN) else float('nan')
    iou_c = TP / (TP+FP+FN) if (TP+FP+FN) else float('nan')
    f1   = 2*prec*rec / (prec+rec) if (prec+rec) else float('nan')
    return prec, rec, iou_c, f1


def classify_verdict(dP, dR):
    if abs(dP) < 0.005 and abs(dR) < 0.005: return "NEGLIGIBLE"
    if -dP > -dR * 1.5 and dP < 0: return "FP-driven"
    if -dR > -dP * 1.5 and dR < 0: return "FN-driven"
    if dP < 0 and dR < 0: return "MIXED (both down)"
    if dP > 0 and dR < 0: return "TRADE (PupRdown)"
    if dP < 0 and dR > 0: return "TRADE (PdownRup)"
    return "AMBIG"


# MAIN
def main():
    import time
    print(f"Device: {DEVICE}, {len(CONFIGS)} configs × {len(SEEDS)} seeds = {len(CONFIGS)*len(SEEDS)} runs", flush=True)
    print(f"Building L8 Biome dataset...", flush=True)
    ds = L8BiomeDataset()
    print(f"  {len(ds)} tiles, biome distribution:", flush=True)
    biome_counts = pd.Series([e[3] for e in ds.entries]).value_counts()
    for b, ct in biome_counts.items(): print(f"    {b}: {ct}", flush=True)
    dl = DataLoader(ds, batch_size=BATCH, shuffle=False, num_workers=2, pin_memory=True)

    all_pooled = []      # (seed, config, exp_id, group, P, R, IoU_c, F1, TP, FP, FN, TN)
    all_biome = []       # (seed, config, exp_id, group, biome, P, R, IoU_c, TP, FP, FN)

    for seed in SEEDS:
        print(f"\n{'='*100}\nSeed {seed}\n{'='*100}", flush=True)
        seed_rows = {}
        for cname, (exp_id, use_cbam, cbam_type, group) in CONFIGS.items():
            ckpt = f'{CKPT_DIR}/Exp{exp_id}_seed{seed}_best.pth'
            if not os.path.exists(ckpt):
                print(f"  [SKIP] {cname} seed={seed}: {ckpt} not found", flush=True); continue
            t0 = time.time()
            model_kwargs = {'use_cbam': use_cbam}
            if use_cbam: model_kwargs['cbam_type'] = cbam_type
            model = load_ckpt(CloudSegModel(**model_kwargs), ckpt).to(DEVICE)
            (TP, FP, FN, TN), biome_stats = run_and_aggregate(model, dl)
            prec, rec, iou_c, f1 = metrics(TP, FP, FN, TN)
            row = dict(seed=seed, config=cname, exp_id=exp_id, group=group,
                       precision=prec, recall=rec, iou_cloud=iou_c, f1=f1,
                       TP=TP, FP=FP, FN=FN, TN=TN)
            seed_rows[cname] = row
            all_pooled.append(row)
            for biome, (btp, bfp, bfn, btn) in biome_stats.items():
                if btp + bfp + bfn == 0: continue
                bp, br, biou, _ = metrics(btp, bfp, bfn, btn)
                all_biome.append(dict(seed=seed, config=cname, exp_id=exp_id, group=group,
                                      biome=biome, precision=bp, recall=br, iou_cloud=biou,
                                      TP=btp, FP=bfp, FN=bfn))
            print(f"  {cname:30s} P={prec:.4f} R={rec:.4f} IoU_c={iou_c:.4f} F1={f1:.4f} "
                  f"FP={FP:>13,} FN={FN:>13,}  [{time.time()-t0:.0f}s]", flush=True)
            del model; torch.cuda.empty_cache()

        # Per-seed verdict
        base_name = "Exp 1  Baseline"
        if base_name in seed_rows:
            base = seed_rows[base_name]
            print(f"\n  --- Verdict for seed {seed} ---", flush=True)
            for cname, r in seed_rows.items():
                if cname == base_name: continue
                dP = r["precision"] - base["precision"]; dR = r["recall"] - base["recall"]
                dFP = r["FP"] - base["FP"]; dFN = r["FN"] - base["FN"]
                v = classify_verdict(dP, dR)
                print(f"    {cname:30s} deltaP={dP:+.4f} deltaR={dR:+.4f} "
                      f"deltaFP={dFP:+,d} deltaFN={dFN:+,d}  => {v}", flush=True)

    # Save CSV
    df_pool = pd.DataFrame(all_pooled)
    df_pool.to_csv(f'{OUTPUT_DIR}/l8_failure_mode_12config_per_seed.csv', index=False)

    df_biome = pd.DataFrame(all_biome)
    df_biome.to_csv(f'{OUTPUT_DIR}/l8_failure_mode_12config_per_biome_per_seed.csv', index=False)

    # Aggregate mean +/- SD
    def summarize(df, key_cols):
        return df.groupby(key_cols).agg(
            P_mean=('precision','mean'), P_std=('precision','std'),
            R_mean=('recall','mean'),    R_std=('recall','std'),
            IoUc_mean=('iou_cloud','mean'), IoUc_std=('iou_cloud','std'),
            FP_mean=('FP','mean'), FN_mean=('FN','mean'),
        ).reset_index()

    pool_summary = summarize(df_pool, ['exp_id','config','group']).sort_values('exp_id')
    pool_summary.to_csv(f'{OUTPUT_DIR}/l8_failure_mode_12config_summary.csv', index=False)

    biome_summary = summarize(df_biome, ['exp_id','config','group','biome']).sort_values(['exp_id','biome'])
    biome_summary.to_csv(f'{OUTPUT_DIR}/l8_failure_mode_12config_biome_summary.csv', index=False)

    print(f"\n\n{'='*100}\nAcross-{len(SEEDS)}-seed pooled mean (all 26,829 tiles)\n{'='*100}", flush=True)
    with pd.option_context('display.max_columns', None, 'display.width', 200, 'display.float_format', '{:.4f}'.format):
        print(pool_summary.to_string(index=False), flush=True)

    # verdict
    print(f"\n\n{'='*100}\nPooled cross-seed mean verdict (each vs Exp 1 baseline)\n{'='*100}", flush=True)
    base_m = df_pool[df_pool.exp_id == 1][['precision','recall','FP','FN']].mean()
    print(f"Baseline (Exp 1): P={base_m.precision:.4f} R={base_m.recall:.4f} "
          f"FP={base_m.FP:,.0f} FN={base_m.FN:,.0f}\n", flush=True)
    verdict_rows = []
    header = f"{'Config':30s} {'group':>15s} {'deltaP':>8s} {'deltaR':>8s} {'deltaFP':>14s} {'deltaFN':>14s} {'verdict':>20s}"
    print(header, flush=True); print('-'*len(header), flush=True)
    for exp_id in sorted(df_pool.exp_id.unique()):
        if exp_id == 1: continue
        rows = df_pool[df_pool.exp_id == exp_id]
        cname = rows.iloc[0]['config']; group = rows.iloc[0]['group']
        m = rows[['precision','recall','FP','FN']].mean()
        dP = m.precision - base_m.precision; dR = m.recall - base_m.recall
        dFP = m.FP - base_m.FP; dFN = m.FN - base_m.FN
        v = classify_verdict(dP, dR)
        print(f"{cname:30s} {group:>15s} {dP:+8.4f} {dR:+8.4f} {dFP:+14,.0f} {dFN:+14,.0f} {v:>20s}", flush=True)
        verdict_rows.append(dict(exp_id=exp_id, config=cname, group=group, dP=dP, dR=dR, dFP=dFP, dFN=dFN, verdict=v))
    pd.DataFrame(verdict_rows).to_csv(f'{OUTPUT_DIR}/l8_failure_mode_12config_verdict.csv', index=False)

    # Per-biome verdict (inspect FP/FN attention effect within each biome)
    print(f"\n\n{'='*100}\nPer-biome verdict for MS-CBAM only (Exp 9) and Full MS-CBAM (Exp 8)\n{'='*100}", flush=True)
    for exp_id in [9, 8]:
        print(f"\n  --- Exp {exp_id} per-biome vs baseline ---", flush=True)
        for biome in FOGA_BIOMES.keys():
            base_b = df_biome[(df_biome.exp_id==1) & (df_biome.biome==biome)][['precision','recall','FP','FN']].mean()
            r_b = df_biome[(df_biome.exp_id==exp_id) & (df_biome.biome==biome)][['precision','recall','FP','FN']].mean()
            dP = r_b.precision - base_b.precision; dR = r_b.recall - base_b.recall
            dFP = r_b.FP - base_b.FP; dFN = r_b.FN - base_b.FN
            v = classify_verdict(dP, dR)
            print(f"    {biome:15s} deltaP={dP:+.4f} deltaR={dR:+.4f} deltaFP={dFP:+11,.0f} deltaFN={dFN:+11,.0f}  => {v}", flush=True)

    print(f"\n[OK] complete. Outputs:", flush=True)
    for f in sorted(os.listdir(OUTPUT_DIR)):
        if 'l8_failure_mode' in f:
            sz = os.path.getsize(f'{OUTPUT_DIR}/{f}')
            print(f"   {f}  ({sz/1024:.1f} KB)", flush=True)


if __name__ == "__main__":
    main()
