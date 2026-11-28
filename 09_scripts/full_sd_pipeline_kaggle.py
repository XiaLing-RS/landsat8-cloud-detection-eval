#!/usr/bin/env python3
"""
full_sd_pipeline_kaggle.py - uses pre-processed SPARCS PNG data
==========================================================
First cell: !pip install -q segmentation-models-pytorch timm
"""

import os, gc, csv, statistics, warnings, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import models, transforms
import segmentation_models_pytorch as smp
warnings.filterwarnings("ignore")

DATA_ROOT = Path("/kaggle/input/datasets/anonymous/data-cloud")
VAL_IMG_DIR  = DATA_ROOT / "images" / "val"
VAL_MASK_DIR = DATA_ROOT / "masks"  / "val"

SPARCS_BASE = Path("/kaggle/input/datasets/anonymous/two-png")

ALL_FILES_DIR = Path("/kaggle/input/datasets/anonymous/aux-data/data/data")
ABLATION_MODEL_DIR = ALL_FILES_DIR
EFFNET_MODEL_DIR   = ALL_FILES_DIR
SOTA_HIST_DIR      = ALL_FILES_DIR
EFFNET_HIST_DIR    = ALL_FILES_DIR
CSV_DIR            = ALL_FILES_DIR

TEST_DETAIL_CSV    = CSV_DIR / "test_set_3seeds_detail.csv"
STRAT_V1_CSV       = CSV_DIR / "stratified_3seeds_all.csv"
SPARCS_SOTA_DETAIL = CSV_DIR / "sparcs_all_remaining_3seeds_detail.csv"
SPARCS_R50_CSV     = CSV_DIR / "sparcs_resnet50_3seeds.csv"
SPARCS_EFFNET_CSV  = CSV_DIR / "efficientnetb4_sparcs_3seeds.csv"
EFFNET_TEST_CSV    = CSV_DIR / "efficientnetb4_test_3seeds.csv"

OUTPUT_DIR = Path("/kaggle/working/ddof1_final")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 1999, 2026]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]
TRANSFORM = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=IMG_MEAN, std=IMG_STD),
])

print(f"Device: {DEVICE}")
if DEVICE.type == 'cuda': print(f"GPU: {torch.cuda.get_device_name(0)}")


def find_sparcs_dirs(base):
    """Auto-detect the SPARCS images and masks directories."""
    print(f"\n  Probing SPARCS directory: {base}")

    for root, dirs, files in os.walk(base):
        level = root.replace(str(base), "").count(os.sep)
        if level < 4:
            indent = "    " * level
            print(f"  {indent}{os.path.basename(root)}/  ({len(files)} files, {len(dirs)} dirs)")
            if files and level >= 2:
                print(f"  {indent}  example: {files[0]}")

    candidates = [
        (base / "images" / "test", base / "masks" / "test"),
        (base / "images", base / "masks"),
        (base / "test" / "images", base / "test" / "masks"),
        (base / "sparcs" / "images" / "test", base / "sparcs" / "masks" / "test"),
    ]

    img_dirs = []
    mask_dirs = []
    for root, dirs, files in os.walk(base):
        pngs = [f for f in files if f.endswith('.png')]
        if pngs:
            rp = Path(root)
            if 'images' in str(rp).lower() and 'mask' not in str(rp).lower():
                img_dirs.append(rp)
            elif 'mask' in str(rp).lower():
                mask_dirs.append(rp)

    if img_dirs and mask_dirs:
        candidates.insert(0, (img_dirs[0], mask_dirs[0]))

    for img_dir, mask_dir in candidates:
        if img_dir.exists() and mask_dir.exists():
            n_img = len([f for f in img_dir.iterdir() if f.suffix == '.png'])
            n_mask = len([f for f in mask_dir.iterdir() if f.suffix == '.png'])
            if n_img > 0 and n_mask > 0:
                print(f"\n  [OK] found SPARCS data:")
                print(f"    Images: {img_dir} ({n_img} PNG)")
                print(f"    Masks:  {mask_dir} ({n_mask} PNG)")
                return img_dir, mask_dir

    print(f"  [FAIL] could not auto-detect the SPARCS directory")
    return None, None


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = max(channels // reduction, 1)
        self.mlp = nn.Sequential(nn.Conv2d(channels, mid, 1, bias=False), nn.ReLU(inplace=True), nn.Conv2d(mid, channels, 1, bias=False))
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        return x * self.sigmoid(self.mlp(x.mean(dim=(2,3), keepdim=True)) + self.mlp(x.amax(dim=(2,3), keepdim=True)))

class MultiScaleSpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv3 = nn.Conv2d(2,1,3,padding=1,bias=False)
        self.conv5 = nn.Conv2d(2,1,5,padding=2,bias=False)
        self.conv7 = nn.Conv2d(2,1,7,padding=3,bias=False)
        self.scale_weight = nn.Parameter(torch.ones(3)/3.0)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg = x.mean(dim=1, keepdim=True); mx, _ = x.max(dim=1, keepdim=True)
        feat = torch.cat([avg, mx], dim=1); w = F.softmax(self.scale_weight, dim=0)
        return x * self.sigmoid(w[0]*self.conv3(feat)+w[1]*self.conv5(feat)+w[2]*self.conv7(feat))

class OriginalSpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(2,1,7,padding=3,bias=False); self.sigmoid = nn.Sigmoid()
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
        self.conv = nn.Sequential(nn.Conv2d(in_ch+skip_ch,out_ch,3,padding=1,bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
                                  nn.Conv2d(out_ch,out_ch,3,padding=1,bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))
    def forward(self, x, skip):
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]: x = F.interpolate(x, size=skip.shape[-2:], mode='bilinear', align_corners=True)
        return self.conv(torch.cat([skip, x], dim=1))

class AuxHead(nn.Module):
    def __init__(self, in_ch=512):
        super().__init__(); self.gap = nn.AdaptiveAvgPool2d(1); self.fc = nn.Linear(in_ch, 1)
    def forward(self, x): return self.fc(self.gap(x).flatten(1)).squeeze(1)

class CloudSegModel(nn.Module):
    def __init__(self, use_cbam=False, use_aux=False, cbam_type='ms'):
        super().__init__(); self.use_cbam = use_cbam; self.use_aux = use_aux
        bb = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        self.enc0 = nn.Sequential(bb.conv1, bb.bn1, bb.relu); self.pool = bb.maxpool
        self.enc1,self.enc2,self.enc3,self.enc4 = bb.layer1,bb.layer2,bb.layer3,bb.layer4
        if use_cbam:
            C = MSCBAM if cbam_type == 'ms' else OriginalCBAM
            self.cbam_e0=C(64);self.cbam_e1=C(64);self.cbam_e2=C(128);self.cbam_e3=C(256);self.cbam_e4=C(512)
        if use_aux: self.aux_head = AuxHead(512)
        self.dec1=DecoderBlock(512,256,256);self.dec2=DecoderBlock(256,128,128)
        self.dec3=DecoderBlock(128,64,64);self.dec4=DecoderBlock(64,64,32)
        self.outc = nn.Conv2d(32,1,1)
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
        d = self.dec4(self.dec3(self.dec2(self.dec1(e4,e3),e2),e1),e0)
        return self.outc(F.interpolate(d, size=orig, mode='bilinear', align_corners=True))

EXP_CONFIGS = {
    'Exp1':{'use_cbam':False,'use_aux':False,'cbam_type':'ms'},
    'Exp2':{'use_cbam':True,'use_aux':False,'cbam_type':'orig'},
    'Exp3':{'use_cbam':False,'use_aux':True,'cbam_type':'ms'},
    'Exp4':{'use_cbam':False,'use_aux':False,'cbam_type':'ms'},
    'Exp5':{'use_cbam':True,'use_aux':True,'cbam_type':'ms'},
    'Exp6':{'use_cbam':True,'use_aux':False,'cbam_type':'ms'},
    'Exp7':{'use_cbam':False,'use_aux':True,'cbam_type':'ms'},
    'Exp8':{'use_cbam':True,'use_aux':True,'cbam_type':'ms'},
    'Exp9':{'use_cbam':True,'use_aux':False,'cbam_type':'ms'},
}


def compute_miou(model, img_dir, mask_dir, device):
    model.eval()
    img_files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {'.png','.jpg','.jpeg'})
    tp = np.zeros(2, dtype=np.int64); fp = np.zeros(2, dtype=np.int64); fn = np.zeros(2, dtype=np.int64)
    with torch.no_grad():
        for img_path in img_files:
            try: img = Image.open(img_path).convert("RGB")
            except: continue
            x = TRANSFORM(img).unsqueeze(0).to(device)
            pred = (torch.sigmoid(model(x)) > 0.5).long().squeeze().cpu().numpy()
            mask_path = mask_dir / img_path.name
            if not mask_path.exists():
                for ext in ['.png','.tif','.jpg']:
                    alt = mask_dir / (img_path.stem + ext)
                    if alt.exists(): mask_path = alt; break
            if not mask_path.exists(): continue
            try: mask = (np.array(Image.open(mask_path).convert("L")) > 127).astype(np.int64)
            except: continue
            for c in range(2):
                p=(pred==c);g=(mask==c); tp[c]+=(p&g).sum(); fp[c]+=(p&~g).sum(); fn[c]+=(~p&g).sum()
    iou = tp / (tp + fp + fn + 1e-10)
    return float(iou.mean()), float(iou[1])

def read_csv_safe(path):
    if not Path(path).exists(): return []
    with open(path, newline='', encoding='utf-8-sig') as f: return list(csv.DictReader(f))

def find_checkpoint(exp, seed, d):
    for n in [f"{exp}_seed{seed}_best.pth", f"{exp.lower()}_seed{seed}_best.pth"]:
        p = d / n
        if p.exists(): return p
    return None

def find_history(d, prefix, seed):
    for n in [f"{prefix}_seed{seed}_history.csv", f"{prefix.replace('+','_')}_seed{seed}_history.csv", f"{prefix.replace('+','__')}_seed{seed}_history.csv"]:
        p = Path(d) / n
        if p.exists(): return p
    return None

def best_val(path):
    rows = read_csv_safe(path)
    return max(float(r['val_mIoU']) for r in rows) if rows else None


def stage1(sparcs_img, sparcs_mask):
    print("\n" + "="*70)
    print("Stage 1: ablation checkpoints (9 x 3 seeds x val + SPARCS)")
    print("="*70)
    files = list(ABLATION_MODEL_DIR.glob("Exp*_seed*_best.pth"))
    print(f"  found {len(files)} checkpoints")
    val_res, sp_res = [], []
    t0 = time.time()
    for exp, cfg in EXP_CONFIGS.items():
        print(f"\n  {exp}: cbam={cfg['use_cbam']}({cfg['cbam_type']}), aux={cfg['use_aux']}")
        for seed in SEEDS:
            ckpt = find_checkpoint(exp, seed, ABLATION_MODEL_DIR)
            if not ckpt: print(f"    [WARN] seed{seed}: not found"); continue
            model = CloudSegModel(**cfg).to(DEVICE)
            model.load_state_dict(torch.load(ckpt, map_location=DEVICE), strict=False)
            ts = time.time()
            vm, vi = compute_miou(model, VAL_IMG_DIR, VAL_MASK_DIR, DEVICE)
            val_res.append({'exp':exp,'seed':seed,'mIoU':vm,'IoU_cloud':vi})
            if sparcs_img and sparcs_mask:
                sm, si = compute_miou(model, sparcs_img, sparcs_mask, DEVICE)
                sp_res.append({'exp':exp,'seed':seed,'mIoU':sm,'IoU_cloud':si})
                print(f"    seed{seed}: val={vm:.10f} SPARCS={sm:.10f} ({time.time()-ts:.1f}s)")
            else:
                print(f"    seed{seed}: val={vm:.10f} (SPARCS skipped) ({time.time()-ts:.1f}s)")
            del model; torch.cuda.empty_cache(); gc.collect()
    print(f"\n  Stage 1 complete: {(time.time()-t0)/60:.1f} minutes")
    pd.DataFrame(val_res).to_csv(OUTPUT_DIR/"ablation_val_fullprecision.csv", index=False)
    if sp_res: pd.DataFrame(sp_res).to_csv(OUTPUT_DIR/"ablation_sparcs_fullprecision.csv", index=False)
    return val_res, sp_res


def stage1b():
    print("\n" + "="*70)
    print("Stage 1b: EfficientNet-B4")
    print("="*70)
    seeds = []
    for s in SEEDS:
        for pf in ['UNet-EfficientNetB4','UNet-EfficientNet-B4']:
            h = find_history(EFFNET_HIST_DIR, pf, s)
            if h:
                v = best_val(h)
                if v: seeds.append(v); print(f"  seed{s}: {v:.10f} (history)"); break
    if len(seeds)==3:
        print(f"  SD={round(statistics.stdev(seeds),4)}")
        return seeds
    print(f"  training history {len(seeds)}/3, trying checkpoint...")
    seeds = []
    for s in SEEDS:
        ckpt = None
        for n in [f"UNet-EfficientNetB4_seed{s}_best.pth", f"UNet-EfficientNet-B4_seed{s}_best.pth"]:
            p = EFFNET_MODEL_DIR / n
            if p.exists(): ckpt = p; break
        if not ckpt: continue
        m = smp.Unet(encoder_name='efficientnet-b4',encoder_weights=None,in_channels=3,classes=1,activation=None).to(DEVICE)
        m.load_state_dict(torch.load(ckpt, map_location=DEVICE))
        v, _ = compute_miou(m, VAL_IMG_DIR, VAL_MASK_DIR, DEVICE)
        seeds.append(v); print(f"  seed{s}: {v:.10f} (checkpoint)")
        del m; torch.cuda.empty_cache(); gc.collect()
    return seeds


def stage2():
    print("\n" + "="*70)
    print("Stage 2: SOTA training history")
    print("="*70)
    models = {'UNet':['UNet'],'DeepLabV3+':['DeepLabV3+','DeepLabV3_'],'UNet++':['UNet++','UNet__','UNet___'],
              'MAnet':['MAnet'],'SegFormer-B2':['SegFormer-B2'],'UNet-ResNet50':['UNet-ResNet50']}
    res = {}
    for model, prefixes in models.items():
        seeds = []
        for pf in prefixes:
            if len(seeds)==3: break
            seeds = []
            for s in SEEDS:
                h = find_history(SOTA_HIST_DIR, pf, s)
                if h:
                    v = best_val(h)
                    if v: seeds.append(v)
        if len(seeds)==3:
            res[model] = seeds; print(f"  {model:>15}: sd={round(statistics.stdev(seeds),4)}")
        else: print(f"  [WARN] {model:>15}: {len(seeds)}/3")
    return res


def stage3(abl_val, abl_sp, sota_val, effnet_val):
    print("\n" + "="*70)
    print("Stage 3: ddof=1 recomputation")
    print("="*70)
    changes = []

    OLD_T1={'Exp1':0.0003,'Exp2':0.0007,'Exp3':0.0008,'Exp4':0.0005,'Exp5':0.0006,'Exp6':0.0052,'Exp7':0.0033,'Exp8':0.0027,'Exp9':0.0016}
    OLD_T2V={'UNet':0.0006,'DeepLabV3+':0.0007,'UNet++':0.0009,'MAnet':0.0003,'SegFormer-B2':0.0047,'UNet-ResNet50':0.0005}
    OLD_T2T={'UNet':0.0003,'DeepLabV3+':0.0019,'UNet++':0.0006,'MAnet':0.0001,'SegFormer-B2':0.0040,'UNet-ResNet50':0.0006}
    OLD_T3={'UNet':{'low':0.004,'mid':0.004,'high':0.001},'DeepLabV3+':{'low':0.013,'mid':0.002,'high':0.001},'UNet++':{'low':0.004,'mid':0.000,'high':0.001},'MAnet':{'low':0.009,'mid':0.002,'high':0.001},'SegFormer-B2':{'low':0.021,'mid':0.013,'high':0.001},'UNet-ResNet50':{'low':0.002,'mid':0.002,'high':0.001}}
    OLD_T4={'UNet':0.0086,'DeepLabV3+':0.0100,'UNet++':0.0068,'MAnet':0.0044,'SegFormer-B2':0.0110,'UNet-ResNet50':0.0080,'UNet-EfficientNet-B4':0.0063}
    OLD_T4B={'Exp1':0.0079,'Exp2':0.0037,'Exp3':0.0077,'Exp4':0.0097,'Exp5':0.0036,'Exp6':0.0112,'Exp7':0.0034,'Exp8':0.0425,'Exp9':0.0066}

    # Table 1
    print("\n[Table 1] ablation on validation set")
    ev={}
    for r in abl_val: ev.setdefault(r['exp'],[]).append(r['mIoU'])
    t1=[]
    for exp in [f'Exp{i}' for i in range(1,10)]:
        if exp in ev and len(ev[exp])==3:
            s=ev[exp]; m=statistics.mean(s); sd=statistics.stdev(s); sd4=round(sd,4)
            old=OLD_T1[exp]; ch='CHANGED' if sd4!=old else 'same'
            print(f"  {exp}: {old} -> {sd4} {ch}")
            t1.append({'exp':exp,'mean':m,'std_ddof1':sd,'std_ddof1_4dp':sd4,'seed42':s[0],'seed1999':s[1],'seed2026':s[2]})
            if sd4!=old: changes.append(f"Table1 {exp}: {old} -> {sd4}")
    pd.DataFrame(t1).to_csv(OUTPUT_DIR/"ddof1_Table1.csv", index=False)

    # Table 2
    print("\n[Table 2] SOTA")
    td=read_csv_safe(TEST_DETAIL_CSV); tbm={}
    for r in td: tbm.setdefault(r['model'].strip(),[]).append(float(r['mIoU']))
    t2=[]
    for model in ['UNet','DeepLabV3+','UNet++','MAnet','SegFormer-B2','UNet-ResNet50']:
        row={'model':model}
        if model in sota_val and len(sota_val[model])==3:
            sd=round(statistics.stdev(sota_val[model]),4); old=OLD_T2V.get(model,0)
            ch='CHANGED' if sd!=old else 'same'; print(f"  {model:>15} val: {old} -> {sd} {ch}")
            row['val_mean']=round(statistics.mean(sota_val[model]),4); row['val_std']=sd
            if sd!=old: changes.append(f"Table2 val {model}: {old} -> {sd}")
        if model in tbm and len(tbm[model])==3:
            sd=round(statistics.stdev(tbm[model]),4); old=OLD_T2T.get(model,0); row['test_std']=sd
            if sd!=old: print(f"  {model:>15} test: {old} -> {sd} CHANGED"); changes.append(f"Table2 test {model}: {old} -> {sd}")
        t2.append(row)
    pd.DataFrame(t2).to_csv(OUTPUT_DIR/"ddof1_Table2.csv", index=False)

    # Table 3
    print("\n[Table 3] stratified IoU")
    sr=read_csv_safe(STRAT_V1_CSV); st={}
    for r in sr:
        m=r['model'].strip(); st.setdefault(m,{'low':[],'mid':[],'high':[]})
        st[m]['low'].append(float(r['IoU_cloud_low'])); st[m]['mid'].append(float(r['IoU_cloud_mid'])); st[m]['high'].append(float(r['IoU_cloud_high']))
    t3=[]
    for m in ['UNet','DeepLabV3+','UNet++','MAnet','SegFormer-B2','UNet-ResNet50']:
        if m not in st: continue
        row={'model':m}
        for tier in ['low','mid','high']:
            seeds=st[m][tier]
            if len(seeds)==3:
                sd=round(statistics.stdev(seeds),3); old=OLD_T3.get(m,{}).get(tier,0)
                row[f'{tier}_mean']=round(statistics.mean(seeds),3); row[f'{tier}_std']=sd
                if sd!=old: print(f"  {m:>15} {tier}: {old} -> {sd} CHANGED"); changes.append(f"Table3 {m} {tier}: {old} -> {sd}")
        t3.append(row)
    pd.DataFrame(t3).to_csv(OUTPUT_DIR/"ddof1_Table3.csv", index=False)

    # Table 4
    print("\n[Table 4] SPARCS SOTA")
    sp={}
    for r in read_csv_safe(SPARCS_SOTA_DETAIL): sp.setdefault(r['model'].strip(),[]).append(float(r['mIoU']))
    for r in read_csv_safe(SPARCS_R50_CSV): sp.setdefault(r.get('model','UNet-ResNet50').strip(),[]).append(float(r['mIoU']))
    for r in read_csv_safe(SPARCS_EFFNET_CSV): sp.setdefault('UNet-EfficientNet-B4',[]).append(float(r['mIoU']))
    t4=[]
    for m in ['UNet','DeepLabV3+','UNet++','MAnet','SegFormer-B2','UNet-ResNet50','UNet-EfficientNet-B4']:
        if m in sp and len(sp[m])==3:
            sd=round(statistics.stdev(sp[m]),4); old=OLD_T4.get(m,0); ch='CHANGED' if sd!=old else 'same'
            print(f"  {m:>25}: {old} -> {sd} {ch}")
            t4.append({'model':m,'mean':round(statistics.mean(sp[m]),4),'std_ddof1':sd})
            if sd!=old: changes.append(f"Table4 {m}: {old} -> {sd}")
    pd.DataFrame(t4).to_csv(OUTPUT_DIR/"ddof1_Table4.csv", index=False)

    # Table 4b
    print("\n[Table 4b] ablation on SPARCS")
    es={}
    for r in abl_sp: es.setdefault(r['exp'],[]).append(r['mIoU'])
    bl_m = statistics.mean(es.get('Exp1',[0,0,0]))
    t4b=[]
    for exp in [f'Exp{i}' for i in range(1,10)]:
        if exp in es and len(es[exp])==3:
            s=es[exp]; m=statistics.mean(s); sd=statistics.stdev(s); sd4=round(sd,4)
            delta=round((m-bl_m)*100,2); old=OLD_T4B[exp]; ch='CHANGED' if sd4!=old else 'same'
            print(f"  {exp}: {old} -> {sd4} {ch}  delta={delta}pp  seeds=[{s[0]:.4f},{s[1]:.4f},{s[2]:.4f}]")
            t4b.append({'exp':exp,'mean':m,'std_ddof1':sd,'std_ddof1_4dp':sd4,'delta_pp':delta,'seed42':s[0],'seed1999':s[1],'seed2026':s[2]})
            if sd4!=old: changes.append(f"Table4b {exp}: {old} -> {sd4}")
    pd.DataFrame(t4b).to_csv(OUTPUT_DIR/"ddof1_Table4b.csv", index=False)

    # Table 6
    print("\n[Table 6] encoder comparison")
    enc_map={'ResNet-34':'UNet','ResNet-50':'UNet-ResNet50','EfficientNet-B4':'UNet-EfficientNet-B4','SegFormer MiT-B2':'SegFormer-B2'}
    t6=[]
    for enc, model in enc_map.items():
        row={'encoder':enc}
        if model in sota_val and len(sota_val[model])==3:
            row['val_mean']=round(statistics.mean(sota_val[model]),4); row['val_std']=round(statistics.stdev(sota_val[model]),4)
        elif enc=='EfficientNet-B4' and len(effnet_val)==3:
            row['val_mean']=round(statistics.mean(effnet_val),4); row['val_std']=round(statistics.stdev(effnet_val),4)
        et=read_csv_safe(EFFNET_TEST_CSV)
        if model in tbm and len(tbm[model])==3: row['test_std']=round(statistics.stdev(tbm[model]),4)
        elif enc=='EfficientNet-B4' and et:
            ss=[float(r['mIoU']) for r in et]
            if len(ss)==3: row['test_std']=round(statistics.stdev(ss),4)
        if model in sp and len(sp[model])==3: row['sparcs_std']=round(statistics.stdev(sp[model]),4)
        t6.append(row)
        print(f"  {enc:>20}: val={row.get('val_std','?')} test={row.get('test_std','?')} sparcs={row.get('sparcs_std','?')}")
    pd.DataFrame(t6).to_csv(OUTPUT_DIR/"ddof1_Table6.csv", index=False)

    print(f"\n{'='*70}")
    print(f"Total SD-value changes: {len(changes)}")
    for c in changes: print(f"  {c}")

    if 'Exp1' in es:
        bl_sd = round(statistics.stdev(es['Exp1']),4)
        bl_seeds = es['Exp1']
        print(f"\n  * Baseline threshold: +/-{bl_sd*100:.2f}% (previous: +/-0.79%)")
        print(f"    Exp1 SPARCS seeds: [{bl_seeds[0]:.4f}, {bl_seeds[1]:.4f}, {bl_seeds[2]:.4f}]")
        print(f"    Expected range: 0.76-0.78 (a value well below this indicates inconsistent SPARCS preprocessing)")
    if 'Exp8' in es:
        e8_sd = round(statistics.stdev(es['Exp8']),4)
        print(f"  * Exp8 SD: {e8_sd} (previous: 0.0425)")

    with open(OUTPUT_DIR/"changes_summary.txt",'w',encoding='utf-8') as f:
        f.write(f"ddof=1 change summary\nTotal {len(changes)} changes\n\n")
        for c in changes: f.write(c+'\n')


def main():
    t0 = time.time()
    print("="*70)
    print("One-shot SD recomputation - Kaggle GPU")
    print(f"Device: {DEVICE}")
    print("="*70)

    sparcs_img, sparcs_mask = find_sparcs_dirs(SPARCS_BASE)

    print("\nPath validation:")
    for name, path in [("Val images",VAL_IMG_DIR),("Val masks",VAL_MASK_DIR),
                       ("SPARCS images",sparcs_img),("SPARCS masks",sparcs_mask),
                       ("Checkpoints",ABLATION_MODEL_DIR)]:
        if path and path.exists():
            n = len(list(path.iterdir()))
            print(f"  [OK] {name}: {path} ({n} files)")
        else:
            print(f"  [MISS] {name}: {path}")

    abl_val, abl_sp = stage1(sparcs_img, sparcs_mask)
    effnet_val = stage1b()
    sota_val = stage2()
    if len(effnet_val)==3: sota_val['UNet-EfficientNet-B4'] = effnet_val
    stage3(abl_val, abl_sp, sota_val, effnet_val)

    print(f"\n{'='*70}")
    print(f"Complete! Elapsed: {(time.time()-t0)/60:.1f} minutes")
    print(f"Outputs: {OUTPUT_DIR}")
    print("="*70)

if __name__ == "__main__":
    main()
