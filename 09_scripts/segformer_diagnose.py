"""
SegFormer-B2 supplementary script
Loads via smp + smp.Unet(encoder_name="mit_b2")
"""
import subprocess, sys

subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "segmentation-models-pytorch"], capture_output=True)
print("Installing latest smp...", flush=True)
r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", 
                    "segmentation-models-pytorch", "timm"],
                   capture_output=True, text=True)
print("returncode:", r.returncode, flush=True)

import os, csv
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T
import segmentation_models_pytorch as smp
import pandas as pd

print(f"smp version: {smp.__version__}")
print(f"torch: {torch.__version__}")

CHECKPOINT_DIR = "/kaggle/input/datasets/anonymous/38cloud-sota-checkpoints/checkpoints"
TEST_IMG_DIR   = "/kaggle/input/datasets/anonymous/data-cloud/images/test"
TEST_MASK_DIR  = "/kaggle/input/datasets/anonymous/data-cloud/masks/test"
DEGEN_LIST_CSV = "/kaggle/input/datasets/anonymous/38cloud-sota-checkpoints/checkpoints/test_set_738_degenerate.csv"
OUTPUT_DIR = "/kaggle/working"

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {DEVICE}")

IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]
TRANSFORM = T.Compose([T.ToTensor(), T.Normalize(mean=IMG_MEAN, std=IMG_STD)])


print("\n" + "="*70)
print("Step 1: diagnose checkpoint structure")
print("="*70)
ckpt_path = Path(CHECKPOINT_DIR) / "SegFormer-B2_seed42_best.pth"
sd = torch.load(ckpt_path, map_location='cpu')
if isinstance(sd, dict):
    for k in ['state_dict', 'model', 'model_state_dict']:
        if k in sd: sd = sd[k]; break

sd_clean = {k.replace('module.', ''): v for k, v in sd.items()}
print(f"Total keys: {len(sd_clean)}")
print(f"Encoder keys sample (first 3):")
enc_keys = [k for k in sd_clean if k.startswith('encoder')]
for k in enc_keys[:3]:
    print(f"  {k}  shape={tuple(sd_clean[k].shape)}")
print(f"Decoder keys sample (first 5):")
dec_keys = [k for k in sd_clean if k.startswith('decoder')]
for k in dec_keys[:5]:
    print(f"  {k}  shape={tuple(sd_clean[k].shape)}")
print(f"Seg head keys:")
sh_keys = [k for k in sd_clean if 'segmentation_head' in k]
for k in sh_keys:
    print(f"  {k}  shape={tuple(sd_clean[k].shape)}")


print("\n" + "="*70)
print("Step 2: attempt loading via smp.Unet(mit_b2)")
print("="*70)

configs_to_try = [
    ("Unet mit_b2 default",       lambda: smp.Unet(encoder_name="mit_b2", encoder_weights=None, in_channels=3, classes=1, activation=None)),
    ("Unet mit_b2 decoder=[256,128,64,32,16]", lambda: smp.Unet(encoder_name="mit_b2", encoder_weights=None, in_channels=3, classes=1, activation=None, decoder_channels=(256, 128, 64, 32, 16))),
    ("Unet mit_b2 decoder=[512,256,128,64,32]", lambda: smp.Unet(encoder_name="mit_b2", encoder_weights=None, in_channels=3, classes=1, activation=None, decoder_channels=(512, 256, 128, 64, 32))),
]

working_config = None
for name, builder in configs_to_try:
    print(f"\nTry: {name}")
    try:
        model = builder()
        try:
            model.load_state_dict(sd_clean, strict=True)
            print(f"  [OK] strict load succeeded! This is the correct configuration.")
            working_config = (name, builder)
            break
        except Exception as e:
            err_str = str(e)
            missing = err_str.count("Missing key")
            unexpected = err_str.count("Unexpected key")
            size_mismatch = err_str.count("size mismatch")
            print(f"  [FAIL] load failed: missing={missing>0}, unexpected={unexpected>0}, size_mm={size_mismatch>0}")
            for line in err_str.split('\n')[:5]:
                print(f"    {line[:150]}")
    except Exception as e:
        print(f"  Construction failed: {e}")

if working_config is None:
    print("\n[FAIL] all UNet + mit_b2 configurations failed.")
    print("Check how SegFormer is defined in the original training script.")
    sys.exit(0)

print("\n" + "="*70)
print(f"Step 3: running 3-seed inference with [{working_config[0]}]")
print("="*70)

@torch.no_grad()
def eval_per_tile(model, img_dir, mask_dir, device, degen_set):
    model.eval()
    img_dir, mask_dir = Path(img_dir), Path(mask_dir)
    img_files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
    tp_g = np.zeros(2, dtype=np.int64); fp_g = np.zeros(2, dtype=np.int64); fn_g = np.zeros(2, dtype=np.int64)
    per_tile = []
    for i, img_path in enumerate(img_files):
        if i % 500 == 0:
            print(f"    tile {i}/{len(img_files)}", flush=True)
        try: img = Image.open(img_path).convert("RGB")
        except: continue
        x = TRANSFORM(img).unsqueeze(0).to(device)
        pred = (torch.sigmoid(model(x)) > 0.5).long().squeeze().cpu().numpy()
        mask_path = mask_dir / img_path.name
        if not mask_path.exists(): continue
        try: mask = (np.array(Image.open(mask_path).convert("L")) > 127).astype(np.int64)
        except: continue
        tp_c = ((pred == 1) & (mask == 1)).sum(); fp_c = ((pred == 1) & (mask == 0)).sum()
        fn_c = ((pred == 0) & (mask == 1)).sum(); tn_c = ((pred == 0) & (mask == 0)).sum()
        iou_cloud = tp_c / (tp_c + fp_c + fn_c) if (tp_c + fp_c + fn_c) > 0 else np.nan
        iou_bg = tn_c / (tn_c + fp_c + fn_c) if (tn_c + fp_c + fn_c) > 0 else np.nan
        if not np.isnan(iou_cloud) and not np.isnan(iou_bg): miou = (iou_cloud + iou_bg) / 2
        elif not np.isnan(iou_bg): miou = iou_bg
        else: miou = np.nan
        per_tile.append({
            'tile_id': img_path.name,
            'iou_cloud': float(iou_cloud) if not np.isnan(iou_cloud) else np.nan,
            'iou_bg': float(iou_bg), 'miou': float(miou),
            'gt_cloud_pixels': int(mask.sum()),
        })
        for c in range(2):
            p_ = (pred == c); g_ = (mask == c)
            tp_g[c] += (p_ & g_).sum(); fp_g[c] += (p_ & ~g_).sum(); fn_g[c] += (~p_ & g_).sum()
    global_iou = tp_g / (tp_g + fp_g + fn_g + 1e-10)
    return per_tile, float(global_iou.mean()), float(global_iou[1])


degen_tiles = set()
with open(DEGEN_LIST_CSV) as f:
    for row in csv.DictReader(f):
        degen_tiles.add(row['filename'])
print(f"Loaded {len(degen_tiles)} degenerate tiles")

results = []
all_per_tile = []
for seed in [42, 1999, 2026]:
    print(f"\n{'='*70}\nSegFormer-B2 (as {working_config[0]})  Seed: {seed}\n{'='*70}", flush=True)
    ckpt = Path(CHECKPOINT_DIR) / f"SegFormer-B2_seed{seed}_best.pth"
    
    model = working_config[1]().to(DEVICE)
    sd = torch.load(ckpt, map_location='cpu')
    if isinstance(sd, dict):
        for k in ['state_dict', 'model', 'model_state_dict']:
            if k in sd: sd = sd[k]; break
    sd_clean = {k.replace('module.', ''): v for k, v in sd.items()}
    model.load_state_dict(sd_clean, strict=True)
    print("  Loaded")
    
    per_tile, global_miou, global_iou_cloud = eval_per_tile(model, TEST_IMG_DIR, TEST_MASK_DIR, DEVICE, degen_tiles)
    non_degen = [r for r in per_tile if r['tile_id'] not in degen_tiles]
    miou_nd = np.nanmean([r['miou'] for r in non_degen])
    iou_cloud_nd = np.nanmean([r['iou_cloud'] for r in non_degen if not np.isnan(r['iou_cloud'])])
    miou_macro = np.nanmean([r['miou'] for r in per_tile])
    
    print(f"  micro mIoU:              {global_miou:.4f}   (paper: 0.9468)")
    print(f"  macro (full 1685):         {miou_macro:.4f}")
    print(f"  macro (removing 738):      {miou_nd:.4f}")
    
    for r in per_tile:
        r['model'] = 'SegFormer-B2'; r['seed'] = seed
        all_per_tile.append(r)
    results.append({
        'model': 'SegFormer-B2', 'seed': seed,
        'test_miou_full_1685_micro': global_miou,
        'test_iou_cloud_full_1685_micro': global_iou_cloud,
        'test_miou_full_1685_macro': miou_macro,
        'test_miou_non_degen_947_macro': miou_nd,
        'test_iou_cloud_non_degen_947_macro': iou_cloud_nd,
        'n_non_degen': len(non_degen),
    })
    del model; torch.cuda.empty_cache()

pd.DataFrame(results).to_csv(f'{OUTPUT_DIR}/A3_segformer_supplement.csv', index=False)
pd.DataFrame(all_per_tile).to_csv(f'{OUTPUT_DIR}/per_tile_segformer.csv', index=False)
print(f"\n[OK] Saved")

if len(results) >= 2:
    micro = [r['test_miou_full_1685_micro'] for r in results]
    full_macro = [r['test_miou_full_1685_macro'] for r in results]
    nd_macro = [r['test_miou_non_degen_947_macro'] for r in results]
    print(f"\nSegFormer-B2 (3-seed) - as [{working_config[0]}]:")
    print(f"  micro:      {np.mean(micro):.4f} +/- {np.std(micro, ddof=1):.4f}   (paper: 0.9468 +/- 0.0040)")
    print(f"  macro full: {np.mean(full_macro):.4f} +/- {np.std(full_macro, ddof=1):.4f}")
    print(f"  macro nd:   {np.mean(nd_macro):.4f} +/- {np.std(nd_macro, ddof=1):.4f}")
