"""
Kaggle background run for the A3 sensitivity analysis: recomputes per-tile IoU for the
architecture and encoder models on the 38-Cloud test set, with ImageNet normalisation
(matching the training pipeline) and activation=None on every build_model call. A3_summary
is written after each model group.
"""

import subprocess, sys
try:
    import segmentation_models_pytorch
except ImportError:
    print("Installing segmentation-models-pytorch...", flush=True)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch", "timm"])
    print("Install OK", flush=True)
try:
    import timm
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "timm"])

import os, csv
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T
import segmentation_models_pytorch as smp
import pandas as pd

CHECKPOINT_DIR = "/kaggle/input/datasets/anonymous/38cloud-sota-checkpoints/checkpoints"
TEST_IMG_DIR   = "/kaggle/input/datasets/anonymous/data-cloud/images/test"
TEST_MASK_DIR  = "/kaggle/input/datasets/anonymous/data-cloud/masks/test"
DEGEN_LIST_CSV = "/kaggle/input/datasets/anonymous/38cloud-sota-checkpoints/checkpoints/test_set_738_degenerate.csv"
OUTPUT_DIR = "/kaggle/working"

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {DEVICE}", flush=True)
print(f"smp version: {smp.__version__}", flush=True)
print(f"torch version: {torch.__version__}", flush=True)
if DEVICE == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

# ImageNet normalize (aligned with training pipeline)
IMG_MEAN = [0.485, 0.456, 0.406]
IMG_STD  = [0.229, 0.224, 0.225]
TRANSFORM = T.Compose([
    T.ToTensor(),
    T.Normalize(mean=IMG_MEAN, std=IMG_STD),
])


def build_model(name):
    if name == "DeepLabV3+":
        return smp.DeepLabV3Plus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1, activation=None)
    elif name == "U-Net":
        return smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1, activation=None)
    elif name == "MAnet":
        return smp.MAnet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1, activation=None)
    elif name == "UNet++":
        return smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1, activation=None)
    elif name == "UNet-ResNet50":
        return smp.Unet(encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=1, activation=None)
    elif name == "SegFormer-B2":
        return smp.Segformer(encoder_name="mit_b2", encoder_weights=None, in_channels=3, classes=1, activation=None)
    elif name == "UNet-EfficientNetB4":
        return smp.Unet(encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=1, activation=None)
    raise ValueError(name)


CHECKPOINT_NAMES = {
    "DeepLabV3+":     ["DeepLabV3+", "DeepLabV3Plus", "deeplabv3plus", "deeplabv3+", "deeplab"],
    "U-Net":          ["UNet", "unet", "U-Net", "u-net", "Unet"],
    "MAnet":          ["MAnet", "manet", "MANet"],
    "UNet++":         ["UNet++", "UnetPlusPlus", "unetplusplus", "unet++", "UNetplusplus"],
    "UNet-ResNet50":  ["UNet-ResNet50", "UNetResNet50", "unet_resnet50", "unet-resnet50", "unet_r50"],
    "SegFormer-B2":   ["SegFormer-B2", "SegFormerB2", "segformer_b2", "segformer-b2", "segformer"],
    "UNet-EfficientNetB4": ["UNet-EfficientNetB4", "UNetEfficientNetB4", "unet_efficientnetb4", "unet-efficientnetb4", "unet_effb4"],
}
MODELS = ["DeepLabV3+", "U-Net", "MAnet", "UNet++", "UNet-ResNet50", "SegFormer-B2", "UNet-EfficientNetB4"]
SEEDS = [42, 1999, 2026]


def find_ckpt(model_name, seed, ckpt_dir):
    ckpt_dir = Path(ckpt_dir)
    all_files = {p.name: p for p in ckpt_dir.rglob("*.pth")}
    all_files.update({p.name: p for p in ckpt_dir.rglob("*.pt")})
    for base in CHECKPOINT_NAMES[model_name]:
        for suffix in ["_best.pth", "_best.pt", ".pth", ".pt"]:
            for pattern in [f"{base}_seed{seed}{suffix}", f"{base.lower()}_seed{seed}{suffix}",
                            f"{base}_{seed}{suffix}"]:
                if pattern in all_files:
                    return all_files[pattern]
    return None


def load_state(model, ckpt_path):
    sd = torch.load(ckpt_path, map_location='cpu')
    if isinstance(sd, dict):
        for k in ['state_dict', 'model', 'model_state_dict']:
            if k in sd:
                sd = sd[k]; break
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model


@torch.no_grad()
def eval_per_tile(model, img_dir, mask_dir, device):
    model.eval()
    img_dir, mask_dir = Path(img_dir), Path(mask_dir)
    img_files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg'})
    tp_g = np.zeros(2, dtype=np.int64); fp_g = np.zeros(2, dtype=np.int64); fn_g = np.zeros(2, dtype=np.int64)
    per_tile = []
    for i, img_path in enumerate(img_files):
        if i % 500 == 0:
            print(f"    tile {i}/{len(img_files)}", flush=True)
        try: img = Image.open(img_path).convert("RGB")
        except Exception: continue
        x = TRANSFORM(img).unsqueeze(0).to(device)
        pred = (torch.sigmoid(model(x)) > 0.5).long().squeeze().cpu().numpy()
        mask_path = mask_dir / img_path.name
        if not mask_path.exists():
            found = False
            for ext in ['.png', '.tif', '.jpg']:
                alt = mask_dir / (img_path.stem + ext)
                if alt.exists(): mask_path = alt; found = True; break
            if not found: continue
        try: mask = (np.array(Image.open(mask_path).convert("L")) > 127).astype(np.int64)
        except Exception: continue
        tp_c = ((pred == 1) & (mask == 1)).sum()
        fp_c = ((pred == 1) & (mask == 0)).sum()
        fn_c = ((pred == 0) & (mask == 1)).sum()
        tn_c = ((pred == 0) & (mask == 0)).sum()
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


def dump_summary(a3_rows, out_dir):
    if not a3_rows: return
    a3_summary = []
    for m in MODELS:
        rows = [r for r in a3_rows if r['model'] == m]
        if len(rows) < 2: continue
        micro = [r['test_miou_full_1685_micro'] for r in rows]
        full_macro = [r['test_miou_full_1685_macro'] for r in rows]
        nd_macro = [r['test_miou_non_degen_947_macro'] for r in rows]
        mi_m, mi_s = np.mean(micro), np.std(micro, ddof=1)
        f_m, f_s = np.mean(full_macro), np.std(full_macro, ddof=1)
        n_m, n_s = np.nanmean(nd_macro), np.nanstd(nd_macro, ddof=1)
        a3_summary.append({
            'model': m,
            'test_miou_full_1685_micro_mean': mi_m,
            'test_miou_full_1685_micro_sd': mi_s,
            'test_miou_full_1685_macro_mean': f_m,
            'test_miou_full_1685_macro_sd': f_s,
            'test_miou_non_degen_947_macro_mean': n_m,
            'test_miou_non_degen_947_macro_sd': n_s,
            'delta_non_degen_minus_full': n_m - f_m,
        })
    pd.DataFrame(a3_summary).to_csv(f'{out_dir}/A3_summary.csv', index=False)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print(f"\n{'='*70}\nCheckpoint directory contents:", flush=True)
    for p in sorted(Path(CHECKPOINT_DIR).rglob("*.pth")):
        print(f"  {p.name}", flush=True)
    print(f"{'='*70}\n", flush=True)
    
    degen_tiles = set()
    if os.path.exists(DEGEN_LIST_CSV):
        with open(DEGEN_LIST_CSV) as f:
            for row in csv.DictReader(f):
                degen_tiles.add(row['filename'])
        print(f"Loaded {len(degen_tiles)} degenerate tile IDs\n", flush=True)
    
    all_records = []
    a3_rows = []
    
    for model_name in MODELS:
        for seed in SEEDS:
            print(f"\n{'='*70}\nModel: {model_name}  Seed: {seed}\n{'='*70}", flush=True)
            ckpt = find_ckpt(model_name, seed, CHECKPOINT_DIR)
            if ckpt is None:
                print(f"  [MISS] checkpoint not found; skipping.", flush=True)
                continue
            print(f"  Checkpoint: {ckpt}", flush=True)
            try:
                model = build_model(model_name).to(DEVICE)
                print(f"  Model built", flush=True)
                model = load_state(model, ckpt)
                print(f"  Checkpoint loaded", flush=True)
            except Exception as e:
                import traceback
                print(f"  [FAIL] build/load failed:", flush=True)
                traceback.print_exc()
                continue
            
            try:
                per_tile, global_miou, global_iou_cloud = eval_per_tile(model, TEST_IMG_DIR, TEST_MASK_DIR, DEVICE)
            except Exception as e:
                import traceback
                print(f"  [FAIL] inference failed:", flush=True)
                traceback.print_exc()
                del model
                if DEVICE == 'cuda': torch.cuda.empty_cache()
                continue
            
            non_degen = [r for r in per_tile if r['tile_id'] not in degen_tiles]
            miou_nd = np.nanmean([r['miou'] for r in non_degen]) if non_degen else np.nan
            iou_cloud_nd = np.nanmean([r['iou_cloud'] for r in non_degen if not np.isnan(r['iou_cloud'])]) if non_degen else np.nan
            miou_macro = np.nanmean([r['miou'] for r in per_tile])
            
            print(f"  micro mIoU (vs Table 2):        {global_miou:.4f}", flush=True)
            print(f"  macro mIoU (full 1685):              {miou_macro:.4f}", flush=True)
            print(f"  macro mIoU (removing 738, n={len(non_degen)}): {miou_nd:.4f}", flush=True)
            
            for r in per_tile:
                r['model'] = model_name; r['seed'] = seed
                all_records.append(r)
            a3_rows.append({
                'model': model_name, 'seed': seed,
                'test_miou_full_1685_micro': global_miou,
                'test_iou_cloud_full_1685_micro': global_iou_cloud,
                'test_miou_full_1685_macro': miou_macro,
                'test_miou_non_degen_947_macro': miou_nd,
                'test_iou_cloud_non_degen_947_macro': iou_cloud_nd,
                'n_non_degen': len(non_degen),
            })
            
            # Dump after every group so a SegFormer crash cannot lose earlier results
            pd.DataFrame(all_records).to_csv(f'{OUTPUT_DIR}/per_tile_iou_all.csv', index=False)
            pd.DataFrame(a3_rows).to_csv(f'{OUTPUT_DIR}/A3_per_seed.csv', index=False)
            dump_summary(a3_rows, OUTPUT_DIR)
            
            del model
            if DEVICE == 'cuda': torch.cuda.empty_cache()
    
    print("\n" + "=" * 90, flush=True)
    print("Table A3 (3-seed mean +/- SD)", flush=True)
    print("=" * 90, flush=True)
    print(f"{'Model':<22} {'Full 1685 micro':<20} {'Full 1685 macro':<20} {'Non-degen 947 macro':<22} {'delta macro':<10}", flush=True)
    print("-" * 90, flush=True)
    for m in MODELS:
        rows = [r for r in a3_rows if r['model'] == m]
        if len(rows) < 2: continue
        micro = [r['test_miou_full_1685_micro'] for r in rows]
        full_macro = [r['test_miou_full_1685_macro'] for r in rows]
        nd_macro = [r['test_miou_non_degen_947_macro'] for r in rows]
        mi_m, mi_s = np.mean(micro), np.std(micro, ddof=1)
        f_m, f_s = np.mean(full_macro), np.std(full_macro, ddof=1)
        n_m, n_s = np.nanmean(nd_macro), np.nanstd(nd_macro, ddof=1)
        print(f"{m:<22} {mi_m:.4f} +/- {mi_s:.4f}  {f_m:.4f} +/- {f_s:.4f}   {n_m:.4f} +/- {n_s:.4f}    {n_m-f_m:+.4f}", flush=True)
    print(f"\n[OK] Output: {OUTPUT_DIR}/", flush=True)


main()
