"""
Compute per-tile IoU for 6 SOTA architectures x 3 seeds on the 38-Cloud test set.
Output: per_tile_iou_all.csv (columns: model, seed, tile_id, iou_cloud, iou_bg, miou)
and Table A3 summary (test mIoU with/without the 738 degenerate tiles).
"""
import os, csv
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T
import segmentation_models_pytorch as smp
import pandas as pd

CHECKPOINT_DIR = r"/path/to/sota_checkpoints"
TEST_IMG_DIR   = r"/path/to/38cloud/images/test"
TEST_MASK_DIR  = r"/path/to/38cloud/masks/test"
OUTPUT_DIR     = r"/path/to/per_tile_output"
DEGEN_LIST_CSV = r"/path/to/test_set_738_degenerate.csv"

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {DEVICE}")


def build_model(name):
    if name == "DeepLabV3+":
        return smp.DeepLabV3Plus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    elif name == "U-Net":
        return smp.Unet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    elif name == "MAnet":
        return smp.MAnet(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    elif name == "UNet++":
        return smp.UnetPlusPlus(encoder_name="resnet34", encoder_weights=None, in_channels=3, classes=1)
    elif name == "UNet-ResNet50":
        return smp.Unet(encoder_name="resnet50", encoder_weights=None, in_channels=3, classes=1)
    elif name == "SegFormer-B2":
        return smp.Segformer(encoder_name="mit_b2", encoder_weights=None, in_channels=3, classes=1)
    elif name == "UNet-EfficientNetB4":
        return smp.Unet(encoder_name="efficientnet-b4", encoder_weights=None, in_channels=3, classes=1)
    else:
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

# ToTensor only, no Normalize (matches the training pipeline)
TRANSFORM = T.Compose([T.ToTensor()])


def find_ckpt(model_name, seed, ckpt_dir):
    ckpt_dir = Path(ckpt_dir)
    for base in CHECKPOINT_NAMES[model_name]:
        for suffix in ["_best.pth", "_best.pt", ".pth", ".pt"]:
            for pattern in [f"{base}_seed{seed}{suffix}", f"{base.lower()}_seed{seed}{suffix}",
                            f"{base}_{seed}{suffix}"]:
                p = ckpt_dir / pattern
                if p.exists():
                    return p
    return None


def load_state(model, ckpt_path):
    sd = torch.load(ckpt_path, map_location='cpu')
    if isinstance(sd, dict):
        for k in ['state_dict', 'model', 'model_state_dict']:
            if k in sd:
                sd = sd[k]; break
    # Strip 'module.' prefix left by DataParallel
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    return model


@torch.no_grad()
def eval_per_tile(model, img_dir, mask_dir, device):
    model.eval()
    img_dir, mask_dir = Path(img_dir), Path(mask_dir)
    img_files = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in {'.png', '.jpg', '.jpeg'})

    tp_g = np.zeros(2, dtype=np.int64)
    fp_g = np.zeros(2, dtype=np.int64)
    fn_g = np.zeros(2, dtype=np.int64)
    per_tile = []

    for i, img_path in enumerate(img_files):
        if i % 200 == 0:
            print(f"    tile {i}/{len(img_files)}", flush=True)
        try:
            img = Image.open(img_path).convert("RGB")
        except Exception as e:
            print(f"    skip {img_path.name}: {e}"); continue
        x = TRANSFORM(img).unsqueeze(0).to(device)
        pred = (torch.sigmoid(model(x)) > 0.5).long().squeeze().cpu().numpy()

        mask_path = mask_dir / img_path.name
        if not mask_path.exists():
            found = False
            for ext in ['.png', '.tif', '.jpg']:
                alt = mask_dir / (img_path.stem + ext)
                if alt.exists():
                    mask_path = alt; found = True; break
            if not found:
                continue
        try:
            mask = (np.array(Image.open(mask_path).convert("L")) > 127).astype(np.int64)
        except Exception:
            continue

        tp_c = ((pred == 1) & (mask == 1)).sum()
        fp_c = ((pred == 1) & (mask == 0)).sum()
        fn_c = ((pred == 0) & (mask == 1)).sum()
        tn_c = ((pred == 0) & (mask == 0)).sum()

        iou_cloud = tp_c / (tp_c + fp_c + fn_c) if (tp_c + fp_c + fn_c) > 0 else np.nan
        iou_bg    = tn_c / (tn_c + fp_c + fn_c) if (tn_c + fp_c + fn_c) > 0 else np.nan
        if not np.isnan(iou_cloud) and not np.isnan(iou_bg):
            miou = (iou_cloud + iou_bg) / 2
        elif not np.isnan(iou_bg):
            miou = iou_bg
        else:
            miou = np.nan

        per_tile.append({
            'tile_id': img_path.name,
            'iou_cloud': float(iou_cloud) if not np.isnan(iou_cloud) else '',
            'iou_bg':    float(iou_bg),
            'miou':      float(miou),
            'gt_cloud_pixels': int(mask.sum()),
        })

        for c in range(2):
            p_ = (pred == c); g_ = (mask == c)
            tp_g[c] += (p_ & g_).sum()
            fp_g[c] += (p_ & ~g_).sum()
            fn_g[c] += (~p_ & g_).sum()

    global_iou = tp_g / (tp_g + fp_g + fn_g + 1e-10)
    return per_tile, float(global_iou.mean()), float(global_iou[1])


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    degen_tiles = set()
    if os.path.exists(DEGEN_LIST_CSV):
        with open(DEGEN_LIST_CSV) as f:
            for row in csv.DictReader(f):
                degen_tiles.add(row['filename'])
        print(f"Loaded {len(degen_tiles)} degenerate tile IDs\n")

    all_records = []
    a3_rows = []

    for model_name in MODELS:
        for seed in SEEDS:
            print(f"\n{'='*70}\nModel: {model_name}  Seed: {seed}\n{'='*70}")
            ckpt = find_ckpt(model_name, seed, CHECKPOINT_DIR)
            if ckpt is None:
                print(f"  [MISS] checkpoint not found; verify the filename convention. Skipping.")
                continue
            print(f"  Checkpoint: {ckpt.name}")

            try:
                model = build_model(model_name).to(DEVICE)
                model = load_state(model, ckpt)
            except Exception as e:
                print(f"  [FAIL] checkpoint load failed: {e}"); continue

            per_tile, global_miou, global_iou_cloud = eval_per_tile(model, TEST_IMG_DIR, TEST_MASK_DIR, DEVICE)

            non_degen = [r for r in per_tile if r['tile_id'] not in degen_tiles]
            if non_degen:
                miou_nd = np.nanmean([r['miou'] for r in non_degen])
                iou_cloud_nd = np.nanmean([r['iou_cloud'] for r in non_degen if r['iou_cloud'] != ''])
            else:
                miou_nd = np.nan; iou_cloud_nd = np.nan

            miou_macro = np.nanmean([r['miou'] for r in per_tile])

            print(f"  test mIoU (full 1685, micro): {global_miou:.4f}")
            print(f"  test mIoU (full 1685, macro): {miou_macro:.4f}")
            print(f"  test mIoU (removing 738, macro): {miou_nd:.4f}")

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
            })

            fn = f"per_tile_{model_name.replace('+','plus').replace('-','_')}_seed{seed}.csv"
            with open(os.path.join(OUTPUT_DIR, fn), 'w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=['tile_id','iou_cloud','iou_bg','miou','gt_cloud_pixels'])
                w.writeheader()
                for r in per_tile:
                    w.writerow({k: r[k] for k in ['tile_id','iou_cloud','iou_bg','miou','gt_cloud_pixels']})

    df = pd.DataFrame(all_records)
    cols = ['model','seed','tile_id','iou_cloud','iou_bg','miou','gt_cloud_pixels']
    df = df[[c for c in cols if c in df.columns]]
    df.to_csv(os.path.join(OUTPUT_DIR, 'per_tile_iou_all.csv'), index=False)
    print(f"\n[OK] combined per-tile: per_tile_iou_all.csv  ({len(df)} rows)")

    a3_df = pd.DataFrame(a3_rows)
    a3_df.to_csv(os.path.join(OUTPUT_DIR, 'A3_per_seed.csv'), index=False)

    print("\n" + "="*70)
    print("Table A3 (3-seed mean +/- SD)")
    print("="*70)
    print(f"{'Model':<20} {'Full 1685 mIoU':<20} {'Non-degen 947 mIoU':<22} {'delta':<10}")
    a3_summary = []
    for m in MODELS:
        rows = [r for r in a3_rows if r['model'] == m]
        if len(rows) < 2:
            continue
        full = [r['test_miou_full_1685_macro'] for r in rows]
        nd   = [r['test_miou_non_degen_947_macro'] for r in rows]
        micro = [r['test_miou_full_1685_micro'] for r in rows]
        f_m, f_s = np.mean(full), np.std(full, ddof=1)
        n_m, n_s = np.nanmean(nd), np.nanstd(nd, ddof=1)
        mi_m = np.mean(micro)
        delta = n_m - f_m
        print(f"{m:<20} {f_m:.4f} +/- {f_s:.4f}   {n_m:.4f} +/- {n_s:.4f}     {delta:+.4f}")
        a3_summary.append({'model': m,
                           'test_miou_full_1685_micro_mean': mi_m,
                           'test_miou_full_1685_macro_mean': f_m,
                           'test_miou_full_1685_macro_sd': f_s,
                           'test_miou_non_degen_947_macro_mean': n_m,
                           'test_miou_non_degen_947_macro_sd': n_s,
                           'delta': delta})
    pd.DataFrame(a3_summary).to_csv(os.path.join(OUTPUT_DIR, 'A3_summary.csv'), index=False)
    print(f"\n[OK] A3 summary: A3_summary.csv")
    print(f"[OK] All done. Output directory: {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
