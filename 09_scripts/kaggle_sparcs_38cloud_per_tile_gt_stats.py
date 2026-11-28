"""
SPARCS + 38-Cloud per-tile GT stats
==========================================================================
Completes the L8 per-tile GT-stats algorithm so the three datasets are fully comparable:
  - 4-connectivity (scipy default)
  - Small: <1,000 px  |  Large: >=10,000 px
  - Method A' (cloudy tiles: per-tile mean_region_size, simple mean)
  - Stratum: 0.33 / 0.66 (aligned with Section 5.3)

Sanity check (critical):
  - SPARCS 4-conn should reproduce the values in dataset_distribution_comparison.csv:
    num_cloud_regions total (18,096) + s:l ratio (484:1) + mean_A' (1,490 px)
  - Exact reproduction confirms that the SPARCS / 38-Cloud official CSVs use 4-conn
  - Otherwise, the connectivity may not be 4-conn (retry with 8-conn)

38-Cloud path notes:
  - Kaggle anonymous/data-cloud contains only the test set (1,685 tiles),
    not the full dataset (6,145).
  - The official 76:1 / 39,541 are computed over the full dataset;
    the script warns if the numbers differ (subset difference, not algorithm difference).

Kaggle setup:
  Add Data: anonymous/two-png + anonymous/data-cloud
  Accelerator: CPU is sufficient
  Time: SPARCS ~1s + 38-Cloud test ~30s = ~30s
"""

import os, re, time
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

# CONFIG
SPARCS_MASK   = "/kaggle/input/datasets/anonymous/two-png/masks/masks/test"
CLOUD38_MASK  = "/kaggle/input/datasets/anonymous/data-cloud/masks/test"
OUTPUT_DIR    = "/kaggle/working"
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = 384
SMALL_THRESHOLD_PX = 1000
LARGE_THRESHOLD_PX = 10000

# Official reference numbers (used for the sanity check)
OFFICIAL = {
    'SPARCS':   {'n_tiles': 78,   'n_cloudy': 75,   'n_regions': 18_096,  'small': 17_901,  'large': 37,    's_l_ratio': 484,   'mean_A': 1_490},
    '38-Cloud': {'n_tiles': 6_145,'n_cloudy': 4_840,'n_regions': 312_095, 'small': 300_670, 'large': 3_957, 's_l_ratio': 76,    'mean_A': 39_541},
}


def stratum_of(cloud_ratio):
    if cloud_ratio == 0:       return 'Clear'
    if cloud_ratio < 0.33:     return 'Low'
    if cloud_ratio < 0.66:     return 'Medium'
    return 'High'


def process_dataset(name, mask_dir):
    """Return (coverage_df, region_df) with 4-conn analysis."""
    if not os.path.exists(mask_dir):
        print(f"[SKIP] {name}: {mask_dir} does not exist", flush=True)
        return None, None
    tiles = sorted([f for f in os.listdir(mask_dir) if f.endswith('.png')])
    print(f"\n{'='*70}\n[{name}] processing {len(tiles)} masks (4-conn, resize->{IMG_SIZE}×{IMG_SIZE})\n{'='*70}", flush=True)
    
    if len(tiles) == 0: return None, None
    
    # Sanity check: values in the first mask
    sample = np.array(Image.open(f'{mask_dir}/{tiles[0]}').convert('L'))
    print(f"  Sample {tiles[0]}: unique={np.unique(sample)}, "
          f"cloud_ratio(>127)={(sample>127).mean():.3f}", flush=True)
    
    t0 = time.time()
    cov_rows, reg_rows = [], []
    
    for i, fn in enumerate(tiles):
        if i > 0 and i % 1000 == 0:
            print(f"  {i}/{len(tiles)}  [{time.time()-t0:.0f}s]", flush=True)
        msk = Image.open(f'{mask_dir}/{fn}').convert('L')
        if IMG_SIZE:
            msk = msk.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
        m = (np.array(msk) > 127)
        total = int(m.size); cloud_px = int(m.sum())
        ratio = cloud_px / total
        
        if cloud_px > 0:
            labels, n_comp = ndimage.label(m)   # 4-conn default
            sizes = np.bincount(labels.ravel())[1:]
            mean_size = float(sizes.mean())
            max_size = int(sizes.max())
            n_small  = int((sizes < SMALL_THRESHOLD_PX).sum())
            n_large  = int((sizes >= LARGE_THRESHOLD_PX).sum())
            n_medium = int(((sizes >= SMALL_THRESHOLD_PX) & (sizes < LARGE_THRESHOLD_PX)).sum())
            for rid, sz in enumerate(sizes, start=1):
                reg_rows.append({
                    'filename': fn, 'region_id': rid, 'region_size_px': int(sz),
                })
        else:
            n_comp = 0; mean_size = 0.0; max_size = 0
            n_small = 0; n_medium = 0; n_large = 0
        
        cov_rows.append({
            'filename': fn,
            'cloud_pixels': cloud_px, 'total_pixels': total,
            'cloud_ratio': ratio, 'stratum': stratum_of(ratio),
            'num_cloud_regions': int(n_comp),
            'mean_region_size': mean_size,
            'max_region_size': max_size,
            'has_small_clouds': n_small,
            'has_medium_clouds': n_medium,
            'has_large_clouds': n_large,
        })
    
    df_cov = pd.DataFrame(cov_rows)
    df_reg = pd.DataFrame(reg_rows)
    print(f"  [OK] done [{time.time()-t0:.0f}s]", flush=True)
    return df_cov, df_reg


def print_summary(name, df_cov, df_reg):
    """Print key metrics and compare against the official numbers."""
    n_tiles = len(df_cov)
    n_cloudy = int((df_cov.cloud_pixels > 0).sum())
    n_regions = int(df_cov.num_cloud_regions.sum())
    n_small = int(df_cov.has_small_clouds.sum())
    n_medium = int(df_cov.has_medium_clouds.sum())
    n_large = int(df_cov.has_large_clouds.sum())
    ratio = n_small / n_large if n_large else float('inf')
    mean_A = df_cov[df_cov.cloud_pixels > 0].mean_region_size.mean()
    
    print(f"\n{'-'*70}\n[{name}] key metrics (4-conn, aligned with the L8 algorithm)\n{'-'*70}", flush=True)
    print(f"  n_tiles:      {n_tiles:>10,}", flush=True)
    print(f"  n_cloudy:     {n_cloudy:>10,}", flush=True)
    print(f"  n_regions:    {n_regions:>10,}", flush=True)
    print(f"  n_small:      {n_small:>10,}  (<{SMALL_THRESHOLD_PX} px)", flush=True)
    print(f"  n_medium:     {n_medium:>10,}  ([{SMALL_THRESHOLD_PX}, {LARGE_THRESHOLD_PX}) px)", flush=True)
    print(f"  n_large:      {n_large:>10,}  (>={LARGE_THRESHOLD_PX} px)", flush=True)
    print(f"  s:l ratio:    {ratio:>10.1f} : 1", flush=True)
    print(f"  mean_A' (cloudy tiles simple mean of per-tile mean_region_size): {mean_A:>10,.1f} px", flush=True)
    
    # Compare against the official numbers
    if name in OFFICIAL:
        o = OFFICIAL[name]
        print(f"\n  Comparison against official dataset_distribution_comparison.csv:", flush=True)
        print(f"    {'metric':<20s} {'ours':>12s}   {'official':>12s}   {'diff':>10s}", flush=True)
        for key, label in [('n_tiles','n_tiles'), ('n_cloudy','n_cloudy'),
                           ('n_regions','n_regions'), ('small','n_small'),
                           ('large','n_large'), ('s_l_ratio','s:l ratio'),
                           ('mean_A','mean_A')]:
            ours_map = {'n_tiles':n_tiles, 'n_cloudy':n_cloudy, 'n_regions':n_regions,
                        'small':n_small, 'large':n_large, 's_l_ratio':ratio, 'mean_A':mean_A}
            ours = ours_map[key]
            off = o[key]
            diff = ours - off
            match = "[OK]" if abs(diff) < max(1, abs(off) * 0.005) else "[X]"
            print(f"    {label:<20s} {ours:>12,.1f}   {off:>12,}   {diff:>+10,.0f}  {match}", flush=True)
        
        # Verdict
        if abs(n_regions - o['n_regions']) < max(10, o['n_regions'] * 0.005):
            print(f"\n  [OK] {name} 4-conn reproduces the official numbers; the official CSV also uses 4-connectivity", flush=True)
        else:
            print(f"\n  [WARN] {name} 4-conn did not reproduce the official n_regions ({n_regions} vs {o['n_regions']}, diff {n_regions - o['n_regions']:+,d})", flush=True)
            print(f"     possible causes: (1) official uses 8-conn (diff would be negative, fewer 8-conn regions)", flush=True)
            print(f"              (2) different sample set (e.g. 38-Cloud official uses full 6,145; here only test {n_tiles})", flush=True)
            print(f"              (3) resize difference (if official uses native resolution rather than 384x384)", flush=True)


# Run SPARCS
sparcs_cov, sparcs_reg = process_dataset('SPARCS', SPARCS_MASK)
if sparcs_cov is not None:
    sparcs_cov.to_csv(f'{OUTPUT_DIR}/sparcs_per_tile_cloud_coverage.csv', index=False)
    sparcs_reg.to_csv(f'{OUTPUT_DIR}/sparcs_per_tile_region_size.csv', index=False)
    print_summary('SPARCS', sparcs_cov, sparcs_reg)

# Run 38-Cloud test set
cloud38_cov, cloud38_reg = process_dataset('38-Cloud', CLOUD38_MASK)
if cloud38_cov is not None:
    cloud38_cov.to_csv(f'{OUTPUT_DIR}/cloud38_per_tile_cloud_coverage.csv', index=False)
    cloud38_reg.to_csv(f'{OUTPUT_DIR}/cloud38_per_tile_region_size.csv', index=False)
    print_summary('38-Cloud', cloud38_cov, cloud38_reg)


# Output file list
print(f"\n{'='*70}\n[OK] complete. Outputs:\n{'='*70}", flush=True)
for f in sorted(os.listdir(OUTPUT_DIR)):
    if 'per_tile' in f and ('sparcs' in f or 'cloud38' in f):
        sz = os.path.getsize(f'{OUTPUT_DIR}/{f}')
        s = f"{sz/1024/1024:.1f} MB" if sz > 1024*1024 else f"{sz/1024:.0f} KB"
        print(f"   {f}  ({s})", flush=True)

print(f"\nNext steps:", flush=True)
print(f"  1. If SPARCS n_regions ~= 18,096 (diff <1%): confirms the official CSV uses 4-conn", flush=True)
print(f"  2. Combine with the L8 CSV to populate the unified three-dataset table for Section 5.3 Table 3 / Figure 7 (b)", flush=True)
print(f"  3. Section 4.1 data-distribution comparison can cite the three 4-conn aligned numbers", flush=True)
