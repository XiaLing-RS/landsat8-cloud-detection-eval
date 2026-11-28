"""
L8 Biome per-tile GT mask statistics (aligned with the SPARCS / 38-Cloud algorithm)
==========================================================================
Uses 4-connectivity (scipy default, matching the SPARCS / 38-Cloud
dataset_distribution_comparison.csv). The coverage CSV has 6 region columns, with a header
aligned to the official dataset_distribution_comparison.csv (for concatenation into a unified
three-dataset table):
        num_cloud_regions
        mean_region_size    (per-tile simple mean of region sizes)
        max_region_size
        has_small_clouds    (count of regions with region_size < 1000)
        has_medium_clouds   (count in [1000, 10000))
        has_large_clouds    (count with size >= 10000)
The print block also reports two official-style metrics:
        - Method A' cloudy mean_region_size (aligned with SPARCS 1,490 / 38-Cloud 39,541)
        - Small:large ratio  (aligned with SPARCS 484:1 / 38-Cloud 76:1)
Per-biome breakdown also reports (mean_region_size, small:large ratio).

Thresholds (back-derived from dataset_distribution_comparison.csv):
  Small: region_size < 1,000 px
  Large: region_size >= 10,000 px

Stratum thresholds (aligned with Section 5.3 Table 3 / Figure 7):
  Clear (0) / Low (<0.33) / Medium (<0.66) / High (>=0.66)

Kaggle setup:
  Add Data: anonymous/l8-new + anonymous/l8-pro
  Accelerator: CPU is sufficient (no model inference)
  Estimated: 26,829 tiles x ~5ms = 2-3 minutes
"""

import os, re, time
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

# CONFIG
L8_NEW_MASK = "/kaggle/input/datasets/anonymous/l8-new/masks/test"
L8_OLD_MASK = "/kaggle/input/datasets/anonymous/l8-pro/masks/test"
OUTPUT_DIR = "/kaggle/working"
os.makedirs(OUTPUT_DIR, exist_ok=True)

IMG_SIZE = 384                      # Aligned with the diagnostic pipeline
SMALL_THRESHOLD_PX = 1000           # region_size < 1000 = small
LARGE_THRESHOLD_PX = 10000          # region_size >= 10000 = large

# Foga 8 biomes × 12 scenes = 96 scenes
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


def stratum_of(cloud_ratio):
    """Aligned with paper Section 5.3 Table 3 / Figure 7(a) (thresholds 0.33/0.66)."""
    if cloud_ratio == 0:       return 'Clear'
    if cloud_ratio < 0.33:     return 'Low'
    if cloud_ratio < 0.66:     return 'Medium'
    return 'High'


# Collect all L8 tiles
print(f"Enumerating L8 Biome tiles...", flush=True)
entries = []
for subset_name, mask_dir in [('new', L8_NEW_MASK), ('old', L8_OLD_MASK)]:
    if not os.path.exists(mask_dir):
        print(f"  [SKIP] {subset_name}: {mask_dir} does not exist", flush=True); continue
    for fn in sorted(os.listdir(mask_dir)):
        if not fn.endswith('.png'): continue
        m = re.search(r'(LC\d{14}LGN\d{2})', fn)
        if not m: continue
        scene_id = m.group(1)
        biome = SCENE_TO_BIOME.get(scene_id, 'Unknown')
        entries.append((subset_name, f'{mask_dir}/{fn}', fn, scene_id, biome))

print(f"  Total: {len(entries)} tiles", flush=True)
biome_counts = pd.Series([e[4] for e in entries]).value_counts()
for b, ct in biome_counts.items():
    print(f"    {b}: {ct}", flush=True)


# Sanity checks
sample_mask = np.array(Image.open(entries[0][1]).convert('L'))
print(f"\nSanity check: {entries[0][2]}", flush=True)
print(f"  mask unique values: {np.unique(sample_mask)}", flush=True)
print(f"  threshold >127 gives cloud_ratio = {(sample_mask>127).mean():.3f}", flush=True)

n_unknown = sum(1 for e in entries if e[4] == 'Unknown')
if n_unknown > 0:
    print(f"  [WARN] {n_unknown} tiles: scene_id did not match a FOGA biome", flush=True)

EXPECTED_TILES = 26829
if len(entries) != EXPECTED_TILES:
    print(f"  [WARN] expected {EXPECTED_TILES} tiles, got {len(entries)} "
          f"(diff = {len(entries) - EXPECTED_TILES})", flush=True)
else:
    print(f"  [OK] tile count {len(entries)} matches the diagnostic pipeline", flush=True)


# Loop: per-tile coverage + region analysis (4-conn, aligned with the official CSV)
print(f"\nProcessing {len(entries)} masks (resize->{IMG_SIZE}×{IMG_SIZE}, 4-connectivity, "
      f"small<{SMALL_THRESHOLD_PX}, large>={LARGE_THRESHOLD_PX})...", flush=True)
t0 = time.time()

coverage_rows = []
region_rows = []

for i, (subset, mp, fn, scene_id, biome) in enumerate(entries):
    if i > 0 and i % 5000 == 0:
        print(f"  {i}/{len(entries)}  [{time.time()-t0:.0f}s]", flush=True)
    msk_pil = Image.open(mp).convert('L')
    if IMG_SIZE:
        msk_pil = msk_pil.resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
    m = (np.array(msk_pil) > 127)
    total = int(m.size)
    cloud_px = int(m.sum())
    ratio = cloud_px / total

    # 4-connectivity (scipy default, aligned with the SPARCS / 38-Cloud official CSVs)
    if cloud_px > 0:
        labels, n_comp = ndimage.label(m)   # default 4-conn
        sizes = np.bincount(labels.ravel())[1:]  # exclude background
        mean_size = float(sizes.mean())
        max_size = int(sizes.max())
        n_small  = int((sizes <  SMALL_THRESHOLD_PX).sum())
        n_large  = int((sizes >= LARGE_THRESHOLD_PX).sum())
        n_medium = int(((sizes >= SMALL_THRESHOLD_PX) & (sizes < LARGE_THRESHOLD_PX)).sum())
        # per-region long
        for rid, sz in enumerate(sizes, start=1):
            region_rows.append({
                'filename': fn, 'scene_id': scene_id, 'biome': biome,
                'region_id': rid, 'region_size_px': int(sz),
            })
    else:
        n_comp = 0; mean_size = 0.0; max_size = 0
        n_small = 0; n_medium = 0; n_large = 0

    coverage_rows.append({
        'filename': fn, 'subset': subset, 'scene_id': scene_id, 'biome': biome,
        'cloud_pixels': cloud_px, 'total_pixels': total,
        'cloud_ratio': ratio, 'stratum': stratum_of(ratio),
        'num_cloud_regions': int(n_comp),
        'mean_region_size': mean_size,
        'max_region_size': max_size,
        'has_small_clouds': n_small,
        'has_medium_clouds': n_medium,
        'has_large_clouds': n_large,
    })

print(f"  [OK] done [{time.time()-t0:.0f}s]", flush=True)


# Save CSV
df_cov = pd.DataFrame(coverage_rows)
df_cov.to_csv(f'{OUTPUT_DIR}/l8_per_tile_cloud_coverage.csv', index=False)
print(f"\n[OK] l8_per_tile_cloud_coverage.csv: {len(df_cov)} rows, "
      f"{os.path.getsize(f'{OUTPUT_DIR}/l8_per_tile_cloud_coverage.csv')/1024:.0f} KB", flush=True)

df_reg = pd.DataFrame(region_rows)
df_reg.to_csv(f'{OUTPUT_DIR}/l8_per_tile_region_size.csv', index=False)
print(f"[OK] l8_per_tile_region_size.csv: {len(df_reg)} rows, "
      f"{os.path.getsize(f'{OUTPUT_DIR}/l8_per_tile_region_size.csv')/1024/1024:.1f} MB", flush=True)


# Official-aligned metrics (same algorithm as dataset_distribution_comparison.csv)
print(f"\n{'='*70}\nOfficial-aligned metrics (same method as SPARCS 1,490 / 38-Cloud 39,541)\n{'='*70}", flush=True)

# Method A' cloudy: per-tile mean_region_size, simple mean across cloudy tiles only
cloudy = df_cov[df_cov.cloud_pixels > 0]
mean_A_prime = cloudy.mean_region_size.mean()
median_A_prime = cloudy.mean_region_size.median()
print(f"\nMean cloud region size (Method A\' cloudy tiles, simple mean):", flush=True)
print(f"  L8 Biome:  {mean_A_prime:>10,.1f} px  (median {median_A_prime:>7,.1f} px, n={len(cloudy)} cloudy tiles)", flush=True)
print(f"  Reference: SPARCS 1,490 px  (n=75 cloudy tiles)", flush=True)
print(f"        38-Cloud 39,541 px  (n=4,840 cloudy tiles)", flush=True)

# Small:large ratio (summed across the whole dataset)
total_small = int(df_cov.has_small_clouds.sum())
total_large = int(df_cov.has_large_clouds.sum())
total_medium = int(df_cov.has_medium_clouds.sum())
total_regions = int(df_cov.num_cloud_regions.sum())
ratio = total_small / total_large if total_large else float('inf')
print(f"\nSmall:large ratio (all regions, small<{SMALL_THRESHOLD_PX}, large>={LARGE_THRESHOLD_PX}):", flush=True)
print(f"  L8 Biome:  {total_small:>10,} : {total_large:>6,} = {ratio:>6.1f} : 1", flush=True)
print(f"    (small {total_small:,} + medium {total_medium:,} + large {total_large:,} = {total_regions:,} regions)", flush=True)
print(f"  Reference: SPARCS   484 : 1", flush=True)
print(f"        38-Cloud  76 : 1", flush=True)

# 4-conn total_regions should be larger than 8-conn (diagonal neighbours split apart)
print(f"\n[Reference: 8-conn was 951,957 regions; 4-conn should be higher (diagonals split)]", flush=True)


# Stratum + Biome × Stratum
print(f"\n{'='*70}\nStratum distribution + biome crosstab\n{'='*70}", flush=True)
print(f"cloud_ratio: median={df_cov.cloud_ratio.median():.3f}  mean={df_cov.cloud_ratio.mean():.3f}", flush=True)
for s in ['Clear','Low','Medium','High']:
    ct = (df_cov.stratum == s).sum()
    print(f"  {s:6s}: {ct:>6,} ({ct/len(df_cov)*100:5.1f}%)", flush=True)

print(f"\nBiome × Stratum:", flush=True)
print(pd.crosstab(df_cov.biome, df_cov.stratum, margins=True).to_string(), flush=True)


# Per-biome Method A' + small:large
print(f"\n{'='*70}\nPer-biome: mean_region_size (Method A') + small:large ratio\n{'='*70}", flush=True)
print(f"{'biome':<15s} {'n_cloudy':>10s} {'mean_A_prime':>14s} "
      f"{'n_regions':>12s} {'small':>8s} {'medium':>8s} {'large':>7s} {'s:l ratio':>11s}", flush=True)
for b in ['Barren','Forest','Grass_Crops','Shrubland','Snow_Ice','Urban','Water','Wetlands']:
    sub = df_cov[df_cov.biome == b]
    sub_cloudy = sub[sub.cloud_pixels > 0]
    ma = sub_cloudy.mean_region_size.mean() if len(sub_cloudy) else 0
    ns = int(sub.has_small_clouds.sum())
    nm = int(sub.has_medium_clouds.sum())
    nl = int(sub.has_large_clouds.sum())
    nr = int(sub.num_cloud_regions.sum())
    r = ns / nl if nl else float('inf')
    print(f"{b:<15s} {len(sub_cloudy):>10,} {ma:>14,.1f} "
          f"{nr:>12,} {ns:>8,} {nm:>8,} {nl:>7,} {r:>9.1f}:1", flush=True)


# ============================================================
print(f"\n{'='*70}\n[OK] complete. Outputs:", flush=True)
for f in sorted(os.listdir(OUTPUT_DIR)):
    if f.startswith('l8_per_tile'):
        sz = os.path.getsize(f'{OUTPUT_DIR}/{f}')
        s = f"{sz/1024/1024:.1f} MB" if sz > 1024*1024 else f"{sz/1024:.0f} KB"
        print(f"   {f}  ({s})", flush=True)

print(f"\nKey reported numbers (directly citable):", flush=True)
print(f"  L8 mean_region_size (A' cloudy): {mean_A_prime:.1f} px", flush=True)
print(f"  L8 small:large ratio:            {ratio:.1f} : 1", flush=True)
print(f"  -> directly comparable to SPARCS (1,490 px, 484:1) and 38-Cloud (39,541 px, 76:1)", flush=True)
