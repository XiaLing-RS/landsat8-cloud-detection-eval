"""
Verify §4.1 KS statistics and mean cloud coverage claims
=========================================================

This script reproduces the 6 numbers reported in manuscript §4.1:

  1. Cleaned Train mean cloud coverage    = 0.46
  2. Cleaned Val mean cloud coverage      = 0.44
  3. Test all mean cloud coverage         = 0.31
  4. Test non-degenerate (947) mean       = 0.55
  5. KS(cleaned Train+Val vs Test all)    = 0.31
  6. KS(cleaned Train+Val vs Test-947)    = 0.13

using a single archived file: per_tile_cloud_coverage.csv

Usage:
    python3 verify_ks_and_means.py

Dependencies:
    pandas, scipy
"""

import pandas as pd
from scipy import stats

CSV = 'per_tile_cloud_coverage.csv'

df = pd.read_csv(CSV)
print(f"Loaded {len(df)} tiles from {CSV}\n")

# Extract the four groups needed
train_cleaned  = df[(df.split == 'train') & (~df.is_cleaned_out)]['cloud_ratio'].values
val_cleaned    = df[(df.split == 'val')   & (~df.is_cleaned_out)]['cloud_ratio'].values
tv_cleaned     = df[df.split.isin(['train','val']) & (~df.is_cleaned_out)]['cloud_ratio'].values
test_all       = df[df.split == 'test']['cloud_ratio'].values
test_non_degen = df[(df.split == 'test') & (~df.is_degenerate)]['cloud_ratio'].values

print("="*68)
print("Mean cloud coverage (manuscript §4.1)")
print("="*68)
print(f"  Cleaned Train  (n = {len(train_cleaned):4d}):  {train_cleaned.mean():.4f}   [claim: 0.46]")
print(f"  Cleaned Val    (n = {len(val_cleaned):4d}):  {val_cleaned.mean():.4f}   [claim: 0.44]")
print(f"  Test all       (n = {len(test_all):4d}):  {test_all.mean():.4f}   [claim: 0.31]")
print(f"  Test 947 nd    (n = {len(test_non_degen):4d}):  {test_non_degen.mean():.4f}   [claim: 0.55]")

print()
print("="*68)
print("Kolmogorov-Smirnov statistic (manuscript §4.1)")
print("="*68)
ks_before = stats.ks_2samp(tv_cleaned, test_all)
ks_after  = stats.ks_2samp(tv_cleaned, test_non_degen)
print(f"  KS(cleaned Train+Val vs Test all)         = {ks_before.statistic:.4f}, p = {ks_before.pvalue:.2e}   [claim: 0.31, p < 10^-5]")
print(f"  KS(cleaned Train+Val vs Test-947 non-deg) = {ks_after.statistic:.4f}, p = {ks_after.pvalue:.2e}   [claim: 0.13]")

print()
print("="*68)
print("Verification")
print("="*68)
tolerances = [
    ("Train mean",            train_cleaned.mean(),  0.46, 0.005),
    ("Val mean",              val_cleaned.mean(),    0.44, 0.005),
    ("Test all mean",         test_all.mean(),       0.31, 0.005),
    ("Test 947 mean",         test_non_degen.mean(), 0.55, 0.005),
    ("KS before removal",     ks_before.statistic,   0.31, 0.005),
    ("KS after removal",      ks_after.statistic,    0.13, 0.005),
]
all_pass = True
for name, computed, claimed, tol in tolerances:
    ok = abs(computed - claimed) < tol
    mark = 'OK ' if ok else 'FAIL'
    print(f"  [{mark}] {name:22s} computed = {computed:.4f} | claim = {claimed:.4f} | diff = {abs(computed - claimed):.4f}")
    all_pass = all_pass and ok

print()
if all_pass:
    print("*** All 6 manuscript claims reproduced within tolerance 0.005 ***")
else:
    print("!!! Some values fall outside tolerance -- please investigate")
