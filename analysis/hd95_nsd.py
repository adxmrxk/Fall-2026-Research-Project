"""HD95 and NSD (2 mm) for the single-box run on the 35 tuning scans.

Inputs:
  single_masks\<case>\z*.npy                     saved masks (transposed vs NIfTI)
  tuning35_scans\labelsTr\<case>.nii.gz          ground-truth labels, gives voxel spacing (mm)
Output:
  single_masks\metrics_single_35.csv

Ground truth = label 1 (pancreas only). Label 2 (tumor) is excluded.
Surface distances are computed with plain numpy (no scipy), by brute force
between surface voxels, so the script does not depend on scipy.
"""
import csv
import glob
import os
import re

import nibabel as nib
import numpy as np

ROOT = r"C:\Users\AdamR\Desktop\Fall 2026 Research"
MASKS = os.path.join(ROOT, "single_masks")
LABELS = os.path.join(ROOT, "tuning35_scans", "labelsTr")
OUT = os.path.join(MASKS, "metrics_single_35.csv")
NSD_TOL_MM = 2.0


def surface(mask):
    """Boundary voxels of a binary 3D mask (6-connected erosion)."""
    inner = mask.copy()
    inner[0, :, :] = False
    inner[-1, :, :] = False
    inner[:, 0, :] = False
    inner[:, -1, :] = False
    inner[:, :, 0] = False
    inner[:, :, -1] = False
    er = np.zeros_like(mask)
    er[1:-1, 1:-1, 1:-1] = (
        mask[1:-1, 1:-1, 1:-1]
        & mask[:-2, 1:-1, 1:-1] & mask[2:, 1:-1, 1:-1]
        & mask[1:-1, :-2, 1:-1] & mask[1:-1, 2:, 1:-1]
        & mask[1:-1, 1:-1, :-2] & mask[1:-1, 1:-1, 2:]
    )
    return mask & ~er


def min_dist(src_pts, dst_pts, spacing):
    """For each point in src_pts, distance (mm) to nearest point in dst_pts."""
    sp = np.asarray(spacing, dtype=np.float64)
    out = np.empty(len(src_pts), dtype=np.float64)
    chunk = 2000
    for i in range(0, len(src_pts), chunk):
        d = (src_pts[i:i + chunk, None, :] - dst_pts[None, :, :]) * sp
        out[i:i + chunk] = np.sqrt((d * d).sum(axis=2)).min(axis=1)
    return out


def load_pred(case, gt_shape):
    pred = np.zeros(gt_shape, dtype=bool)
    for f in glob.glob(os.path.join(MASKS, case, "z*.npy")):
        z = int(re.search(r"z(\d+)\.npy", f).group(1))
        m = np.load(f).astype(bool)
        # saved transposed relative to the NIfTI array (see earlier centroid check)
        pred[:, :, z] = m.T
    return pred


def score_case(case):
    img = nib.load(os.path.join(LABELS, case + ".nii.gz"))
    gt = np.asanyarray(img.dataobj) == 1  # label 1 = pancreas only (2 = tumor, excluded)
    spacing = img.header.get_zooms()[:3]
    pred = load_pred(case, gt.shape)

    # Dice over pancreas slices only (same rule as the run)
    pan = np.where(gt.any(axis=(0, 1)))[0]
    p_sl = pred[:, :, pan]
    g_sl = gt[:, :, pan]
    dice = 2 * np.logical_and(p_sl, g_sl).sum() / (p_sl.sum() + g_sl.sum())

    # Surface distances in mm
    sp = np.argwhere(surface(pred))
    sg = np.argwhere(surface(gt))
    if len(sp) == 0 or len(sg) == 0:
        return dice, np.nan, np.nan, spacing
    d_pred_to_gt = min_dist(sp, sg, spacing)
    d_gt_to_pred = min_dist(sg, sp, spacing)
    allv = np.concatenate([d_pred_to_gt, d_gt_to_pred])
    hd95 = np.percentile(allv, 95)
    nsd = np.mean(allv <= NSD_TOL_MM)
    return dice, hd95, nsd, spacing


def main():
    cases = sorted(os.path.basename(p) for p in glob.glob(os.path.join(MASKS, "pancreas_*")))
    rows = []
    for case in cases:
        dice, hd95, nsd, sp = score_case(case)
        rows.append((case, round(dice, 4), round(hd95, 2), round(nsd, 4), "x".join(f"{s:.2f}" for s in sp)))
        print(case, round(dice, 4), round(hd95, 2), round(nsd, 4), flush=True)

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["case", "volume_dice_recomputed", "hd95_mm", "nsd_2mm", "spacing_mm"])
        w.writerows(rows)

    hd = [r[2] for r in rows if not np.isnan(r[2])]
    ns = [r[3] for r in rows if not np.isnan(r[3])]
    print("\nscans:", len(rows))
    print("HD95 mean %.2f mm, median %.2f mm" % (np.mean(hd), np.median(hd)))
    print("NSD 2mm mean %.4f, median %.4f" % (np.mean(ns), np.median(ns)))
    print("wrote", OUT, flush=True)


if __name__ == "__main__":
    main()
