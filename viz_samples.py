# viz_samples.py
# Quick visual panels from CPDataset batches -> Viz/<idx>_panel.png
# Rows:
#   1) person image | image with human mask overlay | pose heatmap (fused)
#   2) cloth | cloth with mask overlay | upper-cloth crop (im_c)
#   3) cloth_mask | shape | head (for reference)
#
# Usage (PowerShell):
#   python viz_samples.py `
#     --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\male" `
#     --data_list "train_pairs_male.txt" `
#     --stage GMM `
#     --num_samples 6 `
#     --out "Viz" -j 0

import os, os.path as osp
import argparse
import torch
import torchvision.utils as vutils
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np

from cp_dataset import CPDataset, CPDataLoader

def _to_disp01(t):
    """Map normalized tensor [-1,1] or [0,1] to [0,1] for display."""
    if t.min() < 0.0:
        return (t.clamp(-1,1) + 1) * 0.5
    return t.clamp(0,1)

def _overlay_mask_rgb(rgb, mask01, alpha=0.5):
    """Overlay a binary mask onto an RGB image (both tensors), red tint."""
    rgb01 = _to_disp01(rgb)
    if mask01.dim() == 2:
        mask01 = mask01.unsqueeze(0)
    if mask01.size(0) == 1:
        mask01 = mask01.repeat(3,1,1)
    tint = torch.zeros_like(rgb01)
    tint[0] = 1.0  # red
    out = rgb01*(1-alpha*mask01) + tint*(alpha*mask01)
    return out.clamp(0,1)

def _fuse_pose_heatmap(pose_map):
    """Make a single-channel heatmap from N pose channels."""
    if pose_map.numel() == 0:
        return torch.zeros(1, 256, 192)
    # simple max over channels
    fused = pose_map.max(dim=0, keepdim=True)[0]
    return fused.clamp(0,1)

def save_panel(idx, sample, out_dir):
    im        = sample['image']           # (3,H,W) in [-1,1]
    c         = sample['cloth']           # (3,H,W)
    cm        = sample['cloth_mask']      # (1,H,W) in {0,1}
    im_c      = sample['parse_cloth']     # (3,H,W) (upper cloth composed)
    shape     = sample['shape']           # (3,H,W) after our RGB-conversion
    im_h      = sample['head']            # (3,H,W) preserved head
    pose_map  = sample['agnostic'][3+3:]  # agnostic = [shape(3), head(3), pose(~18)]
    # NOTE: If your 'shape' is 1ch in your current code, adjust indexing to pose_map = sample['agnostic'][22-18:]
    # but in our latest cp_dataset we converted shape to 3ch, head is 3ch → pose starts at channel 6.

    # fallbacks if channel layout differs
    if pose_map.dim() != 3 or pose_map.size(0) < 2:
        # try the recorded pose_image
        pose_img = sample.get('pose_image', None)
        if pose_img is not None:
            fused_pose = pose_img
        else:
            fused_pose = torch.zeros(1, im.size(1), im.size(2))
    else:
        fused_pose = _fuse_pose_heatmap(pose_map)

    # overlays
    im_human_overlay = _overlay_mask_rgb(im, sample['shape_ori'].mean(0, keepdim=True), alpha=0.35) \
                       if 'shape_ori' in sample else _to_disp01(im)
    cloth_overlay    = _overlay_mask_rgb(c, cm, alpha=0.5)

    # ensure 3ch for grid
    def g3(x):
        x01 = _to_disp01(x)
        return x01 if x01.size(0)==3 else x01.repeat(3,1,1)

    row1 = torch.stack([
        g3(im),
        g3(im_human_overlay),
        g3(fused_pose),
    ], dim=0)
    row2 = torch.stack([
        g3(c),
        g3(cloth_overlay),
        g3(im_c),
    ], dim=0)
    row3 = torch.stack([
        g3(cm),
        g3(shape),
        g3(im_h),
    ], dim=0)

    panel = torch.cat([row1, row2, row3], dim=0)  # 9 tiles
    # make a nice 3x3 grid
    grid = vutils.make_grid(panel, nrow=3, padding=4)

    os.makedirs(out_dir, exist_ok=True)
    out_path = osp.join(out_dir, f"{idx:04d}_panel.png")
    vutils.save_image(grid, out_path)
    return out_path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--data_list", required=True)
    ap.add_argument("--stage", default="GMM", choices=["GMM","TOM"])
    ap.add_argument("--datamode", default="train")
    ap.add_argument("--fine_width", type=int, default=192)
    ap.add_argument("--fine_height", type=int, default=256)
    ap.add_argument("--radius", type=int, default=5)
    ap.add_argument("--num_samples", "-n", type=int, default=6)
    ap.add_argument("--out", default="Viz")
    ap.add_argument("-j", "--workers", type=int, default=0)
    ap.add_argument("-b", "--batch_size", type=int, default=1)
    args = ap.parse_args()

    # Build opts object compatible with CPDataset
    class O:
        pass
    opt = O()
    opt.dataroot    = args.dataroot
    opt.datamode    = args.datamode
    opt.stage       = args.stage
    opt.data_list   = args.data_list
    opt.fine_width  = args.fine_width
    opt.fine_height = args.fine_height
    opt.radius      = args.radius
    opt.shuffle     = False
    opt.batch_size  = args.batch_size
    opt.workers     = args.workers
    opt.cloth_dir   = None
    opt.cloth_mask_dir = None

    ds = CPDataset(opt)
    # iterate samples directly (avoid mp pickling on Windows)
    N = min(args.num_samples, len(ds))
    paths = []
    for i in range(N):
        sample = ds[i]
        outp = save_panel(i, sample, args.out)
        paths.append(outp)
        print(f"[viz] saved {outp}")

    print(f"Done. Saved {len(paths)} panels to {osp.abspath(args.out)}")

if __name__ == "__main__":
    main()
