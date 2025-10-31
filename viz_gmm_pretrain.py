# coding: utf-8
import os
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

from cp_dataset import CPDataset, CPDataLoader
from networks import GMM, TpsGridGen  # TpsGridGen is defined in networks.py


# ---------- helpers ----------
def to_uint8_img(t):
    """[-1,1] or [0,1] tensor [C,H,W] -> PIL Image (RGB/L)."""
    t = t.detach().cpu()
    if t.dim() == 3 and t.size(0) in (1, 3):
        # guess range
        if t.min().item() < 0.0:
            t = (t + 1.0) * 0.5
        t = t.clamp(0, 1)
        if t.size(0) == 1:
            arr = (t[0].numpy() * 255.0).round().astype(np.uint8)
            return Image.fromarray(arr, mode='L')
        else:
            arr = (t.permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
            return Image.fromarray(arr, mode='RGB')
    raise ValueError(f"Unexpected tensor shape for image: {tuple(t.size())}")


def tile_row(images, pad=2, pad_color=(30, 30, 30)):
    """List[PIL] -> PIL single row."""
    if not images:
        return None
    hs = [im.height for im in images]
    ws = [im.width for im in images]
    H = max(hs)
    Wsum = sum(ws) + pad * (len(images) - 1)
    canvas = Image.new('RGB', (Wsum, H), pad_color)
    x = 0
    for im in images:
        if im.mode != 'RGB':
            im = im.convert('RGB')
        if im.height != H:
            im = im.resize((im.width, H), Image.BILINEAR)
        canvas.paste(im, (x, 0))
        x += im.width + pad
    return canvas


def tile_rows(rows, pad=4, pad_color=(15, 15, 15)):
    """List[row_images] -> PIL stacked rows."""
    if not rows:
        return None
    widths = [row.width for row in rows]
    heights = [row.height for row in rows]
    W = max(widths)
    Hsum = sum(heights) + pad * (len(rows) - 1)
    canvas = Image.new('RGB', (W, Hsum), pad_color)
    y = 0
    for row in rows:
        if row.width != W:
            row = row.resize((W, row.height), Image.BILINEAR)
        canvas.paste(row, (0, y))
        y += row.height + pad
    return canvas


def ensure_dir(p):
    if not os.path.exists(p):
        os.makedirs(p)


def grid_delta_stats(grid):
    """
    grid: [B,H,W,2] in [-1,1]
    returns base_grid[B,H,W,2], delta[B,H,W,2], and per-sample stats dicts.
    """
    B, H, W, _ = grid.shape
    yy, xx = torch.meshgrid(
        torch.linspace(-1, 1, H, device=grid.device),
        torch.linspace(-1, 1, W, device=grid.device),
        indexing="ij"
    )
    base = torch.stack([xx, yy], dim=-1).unsqueeze(0).repeat(B, 1, 1, 1)  # [B,H,W,2]
    delta = (grid - base).abs()
    stats = []
    for i in range(B):
        di = delta[i]
        stats.append({
            "mean": float(di.mean().cpu()),
            "max": float(di.max().cpu())
        })
    return base, delta, stats


def delta_to_img(delta):
    """[H,W,2] abs deviation -> single-channel heat image (normalize 0..1)."""
    # L1 magnitude across the 2 coords
    mag = delta.abs().sum(dim=-1)  # [H,W]
    mmin = float(mag.min().cpu())
    mmax = float(mag.max().cpu())
    if mmax > mmin:
        mag = (mag - mmin) / (mmax - mmin)
    else:
        mag = torch.zeros_like(mag)
    arr = (mag.detach().cpu().numpy() * 255.0).round().astype(np.uint8)
    return Image.fromarray(arr, mode='L')


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--data_list", required=True)
    ap.add_argument("--stage", default="GMM", choices=["GMM"])
    ap.add_argument("--fine_width", type=int, default=192)
    ap.add_argument("--fine_height", type=int, default=256)
    ap.add_argument("--grid_size", type=int, default=5)
    ap.add_argument("--radius", type=int, default=5)
    ap.add_argument("--num_samples", type=int, default=8)
    ap.add_argument("--out", default="Viz/gmm_pretrain_check")
    ap.add_argument("-j", "--workers", type=int, default=0)
    ap.add_argument("-b", "--batch_size", type=int, default=8)
    args = ap.parse_args()

    print(f"Preparing dataset from: {args.dataroot} | pairs: {args.data_list}")

    # minimal opt shim
    class Opt:
        dataroot = args.dataroot
        datamode = "train"
        stage = "GMM"
        data_list = args.data_list
        fine_width = args.fine_width
        fine_height = args.fine_height
        radius = args.radius
        shuffle = False
        batch_size = args.batch_size
        workers = args.workers
        grid_size = args.grid_size

    opt = Opt()

    ds = CPDataset(opt)
    dl = CPDataLoader(opt, ds)
    print(f"Dataset size: {len(ds)}")
    ensure_dir(args.out)

    # 1) Build IDENTITY TPS grid (theta = zeros)
    N = args.grid_size * args.grid_size
    gridGen = TpsGridGen(args.fine_height, args.fine_width, grid_size=args.grid_size, use_cuda=True)

    # pull first batch
    batch = next(iter(dl.data_loader))
    for k in list(batch.keys()):
        if torch.is_tensor(batch[k]):
            batch[k] = batch[k].cuda(non_blocking=True)

    # trim to num_samples
    B = min(args.num_samples, batch['image'].shape[0])
    for k in list(batch.keys()):
        if torch.is_tensor(batch[k]) and batch[k].size(0) > B:
            batch[k] = batch[k][:B]

    im = batch['image']           # [-1,1], [B,3,H,W]
    im_h = batch['head']          # [-1,1], [B,3,H,W]
    shape = batch['shape']        # [-1,1], [B,1,H,W]
    pose = batch['pose_image']    # [0,1],  [B,1,H,W] viz only
    c = batch['cloth']            # [-1,1], [B,3,H,W]
    cm = batch['cloth_mask']      # {0,1},  [B,1,H,W]
    im_c = batch['parse_cloth']   # [-1,1]  [B,1,H,W]
    gridimg = batch['grid_image'] # [-1,1], [B,3,H,W]
    agnostic = batch['agnostic']  # [B,22,H,W]

    # identity theta (no movement)
    theta_id = torch.zeros((B, 2 * N, 1, 1), dtype=torch.float32, device=im.device)
    grid_id = gridGen(theta_id)  # [B,H,W,2]
    wc_id = F.grid_sample(c, grid_id, padding_mode='border', align_corners=False)
    wm_id = F.grid_sample(cm, grid_id, padding_mode='zeros', align_corners=False)
    wg_id = F.grid_sample(gridimg, grid_id, padding_mode='zeros', align_corners=False)
    overlay_id = 0.7 * wc_id + 0.3 * im

    # 2) Untrained GMM predicted grid (to compare with identity)
    gmm = GMM(opt)  # untrained
    gmm.cuda()
    gmm.eval()
    with torch.no_grad():
        grid_pred, theta_pred = gmm(agnostic, cm)
        wc_pred = F.grid_sample(c, grid_pred, padding_mode='border', align_corners=False)
        wg_pred = F.grid_sample(gridimg, grid_pred, padding_mode='zeros', align_corners=False)
        overlay_pred = 0.7 * wc_pred + 0.3 * im

    # ---- Diagnostics: theta stats + deviation from identity ----
    base_pred, delta_pred, stats_pred = grid_delta_stats(grid_pred)
    _, delta_id, stats_id = grid_delta_stats(grid_id)

    print("\n=== θ / grid deviation diagnostics ===")
    th = theta_pred.detach().cpu().numpy()
    for i in range(B):
        t = th[i]
        l2 = float(np.linalg.norm(t))
        tmin, tmax = float(t.min()), float(t.max())
        print(f"[{i}] theta L2={l2:.6f}  min={tmin:.6f}  max={tmax:.6f}  "
              f"|grid-id|_mean={stats_pred[i]['mean']:.6f}  max={stats_pred[i]['max']:.6f}")

    # 3) Save per-sample triptychs (CP-VTON+ style) + delta heatmaps
    out_id = os.path.join(args.out, "identity")
    out_pred = os.path.join(args.out, "untrained_pred")
    ensure_dir(out_id); ensure_dir(out_pred)

    for i in range(B):
        # Row 1
        row1 = tile_row([
            to_uint8_img(im_h[i]),
            to_uint8_img(shape[i]),
            to_uint8_img(pose[i])
        ])

        # Row 2 (identity)
        row2_id = tile_row([
            to_uint8_img(c[i]),
            to_uint8_img(wc_id[i]),
            to_uint8_img(im_c[i])
        ])
        # Row 3 (identity)
        row3_id = tile_row([
            to_uint8_img(wg_id[i]),
            to_uint8_img(overlay_id[i]),
            to_uint8_img(im[i])
        ])
        # Row 4 (delta heatmap vs identity grid)
        row4_id = tile_row([
            delta_to_img(delta_id[i]).convert("RGB")
        ])

        canvas_id = tile_rows([row1, row2_id, row3_id, row4_id])
        canvas_id.save(os.path.join(out_id, f"{i:02d}_viz_identity.png"))

        # predicted (untrained)
        row2_pr = tile_row([
            to_uint8_img(c[i]),
            to_uint8_img(wc_pred[i]),
            to_uint8_img(im_c[i])
        ])
        row3_pr = tile_row([
            to_uint8_img(wg_pred[i]),
            to_uint8_img(overlay_pred[i]),
            to_uint8_img(im[i])
        ])
        row4_pr = tile_row([
            delta_to_img(delta_pred[i]).convert("RGB")
        ])

        canvas_pr = tile_rows([row1, row2_pr, row3_pr, row4_pr])
        canvas_pr.save(os.path.join(out_pred, f"{i:02d}_viz_pred.png"))

    print(f"\nSaved identity grids to:      {out_id}")
    print(f"Saved untrained GMM to:       {out_pred}")
    print("✅ Identity pass should show: Row2 col2 ≈ input cloth, Row3 col1 = clean grid, Row4 = near-zero delta.")
    print("   Untrained pass usually has tiny deltas (near-identity). After training, expect larger, PERSON-SPECIFIC deltas.")


if __name__ == "__main__":
    main()
