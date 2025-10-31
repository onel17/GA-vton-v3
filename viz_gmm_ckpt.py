# coding: utf-8
import os
import argparse
import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image

from cp_dataset import CPDataset, CPDataLoader
from networks import GMM, TpsGridGen, load_checkpoint


# ---------- helpers ----------
def to_uint8_img(t):
    """[-1,1] or [0,1] tensor [C,H,W] -> PIL Image (RGB/L)."""
    t = t.detach().cpu()
    if t.dim() == 3 and t.size(0) in (1, 3):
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
    if not images: return None
    H = max(im.height for im in images)
    Wsum = sum(im.width for im in images) + pad * (len(images) - 1)
    canvas = Image.new('RGB', (Wsum, H), pad_color)
    x = 0
    for im in images:
        if im.mode != 'RGB': im = im.convert('RGB')
        if im.height != H: im = im.resize((im.width, H), Image.BILINEAR)
        canvas.paste(im, (x, 0));
        x += im.width + pad
    return canvas


def tile_rows(rows, pad=4, pad_color=(15, 15, 15)):
    if not rows: return None
    W = max(r.width for r in rows)
    Hsum = sum(r.height for r in rows) + pad * (len(rows) - 1)
    canvas = Image.new('RGB', (W, Hsum), pad_color)
    y = 0
    for r in rows:
        if r.width != W: r = r.resize((W, r.height), Image.BILINEAR)
        canvas.paste(r, (0, y));
        y += r.height + pad
    return canvas


def ensure_dir(p):
    if not os.path.exists(p): os.makedirs(p)


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataroot", required=True)
    ap.add_argument("--data_list", required=True)
    ap.add_argument("--checkpoint", required=True, help="e.g., checkpoints/GMM_male/step_005000.pth")
    ap.add_argument("--fine_width", type=int, default=192)
    ap.add_argument("--fine_height", type=int, default=256)
    ap.add_argument("--grid_size", type=int, default=5)
    ap.add_argument("--radius", type=int, default=5)
    ap.add_argument("--num_samples", type=int, default=8)
    ap.add_argument("--out", default="Viz/GMM_ckpt_check")
    ap.add_argument("-j", "--workers", type=int, default=0)
    ap.add_argument("-b", "--batch_size", type=int, default=8)
    args = ap.parse_args()

    print(f"Preparing dataset from: {args.dataroot} | pairs: {args.data_list}")
    print(f"Using checkpoint: {args.checkpoint}")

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

    # first batch -> trim to N
    batch = next(iter(dl.data_loader))
    for k in list(batch.keys()):
        if torch.is_tensor(batch[k]):
            batch[k] = batch[k].cuda(non_blocking=True)

    B = min(args.num_samples, batch['image'].shape[0])
    for k in list(batch.keys()):
        if torch.is_tensor(batch[k]) and batch[k].size(0) > B:
            batch[k] = batch[k][:B]

    im = batch['image']
    im_h = batch['head']
    shape = batch['shape']
    pose = batch['pose_image']
    c = batch['cloth']
    cm = batch['cloth_mask']
    im_c = batch['parse_cloth']
    gridimg = batch['grid_image']
    agnostic = batch['agnostic']

    # 1) Identity TPS warp (sanity)
    N = args.grid_size * args.grid_size
    gridGen = TpsGridGen(args.fine_height, args.fine_width, grid_size=args.grid_size, use_cuda=True)
    theta_id = torch.zeros((B, 2 * N, 1, 1), dtype=torch.float32, device=im.device)
    grid_id = gridGen(theta_id)
    wc_id = F.grid_sample(c, grid_id, padding_mode='border', align_corners=False)
    wg_id = F.grid_sample(gridimg, grid_id, padding_mode='zeros', align_corners=False)
    overlay_id = 0.7 * wc_id + 0.3 * im

    # 2) Load GMM @ checkpoint and predict grids
    gmm = GMM(opt).cuda().eval()
    load_checkpoint(gmm, args.checkpoint)
    with torch.no_grad():
        grid_pred, theta_pred = gmm(agnostic, cm)
        wc_pred = F.grid_sample(c, grid_pred, padding_mode='border', align_corners=False)
        wg_pred = F.grid_sample(gridimg, grid_pred, padding_mode='zeros', align_corners=False)
        overlay_pred = 0.7 * wc_pred + 0.3 * im

    # 3) Save canvases
    out_id = os.path.join(args.out, "identity")
    out_ckpt = os.path.join(args.out, "ckpt_pred")
    ensure_dir(out_id);
    ensure_dir(out_ckpt)

    for i in range(B):
        row1 = tile_row([to_uint8_img(im_h[i]), to_uint8_img(shape[i]), to_uint8_img(pose[i])])
        row2_id = tile_row([to_uint8_img(c[i]), to_uint8_img(wc_id[i]), to_uint8_img(im_c[i])])
        row3_id = tile_row([to_uint8_img(wg_id[i]), to_uint8_img(overlay_id[i]), to_uint8_img(im[i])])
        tile_rows([row1, row2_id, row3_id]).save(os.path.join(out_id, f"{i:02d}_viz_identity.png"))

        row2_ck = tile_row([to_uint8_img(c[i]), to_uint8_img(wc_pred[i]), to_uint8_img(im_c[i])])
        row3_ck = tile_row([to_uint8_img(wg_pred[i]), to_uint8_img(overlay_pred[i]), to_uint8_img(im[i])])
        tile_rows([row1, row2_ck, row3_ck]).save(os.path.join(out_ckpt, f"{i:02d}_viz_ckpt.png"))

    # 4) Small diagnostics
    with torch.no_grad():
        diff = (grid_pred - grid_id).abs()
        print("\n=== θ / grid deviation diagnostics (ckpt vs identity) ===")
        for i in range(B):
            th = theta_pred[i].flatten()
            l2 = float(torch.linalg.vector_norm(th).item())
            gmean = float(diff[i].mean().item())
            gmax = float(diff[i].max().item())
            print(f"[{i}] theta ||·||2={l2:.6f} |grid-Δ|_mean={gmean:.6f} max={gmax:.6f}")

    print(f"\nSaved identity grids to:  {out_id}")
    print(f"Saved ckpt predictions to:{out_ckpt}")
    print("Row2: [cloth, warped_cloth, target(im_c)]  |  Row3: [warped_grid, overlay, person]")
    print("✅ You should now see person-specific non-identity warps in ckpt_pred/ if learning is working.")


if __name__ == "__main__":
    main()
