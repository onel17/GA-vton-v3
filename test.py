# # test.py
# # coding=utf-8
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
#
# import argparse
# import os
# import time
# from cp_dataset import CPDataset, CPDataLoader
# from networks import GMM, UnetGenerator, load_checkpoint
#
# from tensorboardX import SummaryWriter
# from visualization import board_add_image, board_add_images, save_images
#
#
# def get_opt():
#     parser = argparse.ArgumentParser()
#
#     parser.add_argument("--name", default="GMM")
#     # parser.add_argument("--name", default="TOM")
#
#     parser.add_argument("--gpu_ids", default="")
#     parser.add_argument('-j', '--workers', type=int, default=1)
#     parser.add_argument('-b', '--batch-size', type=int, default=4)
#
#     parser.add_argument("--dataroot", default="data")
#
#     # parser.add_argument("--datamode", default="train")
#     parser.add_argument("--datamode", default="test")
#
#     parser.add_argument("--stage", default="GMM")
#     # parser.add_argument("--stage", default="TOM")
#
#     # parser.add_argument("--data_list", default="train_pairs.txt")
#     parser.add_argument("--data_list", default="test_pairs.txt")
#     # parser.add_argument("--data_list", default="test_pairs_same.txt")
#
#     parser.add_argument("--fine_width", type=int, default=192)
#     parser.add_argument("--fine_height", type=int, default=256)
#     parser.add_argument("--radius", type=int, default=5)
#     parser.add_argument("--grid_size", type=int, default=5)
#
#     parser.add_argument('--tensorboard_dir', type=str,
#                         default='tensorboard', help='save tensorboard infos')
#
#     parser.add_argument('--result_dir', type=str,
#                         default='result', help='save result infos')
#
#     parser.add_argument('--checkpoint', type=str, default='checkpoints/GMM/gmm_final.pth', help='model checkpoint for test')
#     # parser.add_argument('--checkpoint', type=str, default='checkpoints/TOM/tom_final.pth', help='model checkpoint for test')
#
#     parser.add_argument("--display_count", type=int, default=1)
#     parser.add_argument("--shuffle", action='store_true',
#                         help='shuffle input data')
#
#     opt = parser.parse_args()
#     return opt
#
#
# def test_gmm(opt, test_loader, model, board):
#     model.cuda()
#     model.eval()
#
#     base_name = os.path.basename(opt.checkpoint)
#     name = opt.name
#     save_dir = os.path.join(opt.result_dir, name, opt.datamode)
#     if not os.path.exists(save_dir):
#         os.makedirs(save_dir)
#     warp_cloth_dir = os.path.join(save_dir, 'warp-cloth')
#     if not os.path.exists(warp_cloth_dir):
#         os.makedirs(warp_cloth_dir)
#     warp_mask_dir = os.path.join(save_dir, 'warp-mask')
#     if not os.path.exists(warp_mask_dir):
#         os.makedirs(warp_mask_dir)
#     result_dir1 = os.path.join(save_dir, 'result_dir')
#     if not os.path.exists(result_dir1):
#         os.makedirs(result_dir1)
#     overlayed_TPS_dir = os.path.join(save_dir, 'overlayed_TPS')
#     if not os.path.exists(overlayed_TPS_dir):
#         os.makedirs(overlayed_TPS_dir)
#     warped_grid_dir = os.path.join(save_dir, 'warped_grid')
#     if not os.path.exists(warped_grid_dir):
#         os.makedirs(warped_grid_dir)
#     for step, inputs in enumerate(test_loader.data_loader):
#         iter_start_time = time.time()
#
#         c_names = inputs['c_name']
#         im_names = inputs['im_name']
#         im = inputs['image'].cuda()
#         im_pose = inputs['pose_image'].cuda()
#         im_h = inputs['head'].cuda()
#         shape = inputs['shape'].cuda()
#         agnostic = inputs['agnostic'].cuda()
#         c = inputs['cloth'].cuda()
#         cm = inputs['cloth_mask'].cuda()
#         im_c = inputs['parse_cloth'].cuda()
#         im_g = inputs['grid_image'].cuda()
#         shape_ori = inputs['shape_ori']  # original body shape without blurring
#
#         grid, theta = model(agnostic, cm)
#         warped_cloth = F.grid_sample(c,  grid, padding_mode='border', align_corners=False)
#         warped_mask  = F.grid_sample(cm, grid, padding_mode='zeros',  align_corners=False)
#         warped_grid  = F.grid_sample(im_g,grid, padding_mode='zeros', align_corners=False)
#         overlay = 0.7 * warped_cloth + 0.3 * im
#
#         visuals = [[im_h, shape, im_pose],
#                    [c, warped_cloth, im_c],
#                    [warped_grid, (warped_cloth+im)*0.5, im]]
#
#         # save_images(warped_cloth, c_names, warp_cloth_dir)
#         # save_images(warped_mask*2-1, c_names, warp_mask_dir)
#         save_images(warped_cloth, im_names, warp_cloth_dir)
#         save_images(warped_mask * 2 - 1, im_names, warp_mask_dir)
#         save_images(shape_ori.cuda() * 0.2 + warped_cloth * 0.8, im_names, result_dir1)
#         save_images(warped_grid, im_names, warped_grid_dir)
#         save_images(overlay, im_names, overlayed_TPS_dir)
#
#         if (step+1) % opt.display_count == 0:
#             board_add_images(board, 'combine', visuals, step+1)
#             t = time.time() - iter_start_time
#             print('step: %8d, time: %.3f' % (step+1, t), flush=True)
#
#
# def test_tom(opt, test_loader, model, board):
#     model.cuda()
#     model.eval()
#
#     base_name = os.path.basename(opt.checkpoint)
#     # save_dir = os.path.join(opt.result_dir, base_name, opt.datamode)
#     save_dir = os.path.join(opt.result_dir, opt.name, opt.datamode)
#     if not os.path.exists(save_dir):
#         os.makedirs(save_dir)
#     try_on_dir = os.path.join(save_dir, 'try-on')
#     if not os.path.exists(try_on_dir):
#         os.makedirs(try_on_dir)
#     p_rendered_dir = os.path.join(save_dir, 'p_rendered')
#     if not os.path.exists(p_rendered_dir):
#         os.makedirs(p_rendered_dir)
#     m_composite_dir = os.path.join(save_dir, 'm_composite')
#     if not os.path.exists(m_composite_dir):
#         os.makedirs(m_composite_dir)
#     im_pose_dir = os.path.join(save_dir, 'im_pose')
#     if not os.path.exists(im_pose_dir):
#         os.makedirs(im_pose_dir)
#     shape_dir = os.path.join(save_dir, 'shape')
#     if not os.path.exists(shape_dir):
#         os.makedirs(shape_dir)
#     im_h_dir = os.path.join(save_dir, 'im_h')
#     if not os.path.exists(im_h_dir):
#         os.makedirs(im_h_dir)  # for test data
#
#     print('Dataset size: %05d!' % (len(test_loader.dataset)), flush=True)
#     for step, inputs in enumerate(test_loader.data_loader):
#         iter_start_time = time.time()
#
#         im_names = inputs['im_name']
#         im = inputs['image'].cuda()
#         im_pose = inputs['pose_image']
#         im_h = inputs['head']
#         shape = inputs['shape']
#
#         agnostic = inputs['agnostic'].cuda()
#         c = inputs['cloth'].cuda()
#         cm = inputs['cloth_mask'].cuda()
#
#         # outputs = model(torch.cat([agnostic, c], 1))  # CP-VTON
#         outputs = model(torch.cat([agnostic, c, cm], 1))  # CP-VTON+
#         p_rendered, m_composite = torch.split(outputs, 3, 1)
#         p_rendered = F.tanh(p_rendered)
#         m_composite = F.sigmoid(m_composite)
#         p_tryon = c * m_composite + p_rendered * (1 - m_composite)
#
#         visuals = [[im_h, shape, im_pose],
#                    [c, 2*cm-1, m_composite],
#                    [p_rendered, p_tryon, im]]
#
#         save_images(p_tryon, im_names, try_on_dir)
#         save_images(im_h, im_names, im_h_dir)
#         save_images(shape, im_names, shape_dir)
#         save_images(im_pose, im_names, im_pose_dir)
#         save_images(m_composite, im_names, m_composite_dir)
#         save_images(p_rendered, im_names, p_rendered_dir)  # For test data
#
#         if (step+1) % opt.display_count == 0:
#             board_add_images(board, 'combine', visuals, step+1)
#             t = time.time() - iter_start_time
#             print('step: %8d, time: %.3f' % (step+1, t), flush=True)
#
#
# def main():
#     opt = get_opt()
#     print(opt)
#     print("Start to test stage: %s, named: %s!" % (opt.stage, opt.name))
#
#     # create dataset
#     test_dataset = CPDataset(opt)
#
#     # create dataloader
#     test_loader = CPDataLoader(opt, test_dataset)
#
#     # visualization
#     if not os.path.exists(opt.tensorboard_dir):
#         os.makedirs(opt.tensorboard_dir)
#     board = SummaryWriter(logdir=os.path.join(opt.tensorboard_dir, opt.name))
#
#     # create model & test
#     if opt.stage == 'GMM':
#         model = GMM(opt)
#         load_checkpoint(model, opt.checkpoint)
#         with torch.no_grad():
#             test_gmm(opt, test_loader, model, board)
#     elif opt.stage == 'TOM':
#         # model = UnetGenerator(25, 4, 6, ngf=64, norm_layer=nn.InstanceNorm2d)  # CP-VTON
#         model = UnetGenerator(26, 4, 6, ngf=64, norm_layer=nn.InstanceNorm2d)  # CP-VTON+
#         load_checkpoint(model, opt.checkpoint)
#         with torch.no_grad():
#             test_tom(opt, test_loader, model, board)
#     else:
#         raise NotImplementedError('Model [%s] is not implemented' % opt.stage)
#
#     print('Finished test %s, named: %s!' % (opt.stage, opt.name))
#
#
# if __name__ == "__main__":
#     main()
#
#
#


























# test.py
# coding=utf-8
import torch
import torch.nn as nn
import torch.nn.functional as F

import argparse
import os
import time
import csv
import json
import math
from statistics import mean
from typing import Optional, Tuple

from cp_dataset import CPDataset, CPDataLoader
from networks import GMM, UnetGenerator, load_checkpoint

from tensorboardX import SummaryWriter
from visualization import board_add_image, board_add_images, save_images


_HAS_LPIPS = False
_HAS_TORCHMETRICS = False
try:
    import lpips
    _HAS_LPIPS = True
except Exception:
    pass

try:
    from torchmetrics.image.inception import InceptionScore
    _HAS_TORCHMETRICS = True
except Exception:
    pass

MIN_LPIPS_SIDE = 32


def _to01(x: torch.Tensor) -> torch.Tensor:
    """Map [-1,1] or other to [0,1] and clamp."""
    # Heuristic: if min<0 assume [-1,1]
    if x.min().item() < 0.0:
        x = (x + 1.0) * 0.5
    return x.clamp(0.0, 1.0)


def _psnr(x01: torch.Tensor, y01: torch.Tensor, eps: float = 1e-10) -> float:
    """x01,y01 in [0,1], CHW torch tensors."""
    mse = torch.mean((x01 - y01) ** 2).item()
    if mse <= eps:
        return 99.0
    return 10.0 * math.log10(1.0 / mse)


def _gaussian_window(kernel_size: int = 11, sigma: float = 1.5, channels: int = 3, device: Optional[torch.device] = None):
    import math as _math
    k = kernel_size
    g1d = torch.tensor([_math.exp(-(i - (k - 1) / 2.0) ** 2 / (2 * sigma ** 2)) for i in range(k)], dtype=torch.float32, device=device)
    g1d = g1d / g1d.sum()
    w = g1d[:, None] @ g1d[None, :]
    w = w / w.sum()
    w = w.view(1, 1, k, k).repeat(channels, 1, 1, 1)
    return w


@torch.no_grad()
def _ssim(x01: torch.Tensor, y01: torch.Tensor, kernel_size: int = 11, sigma: float = 1.5) -> float:
    """
    x01,y01 in [0,1], CHW tensors; channel-wise SSIM averaged.
    """
    C, H, W = x01.shape
    device = x01.device
    window = _gaussian_window(kernel_size, sigma, C, device)
    padding = kernel_size // 2

    def _conv(img):
        return F.conv2d(img.unsqueeze(0), window, groups=C, padding=padding).squeeze(0)

    mu_x = _conv(x01)
    mu_y = _conv(y01)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = _conv(x01 * x01) - mu_x2
    sigma_y2 = _conv(y01 * y01) - mu_y2
    sigma_xy = _conv(x01 * y01) - mu_xy

    # SSIM constants (assuming range=1)
    C1 = (0.01 ** 2)
    C2 = (0.03 ** 2)

    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / ((mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2) + 1e-12)
    return ssim_map.mean().item()


def _crop_to_mask_bbox(img: torch.Tensor, mask01: torch.Tensor, min_side: int = 16) -> Tuple[torch.Tensor, torch.Tensor]:

    m = (mask01 > 0.5).nonzero(as_tuple=False)
    if m.numel() == 0:
        return img, mask01
    ys, xs = m[:, -2], m[:, -1]
    y0, y1 = int(ys.min().item()), int(ys.max().item()) + 1
    x0, x1 = int(xs.min().item()), int(xs.max().item()) + 1
    # ensure min size
    if (y1 - y0) < min_side:
        pad = (min_side - (y1 - y0)) // 2
        y0 = max(0, y0 - pad)
        y1 = min(img.shape[-2], y1 + pad)
    if (x1 - x0) < min_side:
        pad = (min_side - (x1 - x0)) // 2
        x0 = max(0, x0 - pad)
        x1 = min(img.shape[-1], x1 + pad)
    return img[:, y0:y1, x0:x1], mask01[:, y0:y1, x0:x1]


def _lpips_distance(lpips_model, x_m11: torch.Tensor, y_m11: torch.Tensor, min_side: int = MIN_LPIPS_SIDE) -> float:

    if not _HAS_LPIPS or lpips_model is None:
        return float('nan')

    H, W = x_m11.shape[-2:]
    if H < min_side or W < min_side:
        size = (max(min_side, H), max(min_side, W))
        x_b = F.interpolate(x_m11.unsqueeze(0), size=size, mode='bilinear', align_corners=False)
        y_b = F.interpolate(y_m11.unsqueeze(0), size=size, mode='bilinear', align_corners=False)
    else:
        x_b = x_m11.unsqueeze(0)
        y_b = y_m11.unsqueeze(0)

    with torch.no_grad():
        v = lpips_model(x_b, y_b)
    return float(v.mean().item())


def _ensure_dir(p):
    if not os.path.exists(p):
        os.makedirs(p, exist_ok=True)
    return p


def get_opt():
    parser = argparse.ArgumentParser()

    parser.add_argument("--name", default="GMM")
    parser.add_argument("--gpu_ids", default="")
    parser.add_argument('-j', '--workers', type=int, default=1)
    parser.add_argument('-b', '--batch-size', type=int, default=4)

    parser.add_argument("--dataroot", default="data")
    parser.add_argument("--datamode", default="test")
    parser.add_argument("--stage", default="GMM", choices=["GMM", "TOM"])

    parser.add_argument("--data_list", default="test_pairs.txt")

    parser.add_argument("--fine_width", type=int, default=192)
    parser.add_argument("--fine_height", type=int, default=256)
    parser.add_argument("--radius", type=int, default=5)
    parser.add_argument("--grid_size", type=int, default=5)

    parser.add_argument('--tensorboard_dir', type=str, default='tensorboard')
    parser.add_argument('--result_dir', type=str, default='result')

    parser.add_argument('--checkpoint', type=str, default='checkpoints/GMM/gmm_final.pth',
                        help='model checkpoint for test')

    parser.add_argument("--display_count", type=int, default=1)
    parser.add_argument("--shuffle", action='store_true', help='shuffle input data')

    # metrics knobs
    parser.add_argument("--disable_lpips", action="store_true", help="skip LPIPS computation")
    parser.add_argument("--disable_is", action="store_true", help="skip Inception Score computation")
    parser.add_argument("--metrics_csv", type=str, default="", help="optional explicit CSV path")
    parser.add_argument("--metrics_summary", type=str, default="", help="optional explicit JSON path")

    opt = parser.parse_args()
    return opt


def test_gmm(opt, test_loader, model, board):
    model.cuda()
    model.eval()

    name = opt.name
    save_dir = os.path.join(opt.result_dir, name, opt.datamode)
    warp_cloth_dir   = _ensure_dir(os.path.join(save_dir, 'warp-cloth'))
    warp_mask_dir    = _ensure_dir(os.path.join(save_dir, 'warp-mask'))
    result_dir1      = _ensure_dir(os.path.join(save_dir, 'result_dir'))
    overlayed_TPS_dir= _ensure_dir(os.path.join(save_dir, 'overlayed_TPS'))
    warped_grid_dir  = _ensure_dir(os.path.join(save_dir, 'warped_grid'))
    metrics_dir      = _ensure_dir(os.path.join(save_dir, 'metrics'))

    csv_path = opt.metrics_csv or os.path.join(metrics_dir, "per_image_metrics.csv")
    summary_path = opt.metrics_summary or os.path.join(metrics_dir, "summary.json")

    # init LPIPS / IS if available
    lpips_model = None
    if _HAS_LPIPS and not opt.disable_lpips:
        lpips_model = lpips.LPIPS(net='alex')
        lpips_model = lpips_model.cuda().eval()

    is_images = []
    is_metric = None
    if _HAS_TORCHMETRICS and not opt.disable_is:
        is_metric = InceptionScore(splits=10, normalize=True).cuda()

    rows = []
    print('Dataset size: %05d!' % (len(test_loader.dataset)), flush=True)

    with open(csv_path, "w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["im_name", "scope", "SSIM", "PSNR", "LPIPS"])  # per-image

        for step, inputs in enumerate(test_loader.data_loader):
            iter_start_time = time.time()

            im_names = inputs['im_name']
            im = inputs['image'].cuda()                # [-1,1]
            im_pose = inputs['pose_image'].cuda()
            im_h = inputs['head'].cuda()
            shape = inputs['shape'].cuda()
            agnostic = inputs['agnostic'].cuda()
            c = inputs['cloth'].cuda()                 # [-1,1]
            cm = inputs['cloth_mask'].cuda()
            im_c = inputs['parse_cloth'].cuda()        # target cloth region in [-1,1]
            im_g = inputs['grid_image'].cuda()
            shape_ori = inputs['shape_ori'].cuda()
            pcm = inputs['parse_cloth_mask'].cuda()    # [B,1,H,W] in {0,1}

            grid, theta = model(agnostic, cm)
            warped_cloth = F.grid_sample(c,  grid, padding_mode='border', align_corners=False)  # [-1,1]
            warped_mask  = F.grid_sample(cm, grid, padding_mode='zeros',  align_corners=False)
            warped_grid  = F.grid_sample(im_g,grid, padding_mode='zeros', align_corners=False)
            overlay = 0.7 * warped_cloth + 0.3 * im

            visuals = [[im_h, shape, im_pose],
                       [c, warped_cloth, im_c],
                       [warped_grid, (warped_cloth+im)*0.5, im]]

            save_images(warped_cloth, im_names, warp_cloth_dir)
            save_images(warped_mask * 2 - 1, im_names, warp_mask_dir)
            save_images(shape_ori * 0.2 + warped_cloth * 0.8, im_names, result_dir1)
            save_images(warped_grid, im_names, warped_grid_dir)
            save_images(overlay, im_names, overlayed_TPS_dir)

            # --- per-image metrics against im_c ---
            for bi in range(warped_cloth.size(0)):
                out = warped_cloth[bi]  # CHW, [-1,1]
                tgt = im_c[bi]          # CHW, [-1,1]
                mask = pcm[bi]          # 1HW, {0,1}

                out01 = _to01(out)
                tgt01 = _to01(tgt)

                # FULL
                ssim_full = _ssim(out01, tgt01)
                psnr_full = _psnr(out01, tgt01)
                lpips_full = _lpips_distance(lpips_model, out, tgt) if lpips_model is not None else float('nan')
                writer.writerow([im_names[bi], "full", f"{ssim_full:.6f}", f"{psnr_full:.6f}", f"{lpips_full:.6f}"])
                rows.append(("full", ssim_full, psnr_full, lpips_full))

                # ROI (crop to garment mask bbox)
                out_crop, mask_crop = _crop_to_mask_bbox(out, mask, min_side=MIN_LPIPS_SIDE)
                tgt_crop, _ = _crop_to_mask_bbox(tgt, mask, min_side=MIN_LPIPS_SIDE)
                out01c = _to01(out_crop)
                tgt01c = _to01(tgt_crop)
                ssim_roi = _ssim(out01c, tgt01c)
                psnr_roi = _psnr(out01c, tgt01c)
                lpips_roi = _lpips_distance(lpips_model, out_crop, tgt_crop) if lpips_model is not None else float('nan')
                writer.writerow([im_names[bi], "cloth_roi", f"{ssim_roi:.6f}", f"{psnr_roi:.6f}", f"{lpips_roi:.6f}"])
                rows.append(("cloth_roi", ssim_roi, psnr_roi, lpips_roi))

                # collect for IS
                if is_metric is not None:
                    is_images.append(out01.unsqueeze(0))  # [1,3, H, W]

            if (step+1) % opt.display_count == 0:
                board_add_images(board, 'combine', visuals, step+1)
                t = time.time() - iter_start_time
                print('step: %8d, time: %.3f' % (step+1, t), flush=True)

    # --- dataset-level summaries ---
    def _agg(scope):
        vals = [r for r in rows if r[0] == scope]
        if not vals: return None
        ssim_m = mean([r[1] for r in vals])
        psnr_m = mean([r[2] for r in vals])
        lp = [r[3] for r in vals if not math.isnan(r[3])]
        lp_m = mean(lp) if lp else float('nan')
        return {"SSIM": ssim_m, "PSNR": psnr_m, "LPIPS": lp_m}

    summary = {
        "stage": "GMM",
        "name": name,
        "split": opt.datamode,
        "full": _agg("full"),
        "cloth_roi": _agg("cloth_roi"),
        "IS": None
    }

    if is_metric is not None and len(is_images) > 0:
        with torch.no_grad():
            imgs = torch.cat(is_images, dim=0).cuda()  # [N,3,H,W] in [0,1]
            is_mean, is_std = is_metric(imgs)
            summary["IS"] = {"mean": float(is_mean.item()), "std": float(is_std.item())}

    with open(summary_path, "w") as fj:
        json.dump(summary, fj, indent=2)
    print(f"[Metrics] Wrote per-image CSV -> {csv_path}")
    print(f"[Metrics] Wrote summary JSON -> {summary_path}")


def test_tom(opt, test_loader, model, board):
    model.cuda()
    model.eval()

    save_dir = os.path.join(opt.result_dir, opt.name, opt.datamode)
    try_on_dir       = _ensure_dir(os.path.join(save_dir, 'try-on'))
    p_rendered_dir   = _ensure_dir(os.path.join(save_dir, 'p_rendered'))
    m_composite_dir  = _ensure_dir(os.path.join(save_dir, 'm_composite'))
    im_pose_dir      = _ensure_dir(os.path.join(save_dir, 'im_pose'))
    shape_dir        = _ensure_dir(os.path.join(save_dir, 'shape'))
    im_h_dir         = _ensure_dir(os.path.join(save_dir, 'im_h'))
    metrics_dir      = _ensure_dir(os.path.join(save_dir, 'metrics'))

    csv_path = opt.metrics_csv or os.path.join(metrics_dir, "per_image_metrics.csv")
    summary_path = opt.metrics_summary or os.path.join(metrics_dir, "summary.json")

    # init LPIPS / IS if available
    lpips_model = None
    if _HAS_LPIPS and not opt.disable_lpips:
        lpips_model = lpips.LPIPS(net='alex')
        lpips_model = lpips_model.cuda().eval()

    is_images = []
    is_metric = None
    if _HAS_TORCHMETRICS and not opt.disable_is:
        is_metric = InceptionScore(splits=10, normalize=True).cuda()

    rows = []
    print('Dataset size: %05d!' % (len(test_loader.dataset)), flush=True)

    with open(csv_path, "w", newline="") as fcsv:
        writer = csv.writer(fcsv)
        writer.writerow(["im_name", "scope", "SSIM", "PSNR", "LPIPS"])

        for step, inputs in enumerate(test_loader.data_loader):
            iter_start_time = time.time()

            im_names = inputs['im_name']
            im = inputs['image'].cuda()         # target, [-1,1]
            im_pose = inputs['pose_image']      # CPU tensor ok for save_images
            im_h = inputs['head']
            shape = inputs['shape']

            agnostic = inputs['agnostic'].cuda()
            c = inputs['cloth'].cuda()
            cm = inputs['cloth_mask'].cuda()
            pcm = inputs['parse_cloth_mask'].cuda()  # garment ROI for metrics

            outputs = model(torch.cat([agnostic, c, cm], 1))  # CP-VTON+
            p_rendered, m_composite = torch.split(outputs, 3, 1)
            p_rendered = torch.tanh(p_rendered)
            m_composite = torch.sigmoid(m_composite)
            p_tryon = c * m_composite + p_rendered * (1 - m_composite)  # [-1,1]

            visuals = [[im_h, shape, im_pose],
                       [c, 2*cm-1, m_composite],
                       [p_rendered, p_tryon, im]]

            save_images(p_tryon, im_names, try_on_dir)
            save_images(im_h, im_names, im_h_dir)
            save_images(shape, im_names, shape_dir)
            save_images(im_pose, im_names, im_pose_dir)
            save_images(m_composite, im_names, m_composite_dir)
            save_images(p_rendered, im_names, p_rendered_dir)


            for bi in range(p_tryon.size(0)):
                out = p_tryon[bi]  # CHW [-1,1]
                tgt = im[bi]       # CHW [-1,1]
                mask = pcm[bi]     # 1HW

                out01 = _to01(out)
                tgt01 = _to01(tgt)

                # FULL
                ssim_full = _ssim(out01, tgt01)
                psnr_full = _psnr(out01, tgt01)
                lpips_full = _lpips_distance(lpips_model, out, tgt) if lpips_model is not None else float('nan')
                writer.writerow([im_names[bi], "full", f"{ssim_full:.6f}", f"{psnr_full:.6f}", f"{lpips_full:.6f}"])
                rows.append(("full", ssim_full, psnr_full, lpips_full))

                # ROI (cloth area)
                out_crop, mask_crop = _crop_to_mask_bbox(out, mask, min_side=MIN_LPIPS_SIDE)
                tgt_crop, _ = _crop_to_mask_bbox(tgt, mask, min_side=MIN_LPIPS_SIDE)
                out01c = _to01(out_crop)
                tgt01c = _to01(tgt_crop)
                ssim_roi = _ssim(out01c, tgt01c)
                psnr_roi = _psnr(out01c, tgt01c)
                lpips_roi = _lpips_distance(lpips_model, out_crop, tgt_crop) if lpips_model is not None else float('nan')
                writer.writerow([im_names[bi], "cloth_roi", f"{ssim_roi:.6f}", f"{psnr_roi:.6f}", f"{lpips_roi:.6f}"])
                rows.append(("cloth_roi", ssim_roi, psnr_roi, lpips_roi))

                # collect for IS
                if is_metric is not None:
                    is_images.append(out01.unsqueeze(0))

            if (step+1) % opt.display_count == 0:
                board_add_images(board, 'combine', visuals, step+1)
                t = time.time() - iter_start_time
                print('step: %8d, time: %.3f' % (step+1, t), flush=True)

    # --- dataset-level summaries ---
    def _agg(scope):
        vals = [r for r in rows if r[0] == scope]
        if not vals: return None
        ssim_m = mean([r[1] for r in vals])
        psnr_m = mean([r[2] for r in vals])
        lp = [r[3] for r in vals if not math.isnan(r[3])]
        lp_m = mean(lp) if lp else float('nan')
        return {"SSIM": ssim_m, "PSNR": psnr_m, "LPIPS": lp_m}

    summary = {
        "stage": "TOM",
        "name": opt.name,
        "split": opt.datamode,
        "full": _agg("full"),
        "cloth_roi": _agg("cloth_roi"),
        "IS": None
    }

    if is_metric is not None and len(is_images) > 0:
        with torch.no_grad():
            imgs = torch.cat(is_images, dim=0).cuda()  # [N,3,H,W] in [0,1]
            is_mean, is_std = is_metric(imgs)
            summary["IS"] = {"mean": float(is_mean.item()), "std": float(is_std.item())}

    summary_path = opt.metrics_summary or os.path.join(metrics_dir, "summary.json")
    with open(summary_path, "w") as fj:
        json.dump(summary, fj, indent=2)
    print(f"[Metrics] Wrote per-image CSV -> {csv_path}")
    print(f"[Metrics] Wrote summary JSON -> {summary_path}")


def main():
    opt = get_opt()
    print(opt)
    print("Start to test stage: %s, named: %s!" % (opt.stage, opt.name))

    # create dataset & loader
    test_dataset = CPDataset(opt)
    test_loader = CPDataLoader(opt, test_dataset)

    # visualization
    if not os.path.exists(opt.tensorboard_dir):
        os.makedirs(opt.tensorboard_dir)
    board = SummaryWriter(logdir=os.path.join(opt.tensorboard_dir, opt.name))

    # create model & test
    if opt.stage == 'GMM':
        model = GMM(opt)
        load_checkpoint(model, opt.checkpoint)
        with torch.no_grad():
            test_gmm(opt, test_loader, model, board)
    elif opt.stage == 'TOM':
        model = UnetGenerator(26, 4, 6, ngf=64, norm_layer=nn.InstanceNorm2d)  # CP-VTON+
        load_checkpoint(model, opt.checkpoint)
        with torch.no_grad():
            test_tom(opt, test_loader, model, board)
    else:
        raise NotImplementedError('Model [%s] is not implemented' % opt.stage)

    print('Finished test %s, named: %s!' % (opt.stage, opt.name))


if __name__ == "__main__":
    main()
