# train.py
# coding=utf-8

import torch
import torch.nn as nn
import torch.nn.functional as F

import argparse
import os
import time
from cp_dataset import CPDataset, CPDataLoader
from networks import GicLoss, GMM, UnetGenerator, VGGLoss, load_checkpoint, save_checkpoint

from tensorboardX import SummaryWriter
from visualization import board_add_image, board_add_images
import math
import torch.nn.functional as F

def _to01(x: torch.Tensor) -> torch.Tensor:
    return ((x + 1.0) * 0.5).clamp(0,1) if x.min().item() < 0 else x.clamp(0,1)

def _gaussian_window(kernel_size=11, sigma=1.5, channels=3, device=None):
    import math as _m
    k = kernel_size
    g1d = torch.tensor([_m.exp(-(i-(k-1)/2)**2/(2*sigma**2)) for i in range(k)],
                       dtype=torch.float32, device=device)
    g1d = g1d / g1d.sum()
    w = (g1d[:,None] @ g1d[None,:]).view(1,1,k,k)
    return w.repeat(channels,1,1,1)

@torch.no_grad()
def _ssim(x01: torch.Tensor, y01: torch.Tensor, kernel_size=11, sigma=1.5) -> float:
    C,H,W = x01.shape; device = x01.device
    w = _gaussian_window(kernel_size, sigma, C, device)
    pad = kernel_size//2
    def _conv(z): return F.conv2d(z.unsqueeze(0), w, groups=C, padding=pad).squeeze(0)
    mu_x, mu_y = _conv(x01), _conv(y01)
    mu_x2, mu_y2, mu_xy = mu_x*mu_x, mu_y*mu_y, mu_x*mu_y
    sig_x2 = _conv(x01*x01) - mu_x2
    sig_y2 = _conv(y01*y01) - mu_y2
    sig_xy = _conv(x01*y01) - mu_xy
    C1, C2 = (0.01**2), (0.03**2)
    ssim_map = ((2*mu_xy + C1)*(2*sig_xy + C2))/((mu_x2 + mu_y2 + C1)*(sig_x2 + sig_y2 + C2) + 1e-12)
    return ssim_map.mean().item()

def _psnr(x01: torch.Tensor, y01: torch.Tensor, eps=1e-10) -> float:
    mse = torch.mean((x01 - y01)**2).item()
    return 99.0 if mse <= eps else 10.0 * math.log10(1.0 / mse)

def _crop_to_mask_bbox(img: torch.Tensor, mask01: torch.Tensor, min_side: int = 16):
    m = (mask01 > 0.5).nonzero(as_tuple=False)
    if m.numel() == 0: return img, mask01
    ys, xs = m[:, -2], m[:, -1]
    y0, y1 = int(ys.min().item()), int(ys.max().item())+1
    x0, x1 = int(xs.min().item()), int(xs.max().item())+1
    if (y1-y0) < min_side:
        pad = (min_side - (y1-y0))//2; y0 = max(0,y0-pad); y1 = min(img.shape[-2], y1+pad)
    if (x1-x0) < min_side:
        pad = (min_side - (x1-x0))//2; x0 = max(0,x0-pad); x1 = min(img.shape[-1], x1+pad)
    return img[:, y0:y1, x0:x1], mask01[:, y0:y1, x0:x1]


def _tb_safe_image(x: torch.Tensor) -> torch.Tensor:
    # Expect [C,H,W] or [H,W]; return [3,H,W] in [0,1]
    x = x.detach().cpu()
    if x.dim() == 2:
        x = x.unsqueeze(0)                # [1,H,W]
    if x.size(0) == 1:
        x = x.repeat(3, 1, 1)             # grayscale -> 3ch
    # map from [-1,1] to [0,1] if needed
    if x.min().item() < 0.0:
        x = (x + 1.0) * 0.5
    return x.clamp(0, 1)

def get_opt():
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="GMM")
    # parser.add_argument("--name", default="TOM")

    parser.add_argument("--gpu_ids", default="")
    parser.add_argument('-j', '--workers', type=int, default=1)
    parser.add_argument('-b', '--batch-size', type=int, default=4)

    parser.add_argument("--dataroot", default="data")

    parser.add_argument("--datamode", default="train")

    parser.add_argument("--stage", default="GMM")
    # parser.add_argument("--stage", default="TOM")

    parser.add_argument("--data_list", default="train_pairs.txt")

    parser.add_argument("--fine_width", type=int, default=192)
    parser.add_argument("--fine_height", type=int, default=256)
    parser.add_argument("--radius", type=int, default=5)
    parser.add_argument("--grid_size", type=int, default=5)
    parser.add_argument('--lr', type=float, default=0.0001,
                        help='initial learning rate for adam')
    parser.add_argument('--tensorboard_dir', type=str,
                        default='tensorboard', help='save tensorboard infos')
    parser.add_argument('--checkpoint_dir', type=str,
                        default='checkpoints', help='save checkpoint infos')
    parser.add_argument('--checkpoint', type=str, default='',
                        help='model checkpoint for initialization')
    parser.add_argument("--display_count", type=int, default=100)
    parser.add_argument("--save_count", type=int, default=5000)
    parser.add_argument("--keep_step", type=int, default=100000)
    parser.add_argument("--decay_step", type=int, default=100000)
    parser.add_argument("--shuffle", action='store_true',
                        help='shuffle input data')

    opt = parser.parse_args()
    return opt


def train_gmm(opt, train_loader, model, board):
    model.cuda()
    model.train()

    # criterion
    criterionL1 = nn.L1Loss()
    gicloss = GicLoss(opt)
    # optimizer
    optimizer = torch.optim.Adam(
        model.parameters(), lr=opt.lr, betas=(0.5, 0.999))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0 -
                                                                                    max(0,
                                                                                        step - opt.keep_step) / float(
        opt.decay_step + 1))

    for step in range(opt.keep_step + opt.decay_step):
        iter_start_time = time.time()
        inputs = train_loader.next_batch()

        im = inputs['image'].cuda()
        im_pose = inputs['pose_image'].cuda()
        im_h = inputs['head'].cuda()
        shape = inputs['shape'].cuda()
        agnostic = inputs['agnostic'].cuda()
        c = inputs['cloth'].cuda()
        cm = inputs['cloth_mask'].cuda()
        im_c = inputs['parse_cloth'].cuda()
        im_g = inputs['grid_image'].cuda()

        grid, theta = model(agnostic, cm)
        warped_cloth = F.grid_sample(c, grid, padding_mode='border', align_corners=False)
        warped_mask = F.grid_sample(cm, grid, padding_mode='zeros', align_corners=False)
        warped_grid = F.grid_sample(im_g, grid, padding_mode='zeros', align_corners=False)

        visuals = [[im_h, shape, im_pose],
                   [c, warped_cloth, im_c],
                   [warped_grid, (warped_cloth + im) * 0.5, im]]

        # loss for warped cloth
        Lwarp = criterionL1(warped_cloth, im_c)

        Lgic = gicloss(grid)

        Lgic = Lgic / (grid.shape[0] * grid.shape[1] * grid.shape[2])

        loss = Lwarp + 40 * Lgic  # total GMM loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


        if (step + 1) % opt.display_count == 0:
            # CHW,3ch, [0,1]
            board.add_image('cloth/raw', _tb_safe_image(c[0]), step + 1)
            board.add_image('cloth/warped', _tb_safe_image(warped_cloth[0]), step + 1)
            board.add_image('grid/warped', _tb_safe_image(warped_grid[0]), step + 1)
            board.add_image('target/im_c', _tb_safe_image(im_c[0]), step + 1)
            # optional: also see the person & mask
            board.add_image('person/image', _tb_safe_image(im[0]), step + 1)
            board.add_image('mask/cloth_mask', _tb_safe_image(cm[0].squeeze(0)), step + 1)

            # keep your existing montage if you want
            board_add_images(board, 'combine', visuals, step + 1)

            board.add_scalar('loss', loss.item(), step + 1)
            board.add_scalar('40*Lgic', (40 * Lgic).item(), step + 1)
            board.add_scalar('Lwarp', Lwarp.item(), step + 1)

            t = time.time() - iter_start_time
            print('step: %8d, time: %.3f, loss: %4f, (40*Lgic): %.8f, Lwarp: %.6f' %
                  (step + 1, t, loss.item(), (40 * Lgic).item(), Lwarp.item()), flush=True)

        if (step + 1) % opt.save_count == 0:
            save_checkpoint(model, os.path.join(
                opt.checkpoint_dir, opt.name, 'step_%06d.pth' % (step + 1)))


def train_tom(opt, train_loader, model, board):
    model.cuda()
    model.train()

    # criterion
    criterionL1 = nn.L1Loss()
    criterionVGG = VGGLoss()
    criterionMask = nn.L1Loss()

    # optimizer
    optimizer = torch.optim.Adam(
        model.parameters(), lr=opt.lr, betas=(0.5, 0.999))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda step: 1.0 -
                                                                                    max(0,
                                                                                        step - opt.keep_step) / float(
        opt.decay_step + 1))

    for step in range(opt.keep_step + opt.decay_step):
        iter_start_time = time.time()
        inputs = train_loader.next_batch()

        im = inputs['image'].cuda()
        im_pose = inputs['pose_image']
        im_h = inputs['head']
        shape = inputs['shape']

        agnostic = inputs['agnostic'].cuda()
        c = inputs['cloth'].cuda()
        cm = inputs['cloth_mask'].cuda()
        pcm = inputs['parse_cloth_mask'].cuda()

        # outputs = model(torch.cat([agnostic, c], 1))
        outputs = model(torch.cat([agnostic, c, cm], 1))
        p_rendered, m_composite = torch.split(outputs, 3, 1)
        p_rendered = F.tanh(p_rendered)
        m_composite = F.sigmoid(m_composite)
        p_tryon = c * m_composite + p_rendered * (1 - m_composite)



        visuals = [[im_h, shape, im_pose],
                   [c, pcm * 2 - 1, m_composite * 2 - 1],
                   [p_rendered, p_tryon, im]]

        loss_l1 = criterionL1(p_tryon, im)
        loss_vgg = criterionVGG(p_tryon, im)
        # loss_mask = criterionMask(m_composite, cm)
        loss_mask = criterionMask(m_composite, pcm)
        loss = loss_l1 + loss_vgg + loss_mask
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


        if (step + 1) % opt.display_count == 0:
            board_add_images(board, 'combine', visuals, step + 1)
            board.add_scalar('metric', loss.item(), step + 1)
            board.add_scalar('L1', loss_l1.item(), step + 1)
            board.add_scalar('VGG', loss_vgg.item(), step + 1)
            board.add_scalar('MaskL1', loss_mask.item(), step + 1)
            t = time.time() - iter_start_time
            print('step: %8d, time: %.3f, loss: %.4f, l1: %.4f, vgg: %.4f, mask: %.4f'
                  % (step + 1, t, loss.item(), loss_l1.item(),
                     loss_vgg.item(), loss_mask.item()), flush=True)

        if (step + 1) % opt.save_count == 0:
            save_checkpoint(model, os.path.join(
                opt.checkpoint_dir, opt.name, 'step_%06d.pth' % (step + 1)))


def main():
    opt = get_opt()
    print(opt)
    print("Start to train stage: %s, named: %s!" % (opt.stage, opt.name))

    # create dataset
    train_dataset = CPDataset(opt)

    # create dataloader
    train_loader = CPDataLoader(opt, train_dataset)

    # visualization
    if not os.path.exists(opt.tensorboard_dir):
        os.makedirs(opt.tensorboard_dir)
    board = SummaryWriter(logdir=os.path.join(opt.tensorboard_dir, opt.name))

    # create model & train & save the final checkpoint
    if opt.stage == 'GMM':
        model = GMM(opt)
        if not opt.checkpoint == '' and os.path.exists(opt.checkpoint):
            load_checkpoint(model, opt.checkpoint)
        train_gmm(opt, train_loader, model, board)
        save_checkpoint(model, os.path.join(
            opt.checkpoint_dir, opt.name, 'gmm_final.pth'))
    elif opt.stage == 'TOM':
        # model = UnetGenerator(25, 4, 6, ngf=64, norm_layer=nn.InstanceNorm2d)  # CP-VTON
        model = UnetGenerator(
            26, 4, 6, ngf=64, norm_layer=nn.InstanceNorm2d)  # CP-VTON+
        if not opt.checkpoint == '' and os.path.exists(opt.checkpoint):
            load_checkpoint(model, opt.checkpoint)
        train_tom(opt, train_loader, model, board)
        save_checkpoint(model, os.path.join(
            opt.checkpoint_dir, opt.name, 'tom_final.pth'))
    else:
        raise NotImplementedError('Model [%s] is not implemented' % opt.stage)

    print('Finished training %s, named: %s!' % (opt.stage, opt.name))


if __name__ == "__main__":
    main()


#########################################---MALE---###################################################
# Train the GMM-male model
# python train.py --name GMM_male --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\male" --datamode train --stage GMM --data_list train_pairs_male.txt --fine_width 192 --fine_height 256 --grid_size 5 --radius 5 -b 4 -j 0 --shuffle
# Check some samples to identify model training correctly
# python viz_gmm_ckpt.py --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\male" --data_list "train_pairs_male.txt" --checkpoint "checkpoints\GMM_male\step_010000.pth" --num_samples 8 --out "Viz\GMM_male_step5000" -j 0 -b 8

# Test the GMM-male model (results are saving to the results folder
#1)  python test.py --name GMM_male --stage GMM --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\male" --datamode test --data_list test_pairs_male.txt --fine_width 192 --fine_height 256 --radius 5 -b 8 -j 4 --checkpoint "checkpoints\GMM_male\gmm_final.pth" --result_dir "result"
# 2) python test.py --name GMM_male --stage GMM --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\male" --datamode train --data_list train_pairs_male.txt --fine_width 192 --fine_height 256 --radius 5 -b 8 -j 4 --checkpoint "checkpoints\GMM_male\gmm_final.pth" --result_dir "result"

#### before start TOM training copy the warp-cloth and warp-mask in to main data directory. ####
#### 1) For tom training copy and paste the warp-cloth and warp-mask from result/GMM_male/train ####
#### 2) For tom testing copy and paste the warp-cloth and warp-mask from result/GMM_male/test   ####

#python train.py --name TOM_male --stage TOM --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\male" --datamode train --data_list train_pairs_male.txt --fine_width 192 --fine_height 256 --radius 5 -b 4 -j 4 --shuffle
# python test.py --name TOM_male --stage TOM --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\male" --datamode test --data_list test_pairs_male.txt -b 8 -j 4 --checkpoint "checkpoints\TOM_male\tom_final.pth"

####################################################################################################




#########################################---FEMALE---###################################################
# Train the GMM-male model
#  python train.py --name GMM_female --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\female" --datamode train --stage GMM --data_list train_pairs_female.txt --fine_width 192 --fine_height 256 --grid_size 5 --radius 5 -b 4 -j 0 --shuffle

# Check some samples to identify model training correctly
# python viz_gmm_ckpt.py --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\female" --data_list "train_pairs_male.txt" --checkpoint "checkpoints\GMM_male\step_010000.pth" --num_samples 8 --out "Viz\GMM_male_step5000" -j 0 -b 8

# Test the GMM-male model (results are saving to the results folder
#1)  python test.py --name GMM_female --stage GMM --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\female" --datamode test --data_list test_pairs_female.txt --fine_width 192 --fine_height 256 --radius 5 -b 8 -j 4 --checkpoint "checkpoints\GMM_female\gmm_final.pth" --result_dir "result"
# 2) python test.py --name GMM_female --stage GMM --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\female" --datamode train --data_list train_pairs_female.txt --fine_width 192 --fine_height 256 --radius 5 -b 8 -j 4 --checkpoint "checkpoints\GMM_female\gmm_final.pth" --result_dir "result"

#### before start TOM training copy the warp-cloth and warp-mask in to main data directory. ####
#### 1) For tom training copy and paste the warp-cloth and warp-mask from result/GMM_male/train ####
#### 2) For tom testing copy and paste the warp-cloth and warp-mask from result/GMM_male/test   ####

#python train.py --name TOM_female --stage TOM --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\female" --datamode train --data_list train_pairs_female.txt --fine_width 192 --fine_height 256 --radius 5 -b 4 -j 4 --shuffle
# python test.py --name TOM_female --stage TOM --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\female" --datamode test --data_list test_pairs_female.txt -b 8 -j 4 --checkpoint "checkpoints\TOM_female\tom_final.pth"

####################################################################################################

#python test.py --name GMM_mix --stage GMM --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\mix" --datamode test --data_list test_pairs_all.txt --fine_width 192 --fine_height 256 --radius 5 -b 8 -j 4 --checkpoint "checkpoints\GMM_mix\gmm_final.pth" --result_dir "result"
# python test.py --name GMM_mix --stage GMM --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\mix" --datamode train --data_list train_pairs_all.txt --fine_width 192 --fine_height 256 --radius 5 -b 8 -j 4 --checkpoint "checkpoints\GMM_mix\gmm_final.pth" --result_dir "result"

# python train.py --name TOM_mix --stage TOM --dataroot "C:\Users\DIlangasekara\Downloads\upper_body\mix" --datamode train --data_list train_pairs_all.txt --fine_width 192 --fine_height 256 --radius 5 -b 4 -j 4 --shuffle


