# cp_dataset.py
# coding=utf-8

import os
import os.path as osp
import json
from pathlib import Path
from glob import glob
from typing import Optional
import re  # <-- added

import numpy as np
import torch
import torch.utils.data as data
import torchvision.transforms as transforms

from PIL import Image, ImageDraw



def _infer_gender_suffix(line_root: str, tag: Optional[str]) -> str:

    if tag in ('male', 'female'):
        return tag
    last = os.path.basename(os.path.normpath(line_root)).lower()
    if last in ('male', 'female'):
        return last
    s = str(line_root).lower()
    if 'female' in s:
        return 'female'
    if 'male' in s:
        return 'male'
    return 'female'


def _imread_rgb(path):
    im = Image.open(path).convert('RGB')
    return im


def _imread_L(path):
    im = Image.open(path).convert('L')
    return im


def _first_existing(paths):
    for p in paths:
        if p and osp.exists(p):
            return p
    return None


def _stem(path_or_name: str) -> str:

    return osp.splitext(osp.basename(path_or_name))[0]


def _resolve_image_any(root_dir: str, stem: str):

    for ext in ('.jpg', '.png', '.jpeg', '.JPG', '.PNG', '.JPEG'):
        p = osp.join(root_dir, stem + ext)
        if osp.exists(p):
            return p
    hits = []
    for pat in ('*.jpg', '*.png', '*.jpeg', '*.JPG', '*.PNG', '*.JPEG'):
        hits += glob(osp.join(root_dir, stem + pat))
    return hits[0] if hits else None


def split_tag_and_names(line):

    token0 = line.split()[0]
    if ":" in token0:
        tag, rest = line.split(":", 1)
        return tag.strip(), rest.strip()
    return None, line.strip()


def resolve_tag_to_root(base_root, tag):

    if tag is None:
        return base_root
    parent = Path(base_root).parent
    return str(parent / tag)  # e.g., .../upper_body/male or .../upper_body/female


# ---- NEW: support multiple dataroots (e.g., "path\male|path\female") ----
def _parse_multi_roots(dataroot_str: str):

    parts = [p.strip() for p in re.split(r'[|;]', dataroot_str) if p.strip()]
    if len(parts) <= 1:
        return {'_all': parts if parts else [dataroot_str], 'male': None, 'female': None}
    mapping = {'_all': parts, 'male': None, 'female': None}
    for p in parts:
        low = os.path.basename(os.path.normpath(p)).lower()
        if 'female' in low and mapping['female'] is None:
            mapping['female'] = p
        if 'male' in low and mapping['male'] is None:
            mapping['male'] = p
    return mapping


class CPDataset(data.Dataset):


    def __init__(self, opt):
        super().__init__()
        # ---- base setting
        self.opt = opt
        self.root = opt.dataroot                 # may be single path OR 'male|female'
        self.datamode = opt.datamode             # 'train' | 'test'
        self.stage = opt.stage                   # 'GMM' | 'TOM'
        self.data_list = opt.data_list
        self.fine_height = opt.fine_height
        self.fine_width = opt.fine_width
        self.radius = opt.radius

        # multi-root support
        self.roots_map = _parse_multi_roots(self.root)
        multi_mode = len(self.roots_map.get('_all', [])) > 1

        # optional overrides for garments (useful if garments live elsewhere)
        self.cloth_dir_override = getattr(opt, 'cloth_dir', None)
        self.cloth_mask_dir_override = getattr(opt, 'cloth_mask_dir', None)

        # transforms
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        ])


        pairs_path = Path(self.root) / self.data_list
        if not pairs_path.exists():
            if Path(self.data_list).exists():
                pairs_path = Path(self.data_list)
            else:
                # try the first of multiple roots
                if multi_mode:
                    pairs_path = Path(self.roots_map['_all'][0]) / self.data_list
                if not pairs_path.exists():
                    raise FileNotFoundError(f"Pairs file not found: {pairs_path}")

        self.tags = []           # None or 'male' or 'female'
        self.roots_per_line = [] # resolved root per pair
        im_names, c_names = [], []

        with open(pairs_path, 'r', encoding='utf-8') as f:
            for raw in f:
                raw = raw.strip()
                if not raw:
                    continue
                tag, rest = split_tag_and_names(raw)
                parts = rest.split()
                if len(parts) == 1:
                    im_name = parts[0]
                    base = im_name.split('_')[0]
                    c_name = f"{base}_1.jpg"
                else:
                    im_name, c_name = parts[:2]

                # decide which root this line should use
                line_root = None
                if tag in ('male', 'female') and self.roots_map.get(tag):
                    line_root = self.roots_map[tag]

                if line_root is None and multi_mode:
                    # try to find which root actually contains the person image
                    im_stem = _stem(im_name)
                    for r in self.roots_map['_all']:
                        probe = _resolve_image_any(os.path.join(r, 'images'), im_stem)
                        if probe is not None:
                            line_root = r
                            # infer tag from folder name if not provided
                            if tag is None:
                                low = os.path.basename(os.path.normpath(r)).lower()
                                tag = 'male' if 'male' in low else ('female' if 'female' in low else None)
                            break

                if line_root is None:

                    line_root = resolve_tag_to_root(self.root, tag)

                if line_root is None or not os.path.isdir(line_root):
                    raise FileNotFoundError(
                        f"Could not resolve a valid root for line:\n  {raw}\nChecked roots: {self.roots_map}"
                    )

                im_names.append(im_name)
                c_names.append(c_name)
                self.tags.append(tag)
                self.roots_per_line.append(line_root)

        self.im_names = im_names
        self.c_names = c_names

    def name(self):
        return "CPDataset"

    # ---------- robust pose json loader ----------
    @staticmethod
    def _load_pose_json(path):

        with open(path, 'r', encoding='utf-8') as f:
            j = json.load(f)

        # Your format Nx4: [x,y,conf,id]  OR Nx3: [x,y,conf]
        if isinstance(j, dict) and 'keypoints' in j:
            arr = np.array(j['keypoints'], dtype=np.float32)
            if arr.ndim == 2:
                if arr.shape[1] >= 3:
                    return arr[:, :3]
                if arr.shape[1] == 2:
                    ones = np.ones((arr.shape[0], 1), dtype=np.float32)
                    return np.concatenate([arr, ones], axis=1)

        # OpenPose legacy
        if isinstance(j, dict) and 'people' in j and j['people']:
            p0 = j['people'][0]
            for key in ('pose_keypoints', 'pose_keypoints_2d'):
                if key in p0 and isinstance(p0[key], list) and len(p0[key]) >= 3:
                    a = np.array(p0[key], dtype=np.float32).reshape(-1, 3)
                    return a

        # Fallback variants
        for key in ('keypoints_2d',):
            if key in j and isinstance(j[key], list):
                a = np.array(j[key], dtype=np.float32)
                if a.ndim == 2 and a.shape[1] >= 2:
                    if a.shape[1] == 2:
                        ones = np.ones((a.shape[0], 1), dtype=np.float32)
                        a = np.concatenate([a, ones], axis=1)
                    return a[:, :3]

        raise ValueError(f"Unrecognized pose format: {path}")

    def __getitem__(self, index):
        # ---------- per-line root & gender ----------
        line_root = self.roots_per_line[index]
        im_name = self.im_names[index]
        c_name = self.c_names[index]
        base = im_name.split('_')[0]

        # robust gender detection (uses tag if present)
        tag_for_line = self.tags[index] if hasattr(self, 'tags') else None
        gender_suffix = _infer_gender_suffix(line_root, tag_for_line)

        dir_images   = osp.join(line_root, 'images')
        dir_labels   = osp.join(line_root, 'label_maps')
        dir_pose     = osp.join(line_root, 'keypoints')
        dir_dense    = osp.join(line_root, 'dense')  # optional, not used here
        dir_imgparse = osp.join(line_root, f'image-parse-{gender_suffix}')  # optional alternative to label_maps
        dir_human    = osp.join(line_root, f'human-mask-{gender_suffix}')
        dir_onpc     = osp.join(line_root, f'onperson-cloth-mask-{gender_suffix}')  # not used by CP-VTON+
        dir_clothmsk = osp.join(line_root, f'cloth-mask-{gender_suffix}')

        # ---------- person image (resolve ANY ext), then resize ----------
        im_stem = _stem(im_name)
        im_path = _resolve_image_any(dir_images, im_stem)
        if im_path is None:
            raise FileNotFoundError(f"Person image not found (any ext) for stem '{im_stem}' in {dir_images}")
        im_raw = Image.open(im_path).convert('RGB')
        W0, H0 = im_raw.size
        im_resized = im_raw.resize((self.fine_width, self.fine_height), Image.BILINEAR)
        im = self.transform(im_resized)  # [-1,1], 3ch

        # ---------- cloth & cloth mask ----------
        if self.stage == 'GMM':
            # derive garment stem/base from c_name; fallback to person base if c_name missing
            person_base = base
            c_stem = _stem(c_name) if c_name else f"{person_base}_1"
            garment_base = c_stem.split('_')[0]  # e.g., "049908" from "049908_1"

            # resolve garment image
            if self.cloth_dir_override:
                c_path = _resolve_image_any(self.cloth_dir_override, c_stem)
            else:
                c_path = _resolve_image_any(dir_images, c_stem)
                if c_path is None:
                    maybe_cloth_dir = osp.join(line_root, 'cloth')
                    if osp.isdir(maybe_cloth_dir):
                        c_path = _resolve_image_any(maybe_cloth_dir, c_stem)

            if c_path is None:
                raise FileNotFoundError(f"[GMM] Garment image not found (any ext) for stem '{c_stem}'")

            # resolve garment mask (prefer garment_base, then fallback to person_base)
            mask_dir = self.cloth_mask_dir_override or dir_clothmsk
            cm_candidates = [
                osp.join(mask_dir, f"{garment_base}_clothmask.png"),
            ]
            if garment_base != person_base:
                cm_candidates.append(osp.join(mask_dir, f"{person_base}_clothmask.png"))

            cm_path = _first_existing(cm_candidates)
            if cm_path is None:
                tried = "\n    ".join(cm_candidates)
                raise FileNotFoundError(
                    "[GMM] Garment mask not found for this sample. Tried:\n"
                    f"    {tried}\n"
                    "Hint: mask filename must match the GARMENT base (e.g., 049908_clothmask.png)."
                )

            c_img = Image.open(c_path).convert('RGB').resize((self.fine_width, self.fine_height), Image.BILINEAR)
            c = self.transform(c_img)  # [-1,1], 3ch
            cm_img = Image.open(cm_path).convert('L').resize((self.fine_width, self.fine_height), Image.NEAREST)
            cm = torch.from_numpy((np.array(cm_img) >= 128).astype(np.float32)).unsqueeze(0)  # [1,H,W]
        else:
            # TOM: warped cloth/mask follow CP-VTON+ convention under the SAME dataroot split
            im_stem = _stem(im_name)
            wc_path = _first_existing([
                _resolve_image_any(osp.join(line_root, 'warp-cloth'), im_stem),
            ])
            wm_path = _first_existing([
                _resolve_image_any(osp.join(line_root, 'warp-mask'), im_stem),
            ])
            if not (wc_path and wm_path):
                raise FileNotFoundError(
                    f"[TOM] Missing warped inputs (any ext) for '{im_stem}':\n"
                    f"  warp-cloth: {osp.join(line_root, 'warp-cloth')}\n"
                    f"  warp-mask : {osp.join(line_root, 'warp-mask')}\n"
                    "Copy/symlink warped outputs from your GMM run into this split."
                )
            c = self.transform(Image.open(wc_path).convert('RGB').resize((self.fine_width, self.fine_height), Image.BILINEAR))
            cm = torch.from_numpy(
                (np.array(Image.open(wm_path).convert('L').resize((self.fine_width, self.fine_height), Image.NEAREST)) >= 128
                 ).astype(np.float32)
            ).unsqueeze(0)

        # ---------- label map (index PNG) & human mask ----------
        parse_name_default = f"{base}_4.png"
        lab_path = _first_existing([
            osp.join(dir_labels, parse_name_default),
            osp.join(dir_imgparse, parse_name_default),
            osp.join(dir_imgparse, f"{base}_parse.png"),
        ])
        if lab_path is None:
            raise FileNotFoundError(
                f"Label map not found for base {base}. Tried:\n"
                f"  {osp.join(dir_labels, parse_name_default)}\n"
                f"  {osp.join(dir_imgparse, parse_name_default)}\n"
                f"  {osp.join(dir_imgparse, f'{base}_parse.png')}"
            )
        lab_img = Image.open(lab_path).convert('L').resize((self.fine_width, self.fine_height), Image.NEAREST)
        lab = np.array(lab_img, dtype=np.uint8)

        mask_name = f"{base}_humanmask.png"
        human_path = osp.join(dir_human, mask_name)
        if not osp.exists(human_path):
            raise FileNotFoundError(f"Human/body mask not found: {human_path}")
        human_img = Image.open(human_path).convert('L').resize((self.fine_width, self.fine_height), Image.NEAREST)
        parse_shape = (np.array(human_img) > 0).astype(np.float32)  # [H,W], 0/1


        if self.stage == 'GMM':
            parse_head = (lab == 11).astype(np.float32) + (lab == 2).astype(np.float32) + (lab == 3).astype(np.float32)
        else:
            reserved_ids = [11, 2, 3, 14, 15, 12, 13, 6, 5]
            parse_head = np.isin(lab, reserved_ids).astype(np.float32)

        # ---- garment region: prefer on-person cloth mask; fallback to label IDs
        onperson_path = osp.join(dir_onpc, f"{base}_cloth_onperson.png")
        if osp.exists(onperson_path):
            onp_img = Image.open(onperson_path).convert('L').resize((self.fine_width, self.fine_height), Image.NEAREST)
            parse_cloth = (np.array(onp_img) >= 128).astype(np.float32)
        else:
            parse_cloth = np.isin(lab, [4, 7]).astype(np.float32)  # adjust IDs if your schema differs


        parse_shape_ori_img = Image.fromarray((parse_shape * 255).astype(np.uint8))        # 'L'
        parse_shape_s_img   = parse_shape_ori_img.resize((self.fine_width // 16, self.fine_height // 16), Image.BILINEAR)

        # 1-channel tensors in [-1,1]
        shape_1ch = transforms.ToTensor()(
            parse_shape_s_img.resize((self.fine_width, self.fine_height), Image.BILINEAR)
        )  # [1,H,W] in [0,1]
        shape = shape_1ch * 2.0 - 1.0

        shape_ori = transforms.ToTensor()(
            parse_shape_ori_img.resize((self.fine_width, self.fine_height), Image.BILINEAR)
        ) * 2.0 - 1.0  # [1,H,W] in [-1,1]

        phead = torch.from_numpy(parse_head)   # [H,W]
        pcm = torch.from_numpy(parse_cloth)    # [H,W]


        im_c = im * pcm + (1 - pcm)        # [-1,1], fill 1
        im_h = im * phead - (1 - phead)    # [-1,1], fill -1


        pose_json = _first_existing([
            osp.join(dir_pose, f"{base}_2.json"),
            osp.join(dir_pose, im_stem + '_keypoints.json'),
            osp.join(dir_pose, _stem(im_name) + '_keypoints.json'),
        ])
        if pose_json is None:
            raise FileNotFoundError(f"Pose json not found for base {base} in {dir_pose}")
        pose_data = self._load_pose_json(pose_json)  # [N,3] -> (x,y,conf)
        sx = self.fine_width / max(1.0, float(W0))
        sy = self.fine_height / max(1.0, float(H0))
        pose_data[:, 0] *= sx
        pose_data[:, 1] *= sy


        TARGET_KPTS = 18
        point_num = pose_data.shape[0]
        # build enough channels, then pad/truncate to exactly 18
        pose_map = torch.zeros(max(point_num, TARGET_KPTS), self.fine_height, self.fine_width)
        r = self.radius
        im_pose = Image.new('L', (self.fine_width, self.fine_height))
        for i in range(point_num):
            x, y, conf = pose_data[i]
            if x > 1 and y > 1 and conf > 0.05:  # skip missing (-2,-2,0) or very low conf
                rect = (x - r, y - r, x + r, y + r)
                ImageDraw.Draw(im_pose).rectangle(rect, fill='white', outline='white')
                one_map = Image.new('L', (self.fine_width, self.fine_height))
                ImageDraw.Draw(one_map).rectangle(rect, fill='white', outline='white')
                pose_map[i] = transforms.ToTensor()(one_map)[0]
        # ensure exactly 18 channels
        if pose_map.shape[0] < TARGET_KPTS:
            pad = TARGET_KPTS - pose_map.shape[0]
            pose_map = torch.cat([pose_map, torch.zeros(pad, self.fine_height, self.fine_width)], dim=0)
        elif pose_map.shape[0] > TARGET_KPTS:
            pose_map = pose_map[:TARGET_KPTS]

        im_pose = transforms.ToTensor()(im_pose)  # just for visualization


        pcm = pcm.unsqueeze(0)                    # [1,H,W]
        agnostic = torch.cat([shape, im_h, pose_map], 0)  # [22,H,W]

        # ---- grid image for vis (as original code)
        if self.stage == 'GMM':
            # expects grid.png at CWD; if missing, create a blank grid
            grid_path = 'grid.png'
            if osp.exists(grid_path):
                im_g = self.transform(_imread_rgb(grid_path))
            else:
                gimg = Image.new('RGB', (self.fine_width, self.fine_height), (127, 127, 127))
                im_g = self.transform(gimg)
        else:
            im_g = ''

        return {
            'c_name': c_name,
            'im_name': im_name,
            'cloth': c,
            'cloth_mask': cm,
            'image': im,
            'agnostic': agnostic,
            'parse_cloth': im_c,
            'shape': shape,
            'head': im_h,
            'pose_image': im_pose,
            'grid_image': im_g,
            'parse_cloth_mask': pcm,
            'shape_ori': shape_ori,
        }

    def __len__(self):
        return len(self.im_names)


class CPDataLoader(object):
    def __init__(self, opt, dataset):
        super().__init__()
        if opt.shuffle:
            train_sampler = torch.utils.data.sampler.RandomSampler(dataset)
        else:
            train_sampler = None

        self.data_loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=opt.batch_size,
            shuffle=(train_sampler is None),
            num_workers=opt.workers,
            pin_memory=True,
            sampler=train_sampler
        )
        self.dataset = dataset
        self.data_iter = iter(self.data_loader)

    def next_batch(self):
        try:
            batch = next(self.data_iter)
        except StopIteration:
            self.data_iter = iter(self.data_loader)
            batch = next(self.data_iter)
        return batch


if __name__ == "__main__":
    print("Quick check for the adapted CP-VTON+ dataset.")

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataroot", required=True,
        help=".../upper_body/male OR .../upper_body/female; "
             "OR multiple like '...\\male|...\\female'; "
             "for 'all', point to either split and pass tagged lists"
    )
    parser.add_argument("--datamode", default="train")
    parser.add_argument("--stage", default="GMM", choices=["GMM", "TOM"])
    parser.add_argument("--data_list", default="train_pairs.txt")
    parser.add_argument("--fine_width", type=int, default=192)
    parser.add_argument("--fine_height", type=int, default=256)
    parser.add_argument("--radius", type=int, default=3)
    parser.add_argument("--shuffle", action='store_true')
    parser.add_argument("-b", "--batch-size", type=int, default=4)
    parser.add_argument("-j", "--workers", type=int, default=1)
    parser.add_argument("--cloth_dir", default=None, help="override garment image dir (for GMM)")
    parser.add_argument("--cloth_mask_dir", default=None, help="override garment mask dir (for GMM)")
    opt = parser.parse_args()

    dataset = CPDataset(opt)
    loader = CPDataLoader(opt, dataset)
    print('Size of the dataset: %05d, dataloader: %04d' % (len(dataset), len(loader.data_loader)))

    # Fetch a sample quickly
    item = dataset.__getitem__(0)
    print("Sample keys:", list(item.keys()))
