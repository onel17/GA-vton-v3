# Gender-Aware Virtual Try-On (Upper-Body)

A two-stage, CP-VTON+-style virtual try-on pipeline built on a **custom, gender-split upper-body dataset** prepared from an upper-body wardrobe corpus. The system performs:

1) **Geometric alignment** of an in-shop garment to a target person via thin-plate spline (TPS) warping.  
2) **Image-based try-on synthesis** using a U-Net generator with a soft composition mask, conditioned on a **cloth-agnostic person tensor** (22 channels).

> **Note (prose):** This README describes stages as *geometric alignment* and *try-on synthesis*. CLI flags still use `--stage GMM` and `--stage TOM` for compatibility with the code.

---

## Table of Contents

- [Features](#features)  
- [Environment](#environment)  
- [Dataset Requirements](#dataset-requirements)  
- [Directory Layout](#directory-layout)  
- [Pairs Files](#pairs-files)  
- [Quick Start](#quick-start)  
  - [Train — Geometric Alignment](#train--geometric-alignment)  
  - [Train — Try-On Synthesis](#train--try-on-synthesis)  
  - [Test / Inference](#test--inference)  
  - [Mixed & Cross-Gender Inference](#mixed--cross-gender-inference)  
  - [Negative-Control / Stress Test](#negative-control--stress-test)  
- [Evaluation](#evaluation)  
- [Experiments E1–E4](#experiments-e1e4)  
- [TensorBoard](#tensorboard)  
- [Troubleshooting](#troubleshooting)  
- [Reproducibility Checklist](#reproducibility-checklist)  
- [License](#license)

---

## Features

- **Custom gender-split dataset** (male / female) with a robust loader:
  - Works with *single split* or *multi-root* (e.g., `male|female`) dataroots.
  - Supports **tagged pairs** for mixed evaluations.
  - Resolves images by stem across common extensions (`.jpg/.png/.jpeg`).
- **Cloth-agnostic person representation (22 channels)**:
  - 1 × body-shape map (down/up-sample trick, 1 channel)
  - 3 × head-preserved RGB (face/hair/sunglasses kept)
  - 18 × pose heatmaps (COCO-18)
- **TPS warping** with grid-smoothness regularizer.
- **U-Net generator** produces a rendered person and a soft composition mask for the final composite.
- **Windows-friendly** PowerShell commands and one-liners.
- **In-gender and cross-gender** evaluations with SSIM/PSNR (optional LPIPS/IS).

---

## Environment

```bash
# Python 3.9+ recommended
conda create -n vton python=3.9 -y
conda activate vton

# Core
pip install torch torchvision  # choose builds matching your CUDA
pip install pillow numpy tensorboardX

# Optional metrics
# pip install lpips
```

---

## Dataset Requirements

Per sample (BB=person base, GG=garment base):

- `images/BB_0.jpg|png|jpeg` — **person image** (required)
- `images/BB_1.*` or `cloth/GG_1.*` — **garment image** (required)
- `label_maps/BB_4.png` — **semantic label map** (required)
- `keypoints/BB_2.json` (or `<im_stem>_keypoints.json`) — **pose keypoints** (required)
- `human-mask-<gender>/BB_humanmask.png` — **binary human/body mask** (required)
- `cloth-mask-<gender>/GG_clothmask.png` — **binary garment mask** (required for warping)
- *(optional)* `onperson-cloth-mask-<gender>/BB_cloth_onperson.png`
- *(optional)* `image-parse-<gender>/BB_4.png` or `BB_parse.png`
- *(optional)* `dense/BB_5.png`, `dense/BB_5_uv.npz`

> Warped results from the alignment stage must be placed under `<split-root>/warp-cloth/` and `<split-root>/warp-mask/` before running try-on synthesis.

---

## Directory Layout

```
<split-root>/
├─ images/
│   ├─ BBBBBB_0.jpg
│   └─ BBBBBB_1.jpg
├─ label_maps/
│   └─ BBBBBB_4.png
├─ keypoints/
│   ├─ BBBBBB_2.json
│   └─ BBBBBB_0_keypoints.json
├─ human-mask-<gender>/
│   └─ BBBBBB_humanmask.png
├─ cloth-mask-<gender>/
│   └─ GGGGGG_clothmask.png
├─ onperson-cloth-mask-<gender>/
│   └─ BBBBBB_cloth_onperson.png
├─ image-parse-<gender>/
│   ├─ BBBBBB_4.png
│   └─ BBBBBB_parse.png
├─ dense/
│   ├─ BBBBBB_5.png
│   └─ BBBBBB_5_uv.npz
├─ warp-cloth/
│   └─ BBBBBB_0.jpg
└─ warp-mask/
    └─ BBBBBB_0.jpg
```

> Prepare **two splits**: `.../upper_body/male/` and `.../upper_body/female/`.

---

## Pairs Files

Each line is `person_image [garment_image]`. If the garment is omitted, the loader infers `<person_base>_1`.

```
000123_0.jpg 000123_1.jpg
000456_0.jpg
```

For **mixed runs**, tag lines so the loader resolves the correct split:

```
male:000123_0.jpg 000123_1.jpg
female:000456_0.jpg
```

**PowerShell one-liner to auto-tag** a pairs file by probing `male/images` and `female/images`:

```powershell
$root="C:\path\upper_body"; $in="$root\mix\test_pairs_all.txt"; $out="$root\mix\test_pairs_all_tagged.txt";
$mi=Join-Path $root "male\images"; $fi=Join-Path $root "female\images";
New-Item -ItemType Directory -Force -Path (Split-Path $out) | Out-Null;
"# auto-tagged $(Get-Date -Format s)" | Set-Content $out;
Get-Content $in | % {
  $line=$_.Trim(); if(-not $line){return}
  if($line -match "^\s*(male|female)\s*:"){ Add-Content $out $line; return }
  $parts=-split $line; $stem=[IO.Path]::GetFileNameWithoutExtension($parts[0]);
  $mh=@(Get-ChildItem -LiteralPath $mi -File -Include "$stem.jpg",""$stem.png"",""$stem.jpeg"",""$stem.JPG"",""$stem.PNG"",""$stem.JPEG"").Count -gt 0;
  $fh=@(Get-ChildItem -LiteralPath $fi -File -Include "$stem.jpg",""$stem.png"",""$stem.jpeg"",""$stem.JPG"",""$stem.PNG"",""$stem.JPEG"").Count -gt 0;
  if($mh){ $tag="male" } elseif($fh){ $tag="female" } else { Write-Host "[WARN] $stem not found"; Add-Content $out $line; return }
  Add-Content $out ("{0}:{1}" -f $tag,$line)
};
Write-Host "Wrote $out"
```

---

## Quick Start

### Train — Geometric Alignment
```powershell
python train.py --name ALIGN_female --dataroot "C:\path\upper_body\female" --datamode train --stage GMM --data_list train_pairs_female.txt --fine_width 192 --fine_height 256 --grid_size 5 --radius 5 -b 4 -j 1 --shuffle
```

### Train — Try-On Synthesis

First, place the **warped cloth/mask** from alignment into the split:

```powershell
Copy-Item -Force -Recurse "result\ALIGN_female\test\warp-cloth\*" "C:\path\upper_body\female\warp-cloth\"
Copy-Item -Force -Recurse "result\ALIGN_female\test\warp-mask\*"  "C:\path\upper_body\female\warp-mask\"
```

Then train:
```powershell
python train.py --name SYNTH_female --dataroot "C:\path\upper_body\female" --datamode train --stage TOM --data_list train_pairs_female.txt --fine_width 192 --fine_height 256 -b 4 -j 1 --shuffle
```

### Test / Inference

**Alignment test** (writes `warp-cloth/` & `warp-mask/` under `result\...`):
```powershell
python test.py --name ALIGN_female --stage GMM --dataroot "C:\path\upper_body\female" --datamode test --data_list test_pairs_female.txt -b 8 -j 4 --checkpoint "checkpoints\ALIGN_female\gmm_final.pth" --result_dir "result"
```

**Synthesis test** (writes `try-on/`):
```powershell
python test.py --name SYNTH_female --stage TOM --dataroot "C:\path\upper_body\female" --datamode test --data_list test_pairs_female.txt -b 8 -j 4 --checkpoint "checkpoints\SYNTH_female\tom_final.pth" --result_dir "result"
```



## Experiments E1–E4

| ID | Train data | Test data | Primary question |
|---:|:-----------|:----------|:-----------------|
| E1 | Female     | Female    | In-gender performance for the female subset. |
| E2 | Male       | Male      | In-gender performance for the male subset. |
| E3 | Female     | Male      | Cross-gender generalisation from female to male. |
| E4 | Male       | Female    | Cross-gender generalisation from male to female. |

**How to run**  
- E1/E2: train and test on the *same* split (female/female or male/male).  
- E3/E4: train on one split, test on the other using tagged pairs or multi-root dataroot.  
- Optionally add `test2.py --demo_bad` to stress the model and visualise failure cases.

---

## TensorBoard

```bash
tensorboard --logdir tensorboard
```

You’ll see losses (reconstruction, perceptual, mask), sample grids, and deformation quality.

---

## Troubleshooting

- **“Person image not found … in …/images”**  
  The pairs entry points to a person stem that is not present under the split used for that line. For mixed lists, use **tagged** pairs or `--dataroot "...\male|...\female"`.

- **“Garment mask not found … Tried: …”**  
  The mask must be named by the **garment base**: `GGGGGG_clothmask.png`. If you paired `BB_0.jpg` with `GG_1.jpg`, ensure `cloth-mask-<gender>/GG_clothmask.png` exists (not `BB_clothmask.png`).

- **Cross-gender looks “too good”**  
  Double-check GT construction (same pairs used for testing), confirm resize is applied both sides, and consider `test2.py --demo_bad` to validate sensitivity.

- **LPIPS/IS disabled**  
  Install `lpips` and ensure GPU memory is adequate. You can toggle flags in `eval_tryon_metrics.py`.

---

## Reproducibility Checklist

- [ ] Folder structure as in [Directory Layout](#directory-layout).  
- [ ] Pairs files exist and are consistent with the images.  
- [ ] Warped cloth/mask copied into each split before try-on synthesis.  
- [ ] Checkpoints paths in `train.py`/`test.py` are valid.  
- [ ] GT folder built from the *exact* test pairs.  
- [ ] TensorBoard logs archived with the CLI flags used.

---

## License

For academic/research use. Ensure image and annotation rights for the custom dataset.  
Attribution to the original CP-VTON / CP-VTON+ ideas is appreciated when publishing results.

--- 

**Maintainers:**  
This repository accompanies work on gender-aware virtual try-on using a custom upper-body dataset and a two-stage alignment-and-synthesis pipeline.
