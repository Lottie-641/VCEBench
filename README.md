# VCEBench

Code for **VCEBench: A Large-Scale Video-Centric Benchmark for Video Capsule Endoscopy Analysis**
(AAAI 2027).

Paper: [arXiv:2612.21658](https://arxiv.org/abs/2612.21658)

![VCEBench framework](assets/framework.png)

## Environment

```bash
conda create -n vcebench python=3.11 -y
conda activate vcebench
pip install -r environment/requirements.txt
pip install --no-deps -r environment/requirements-openmmlab.txt
```

Vim-Tiny and VideoMamba-Tiny additionally need the original model sources and the `mamba_ssm`
fork that ships with Vim (not the `mamba-ssm` package from PyPI):

```bash
git clone https://github.com/hustvl/Vim.git           vendor/Vim
git clone https://github.com/OpenGVLab/VideoMamba.git vendor/VideoMamba
git -C vendor/Vim checkout dd0358ad1e42701f22afbefa0717cc8825cf9f45
git -C vendor/VideoMamba checkout 37355c26d0ae99ca2459f6d4044a5f509031a79f
git -C vendor/Vim apply ../../environment/vim_rmsnorm_import.patch
pip install causal-conv1d==1.4.0
(cd vendor/Vim/mamba-1p1p1 && MAMBA_FORCE_BUILD=TRUE pip install . --no-deps --no-build-isolation --force-reinstall)
```

## Data and checkpoints

- [`VCEBench-Data`](https://drive.google.com/drive/folders/1yqYXF6i-nmdf0Bt0PF7wKWiWB2vkP31A?usp=sharing):
  training and validation frames from
  [Galar](https://doi.org/10.1038/s41597-025-05112-7) and the densely annotated
  [Kvasir-Capsule](https://doi.org/10.1038/s41597-021-00920-z) test set.
- [`VCEBench-Checkpoints`](https://drive.google.com/file/d/1EUSoXisUZL9T40n2IEjP2DUAC4u6HcVI/view?usp=sharing):
  trained weights of all models.

```bash
bash scripts/download.sh data                 # requires: pip install gdown
bash scripts/download.sh checkpoints
bash scripts/unpack.sh data        downloads/VCEBench-Data
bash scripts/unpack.sh checkpoints downloads/VCEBench-Checkpoints.tar
```

```
data/
  GalarPack/
    frame_wds/{train,val}/            one JPEG per frame (single-frame models)
    context_block_wds/{train,val}/    blocks of adjacent frames (temporal and video models)
    metadata/                         manifests with the labels and location of every frame
  KvasirCapsule-DenseTest/
    frames/<video_id>.tar             all frames of one examination
    labels/dense_anomaly_labels.csv   video_id, frame_idx, y_anom
    videos.csv
checkpoints/
  anomaly/<model>.pth
  section/<model>.pth
  model_zoo.csv
```

GalarPack can be rebuilt from the original Galar frames
(`<raw_frames_root>/<video_id>/frame_<frame_idx:06d>.PNG`):

```bash
python tools/data/build_galarpack.py \
    --raw_frames_root <raw_frames_root> \
    --labels_root data/GalarPack/source_labels/Labels \
    --corrected_labels data/GalarPack/source_labels/galar_results.csv \
    --output_root <output_root>
```

## Usage

```bash
# Train on the Galar training split, then evaluate on the validation split
NPROC_PER_NODE=4 bash scripts/train_eval.sh <anomaly|section> <model>

# Evaluate a released checkpoint on the Galar validation split
NPROC_PER_NODE=4 bash scripts/eval.sh <anomaly|section> <model>

# Test an anomaly model on the Kvasir-Capsule dense test set
NPROC_PER_NODE=4 bash scripts/test_kvasir_dense.sh <model>
```

`NPROC_PER_NODE` is the number of GPUs and must divide 64. Further options are listed at the top
of each script.

Models: `mobilenetv4_small`, `repvit_m1`, `vim_tiny`, `resnet50`, `swin_tiny`, `convnextv2_tiny`,
`dinov2_base`, `dinov3_base`, `tsm_resnet50`, `tdn_resnet50`, `swin_tiny_tcn`, `x3d_s`,
`movinet_a0`, `videomamba_tiny`, `slowfast_r50`, `video_swin_tiny`, `uniformerv2_b`,
`videomaev2_b`.
