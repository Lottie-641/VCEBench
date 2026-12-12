"""Class3 3D baseline: Video Swin-Tiny on 8-frame clips with stride 4."""

_base_ = ["./galar_mvp_class3_video_swin_tiny_8x1_224.py"]

clip = dict(
    clip_len=8,
    temporal_stride=4,
    anchor_stride=1,
    train_sample_mode="center",
    eval_sample_mode="center",
    pad_mode="edge",
)
clip_len = clip["clip_len"]
temporal_stride = clip["temporal_stride"]

work_dir = "outputs/galar_mvp_class3_video_swin_tiny_8x4_224"
