"""Class3 VideoMamba-Tiny for corrected-anomaly binary detection."""

_base_ = ["./galar_corrected_anomaly_class3_video_swin_tiny_8x4_224_weighted_bce.py"]

custom_imports = dict(
    imports=[
        "vcebench.datasets.pathology_coarse_anchor",
        "vcebench.datasets.galar_context_block",
        "vcebench.datasets.pathology_samplers",
        "vcebench.losses.focal_loss",
        "vcebench.models.videomae_v2",
        "vcebench.models.movinet",
        "vcebench.models.videomamba",
    ],
    allow_failed_imports=False,
)

pretraining = "OpenGVLab VideoMamba-Ti, Kinetics-400, 8-frame 224"
pretrained_checkpoint = (
    "https://huggingface.co/OpenGVLab/VideoMamba/resolve/main/"
    "videomamba_t16_k400_f8_res224.pth"
)
num_classes = 1
image_size = 224
clip_len = 8

model = dict(
    _delete_=True,
    type="Recognizer3D",
    backbone=dict(
        type="VideoMambaBackbone",
        model_name="videomamba_tiny",
        pretrained=pretrained_checkpoint,
        checkpoint_env="VIDEOMAMBA_T16_CHECKPOINT",
        img_size=image_size,
        patch_size=16,
        num_frames=clip_len,
        kernel_size=1,
        channels=3,
        embed_dim=192,
        depth=24,
        drop_rate=0.0,
        drop_path_rate=0.1,
        fc_drop_rate=0.0,
        fused_add_norm=True,
        rms_norm=True,
        residual_in_fp32=True,
        bimamba=True,
    ),
    cls_head=dict(
        type="I3DHead",
        in_channels=192,
        num_classes=num_classes,
        spatial_type="avg",
        dropout_ratio=0.5,
        average_clips="score",
        multi_class=True,
        loss_cls=dict(type="MultiLabelBCELoss", loss_weight=1.0),
    ),
    data_preprocessor=dict(
        type="ActionDataPreprocessor",
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        format_shape="NCTHW",
    ),
    train_cfg=None,
    test_cfg=dict(average_clips="score"),
)

work_dir = "outputs/galar_corrected_anomaly_class3_videomamba_tiny_8x4_224_weighted_bce"
