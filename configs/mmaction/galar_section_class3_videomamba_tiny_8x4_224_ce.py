"""Class3 VideoMamba-Tiny for section classification."""

_base_ = ["./galar_section_class3_video_swin_tiny_8x4_224_ce.py"]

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
num_classes = 5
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
        average_clips="prob",
        multi_class=False,
        loss_cls=dict(
            type="CrossEntropyLoss",
            loss_weight=1.0,
            class_weight="auto",
            min_class_weight=0.1,
            max_class_weight=20.0,
        ),
    ),
    data_preprocessor=dict(
        type="ActionDataPreprocessor",
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        format_shape="NCTHW",
    ),
    train_cfg=None,
    test_cfg=dict(average_clips="prob"),
)

work_dir = "outputs/galar_section_class3_videomamba_tiny_8x4_224_ce"
