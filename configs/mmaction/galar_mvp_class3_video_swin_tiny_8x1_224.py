"""Class3 3D baseline: Video Swin-Tiny on anchor-centered clips."""

_base_ = ["./galar_mvp_class3_base.py"]

task_name = "pathology_coarse_mvp"
model_class = "class3_3d_video"
pretraining = "ImageNet-1k + Kinetics-400"
pretrained_checkpoint = (
    "https://download.openmmlab.com/mmaction/v1.0/recognition/swin/"
    "swin-tiny-p244-w877_in1k-pre_8xb8-amp-32x2x1-30e_kinetics400-rgb/"
    "swin-tiny-p244-w877_in1k-pre_8xb8-amp-32x2x1-30e_kinetics400-rgb_20220930-241016b2.pth"
)

anchor_data = dict(
    root="data/anchors/anomaly",
    train_anchors="train_anchors.csv",
    val_anchors="val_anchors.csv",
    test_anchors="test_anchors.csv",
    train_frame_index="train_frame_index.csv",
    val_frame_index="val_frame_index.csv",
    test_frame_index="test_frame_index.csv",
    frames_root=None,
)

num_classes = 2
image_size = 224
resize_short = 256
dataset_normalize = True
max_open_archives = 128
batch_size = 2
eval_batch_size = 2
num_workers = 4
total_steps = 30000
steps_per_epoch = 1000
sampler = dict(mode="random", replacement=True)
enable_early_stopping = False

clip = dict(
    clip_len=8,
    temporal_stride=1,
    anchor_stride=1,
    train_sample_mode="center",
    eval_sample_mode="center",
    pad_mode="edge",
)
clip_len = clip["clip_len"]
temporal_stride = clip["temporal_stride"]

model = dict(
    type="Recognizer3D",
    backbone=dict(
        type="SwinTransformer3D",
        init_cfg=dict(type="Pretrained", checkpoint=pretrained_checkpoint, prefix="backbone."),
        pretrained=None,
        pretrained2d=False,
        arch="tiny",
        patch_size=(2, 4, 4),
        window_size=(8, 7, 7),
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.2,
        patch_norm=True,
    ),
    cls_head=dict(
        type="I3DHead",
        in_channels=768,
        num_classes=num_classes,
        spatial_type="avg",
        dropout_ratio=0.5,
        average_clips="score",
        multi_class=True,
        loss_cls=dict(type="TwoHeadBCELoss", loss_weight=1.0),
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

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=num_workers,
    persistent_workers=True,
    sampler=dict(
        type="PathologyRandomReplacementSampler",
        batch_size=batch_size,
        num_batches=steps_per_epoch,
        replacement=True,
    ),
)
val_dataloader = dict(batch_size=eval_batch_size, num_workers=num_workers, persistent_workers=True)
test_dataloader = dict(batch_size=eval_batch_size, num_workers=num_workers, persistent_workers=True)

train_cfg = dict(type="IterBasedTrainLoop", max_iters=total_steps, val_interval=steps_per_epoch)
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

optim_wrapper = dict(
    optimizer=dict(type="AdamW", lr=1e-4, weight_decay=0.05, betas=(0.9, 0.999)),
    clip_grad=dict(max_norm=40.0, norm_type=2),
)
warmup_iters = 3 * steps_per_epoch
param_scheduler = [
    dict(type="LinearLR", start_factor=0.1, by_epoch=False, begin=0, end=warmup_iters),
    dict(type="CosineAnnealingLR", by_epoch=False, begin=warmup_iters, end=total_steps, eta_min=1e-6),
]

metrics = dict(primary_metric="frame_macro_auprc", threshold=0.5, aggregation="mean")
threshold = 0.5
multilabel_loss = dict(type="TwoHeadBCELoss", loss_weight=1.0)
early_stop_patience = 10

work_dir = "outputs/galar_mvp_class3_video_swin_tiny_8x1_224"
