"""Class3 3D baseline: SlowFast-R50 on 8-frame clips with stride 4."""

_base_ = ["./galar_mvp_class3_base.py"]

task_name = "pathology_coarse_mvp"
model_class = "class3_3d_video"
pretraining = "Kinetics-400"
pretrained_checkpoint = (
    "https://download.openmmlab.com/mmaction/v1.0/recognition/slowfast/"
    "slowfast_r50_8xb8-8x8x1-256e_kinetics400-rgb/"
    "slowfast_r50_8xb8-8x8x1-256e_kinetics400-rgb_20220818-1cb6dfc8.pth"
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
    temporal_stride=4,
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
        type="ResNet3dSlowFast",
        init_cfg=dict(type="Pretrained", checkpoint=pretrained_checkpoint, prefix="backbone."),
        pretrained=None,
        resample_rate=8,
        speed_ratio=8,
        channel_ratio=8,
        slow_pathway=dict(
            type="resnet3d",
            depth=50,
            pretrained=None,
            lateral=True,
            conv1_kernel=(1, 7, 7),
            dilations=(1, 1, 1, 1),
            conv1_stride_t=1,
            pool1_stride_t=1,
            inflate=(0, 0, 1, 1),
        ),
        fast_pathway=dict(
            type="resnet3d",
            depth=50,
            pretrained=None,
            lateral=False,
            base_channels=8,
            conv1_kernel=(5, 7, 7),
            conv1_stride_t=1,
            pool1_stride_t=1,
        ),
    ),
    cls_head=dict(
        type="SlowFastHead",
        in_channels=2304,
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
    optimizer=dict(type="SGD", lr=0.01, momentum=0.9, weight_decay=1e-4),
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

work_dir = "outputs/galar_mvp_class3_slowfast_r50_8x4_224"
