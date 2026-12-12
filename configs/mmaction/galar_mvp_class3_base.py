"""Common MMAction runtime settings for Galar MVP class3 anchor models."""

default_scope = "mmaction"
custom_imports = dict(
    imports=[
        "vcebench.datasets.pathology_coarse_anchor",
        "vcebench.datasets.galar_context_block",
        "vcebench.datasets.pathology_samplers",
        "vcebench.losses.focal_loss",
        "vcebench.models.videomae_v2",
        "vcebench.models.movinet",
    ],
    allow_failed_imports=False,
)

dataset_type = "PathologyCoarseAnchorDataset"
task_name = "pathology_coarse_mvp"
num_classes = 2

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

image_size = 224
resize_short = 256
dataset_normalize = False
max_open_archives = 128
batch_size = 2
eval_batch_size = 2
num_workers = 4
total_steps = 30000
steps_per_epoch = 1000
sampler = dict(mode="random", replacement=True)
enable_early_stopping = False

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
    dataset=dict(type=dataset_type),
)

val_dataloader = dict(
    batch_size=eval_batch_size,
    num_workers=num_workers,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=False, round_up=False),
    dataset=dict(type=dataset_type),
)

test_dataloader = dict(
    batch_size=eval_batch_size,
    num_workers=num_workers,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=False, round_up=False),
    dataset=dict(type=dataset_type),
)

val_evaluator = dict(type="AccMetric")
test_evaluator = dict(type="AccMetric")

train_cfg = dict(type="IterBasedTrainLoop", max_iters=total_steps, val_interval=steps_per_epoch)
val_cfg = dict(type="ValLoop")
test_cfg = dict(type="TestLoop")

default_hooks = dict(
    timer=dict(type="IterTimerHook"),
    logger=dict(type="LoggerHook", interval=50),
    param_scheduler=dict(type="ParamSchedulerHook"),
    checkpoint=dict(
        type="CheckpointHook",
        by_epoch=False,
        interval=steps_per_epoch,
        save_last=True,
        max_keep_ckpts=3,
    ),
    sampler_seed=dict(type="DistSamplerSeedHook"),
    visualization=dict(type="VisualizationHook", enable=False),
)

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0),
    dist_cfg=dict(backend="nccl"),
)

log_level = "INFO"
log_processor = dict(type="LogProcessor", window_size=50, by_epoch=False)
auto_scale_lr = dict(enable=False, base_batch_size=8)

metrics = dict(primary_metric="frame_macro_auprc", threshold=0.5, aggregation="mean")
threshold = 0.5
multilabel_loss = dict(type="TwoHeadBCELoss", loss_weight=1.0)
early_stop_patience = 10
load_from = None
resume = False
