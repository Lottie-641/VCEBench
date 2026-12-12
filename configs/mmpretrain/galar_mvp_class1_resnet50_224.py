"""Class1 image-only baseline: ResNet-50 target-frame classifier."""

_base_ = ["./base_runtime.py"]

task_name = "pathology_coarse_mvp"
model_class = "class1_image_2d"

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

image_size = 224
pre_resized_input = True
batch_size = 128
eval_batch_size = 128
num_workers = 8
max_open_archives = 128
max_epochs = 30
total_steps = 30000
steps_per_epoch = 1000
train_log_interval = 25
sampler = dict(mode="random", replacement=True)
early_stop_patience = 10

img_mean = [123.675, 116.28, 103.53]
img_std = [58.395, 57.12, 57.375]

model = dict(
    type="ImageClassifier",
    backbone=dict(
        type="ResNet",
        depth=50,
        init_cfg=dict(type="Pretrained", checkpoint="torchvision://resnet50"),
    ),
    head=dict(num_classes=2, loss=dict(type="BCEWithLogitsLoss", loss_weight=1.0)),
)

train_dataloader = dict(
    batch_size=batch_size,
    num_workers=num_workers,
    persistent_workers=True,
    prefetch_factor=4,
)
val_dataloader = dict(
    batch_size=eval_batch_size,
    num_workers=num_workers,
    persistent_workers=True,
    prefetch_factor=4,
)
test_dataloader = dict(
    batch_size=eval_batch_size,
    num_workers=num_workers,
    persistent_workers=True,
    prefetch_factor=4,
)

optim_wrapper = dict(
    optimizer=dict(type="SGD", lr=0.01, momentum=0.9, weight_decay=1e-4),
)
param_scheduler = [dict(type="CosineAnnealingLR", T_max=max_epochs, eta_min=1e-6)]

metrics = dict(primary_metric="frame_macro_auprc", threshold=0.5, aggregation="mean")
threshold = 0.5

work_dir = "outputs/galar_mvp_class1_resnet50_224"
