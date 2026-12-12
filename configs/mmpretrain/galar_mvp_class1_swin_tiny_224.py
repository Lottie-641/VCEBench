"""Class1 image-only baseline: Swin-Tiny target-frame classifier."""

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
batch_size = 64
eval_batch_size = 128
num_workers = 8
max_open_archives = 128
max_epochs = 30
total_steps = 30000
steps_per_epoch = 1000
sampler = dict(mode="random", replacement=True)
early_stop_patience = 10

img_mean = [123.675, 116.28, 103.53]
img_std = [58.395, 57.12, 57.375]

model = dict(
    type="ImageClassifier",
    backbone=dict(
        type="SwinTransformer",
        arch="tiny",
        img_size=224,
        patch_size=4,
        window_size=7,
        init_cfg=dict(type="Pretrained", checkpoint="torchvision://swin_t"),
    ),
    head=dict(num_classes=2, loss=dict(type="BCEWithLogitsLoss", loss_weight=1.0)),
)

train_dataloader = dict(batch_size=batch_size, num_workers=num_workers)
val_dataloader = dict(batch_size=eval_batch_size, num_workers=num_workers)
test_dataloader = dict(batch_size=eval_batch_size, num_workers=num_workers)

optim_wrapper = dict(
    optimizer=dict(type="AdamW", lr=1e-4, weight_decay=0.05, betas=(0.9, 0.999)),
)
param_scheduler = [dict(type="CosineAnnealingLR", T_max=max_epochs, eta_min=1e-6)]

metrics = dict(primary_metric="frame_macro_auprc", threshold=0.5, aggregation="mean")
threshold = 0.5

work_dir = "outputs/galar_mvp_class1_swin_tiny_224"
