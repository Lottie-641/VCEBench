"""Class2 2D+temporal baseline: UniFormerV2-B style ViT-B/16 plus temporal blocks."""

_base_ = ["./base_runtime.py"]

task_name = "pathology_coarse_mvp"
model_class = "class2_2d_temporal"
anchor_input_mode = "clip"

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

clip = dict(clip_len=8, temporal_stride=4)
clip_len = clip["clip_len"]
temporal_stride = clip["temporal_stride"]

image_size = 224
batch_size = 8
eval_batch_size = 16
num_workers = 8
max_open_archives = 128
max_epochs = 30
total_steps = 30000
steps_per_epoch = 1000
sampler = dict(mode="random", replacement=True)
early_stop_patience = 10

# CLIP ViT-B/16 preprocessing, scaled to 0-255 image tensors.
img_mean = [122.7709383, 116.7460125, 104.09373615]
img_std = [68.5005327, 66.6321579, 70.32316305]

model = dict(
    type="ImageTemporalClassifier",
    backbone=dict(
        type="UniFormerV2B",
        frame_model_name="vit_base_patch16_clip_224.openai",
        init_cfg=dict(type="Pretrained", checkpoint="timm://vit_base_patch16_clip_224.openai"),
    ),
    uniformerv2=dict(
        temporal_depth=4,
        num_heads=12,
        mlp_ratio=4.0,
        dropout=0.1,
        conv_kernel_size=3,
        temporal_pool="mean",
        max_clip_len=32,
        freeze_frame_encoder=False,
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

work_dir = "outputs/galar_mvp_class2_uniformerv2_b_8x4_224"
