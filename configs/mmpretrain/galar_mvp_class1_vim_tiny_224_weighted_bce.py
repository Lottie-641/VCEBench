"""Class1 Vim-Tiny setting: image-only weighted BCE."""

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
batch_size = 64
global_batch_size = 64
eval_batch_size = 64
num_workers = 8
max_open_archives = 128
total_steps = 89306
validation_count = 16
steps_per_epoch = 5582
val_interval_steps = 5582
warmup_steps = 4465
max_epochs = 16
train_log_interval = 25
sampler = dict(mode="shuffled_no_replacement", replacement=False)
enable_early_stopping = False
compute_complexity = False

img_mean = [123.675, 116.28, 103.53]
img_std = [58.395, 57.12, 57.375]

model = dict(
    type="ImageClassifier",
    backbone=dict(
        type="Vim",
        model_name="vim_tiny_patch16_stride8_224_bimambav2_final_pool_mean_abs_pos_embed_with_midclstok_div2",
        official_module="models_mamba",
        img_size=image_size,
        drop_path_rate=0.0,
        checkpoint_env="VIM_T_CHECKPOINT",
        init_cfg=dict(
            type="Pretrained",
            checkpoint="hf://hustvl/Vim-tiny-midclstok/vim_t_midclstok_ft_78p3acc.pth",
        ),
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
    optimizer=dict(type="AdamW", lr=5e-6, weight_decay=1e-8, betas=(0.9, 0.999), eps=1e-8),
)
scheduler = dict(type="linear_warmup_cosine", warmup_steps=warmup_steps, total_steps=total_steps)
param_scheduler = [dict(type="CosineAnnealingLR", T_max=max_epochs, eta_min=1e-6)]

loss = dict(type="TwoHeadBCEWithLogitsLoss", pos_weight="auto", max_pos_weight=20.0)
metrics = dict(primary_metric="frame_macro_auprc", threshold=0.5, aggregation="mean")
threshold = 0.5

work_dir = "outputs/galar_mvp_class1_vim_tiny_224_weighted_bce"
