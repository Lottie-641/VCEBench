"""Class3 Video Swin-Tiny main setting: 8x4 clips with weighted BCE."""

_base_ = ["./galar_mvp_class3_video_swin_tiny_8x4_224.py"]

pre_resized_input = True
batch_size = 64
global_batch_size = 64
eval_batch_size = 64
total_steps = 89306
validation_count = 16
steps_per_epoch = 5582
val_interval_steps = 5582
warmup_iters = 4465
sampler = dict(mode="shuffled_no_replacement", replacement=False)
enable_early_stopping = False
train_dataloader = dict(
    batch_size=batch_size,
    sampler=dict(batch_size=batch_size, num_batches=steps_per_epoch, replacement=False),
)
val_dataloader = dict(batch_size=eval_batch_size)
test_dataloader = dict(batch_size=eval_batch_size)
train_cfg = dict(type="IterBasedTrainLoop", max_iters=total_steps, val_interval=val_interval_steps)
param_scheduler = [
    dict(type="LinearLR", start_factor=1e-6, by_epoch=False, begin=0, end=warmup_iters),
    dict(type="CosineAnnealingLR", by_epoch=False, begin=warmup_iters, end=total_steps, eta_min=1e-6),
]
multilabel_loss = dict(type="TwoHeadBCELoss", loss_weight=1.0, pos_weight="auto", max_pos_weight=20.0)
metrics = dict(primary_metric="frame_macro_auprc", threshold=0.5, aggregation="mean")
work_dir = "outputs/galar_mvp_class3_video_swin_tiny_8x4_224_weighted_bce"
