"""Class2 UniFormerV2-B main setting: no-replacement sampler with weighted BCE."""

_base_ = ["./galar_mvp_class2_uniformerv2_b_8x4_224.py"]

pre_resized_input = True
batch_size = 64
global_batch_size = 64
eval_batch_size = 64
total_steps = 89306
validation_count = 16
steps_per_epoch = 5582
val_interval_steps = 5582
warmup_steps = 4465
max_epochs = 16
train_dataloader = dict(batch_size=batch_size)
val_dataloader = dict(batch_size=eval_batch_size)
sampler = dict(mode="shuffled_no_replacement", replacement=False)
enable_early_stopping = False
scheduler = dict(type="linear_warmup_cosine", warmup_steps=warmup_steps, total_steps=total_steps)
loss = dict(type="TwoHeadBCEWithLogitsLoss", pos_weight="auto", max_pos_weight=20.0)
metrics = dict(primary_metric="frame_macro_auprc", threshold=0.5, aggregation="mean")
work_dir = "outputs/galar_mvp_class2_uniformerv2_b_8x4_224_weighted_bce"
