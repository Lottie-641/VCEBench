"""Class3 VideoMAE V2-B for section classification."""

_base_ = ["./galar_mvp_class3_videomaev2_b_8x4_224_weighted_bce.py"]

task_name = "section"
target_columns = ["mouth", "esophagus", "stomach", "small_intestine", "colon"]
class_column = "section_id"
num_classes = 5

anchor_data = dict(
    root="data/anchors/section",
    train_anchors="train_anchors.csv",
    val_anchors="val_anchors.csv",
    frames_root=None,
    target_columns=target_columns,
)

model = dict(
    cls_head=dict(
        num_classes=num_classes,
        multi_class=False,
        loss_cls=dict(
            type="CrossEntropyLoss",
            loss_weight=1.0,
            class_weight="auto",
            min_class_weight=0.1,
            max_class_weight=20.0,
        ),
    )
)
loss = dict(
    type="CrossEntropyLoss",
    loss_weight=1.0,
    class_weight="auto",
    min_class_weight=0.1,
    max_class_weight=20.0,
)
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
train_dataloader = dict(batch_size=batch_size, sampler=dict(batch_size=batch_size, num_batches=steps_per_epoch, replacement=False))
val_dataloader = dict(batch_size=eval_batch_size)
test_dataloader = dict(batch_size=eval_batch_size)
train_cfg = dict(type="IterBasedTrainLoop", max_iters=total_steps, val_interval=val_interval_steps)
param_scheduler = [
    dict(type="LinearLR", start_factor=1e-6, by_epoch=False, begin=0, end=warmup_iters),
    dict(type="CosineAnnealingLR", by_epoch=False, begin=warmup_iters, end=total_steps, eta_min=1e-6),
]
metrics = dict(primary_metric="frame_macro_f1", aggregation="mean")
work_dir = "outputs/galar_section_class3_videomaev2_b_8x4_224_ce"
