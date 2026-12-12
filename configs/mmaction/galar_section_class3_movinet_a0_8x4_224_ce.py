"""Class3 MoViNet-A0 for section classification."""

_base_ = ["./galar_mvp_class3_movinet_a0_8x4_224_weighted_bce.py"]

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
metrics = dict(primary_metric="frame_macro_f1", aggregation="mean")
work_dir = "outputs/galar_section_class3_movinet_a0_8x4_224_ce"
