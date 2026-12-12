"""Class1 MobileNetV4-Small for section classification."""

_base_ = ["./galar_mvp_class1_mobilenetv4_small_224_weighted_bce.py"]

task_name = "section"
model_class = "class1_image_2d"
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
    head=dict(
        num_classes=num_classes,
        loss=dict(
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
work_dir = "outputs/galar_section_class1_mobilenetv4_small_224_ce"
