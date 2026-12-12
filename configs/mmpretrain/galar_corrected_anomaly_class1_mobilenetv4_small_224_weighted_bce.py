"""Class1 MobileNetV4-Small for corrected-anomaly binary detection."""

_base_ = ["./galar_mvp_class1_mobilenetv4_small_224_weighted_bce.py"]

task_name = "corrected_anomaly_binary"
model_class = "class1_image_2d"
target_columns = ["y_anom"]

anchor_data = dict(
    root="data/anchors/anomaly",
    train_anchors="train_anchors.csv",
    val_anchors="val_anchors.csv",
    frames_root=None,
    target_columns=target_columns,
)

loss = dict(type="MultiLabelBCEWithLogitsLoss", pos_weight="auto", max_pos_weight=20.0)
metrics = dict(primary_metric="frame_auprc", threshold=0.5, aggregation="mean")
work_dir = "outputs/galar_corrected_anomaly_class1_mobilenetv4_small_224_weighted_bce"
