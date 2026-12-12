"""Corrected anomaly binary task with class3 VideoMAE V2-B 8x4 clips."""

_base_ = ["./galar_mvp_class3_videomaev2_b_8x4_224_weighted_bce.py"]

task_name = "corrected_anomaly_binary"
official_task = "corrected_anomaly_binary"
binary_output_mode = "sigmoid"
target_columns = ["y_anom"]
num_classes = 1

anchor_data = dict(
    root="data/anchors/anomaly",
    train_anchors="train_anchors.csv",
    val_anchors="val_anchors.csv",
    train_frame_index="train_frame_index.csv",
    val_frame_index="val_frame_index.csv",
    frames_root=None,
)

model = dict(cls_head=dict(num_classes=num_classes, multi_class=True))
multilabel_loss = dict(type="MultiLabelBCELoss", loss_weight=1.0, pos_weight="auto", max_pos_weight=20.0)
metrics = dict(primary_metric="frame_auprc", threshold=0.5, aggregation="mean")

work_dir = "outputs/galar_corrected_anomaly_class3_videomaev2_b_8x4_224_weighted_bce"
