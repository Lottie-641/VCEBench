"""Minimal MMEngine runtime defaults for MMPreTrain experiments."""

custom_imports = dict(
    imports=["mmpretrain", "vcebench.datasets"],
    allow_failed_imports=False,
)

default_scope = "mmpretrain"

default_hooks = dict(
    timer=dict(type="IterTimerHook"),
    logger=dict(type="LoggerHook", interval=50),
    param_scheduler=dict(type="ParamSchedulerHook"),
    checkpoint=dict(type="CheckpointHook", interval=1, max_keep_ckpts=3),
    sampler_seed=dict(type="DistSamplerSeedHook"),
    visualization=dict(type="VisualizationHook", enable=False),
)

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method="fork", opencv_num_threads=0),
    dist_cfg=dict(backend="nccl"),
)

log_level = "INFO"
log_processor = dict(type="LogProcessor", window_size=50, by_epoch=True)

load_from = None
resume = False
