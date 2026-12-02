# Derived LEVIR-CD high-agreement example: warm-up LEVIR settings + user-provided second training loop.
# User-supplied LEVIR-CD second-phase config was unavailable; GPU parity is not established.
_base_ = [
    '../../_base_/models/changer_r18_pre.py',
    '../../common/standard_512x512_40k_levircd.py']

crop_size = (512, 512)
model = dict(
    backbone=dict(
        interaction_cfg=(
            None,
            dict(type='SpatialExchange', p=1/2),
            dict(type='ChannelExchange', p=1/2),
            dict(type='ChannelExchange', p=1/2))
    ),
    decode_head=dict(
        num_classes=2,
        sampler=dict(type='mmseg.OHEMPixelSampler', thresh=0.7, min_kept=100000),
        # test_cfg=dict(mode='slide', crop_size=crop_size, stride=(crop_size[0]//2, crop_size[1]//2)),
    loss_decode=[
        dict(type='SymmetricCELoss', loss_name='loss_sce', loss_weight=1.0, ignore_index=2),
        dict(type='LovaszLoss',classes='present',per_image=False,reduction='none',loss_weight=1.0,loss_name='loss_lovasz'),
        dict(type='DiceLoss', loss_name='loss_dice',loss_weight=1.0, ignore_index=2)
    ]
    ))

train_pipeline = [
    dict(type='MultiImgLoadImageFromFile'),
    dict(type='MultiImgLoadAnnotations'),
    dict(type='MultiImgRandomRotFlip', rotate_prob=0.5, flip_prob=0.5, degree=(-20, 20)),
    dict(type='MultiImgRandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='MultiImgExchangeTime', prob=0.5),
    dict(
        type='MultiImgPhotoMetricDistortion',
        brightness_delta=10,
        contrast_range=(0.8, 1.2),
        saturation_range=(0.8, 1.2),
        hue_delta=10),
    dict(type='MultiImgPackSegInputs')
]

train_dataloader = dict(
    dataset=dict(pipeline=train_pipeline))

# optimizer
optimizer=dict(
    type='AdamW', lr=0.001, betas=(0.9, 0.999), weight_decay=0.05)
optim_wrapper = dict(
    _delete_=True,
    type='OptimWrapper',
    optimizer=optimizer)
# compile = True # use PyTorch 2.x
train_cfg = dict(type='AIO2loops_WHUCD_train2', max_iters=60000, val_interval=500)
val_cfg = dict(type='ValLoop_AIO2_WHUCD_train2')
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=100, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=500,
                    save_best='F1_Prec_mean',rule='greater'),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='CDVisualizationHook', interval=1,
                       img_shape=(1024, 1024, 3)))
param_scheduler = [
    dict(
        type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=1000),
    dict(
        type='PolyLR',
        power=1.0,
        begin=1000,
        end=60000,
        eta_min=1e-6,
        by_epoch=False,
    )
]
# compile = True # use PyTorch 2.x