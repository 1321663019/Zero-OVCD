"""Export Open-CD ChangerEx checkpoint predictions as 0/255 PNG masks.

This uses the original config's deterministic test transforms and model.test_step.
Labels are intentionally not read: inference uses only temporal image pairs.
"""
from __future__ import annotations
import os
from pathlib import Path
import numpy as np


def predict(config_path, checkpoint_path, data_root, split, output_dir, device='cuda:0'):
    import torch
    import cv2
    from mmengine.config import Config
    from mmengine.runner import Runner, load_checkpoint
    from mmengine.registry import init_default_scope
    # Import registrations just as the Open-CD runner does.
    import opencd.datasets  # noqa: F401
    import opencd.models  # noqa: F401
    import opencd.engine  # noqa: F401
    import opencd.visualization  # noqa: F401
    from opencd.registry import MODELS

    checkpoint_path = Path(checkpoint_path).resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    data_root = Path(data_root).resolve()
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    init_default_scope('opencd')
    cfg = Config.fromfile(str(config_path))
    # Do not reload the backbone pretrained weights: this checkpoint includes
    # the full trained model parameters.
    cfg.model.pretrained = None
    dataset = cfg.test_dataloader.dataset
    dataset.data_root = str(data_root)
    dataset.data_prefix = dict(img_path_from=f'{split}/A', img_path_to=f'{split}/B',
                               seg_map_path=None)
    dataset.test_mode = True
    dataset.pipeline = [item for item in dataset.pipeline
                        if item['type'] != 'MultiImgLoadAnnotations']
    dlcfg = cfg.test_dataloader
    dlcfg.batch_size = 1
    dlcfg.num_workers = 0
    dlcfg.persistent_workers = False
    dl = Runner.build_dataloader(dlcfg, seed=0, diff_rank_seed=False)
    model = MODELS.build(cfg.model)
    load_checkpoint(model, str(checkpoint_path), map_location='cpu')
    model.to(device)
    model.eval()
    names = set()
    with torch.no_grad():
        for batch in dl:
            outputs = model.test_step(batch)
            for sample in outputs:
                name = Path(sample.metainfo['img_path'][1]).name
                if name in names or (output_dir/name).exists():
                    raise ValueError(f'Prediction filename collision: {output_dir/name}')
                names.add(name)
                mask = sample.pred_sem_seg.data[0].detach().cpu().numpy()
                if mask.ndim != 2:
                    raise ValueError(f'Unexpected mask shape {mask.shape} for {name}')
                if not cv2.imwrite(str(output_dir/name), (mask.astype(np.uint8)*255)):
                    raise IOError(f'Failed to save {output_dir/name}')
    if not names:
        raise ValueError(f'No images predicted from {data_root}/{split}')
    print(f'{checkpoint_path.name}: split={split}, saved={len(names)} -> {output_dir}')
    return names
