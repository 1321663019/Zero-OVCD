"""SMFM semantic identifier and reliability filtering (SegEarth-OV3)."""

from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from torchvision import transforms
from mmseg.structures import SegDataSample
from .segearth_ov3 import SegEarthOV3Segmentation
from PIL import Image
def filter_classes_by_reliability(seg_logit, mask_data, tau=0.4, bg_idx=0, eps=1e-6):
    mask_classes = []

    for proposal_mask in mask_data:
        proposal_mask = torch.tensor(proposal_mask, device=seg_logit.device).to(torch.uint8)
        proposal_mask = F.interpolate(
            proposal_mask[None, None].float(),
            size=(seg_logit.shape[1], seg_logit.shape[2]),
            mode='nearest'
        ).squeeze(0).squeeze(0).to(torch.bool)

        mask_logit = seg_logit[:, proposal_mask].mean(dim=1)

        # 比例归一化，而不是 softmax
        score_sum = mask_logit.sum().clamp_min(eps)
        mask_score = mask_logit / score_sum

        mask_pred = mask_score.argmax(0)

        if mask_pred.item() != bg_idx:
            pred_score = mask_score.max(0)[0]
            bg_score = mask_score[bg_idx]
            reliability_score = pred_score - bg_score
            if reliability_score.item() < tau:
                mask_pred = torch.tensor(bg_idx, device=seg_logit.device)

        mask_classes.append(mask_pred.item())

    return mask_classes
@torch.no_grad()
def get_identifier(
    model_type: str,
    device: str,
    name_list: list,
    processor_config: dict = None,
    model_config: dict = None,
) -> tuple:
    """
    Initializes the model and processor.

    Parameters:
    - model_type (str): Type of the model (e.g., 'SegEarth-OV').
    - device (str): Device to run the model on (e.g., 'cpu', 'cuda').
    - name_list (list): List of names to be processed.
    - processor_config (dict, optional): Configuration dictionary for the processor.
    - model_config (dict, optional): Configuration dictionary for the model.

    Returns:
    - tuple: A tuple containing the model and the processor.
    """

    if model_type == 'SegEarth-OV3':
        # Default model configuration
        default_model_config = {
            'type': 'SegEarthOV3Segmentation',
            'model_type': 'SAM3',
            'slide_stride': 512,
            'slide_crop': 512,
            'confidence_threshold': 0.1,
            'prob_thd': 0.1,
            # Internal path used by SegEarth-OV3; generated on every run.
            'classname_path': str(Path(__file__).resolve().parents[2] / 'class_name.txt'),
            'scales': (0.8, 1.0, 1.2),
        }
        # Update default processor config with provided values
        if model_config:
            default_model_config.update(model_config)
        if model_type == 'SegEarth-OV3':
            processor = transforms.Compose([
                transforms.ToTensor(),])

        # Save class prompts to the exact file consumed by SegEarth-OV3.
        with open(default_model_config['classname_path'], 'w', encoding='utf-8') as writer:
            writer.write('\n'.join(name_list))

        default_model_config.update({'device': device})
        model = SegEarthOV3Segmentation(**default_model_config)
        return model, processor


@torch.no_grad()
def identify(
    img1_path,
    img2_path,
    mask_data: np.array,
    img1_mask_num: int,
    model: torch.nn.Module,
    processor: transforms.Compose,
    model_type: str = 'SegEarth-OV3',
    device: str = 'cuda',
    is_instance_class: bool = True,
) -> np.array:
    if model_type == 'SegEarth-OV3':
        img1 = Image.open(img1_path)
        img1_tensor = processor(img1).unsqueeze(0).to(device)
        data_sample = SegDataSample()
        img_meta1 = {
            'img_path': img1_path,
            'ori_shape': img1.size
        }
        data_sample.set_metainfo(img_meta1)
        img1_mask_classes,seg_logit1 = model.predict(img1_tensor, data_samples=[data_sample], proposal_masks=mask_data)
        img1_mask_classes =filter_classes_by_reliability(seg_logit1, mask_data, tau=0.1, bg_idx=0)
        img2 = Image.open(img2_path)
        img2_tensor = processor(img2).unsqueeze(0).to(device)
        data_sample = SegDataSample()
        img_meta2 = {
            'img_path': img2_path,
            'ori_shape': img2.size
        }
        data_sample.set_metainfo(img_meta2)
        img2_mask_classes,seg_logit2 = model.predict(img2_tensor, data_samples=[data_sample], proposal_masks=mask_data)
        img2_mask_classes=filter_classes_by_reliability(seg_logit2, mask_data, tau=0.1, bg_idx=0)
    else:
        raise NotImplementedError("Model type not supported.")

    # Only for binary classification
    if is_instance_class:  # e.g. building
        change_instance_match = img1_mask_classes[:img1_mask_num] + img2_mask_classes[img1_mask_num:]
        change_idx = np.where((np.array(img1_mask_classes) != np.array(img2_mask_classes))
                              &np.array(change_instance_match).astype(bool))
    else:
        # e.g. tree, low-vegetation
        change_idx = np.where(np.array(img1_mask_classes) != np.array(img2_mask_classes))

    cmasks = np.array(mask_data)[change_idx]
    img1_mask_num = np.sum(change_idx[0] < img1_mask_num)

    # return cmasks, img1_mask_num#单类别
    return cmasks, img1_mask_num,seg_logit1,seg_logit2#多类别