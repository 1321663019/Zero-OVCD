"""SMFM SegEarth-OV3 multiscale semantic-response engine."""

import torch
from torch import nn
import torch.nn.functional as F
from mmseg.models.segmentors import BaseSegmentor
from mmseg.models.data_preprocessor import SegDataPreProcessor
from mmengine.structures import PixelData
from mmseg.registry import MODELS
from PIL import Image

from sam3 import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor


@MODELS.register_module()
class SegEarthOV3Segmentation(BaseSegmentor):
    def __init__(self, classname_path,
                 device=torch.device('cuda'),
                 prob_thd=0.0,
                 bg_idx=0,
                 slide_stride=0,
                 slide_crop=0,
                 confidence_threshold=0.5,
                 use_sem_seg=True,
                 use_presence_score=True,
                 use_transformer_decoder=True,
                 scales=(1.0, 1.5, 2.0),
                 sam3_checkpoint=None,
                 sam3_bpe_path=None,
                 **kwargs):
        super().__init__()
        
        self.device = device
        # Initialize SAM3 model
        model = build_sam3_image_model(
            bpe_path=sam3_bpe_path,
            checkpoint_path=sam3_checkpoint,
            device="cuda"
        )
        self.processor = Sam3Processor(model, confidence_threshold=confidence_threshold, device=device)
        self.query_words, self.query_idx = get_cls_idx(classname_path)
        self.num_cls = max(self.query_idx) + 1
        self.num_queries = len(self.query_idx)
        self.query_idx = torch.Tensor(self.query_idx).to(torch.int64).to(device)
        self.scales = list(scales)
        self.prob_thd = prob_thd
        self.bg_idx = bg_idx
        self.slide_stride = slide_stride
        self.slide_crop = slide_crop
        self.confidence_threshold = confidence_threshold
        self.use_sem_seg = use_sem_seg
        self.use_presence_score = use_presence_score
        self.use_transformer_decoder = use_transformer_decoder

    def _inference_single_view(self, image):
        """Inference on a single PIL image or crop patch."""
        w, h = image.size
        seg_logits = torch.zeros((self.num_queries, h, w), device=self.device)

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            inference_state = self.processor.set_image(image)
            
            for query_idx, query_word in enumerate(self.query_words):
                self.processor.reset_all_prompts(inference_state)
                inference_state = self.processor.set_text_prompt(state=inference_state, prompt=query_word)

                if self.use_transformer_decoder:
                    if inference_state['masks_logits'].shape[0] > 0:
                        inst_len = inference_state['masks_logits'].shape[0]
                        for inst_id in range(inst_len):
                            instance_logits = inference_state['masks_logits'][inst_id].squeeze()
                            instance_score = inference_state['object_score'][inst_id]
                            # instance_mask = inference_state['masks'][inst_id].squeeze()
                            
                            # Handle potential dimension mismatch if SAM3 output differs slightly
                            if instance_logits.shape != (h, w):
                                instance_logits = F.interpolate(
                                    instance_logits.view(1, 1, *instance_logits.shape), 
                                    size=(h, w), 
                                    mode='bilinear', 
                                    align_corners=False
                                ).squeeze()

                            seg_logits[query_idx] = torch.max(seg_logits[query_idx], instance_logits * instance_score)
                    
                if self.use_sem_seg:
                    semantic_logits = inference_state['semantic_mask_logits']
                    if semantic_logits.shape != (h, w):
                            semantic_logits = F.interpolate(
                                semantic_logits, 
                                size=(h, w), 
                                mode='bilinear', 
                                align_corners=False
                            ).squeeze()
                    
                    seg_logits[query_idx] = torch.max(seg_logits[query_idx], semantic_logits)
                
                if self.use_presence_score:
                    seg_logits[query_idx] = seg_logits[query_idx] * inference_state["presence_score"]
                
        return seg_logits

    def slide_inference(self, image, stride, crop_size):
        """Inference by sliding-window with overlap using PIL cropping."""
        w_img, h_img = image.size
        
        if isinstance(stride, int):
            stride = (stride, stride)
        if isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)

        h_stride, w_stride = stride
        h_crop, w_crop = crop_size
        
        # Initialize accumulators
        preds = torch.zeros((self.num_queries, h_img, w_img), device=self.device)
        count_mat = torch.zeros((1, h_img, w_img), device=self.device)
        
        h_grids = max(h_img - h_crop + h_stride - 1, 0) // h_stride + 1
        w_grids = max(w_img - w_crop + w_stride - 1, 0) // w_stride + 1

        for h_idx in range(h_grids):
            for w_idx in range(w_grids):
                y1 = h_idx * h_stride
                x1 = w_idx * w_stride
                y2 = min(y1 + h_crop, h_img)
                x2 = min(x1 + w_crop, w_img)
                
                # Adjust start points to ensure crop size is valid at boundaries
                y1 = max(y2 - h_crop, 0)
                x1 = max(x2 - w_crop, 0)
                
                # Crop via PIL
                crop_img = image.crop((x1, y1, x2, y2))
                
                # Inference on crop
                crop_seg_logit = self._inference_single_view(crop_img)
                
                # Accumulate results
                preds[:, y1:y2, x1:x2] += crop_seg_logit
                count_mat[:, y1:y2, x1:x2] += 1

        assert (count_mat == 0).sum() == 0, "Error: Sparse sliding window coverage."
        
        preds = preds / count_mat
        return preds

    def multi_scale_inference(self, image: Image.Image) -> torch.Tensor:
        """
        多尺度推理：
        - 输入：PIL.Image（原图大小）
        - 输出：融合后的 seg_logits，形状 (num_queries, H, W)
        """
        # 原始尺寸 (W, H)
        w, h = image.size
        # ★ 注意：后面统一按 (H, W) 处理
        H, W = h, w

        # 累加 logits（还没 softmax）
        fused_logits = None
        num_scales = len(self.scales)

        for s in self.scales:
            # 1. 按尺度缩放图片
            if s == 1.0:
                img_s = image
                Hs, Ws = H, W
            else:
                Ws = int(round(W * s))
                Hs = int(round(H * s))
                img_s = image.resize((Ws, Hs), resample=Image.BICUBIC)

            # 2. 在该尺度上跑你原来的单尺度逻辑
            if self.slide_crop > 0 and (self.slide_crop < Ws or self.slide_crop < Hs):
                seg_logits_s = self.slide_inference(img_s, self.slide_stride, self.slide_crop)
            else:
                seg_logits_s = self._inference_single_view(img_s)
            # 此时 seg_logits_s 形状应为 (num_queries, Hs, Ws)

            # 3. 把各尺度结果插值回原始尺度 (H, W)
            if seg_logits_s.shape[-2:] != (H, W):
                seg_logits_s = F.interpolate(
                    seg_logits_s.unsqueeze(0),  # (1, Q, Hs, Ws)
                    size=(H, W),
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0)  # (Q, H, W)

            # 4. 累加 / 平均
            if fused_logits is None:
                fused_logits = seg_logits_s / num_scales
            else:
                fused_logits = fused_logits + seg_logits_s / num_scales

        return fused_logits  # (num_queries, H, W)
    def predict(self, inputs, data_samples, proposal_masks=None):
        if data_samples is not None:
            batch_img_metas = [data_sample.metainfo for data_sample in data_samples]
        else:
            # Fallback for meta info construction
            batch_img_metas = [
                dict(
                    ori_shape=inputs.shape[2:],
                    img_shape=inputs.shape[2:],
                    pad_shape=inputs.shape[2:],
                    padding_size=[0, 0, 0, 0])
            ] * inputs.shape[0]
        mask_classes_all = []
        for i, meta in enumerate(batch_img_metas):
            # Load original image to preserve details for SAM3
            image_path = meta.get('img_path')
            image = Image.open(image_path).convert('RGB')
            ori_shape = meta['ori_shape']
            seg_logits = self.multi_scale_inference(image)

            # Resize to original shape if necessary (e.g. padding effects)
            if seg_logits.shape[-2:] != ori_shape:
                seg_logits = F.interpolate(
                    seg_logits.unsqueeze(0), 
                    size=ori_shape, 
                    mode='bilinear', 
                    align_corners=False
                ).squeeze(0)
            
            # Post-processing
            if self.num_cls != self.num_queries:
                seg_logits = seg_logits.unsqueeze(0)
                cls_index = nn.functional.one_hot(self.query_idx)
                cls_index = cls_index.T.view(self.num_cls, len(self.query_idx), 1, 1)
                seg_logits = (seg_logits * cls_index).max(1)[0]
            if proposal_masks is not None:
                seg_logit = seg_logits * 1.0  # (num_cls, H, W)
                seg_logit = seg_logit.softmax(0)  # 和老版本保持一致

                for proposal_mask in proposal_masks:
                    proposal_mask = torch.tensor(proposal_mask, device=seg_logit.device).to(torch.uint8)
                    proposal_mask = F.interpolate(
                        proposal_mask[None, None].float(),
                        size=(seg_logit.shape[1], seg_logit.shape[2]),
                        mode='nearest'
                    ).squeeze(0).squeeze(0).to(torch.bool)

                    # 每个类别在该掩码区域的平均概率
                    mask_logit = seg_logit[:, proposal_mask].mean(dim=1)  # (num_cls,)
                    mask_pred = mask_logit.argmax(0)

                    # 阈值过滤，低于 prob_thd 的强制设为 bg_idx
                    if mask_logit.max().item() < self.prob_thd:
                        mask_pred = torch.tensor(self.bg_idx, device=seg_logit.device)

                    mask_classes_all.append(mask_pred.item()),seg_logit
            else:
                seg_pred = torch.argmax(seg_logits, dim=0)

                # Apply probability threshold
                max_vals = seg_logits.max(0)[0]
                seg_pred[max_vals < self.prob_thd] = self.bg_idx

                data_samples[i].set_data({
                    'seg_logits': PixelData(**{'data': seg_logits}),
                    'pred_sem_seg': PixelData(**{'data': seg_pred.unsqueeze(0)})
                })

        if proposal_masks is not None:
            return mask_classes_all,seg_logits
        else:
            return data_samples

    def _forward(data_samples):
            """
        """
    
    def inference(self, img, batch_img_metas):
        """
        """

    def encode_decode(self, inputs, batch_img_metas):
        """
        """
    
    def extract_feat(self, inputs):
        """
        """
    
    def loss(self, inputs, data_samples):
        """
        """


def get_cls_idx(path):
    with open(path, 'r') as f:
        name_sets = f.readlines()
    num_cls = len(name_sets)

    class_names, class_indices = [], []
    for idx in range(num_cls):
        names_i = name_sets[idx].split(',')
        names_i = [i.strip() for i in names_i]
        class_names += names_i
        class_indices += [idx for _ in range(len(names_i))]
    class_names = [item.replace('\n', '') for item in class_names]
    return class_names, class_indices