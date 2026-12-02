import math
import torch
import numpy as np
import torch.nn.functional as F
from skimage.filters.thresholding import threshold_otsu


def angle_to_cosine(angle):
    """Convert an angle in degrees to its cosine value."""
    assert 0 <= angle <= 180, "Angle must be between 0 and 180 degrees."
    return math.cos(math.radians(angle))


def cosine_to_angle(cosine):
    """Convert a cosine value to its corresponding angle in degrees."""
    assert -1 <= cosine <= 1, "Cosine value must be between -1 and 1."
    return math.degrees(math.acos(cosine))


def extract_features(image: np.ndarray, model, processor, model_config: dict, device: str) -> torch.Tensor:
    """
    Process the input image and extract features using the specified model.

    Args:
        image (np.ndarray): Input image as a NumPy array.
        model: Pre-trained model for feature extraction.
        processor: Pre-processing function for images.
        model_config (dict): Configuration dictionary containing model type, feature dimension, and patch size.
        device (str): Device to run the model on ('cpu' or 'cuda').

    Returns:
        torch.Tensor: Extracted feature tensor.
    """
    model_type = model_config['model_type']
    feature_dim = model_config['feature_dim']
    patch_size = model_config['patch_size']

    if model_type == 'DINO':
        processed_image = processor(image).unsqueeze(0).to(device)
        h, w = processed_image.shape[-2:]
        # model.get_intermediate_layers(processed_image,n)[X]表示模型倒数第n-X层提取的图像特征。其中X∈[0,n-1]。
        # features为矩阵[CLS token, patch token 1, patch token 2, ...]CLS token为全局特征，patch token为局部区域特征。
        features = model.get_intermediate_layers(processed_image)[0]  # 没写n默认n=1,features是模型倒数第1层即最后一层提取的图像特征。
        # 去掉全局特征[CLS]（即features[:,0]）且把形状变为[1, C, H/patch_size, W/patch_size]。
        features = features[:, 1:].permute(0, 2, 1).view(1, feature_dim, h // patch_size, w // patch_size)
    elif model_type == 'DINOv2':
        processed_image = processor(images=image, return_tensors="pt").to(device)
        h, w = processed_image['pixel_values'].shape[-2:]
        features = model(**processed_image)#features.last_hidden_state.shape: [1, 5330, 768]
        features = features.last_hidden_state[:, 1:].permute(0, 2, 1).view(1, feature_dim, h // patch_size,
                                                                           w // patch_size)#[1, 768, 73, 73]
    elif model_type == 'C-RADIOv3-H':
        processed_image = processor(images=image, return_tensors="pt").to(device)
        pixel_values=processed_image.pixel_values.to(device)
        summary, features = model(pixel_values)#[1, 4096, 1280]
        h, w = pixel_values.shape[-2:]
        features = features.permute(0, 2, 1).view(1, feature_dim, h // patch_size, w // patch_size)#[1, 1280, 64, 64]
    elif model_type == 'DINOv3':
        processed_image = processor(image).unsqueeze(0).to(device)#[1, 3, 224, 224]
        h, w = processed_image.shape[-2:]
        features = model.get_intermediate_layers(processed_image)[0]#(1,196,1024)
        print(f'features.shape={features.shape}')
        features = features.permute(0, 2, 1).view(1, feature_dim, h // patch_size, w // patch_size)
        print(f'features.shape={features.shape}')
    else:
        raise ValueError("Unsupported model type. Use 'DINO' or 'DINOv2'.")

    return features


@torch.no_grad()
def bitemporal_match(
        img1: np.ndarray,
        img2: np.ndarray,
        mask_data: np.ndarray,
        model,
        processor,
        img1_mask_num: int,
        model_config: dict = None,
        device='cpu',
        auto_threshold=False,
        change_confidence_threshold=145,
        mask_source_counts=None,
):
    """
    Perform a bitemporal change detection between two images using a specified model.
    This function is an extension of AnyChange. ``Segment any change. arXiv:2402.01188.``

    Args:
        img1 (np.ndarray): T1 image.
        img2 (np.ndarray): T2 image.
        mask_data (np.ndarray): Mask data for change detection (boolean array).
        model: Pre-trained model for feature extraction.
        processor: Pre-processing function for images.
        img1_mask_num (int): Number of masks from img1 to consider.
        model_config (dict, optional): Configuration dictionary for model parameters.
            Defaults to {'model_type': 'DINO', 'feature_dim': 768, 'patch_size': 16}.
        device (str): Device to run the model on ('cpu' or 'cuda').
        auto_threshold (bool): Whether to compute threshold automatically.
        change_confidence_threshold (float): Threshold for change confidence.

    Returns:
        np.ndarray: Filtered mask data after change detection.
        int: Number of masks retained from img1 after filtering.
    """

    # 没有任何候选时，原实现仍会进行两次昂贵的 DINOv3 前向计算；结果恒为空。
    # 直接返回完全相同的空集合/统计字段。
    if len(mask_data) == 0:
        stats = None
        if mask_source_counts is not None:
            auto1, text1, auto2, text2 = map(int, mask_source_counts)
            assert auto1 + text1 == img1_mask_num
            assert auto2 + text2 == len(mask_data) - img1_mask_num
            stats = {"T1_total": 0, "T2_total": 0, "AUTO_T1": 0, "AUTO_T2": 0}
        return mask_data, 0, stats

    # Set default model configuration if none provided
    if model_config is None:
        model_config = {
            'model_type': 'DINO',
            'feature_dim': 768,
            'patch_size': 16
        }

    # img1_embed是由DINO或DINOV2模型最后一层提取的所有局部区域图像特征,即矩阵[patchtoken1,patchtoken2...]。形状为[1,C,H/patch_size,W/patch_size]
    img1_embed = extract_features(img1, model, processor, model_config, device)  # 输入图像需要时numpy数组
    img2_embed = extract_features(img2, model, processor, model_config, device)

    # 将img1_embed上采样到输入图像的大小(H*W),最后得到img1_embed形状为(C, H, W)
    H, W = img1.shape[:2]
    # 采用双线性插值，align_corners=True表示插值时保留边缘精度。.squeeze_(0)去除batch维度,把(1, C, H, W)变为(C, H, W)
    img1_embed = F.interpolate(img1_embed, size=(H, W), mode='bilinear', align_corners=True).squeeze_(0)
    img2_embed = F.interpolate(img2_embed, size=(H, W), mode='bilinear', align_corners=True).squeeze_(0)

    # 根据双时相图像特征计算的负余弦相似度自动选取阈值
    if auto_threshold:  # 默认False
        # 计算两个特征的负余弦相似度
        cos_similarity = -F.cosine_similarity(img1_embed, img2_embed, dim=0)
        # 把负余弦相似度转换为一维numpy数组
        cos_similarity_flat = cos_similarity.reshape(-1).cpu().numpy()
        # 使用全局自适应阈值选择算法（otsu）自动找出最佳阈值
        threshold = threshold_otsu(cos_similarity_flat)
        # 把阈值y转换为角度形式的阈值x，y=cos(x*Π/180)。y∈[-1,1],x∈[0,180].例如x=60，y=cos（Π/3）=0.5。
        change_confidence_threshold = cosine_to_angle(threshold)

    def _latent_match(mask_data: np.ndarray, img1_embed: torch.Tensor, img2_embed: torch.Tensor):
        # 创建一个存放每个实例掩码区域的负余弦相似度的矩阵（一维向量）
        change_confidence = torch.zeros(len(mask_data), dtype=torch.float32, device=device)
        # 一次传送至多 8 个 bool masks，而后仍逐实例进行完全相同的 GPU masked mean。
        # 分块限制额外显存，且不改变原来的求平均次序和判定阈值。
        for start in range(0, len(mask_data), 8):
            mask_chunk = torch.from_numpy(np.ascontiguousarray(mask_data[start:start + 8])).to(device, dtype=torch.bool)
            for offset, binary_mask in enumerate(mask_chunk):
                i = start + offset
                # img1_embed[:, binary_mask]是只提取实例掩码区域的特征，形状为(C, N)，其中N是掩码区域中像素点的总个数。
                t1_mask_embed = torch.mean(img1_embed[:, binary_mask], dim=-1)  # 沿维度N（对掩码区域的像素点特征取平均值）取平均
                t2_mask_embed = torch.mean(img2_embed[:, binary_mask], dim=-1)
                # 计算负余弦相似度并把每个分数放入change_confidence
                score = -F.cosine_similarity(t1_mask_embed, t2_mask_embed, dim=0)
                change_confidence[i] += score

        # 得到bool型一维向量,其中keep_indices[i]=true表示第i个掩码的负余弦相似度＞设定阈值
        keep_indices = change_confidence > angle_to_cosine(change_confidence_threshold)
        keep_indices = keep_indices.cpu().numpy()  # 把bool型一维向量（tensor型）换为bool型NumPy数组
        # 只保留bool值为true的索引，因此得到的retained_mask_data为通过潜在匹配法过滤后的变化掩码集合
        retained_mask_data = mask_data[keep_indices]
        retained_count_img1 = len(np.where(keep_indices[:img1_mask_num])[0])  # 通过潜在匹配法过滤后的来自图像1的掩码数量。

        return retained_mask_data, retained_count_img1, keep_indices

    # Perform latent matching and return results
    filtered_mask_data, filtered_img1_mask_num, keep_indices = _latent_match(mask_data, img1_embed, img2_embed)
    # 统计（若给了四段长度就算；否则返回 None）
    stats = None
    if mask_source_counts is not None:
        auto1, text1, auto2, text2 = map(int, mask_source_counts)
        assert auto1 + text1 == img1_mask_num, "T1段长度与 img1_mask_num 不一致"
        assert auto2 + text2 == len(mask_data) - img1_mask_num, "T2段长度与 mask_data 不一致"
        stats = {
            "T1_total":filtered_img1_mask_num ,
            "T2_total": len(np.where(keep_indices[img1_mask_num:])[0]) ,
            "AUTO_T1": len(np.where(keep_indices[:auto1])[0]) ,
            "AUTO_T2": len(np.where(keep_indices[img1_mask_num:img1_mask_num+auto2])[0]),
        }
    return filtered_mask_data, filtered_img1_mask_num, stats