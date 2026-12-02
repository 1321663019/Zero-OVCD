import os
#os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'#将通过.from_pretrained下载的地址从https://huggingface.co改为https://hf-mirror.com。

import torch
from torchvision import transforms
from transformers import AutoImageProcessor, AutoModel,CLIPImageProcessor


@torch.no_grad()
def get_model_and_processor(model_type,device,dino_checkpoint=None,dino_repo=None):
    if model_type == 'DINO':
        processor = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
            ])
        #从https://github.com/facebookresearch/dino的main分支中找到hubconf.py文件,执行函数dino_vitb16(),返回一个预训练模型。
        model = torch.hub.load('facebookresearch/dino:main', 'dino_vitb16').to(device)
    elif model_type == 'DINOv2':
        #从https://hf-mirror.com/facebook/dinov2-base中下载preprocessor的json文件，
        #等同于BitImageProcessor（也就是json中的processor_type）.from_pretrained('facebook/dinov2-base',do_resize=False,do_center_crop=False)
        #transformers库是有BitImageProcessor的，BitImageProcessor.from_pretrained(）会得到初始化好的processor。
        processor = AutoImageProcessor.from_pretrained('facebook/dinov2-base', \
            do_resize=False, do_center_crop=False)#do_resize=False等就是想改json文件的默写参数时才会写的。
        #从https://hf-mirror.com/facebook/dinov2-base中下载config.json文件，
        #等同于dinov2（也就是json中的model_type）.from_pretrained('facebook/dinov2-base').to(device)
        #transformers库是有dinov2的，dinov2.from_pretrained(）会得到初始化好的model。
        model = AutoModel.from_pretrained('facebook/dinov2-base').to(device)
    elif model_type == 'C-RADIOv3-H':
        hf_repo = "nvidia/C-RADIO"
        processor = CLIPImageProcessor.from_pretrained(hf_repo)
        model = AutoModel.from_pretrained(hf_repo, trust_remote_code=True).to(device)
    elif model_type == 'DINOv3':
        if not dino_checkpoint or not dino_repo:
            raise ValueError('Provide DINOv3 checkpoint and local repo paths.')
        processor = transforms.Compose([
            transforms.ToTensor(),
            # transforms.Resize((224, 224), antialias=True),
            transforms.Normalize((0.430, 0.411, 0.296), (0.213, 0.156, 0.143)),
        ])
        ckpt = dino_checkpoint
        REPO_DIR = dino_repo
        model = torch.hub.load(REPO_DIR, 'dinov3_vitl16',source='local',weights=ckpt).to(device)
    return model, processor
