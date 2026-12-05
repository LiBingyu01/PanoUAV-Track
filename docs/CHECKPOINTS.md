# Initialization checkpoints

`configs/checkpoints.json` is authoritative. `python
scripts/download_checkpoints.py --download --model MODEL` installs or links
the required files below `checkpoints/MODEL`; `--strict` verifies them without
network access.

| Model | Required initialization | Source |
|---|---|---|
| DTPTrack | DINOv2 ViT-B/14 | https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth |
| ORTrack | DeiT Tiny | https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth |
| OSTrack | MAE ViT-B | https://dl.fbaipublicfiles.com/mae/pretrain/mae_pretrain_vit_base.pth |
| SGLATrack | DeiT Tiny Distilled | https://dl.fbaipublicfiles.com/deit/deit_tiny_distilled_patch16_224-b40b3cf7.pth |
| DUTrack | Fast-iTPN, BERT cased, BLIP base | https://huggingface.co/xche32/SUTrack ; https://huggingface.co/google-bert/bert-base-cased ; https://huggingface.co/Salesforce/blip-image-captioning-base |
| UETrack | CLIP ViT-L/14, Fast-iTPN Tiny, SUTRACK teacher | https://huggingface.co/kangben258/UETrack |
| UVLTrack | MAE ViT-B, BERT uncased | https://huggingface.co/google-bert/bert-base-uncased |
| SAM 2.1 | Hiera Large | https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt |
| SAM2Long | Hiera Large | https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt |
| SAM 3.1 | multiplex checkpoint/config | https://huggingface.co/facebook/sam3.1 |

Training outputs are not initialization files. The train/eval scripts always
pass the selected final native checkpoint explicitly to inference.
