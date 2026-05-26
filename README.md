# robot-uc

Fine-tuning and inference pipeline for robotic grasping classification using CLIP-based vision-language models (SigLIP2, LAST-ViT).

---

## Scripts Overview

| File | Purpose |
|---|---|
| `fine_tuning_lastvit_clip.py` | Fine-tune ViT-B/16 with LAST-ViT frequency-domain token selection + CLIP text encoder using SigLip loss. |
| `fine_tuning_lastvit_clip_quantize.py` | Same as above but with mixed-precision (AMP) quantization support. |
| `fine_tuning_siglip2_fixed_eval.py` | Fine-tune SigLIP2 (naflex) using HuggingFace `AutoModel`/`AutoProcessor` with fixed collation and evaluation. |
| `inference_lastvit_clip.py` | Inference for LAST-ViT CLIP model: classify a single image against a graph-info knowledge base via cosine similarity. |
| `inference_standalone.py` | Standalone SigLIP2 inference: classify images using either a `.pt` checkpoint or a full HF model directory. |
| `padding_img_head.py` | Preprocessing: black-pad the top 25% of training images (used for `task_pencilbag_supple`). |
| `server_modify/ZeroMQServer_lastvit.py` | ZeroMQ-based inference server for LAST-ViT model, receiving base64 images and returning Top-K predictions. |

| `last-vit-openai-clip-pt` | Pre-trained weights: [openai_b_16.pt](https://github.com/ChengShiest/LAST-ViT/releases/download/weights/openai_b_16.pt) |

---

## 脚本概览 (中文)

| 文件 | 作用 |
|---|---|
| `fine_tuning_lastvit_clip.py` | 使用 LAST-ViT 频域令牌选择 + CLIP 文本编码器进行微调，损失函数为 SigLip。 |
| `fine_tuning_lastvit_clip_quantize.py` | 同上，但启用混合精度量化 (AMP)。 |
| `fine_tuning_siglip2_fixed_eval.py` | 使用 HuggingFace `AutoModel`/`AutoProcessor` 微调 SigLIP2，修复了 collation 和评估逻辑。 |
| `inference_lastvit_clip.py` | 加载 LAST-ViT CLIP 模型，对单张图片进行余弦相似度分类推理。 |
| `inference_standalone.py` | 独立的 SigLIP2 推理脚本，支持 `.pt` 权重或完整 HF 模型目录两种模式。 |
| `padding_img_head.py` | 数据预处理：将图片顶部 25% 区域填充为黑色（用于 `task_pencilbag_supple`）。 |
| `server_modify/ZeroMQServer_lastvit.py` | 基于 ZeroMQ 的推理服务，接收 base64 图片并返回 Top-K 分类结果。 |

---

## Acknowledgments / 致谢

Special thanks to **Cheng Shiest** and contributors of [LAST-ViT](https://github.com/ChengShiest/LAST-ViT) for their inspiring work on frequency-domain token selection in Vision Transformers (CVPR 2026). 

特别感谢 **Cheng Shiest** 及 [LAST-ViT](https://github.com/ChengShiest/LAST-ViT) 贡献者的杰出工作与思路启发。

