#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LAST-ViT CLIP 推理脚本
=======================

加载训练好的 model_lastvit_clip_best_loss.pt 进行单图分类推理。
与 graph_info.json（含 center_feature_lastvit）配合使用。

用法:
  python inference_lastvit_clip.py \
    --image test.png \
    --checkpoint /path/to/model_lastvit_clip_best_loss.pt \
    --graph-info /path/to/graph_info_epoch20.json

可选:
  --tokenizer-path  CLIP tokenizer 缓存路径（默认自动查找 HF 缓存）
  --topk            返回 Top-K 结果（默认 5）
  --output          结果输出为 JSON 文件
"""

import argparse
import ast
import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn
from PIL import Image
from torchvision.transforms import functional as F, InterpolationMode

warnings.filterwarnings("ignore")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOPK = 5


# =============================================================================
# 模型定义（与训练脚本保持一致）
# =============================================================================

class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model, n_head, mlp_ratio=4.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_head, batch_first=True)
        self.ln_1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, int(d_model * mlp_ratio)),
            QuickGELU(),
            nn.Linear(int(d_model * mlp_ratio), d_model),
        )
        self.ln_2 = nn.LayerNorm(d_model)

    def forward(self, x, attn_mask=None):
        attn_out, _ = self.attn(
            self.ln_1(x), self.ln_1(x), self.ln_1(x),
            attn_mask=attn_mask, need_weights=False
        )
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x


class TransformerWithMask(nn.Module):
    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, attn_mask=None):
        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)
        return x


class LASTViTVisionEncoder(nn.Module):
    """ViT-B/16 + LAST-ViT 频域 token 选择"""
    def __init__(self, embed_dim=512, image_size=224, patch_size=16,
                 width=768, layers=12, heads=12, mlp_ratio=4.0):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.width = width
        scale = width ** -0.5

        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size, bias=False)
        num_patches = self.grid_size * self.grid_size
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn(num_patches + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = nn.Sequential(*[
            ResidualAttentionBlock(width, heads, mlp_ratio) for _ in range(layers)
        ])
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(scale * torch.randn(width, embed_dim))
        self.register_buffer('_cached_gaussian', None, persistent=False)

    def _build_gaussian_kernel(self, device):
        w = self.width
        kernel = torch.exp(-0.5 * (torch.arange(-w//2+1, w//2+1, device=device).float() / (w**0.5)) ** 2)
        return (kernel / kernel.max()).unsqueeze(0).unsqueeze(0)

    def forward(self, x):
        x = self.conv1(x)
        B, C, H, W = x.shape
        x = x.reshape(B, C, H*W).permute(0, 2, 1).contiguous()
        cls_token = self.class_embedding.view(1, 1, -1).expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1) + self.positional_embedding.unsqueeze(0)
        x = self.ln_pre(x)
        x = self.transformer(x)

        # LAST-ViT: frequency-domain token selection
        if self._cached_gaussian is None or self._cached_gaussian.device != x.device:
            self._cached_gaussian = self._build_gaussian_kernel(x.device)
        x_detach = x[:, 1:]
        x_f = torch.fft.fftshift(torch.fft.fft(x_detach, dim=-1), dim=-1)
        x_smooth = torch.fft.ifft(torch.fft.ifftshift(x_f * self._cached_gaussian, dim=-1), dim=-1).real
        diff = x_detach / torch.abs(x_smooth - x_detach).clamp(min=1e-8)
        _, idx = torch.topk(diff, k=1, dim=1, largest=True)
        x = torch.mean(torch.gather(x_detach, 1, idx), dim=1)
        x = self.ln_post(x)
        return x @ self.proj if self.proj is not None else x


class LASTViTCLIP(nn.Module):
    def __init__(self, embed_dim=512, max_text_length=77):
        super().__init__()
        self.vision_encoder = LASTViTVisionEncoder(embed_dim=embed_dim)

    def forward(self, pixel_values):
        return self.vision_encoder(pixel_values)


# =============================================================================
# 模型加载
# =============================================================================

def load_model(checkpoint_path):
    """加载 LAST-ViT CLIP 训练好的 checkpoint（仅 vision_encoder）"""
    print(f"[INIT] 构建 LAST-ViT vision encoder...")

    # 只需要 vision encoder（推理只用图像编码）
    vision_encoder = LASTViTVisionEncoder(embed_dim=512)
    model = nn.Module()
    model.vision_encoder = vision_encoder

    print(f"[INIT] 加载 checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = ckpt.get("model_state_dict", ckpt)

    # 提取 vision_encoder 的权重
    vis_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("vision_encoder."):
            vis_state_dict[k[len("vision_encoder."):]] = v

    missing, unexpected = vision_encoder.load_state_dict(vis_state_dict, strict=False)
    if missing:
        print(f"  [WARN] missing keys: {[k for k in missing if 'cached' not in k][:5]}")
    if unexpected:
        print(f"  [WARN] unexpected keys: {unexpected[:5]}")

    vision_encoder = vision_encoder.to(DEVICE)
    vision_encoder.eval()
    print(f"  ✓ 模型加载完成（{DEVICE}）")
    return vision_encoder


# =============================================================================
# 类别中心向量加载（graph_info.json）
# =============================================================================

def _parse_center_feature(value) -> np.ndarray:
    """解析 graph_info.json 中的 center_feature_lastvit 字段"""
    if isinstance(value, str):
        text = value.strip()
        try:
            value = json.loads(text)
        except Exception:
            value = ast.literal_eval(text)
    arr = np.array(value, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"center feature must be 1D, got shape={arr.shape}")
    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return arr


def load_centers(graph_info_path, field_name="center_feature_lastvit"):
    """从 graph_info.json 加载类别中心向量"""
    with open(graph_info_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    nodes = data.get("nodes", [])
    nodes = sorted(nodes, key=lambda n: int(n.get("node_id", 0)))

    state_list = []
    idx = 0
    for n in nodes:
        desc = str(n.get("state_description", "")).strip()
        center_raw = n.get(field_name, None)
        if not desc or center_raw is None:
            continue
        idx += 1
        cid = f"C{idx}"
        center = _parse_center_feature(center_raw)
        state_list.append({
            "id": cid,
            "node_id": str(n.get("node_id", "")).strip(),
            "name": desc,
            "category": f"{cid}: {desc}",
            "vector": center,
        })

    if not state_list:
        raise RuntimeError(
            f"未从 {graph_info_path} 读取到有效类别中心字段 '{field_name}'。"
            f"可用字段示例: center_feature_lastvit, center_feature_siglip2"
        )
    print(f"[INIT] 加载类别: {len(state_list)} 个")
    return state_list


# =============================================================================
# 图像编码
# =============================================================================

def preprocess_image(image: Image.Image, image_size=224):
    """CLIP 标准预处理：Resize → CenterCrop → ToTensor → Normalize"""
    img = F.resize(image, [image_size, image_size], interpolation=InterpolationMode.BICUBIC)
    img = F.to_tensor(img)
    img = F.normalize(img, mean=[0.48145466, 0.4578275, 0.40821073],
                      std=[0.26862954, 0.26130258, 0.27577711])
    return img.unsqueeze(0)  # [1, 3, 224, 224]


@torch.inference_mode()
def encode_image(vision_encoder, image: Image.Image) -> np.ndarray:
    """提取图像特征向量并 L2 归一化"""
    pixel_values = preprocess_image(image).to(DEVICE)
    feature = vision_encoder(pixel_values)  # [1, 512]
    feature = feature / feature.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    return feature[0].detach().cpu().numpy().astype(np.float32)


# =============================================================================
# 相似度计算
# =============================================================================

def calculate_similarity(feat_np: np.ndarray, state_list: list[dict], topk=5) -> list[dict]:
    """与所有类别中心计算余弦相似度，返回 Top-K"""
    scores = []
    for st in state_list:
        sim = float(np.dot(feat_np, st["vector"]))
        scores.append({
            "id": st["id"],
            "node_id": st["node_id"],
            "name": st["name"],
            "category": st["category"],
            "similarity": sim,
        })
    scores.sort(key=lambda x: x["similarity"], reverse=True)
    return scores[:topk]


# =============================================================================
# 主流程
# =============================================================================

def inference(
    image_path: str,
    checkpoint_path: str,
    graph_info_path: str,
    field_name="center_feature_lastvit",
    topk=5,
) -> list[dict]:
    """完整推理流程：加载模型 → 加载中心 → 编码图片 → 余弦相似度 → 返回 TopK"""
    vision_encoder = load_model(checkpoint_path)
    state_list = load_centers(graph_info_path, field_name)

    print(f"[INFER] 输入图片: {image_path}")
    image = Image.open(image_path).convert("RGB")

    start = time.perf_counter()
    feat = encode_image(vision_encoder, image)
    topk_results = calculate_similarity(feat, state_list, topk)
    elapsed = (time.perf_counter() - start) * 1000

    best = topk_results[0]
    print(f"[RESULT] 最佳匹配: {best['category']}  (相似度={best['similarity']:.4f})")
    print(f"[RESULT] 推理耗时: {elapsed:.2f} ms")

    print(f"\n{'Rank':<6}{'ID':<6}{'相似度':<10}{'描述'}")
    print("-" * 60)
    for rank, item in enumerate(topk_results, 1):
        print(f"{rank:<6}{item['id']:<6}{item['similarity']:.4f}    {item['name']}")

    return topk_results


def main():
    parser = argparse.ArgumentParser(description="LAST-ViT CLIP 单图分类推理")
    parser.add_argument("--image", required=True, help="输入图片路径")
    parser.add_argument("--checkpoint", default="model_lastvit_clip_epoch_10.pt",
                        help="训练好的 .pt 权重文件")
    parser.add_argument("--graph-info", default="graph_info_epoch10.json",
                        help="graph_info JSON 文件")
    parser.add_argument("--field", default="center_feature_lastvit",
                        help="graph_info 中的特征字段名（默认 center_feature_lastvit）")
    parser.add_argument("--topk", type=int, default=5, help="返回 Top-K 结果")
    parser.add_argument("--output", default=None, help="JSON 输出文件路径")
    args = parser.parse_args()

    TOPK = args.topk

    results = inference(
        image_path=args.image,
        checkpoint_path=args.checkpoint,
        graph_info_path=args.graph_info,
        field_name=args.field,
        topk=args.topk,
    )

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n[OUTPUT] 结果已写入: {args.output}")


if __name__ == "__main__":
    main()
