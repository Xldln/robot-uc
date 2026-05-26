#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Standalone SigLIP2 推理脚本：输入图片，输出余弦相似度分类结果。"""

import argparse
import ast
import json
import os
import time
from pathlib import Path
from typing import Optional, Union

import numpy as np
import torch
from PIL import Image
from transformers import AutoModel, AutoProcessor


DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TOPK = 5


# ---------------------------------------------------------------------------
# 模型加载
# ---------------------------------------------------------------------------

def load_model(model_path: str, checkpoint_path: str):
    """加载 SigLIP2 基础模型 + 训练权重

    支持两种模式：
    1. checkpoint_path 是 .pt 文件 — 加载基础模型 + checkpoint 权重（传统方式）
    2. checkpoint_path 是目录 — 直接从目录加载完整 HuggingFace 模型（无需基础模型）
    """
    if os.path.isdir(checkpoint_path):
        print(f"[INIT] 直接从目录加载完整模型: {checkpoint_path}")
        model = AutoModel.from_pretrained(checkpoint_path)
        processor = AutoProcessor.from_pretrained(checkpoint_path)
        model = model.to(DEVICE)
        model.eval()
        return model, processor

    print(f"[INIT] 加载基础模型: {model_path}")
    model = AutoModel.from_pretrained(model_path)
    processor = AutoProcessor.from_pretrained(model_path)

    print(f"[INIT] 加载 checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_state = checkpoint.get("model_state_dict", checkpoint)

    incompatible = model.load_state_dict(model_state, strict=False)
    if getattr(incompatible, "missing_keys", None):
        print(f"[WARN] 缺失键: {incompatible.missing_keys}")
    if getattr(incompatible, "unexpected_keys", None):
        print(f"[WARN] 多余键: {incompatible.unexpected_keys}")

    model = model.to(DEVICE)
    model.eval()
    return model, processor


# ---------------------------------------------------------------------------
# graph_info 加载 —— 类别中心向量
# ---------------------------------------------------------------------------

def _parse_center_feature(value) -> np.ndarray:
    if isinstance(value, str):
        text = value.strip()
        try:
            value = json.loads(text)
        except Exception:
            value = ast.literal_eval(text)

    arr = np.array(value, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"center feature 必须为 1D，当前 shape={arr.shape}")

    norm = np.linalg.norm(arr)
    if norm > 0:
        arr = arr / norm
    return arr


def load_centers(graph_info_path: str) -> list[dict]:
    """从 graph_info JSON 读取每个节点的 state_description 和 center_feature_siglip2"""
    with open(graph_info_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    nodes = data.get("nodes", [])

    def _node_key(n):
        try:
            return int(n.get("node_id", 0))
        except Exception:
            return 10**9

    nodes = sorted(nodes, key=_node_key)

    state_list = []
    idx = 0
    for n in nodes:
        desc = str(n.get("state_description", "")).strip()
        center_raw = n.get("center_feature_siglip2", None)

        if not desc or center_raw is None:
            continue


        idx += 1
        cid = f"C{idx}"
        category_name = f"{cid}: {desc}"
        center = _parse_center_feature(center_raw)

        state_list.append({
            "id": cid,
            "node_id": str(n.get("node_id", "")).strip(),
            "name": desc,
            "category": category_name,
            "vector": center,
        })

    if not state_list:
        raise RuntimeError(f"未从 {graph_info_path} 读取到有效类别中心")

    print(f"[INIT] 加载类别数: {len(state_list)}")
    return state_list


# ---------------------------------------------------------------------------
# SigLIP2 推理 —— 图片 → 特征向量
# ---------------------------------------------------------------------------

@torch.inference_mode()
def encode_image(model, processor, image: Image.Image) -> np.ndarray:
    """对 PIL 图片提取归一化特征向量"""
    inputs = processor(images=[image], return_tensors="pt")
    pixel_values = inputs["pixel_values"].to(DEVICE)

    outputs = model.get_image_features(pixel_values=pixel_values)
    feature = outputs.pooler_output
    feature = feature / (feature.norm(dim=-1, keepdim=True) + 1e-12)

    return feature[0].detach().cpu().numpy().astype(np.float32)


# ---------------------------------------------------------------------------
# 余弦相似度计算（向量已归一化 → 点积即余弦相似度）
# ---------------------------------------------------------------------------

def calculate_similarity(feat_np: np.ndarray, state_list: list[dict]) -> list[dict]:
    """与所有类别中心计算余弦相似度，返回 TopK 结果"""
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
    return scores[:TOPK]


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def inference(
    image_path: str,
    model_path: str,
    checkpoint_path: str,
    graph_info_path: str,
) -> list[dict]:
    """完整推理流程：加载模型 → 加载中心 → 编码图片 → 余弦相似度 → 返回 TopK"""
    model, processor = load_model(model_path, checkpoint_path)
    state_list = load_centers(graph_info_path)

    print(f"[INFER] 输入图片: {image_path}")
    image = Image.open(image_path).convert("RGB")

    start = time.perf_counter()
    feat = encode_image(model, processor, image)
    topk = calculate_similarity(feat, state_list)
    elapsed = (time.perf_counter() - start) * 1000

    best = topk[0]
    print(f"[RESULT] 最佳匹配: {best['category']}  (相似度={best['similarity']:.4f})")
    print(f"[RESULT] 推理耗时: {elapsed:.2f} ms")

    print(f"\n{'Rank':<6}{'ID':<6}{'相似度':<10}{'描述'}")
    print("-" * 60)
    for rank, item in enumerate(topk, 1):
        print(f"{rank:<6}{item['id']:<6}{item['similarity']:.4f}    {item['name']}")

    return topk


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="SigLIP2 单图余弦相似度推理")
    parser.add_argument("--image", required=True,help="输入图片路径")
    parser.add_argument("--model-path", default="/home/kewei/siglip2_train/siglip2-so400m-patch14-224", help="SigLIP2 基础模型目录")
    parser.add_argument("--checkpoint", default="model_siglip2_epoch_20.pt", help="训练好的 .pt 权重文件，或完整 HuggingFace 模型目录")
    parser.add_argument("--graph-info", default="graph_info_epoch20.json", help="graph_info JSON 文件（含 center_feature_siglip2）")
    parser.add_argument("--output", default=None, help="可选：JSON 输出文件路径")
    args = parser.parse_args()

    
    TOPK = 5

    results = inference(
        image_path=args.image,
        model_path=args.model_path,
        checkpoint_path=args.checkpoint,
        graph_info_path=args.graph_info,
    )

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"\n[OUTPUT] 结果已写入: {args.output}")


if __name__ == "__main__":
    main()
