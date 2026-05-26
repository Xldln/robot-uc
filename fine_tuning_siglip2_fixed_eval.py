"""
SigLIP2 Fine-tuning
===================

Fixed version:
  - collate_fn 使用完整 processor 一次调用，自动生成 spatial_shapes（naflex 必需）
  - 训练和测试均使用 image_embeds（经过 visual_projection），保持特征一致
  - 使用 AutoModel 和 AutoProcessor，代码更通用
  - 记录完整的训练配置和数据集信息
  - 修复 BATCH_SIZE > 1 时同类样本被错误视为负样本的问题

Author: Fine-tuned version (SigLIP2 naflex) - Universal
Date: 2026-03-06
"""

import os
import re
import time
import argparse
from datetime import datetime
import json

import numpy as np
import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from transformers import AutoModel, AutoProcessor

from torchvision import transforms


# =============================================================================
# 自定义 JSON 编码器（处理 numpy 类型）
# =============================================================================

class NumpyEncoder(json.JSONEncoder):
    """自定义 JSON 编码器，自动转换 numpy 类型"""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: self.default(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return [self.default(item) for item in obj]
        return super().default(obj)


# =============================================================================
# Image Augmentation
# =============================================================================

class SigLIPAugmentation:
    def __init__(self, is_training=True, augment_config=None):
        self.is_training = is_training

        default_config = {
            'horizontal_flip_prob': 0.5,
            'rotation_degrees': 5,
            'crop_scale': (0.9, 1.0),
            'crop_ratio': (0.95, 1.05),
            'brightness': 0.15,
            'contrast': 0.15,
            'saturation': 0.1,
            'hue': 0.05,
            'grayscale_prob': 0.1,
            'use_blur': False,
            'blur_kernel': 3,
            'blur_sigma': (0.1, 0.3),
        }

        self.config = {**default_config, **(augment_config or {})}
        aug_transforms = []

        if self.is_training:
            # aug_transforms.append(
            #     transforms.RandomHorizontalFlip(p=self.config['horizontal_flip_prob'])
            # )
            # aug_transforms.append(
            #     transforms.RandomRotation(degrees=self.config['rotation_degrees'], fill=0)
            # )
            # aug_transforms.append(
            #     transforms.RandomResizedCrop(
            #         size=224,
            #         scale=self.config['crop_scale'],
            #         ratio=self.config['crop_ratio'],
            #         interpolation=transforms.InterpolationMode.BICUBIC
            #     )
            # )
            aug_transforms.append(
                transforms.ColorJitter(
                    brightness=self.config['brightness'],
                    contrast=self.config['contrast'],
                    saturation=self.config['saturation'],
                    hue=self.config['hue']
                )
            )
            # if self.config['grayscale_prob'] > 0:
            #     aug_transforms.append(
            #         transforms.RandomGrayscale(p=self.config['grayscale_prob'])
            #     )
            # if self.config['use_blur']:
            #     aug_transforms.append(
            #         transforms.GaussianBlur(
            #             kernel_size=self.config['blur_kernel'],
            #             sigma=self.config['blur_sigma']
            #         )
            #     )

        self.augment_transform = transforms.Compose(aug_transforms) if aug_transforms else None

    def __call__(self, image):
        if self.augment_transform is not None:
            image = self.augment_transform(image)
        return image


# =============================================================================
# Configuration
# =============================================================================

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='SigLIP2 Fine-tuning')

    # 训练参数
    parser.add_argument('--epochs', type=int, default=200,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                        help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=0.01,
                        help='Weight decay')
    parser.add_argument('--warmup_epochs', type=int, default=2,
                        help='Number of warmup epochs')
    parser.add_argument('--min_lr', type=float, default=1e-7,
                        help='Minimum learning rate')

    # 评估和保存
    parser.add_argument('--save_every_n_epochs', type=int, default=1,
                        help='Save checkpoint every N epochs')
    parser.add_argument('--max_checkpoints', type=int, default=5,
                        help='Maximum number of checkpoints to keep')
    parser.add_argument('--eval_every_n_epochs', type=int, default=10,
                        help='Evaluate every N epochs')

    # 数据集划分
    parser.add_argument('--val_ratio', type=float, default=0.05,
                        help='Validation set ratio')
    parser.add_argument('--test_ratio', type=float, default=0.1,
                        help='Test set ratio')

    # 早停
    parser.add_argument('--early_stopping', action='store_true', default=True,
                        help='Enable early stopping')
    parser.add_argument('--patience', type=int, default=5,
                        help='Early stopping patience')

    # 模型配置
    parser.add_argument('--siglip_model', type=str,
                        default="/home/kewei/siglip2_train/siglip2-so400m-patch14-224",
                        help='Path to SigLIP model')
    parser.add_argument('--max_text_length', type=int, default=64,
                        help='Maximum text length')
    parser.add_argument('--finetune_strategy', type=str, default='last_n_blocks',
                        choices=['proj_only', 'last_n_blocks', 'all'],
                        help='Fine-tuning strategy')
    parser.add_argument('--num_last_visual_blocks', type=int, default=10,
                        help='Number of last visual blocks to fine-tune')
    parser.add_argument('--num_last_text_blocks', type=int, default=2,
                        help='Number of last text blocks to fine-tune')

    # 数据路径
    parser.add_argument('--image_root', type=str,
                        default="",
                        help='Path to training images')
    parser.add_argument('--text_root', type=str,
                        default="",
                        help='Path to training texts')

    # 保存路径
    parser.add_argument('--model_dir', type=str,
                        default="",
                        help='Directory to save models')
    parser.add_argument('--model_name', type=str, default='model_siglip2',
                        help='Model name')

    # Resume training
    parser.add_argument('--resume_from_checkpoint', type=str, default='',
                        help='Path to checkpoint to resume from')

    # 数据增强
    parser.add_argument('--use_augmentation', action='store_true', default=True,
                        help='Use data augmentation')
    parser.add_argument('--no_augmentation', action='store_true',
                        help='Disable data augmentation')

    # Device
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device to use (cuda:0, cuda:1, cpu)')

    return parser.parse_args()


# =============================================================================
# Configuration
# =============================================================================

class Config:
    # Training parameters (10个类别/每类600样本 = 总数6000，训练数据约3600)
    EPOCHS        = 200         # 减少Epoch数量，由于数据集变大，30轮已有足够多的迭代次数(约 3300 steps)
    BATCH_SIZE    = 64    # Contrastive Loss十分依赖大Batch Size提供负样本，如果显存足够，强烈建议升到 64 甚至 128
    LEARNING_RATE = 1e-4         # 对于SigLIP2微调，1e-4 可能稍大，调至 5e-5 更稳定，能够避免灾难性遗忘
    WEIGHT_DECAY  = 0.01

    # Learning rate scheduler
    SCHEDULER_TYPE = "warmup_cosine"
    WARMUP_EPOCHS  = 2           # 数据量变大，预热所需的Epoch可以适度减小（2个Epoch已有约220 steps）
    MIN_LR         = 1e-7

    # Checkpoint saving
    SAVE_EVERY_N_EPOCHS = 1      # 增加保存频率，避免训练中断
    MAX_CHECKPOINTS     = 5

    # Early stopping
    EARLY_STOPPING = True
    PATIENCE       = 5           # 评估频率增高后，如果连续5次评估（即10个Epoch）不提升，即可停止
    MIN_DELTA      = 1e-4

    # 数据集划分
    VAL_RATIO = 0.05              # 验证集比例（用于分离度评估）
    TEST_RATIO = 0.1             # 测试集比例（用于测试可视化）
    EVAL_EVERY_N_EPOCHS = 10      # 每10个epoch评估一次，每个epoch约有 100多个步长，因此不用等5轮那么久

    SIGLIP_MODEL    = "/home/kewei/siglip2_train/siglip2-so400m-patch14-224"
    MAX_TEXT_LENGTH = 64

    # Fine-tuning strategy
    FINETUNE_STRATEGY      = "last_n_blocks"
    NUM_LAST_VISUAL_BLOCKS = 10
    NUM_LAST_TEXT_BLOCKS   = 2
    TRAIN_VISUAL_PROJ      = True
    TRAIN_TEXT_PROJ        = True

    # # # Data paths
    IMAGE_ROOT = "/home/kewei/siglip2_train/train_data/task_pencilbag_simplify/image_train"
    TEXT_ROOT = "/home/kewei/siglip2_train/train_data/task_pencilbag_simplify/text_train"
    # Save paths
    MODEL_DIR = "/home/kewei/siglip2_train/train_data/task_pencilbag_simplify/vs_lazy_vit"
    # MODEL_DIR = "/home/kewei/spatial_encoder/clip/train/siglip2_output/gift_all_1"
    MODEL_NAME = "model_siglip2"

    # Resume training from checkpoint (如果非空，则从该checkpoint继续训练)
    # 示例: "/home/kewei/spatial_encoder/clip/train/siglip2_output/drawer_c9/model_siglip2_best.pt"
    RESUME_FROM_CHECKPOINT = ""

    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

    # Image augmentation
    USE_AUGMENTATION   = True
    AUGMENTATION_CONFIG = {
        'horizontal_flip_prob': 0.5,
        'rotation_degrees': 5,
        'crop_scale': (0.9, 1.0),
        'crop_ratio': (0.95, 1.05),
        'brightness': 0.15,
        'contrast': 0.15,
        'saturation': 0.1,
        'hue': 0.05,
        'grayscale_prob': 0.1,
        'use_blur': False,
        'blur_kernel': 3,
        'blur_sigma': (0.1, 0.3),
    }

    def to_dict(self):
        """将配置转换为字典"""
        config_dict = {}
        for attr in dir(self):
            if not attr.startswith('_') and attr.isupper():
                value = getattr(self, attr)
                # 跳过方法
                if not callable(value):
                    config_dict[attr] = value
        return config_dict


# =============================================================================
# Configuration Logging
# =============================================================================

def save_training_config(config, dataset_info, model_info, save_dir):
    """
    保存完整的训练配置信息
    
    Args:
        config: Config 对象
        dataset_info: 数据集信息字典
        model_info: 模型信息字典
        save_dir: 保存目录
    """
    os.makedirs(save_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # 1. 保存为 JSON 格式（机器可读）
    json_path = os.path.join(save_dir, "training_config.json")
    
    config_data = {
        'metadata': {
            'timestamp': timestamp,
            'datetime': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'script_name': os.path.basename(__file__),
        },
        'training_parameters': config.to_dict(),
        'dataset_info': dataset_info,
        'model_info': model_info,
    }
    
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(config_data, f, indent=2, ensure_ascii=False)
    
    print(f"✓ Training config saved (JSON): {json_path}")
    
    # 2. 保存为可读文本格式（人类可读）
    txt_path = os.path.join(save_dir, "training_config.txt")
    
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write("="*80 + "\n")
        f.write("SigLIP2 Training Configuration\n")
        f.write("="*80 + "\n\n")
        
        # 元数据
        f.write("[Metadata]\n")
        f.write("-"*80 + "\n")
        f.write(f"Training Started:  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Script:            {os.path.basename(__file__)}\n")
        f.write(f"Working Directory: {os.getcwd()}\n")
        f.write(f"Python Version:    {os.sys.version.split()[0]}\n")
        f.write(f"PyTorch Version:   {torch.__version__}\n")
        f.write("\n")
        
        # 模型配置
        f.write("[Model Configuration]\n")
        f.write("-"*80 + "\n")
        f.write(f"Base Model:        {config.SIGLIP_MODEL}\n")
        f.write(f"Model Type:        {model_info.get('model_type', 'N/A')}\n")
        f.write(f"Total Parameters:  {model_info.get('total_params', 0):,}\n")
        f.write(f"Trainable Params:  {model_info.get('trainable_params', 0):,}\n")
        f.write(f"Trainable Ratio:   {model_info.get('trainable_ratio', 0):.2f}%\n")
        f.write(f"Fine-tune Strategy: {config.FINETUNE_STRATEGY}\n")
        if config.FINETUNE_STRATEGY == "last_n_blocks":
            f.write(f"  - Visual Blocks:  {config.NUM_LAST_VISUAL_BLOCKS}\n")
            f.write(f"  - Text Blocks:    {config.NUM_LAST_TEXT_BLOCKS}\n")
        f.write(f"Train Visual Proj: {config.TRAIN_VISUAL_PROJ}\n")
        f.write(f"Train Text Proj:   {config.TRAIN_TEXT_PROJ}\n")
        f.write(f"Max Text Length:   {config.MAX_TEXT_LENGTH}\n")
        f.write("\n")
        
        # 训练超参数
        f.write("[Training Hyperparameters]\n")
        f.write("-"*80 + "\n")
        f.write(f"Epochs:            {config.EPOCHS}\n")
        f.write(f"Batch Size:        {config.BATCH_SIZE}\n")
        f.write(f"Learning Rate:     {config.LEARNING_RATE}\n")
        f.write(f"Weight Decay:      {config.WEIGHT_DECAY}\n")
        f.write(f"Optimizer:         Adam (betas=(0.9, 0.98), eps=1e-6)\n")
        f.write(f"Device:            {config.DEVICE}\n")
        f.write("\n")
        
        # 学习率调度
        f.write("[Learning Rate Scheduler]\n")
        f.write("-"*80 + "\n")
        f.write(f"Scheduler Type:    {config.SCHEDULER_TYPE}\n")
        if config.SCHEDULER_TYPE == "warmup_cosine":
            f.write(f"Warmup Epochs:     {config.WARMUP_EPOCHS}\n")
        f.write(f"Min Learning Rate: {config.MIN_LR}\n")
        f.write("\n")
        
        # 数据集信息
        f.write("[Dataset Information]\n")
        f.write("-"*80 + "\n")
        f.write(f"Image Root:        {config.IMAGE_ROOT}\n")
        f.write(f"Text Root:         {config.TEXT_ROOT}\n")
        f.write(f"Number of Classes: {dataset_info.get('num_classes', 0)}\n")
        f.write(f"Samples per Class: {dataset_info.get('samples_per_class', 0)}\n")
        f.write(f"Total Samples:     {dataset_info.get('total_samples', 0)}\n")
        f.write(f"Dataset Length:    {dataset_info.get('dataset_length', 0)}\n")
        
        # 类别详情
        if 'class_details' in dataset_info:
            f.write("\nClass Details:\n")
            for class_info in dataset_info['class_details']:
                f.write(f"  {class_info['name']:20s} - "
                       f"{class_info['num_images']:3d} images, "
                       f"{class_info['num_texts']:3d} texts\n")
        f.write("\n")
        
        # 数据增强
        f.write("[Data Augmentation]\n")
        f.write("-"*80 + "\n")
        f.write(f"Use Augmentation:  {config.USE_AUGMENTATION}\n")
        if config.USE_AUGMENTATION:
            aug_config = config.AUGMENTATION_CONFIG
            f.write(f"  - Horizontal Flip Prob: {aug_config['horizontal_flip_prob']}\n")
            f.write(f"  - Rotation Degrees:     {aug_config['rotation_degrees']}\n")
            f.write(f"  - Crop Scale:           {aug_config['crop_scale']}\n")
            f.write(f"  - Crop Ratio:           {aug_config['crop_ratio']}\n")
            f.write(f"  - Brightness:           {aug_config['brightness']}\n")
            f.write(f"  - Contrast:             {aug_config['contrast']}\n")
            f.write(f"  - Saturation:           {aug_config['saturation']}\n")
            f.write(f"  - Hue:                  {aug_config['hue']}\n")
            f.write(f"  - Grayscale Prob:       {aug_config['grayscale_prob']}\n")
            f.write(f"  - Use Blur:             {aug_config['use_blur']}\n")
        f.write("\n")
        
        # Checkpoint 和早停
        f.write("[Checkpoint & Early Stopping]\n")
        f.write("-"*80 + "\n")
        f.write(f"Save Directory:    {config.MODEL_DIR}\n")
        f.write(f"Model Name:        {config.MODEL_NAME}\n")
        f.write(f"Save Every N Epochs: {config.SAVE_EVERY_N_EPOCHS}\n")
        f.write(f"Max Checkpoints:   {config.MAX_CHECKPOINTS}\n")
        f.write(f"Early Stopping:    {config.EARLY_STOPPING}\n")
        if config.EARLY_STOPPING:
            f.write(f"  - Patience:        {config.PATIENCE}\n")
            f.write(f"  - Min Delta:       {config.MIN_DELTA}\n")
        f.write("\n")
        
        # 训练策略
        f.write("[Training Strategy]\n")
        f.write("-"*80 + "\n")
        f.write(f"DataLoader Workers: 4\n")
        f.write(f"Pin Memory:        {config.DEVICE != 'cpu'}\n")
        f.write(f"Drop Last Batch:   True\n")
        f.write(f"Shuffle:           True\n")
        f.write("\n")
        
        f.write("="*80 + "\n")
    
    print(f"✓ Training config saved (TXT):  {txt_path}")
    
    return json_path, txt_path


def collect_dataset_info(dataset, image_root, text_root):
    """
    收集数据集的详细信息
    兼容 GroupedDataset 和 SimpleDataset

    Args:
        dataset: GroupedDataset 或 SimpleDataset 对象
        image_root: 图像根目录
        text_root: 文本根目录

    Returns:
        dataset_info: 数据集信息字典
    """
    # 检测 dataset 类型
    is_grouped = hasattr(dataset, 'num_classes') and hasattr(dataset, 'img_dict')

    if is_grouped:
        # GroupedDataset
        dataset_info = {
            'dataset_type': 'GroupedDataset',
            'num_classes': dataset.num_classes,
            'samples_per_class': dataset.num_samples_per_class,
            'total_samples': dataset.num_classes * dataset.num_samples_per_class,
            'dataset_length': len(dataset),
            'image_root': image_root,
            'text_root': text_root,
            'class_names': dataset.classes,
            'class_details': []
        }

        # 每个类别的详细信息
        for class_name in dataset.classes:
            num_images = len(dataset.img_dict.get(class_name, []))
            num_texts = len(dataset.txt_dict.get(class_name, []))

            dataset_info['class_details'].append({
                'name': class_name,
                'index': dataset.class_to_idx[class_name],
                'num_images': num_images,
                'num_texts': num_texts,
            })
    else:
        # SimpleDataset
        dataset_info = {
            'dataset_type': 'SimpleDataset',
            'num_classes': len(dataset.classes),
            'samples_per_class': 'variable',
            'total_samples': len(dataset.samples),
            'dataset_length': len(dataset),
            'image_root': image_root,
            'text_root': text_root,
            'class_names': dataset.classes,
            'class_details': []
        }

        # 统计每个类别的样本数
        class_counts = {}
        for sample in dataset.samples:
            class_name = sample['class']
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

        # 每个类别的详细信息
        for class_name in dataset.classes:
            dataset_info['class_details'].append({
                'name': class_name,
                'index': dataset.class_to_idx[class_name],
                'num_images': class_counts.get(class_name, 0),
                'num_texts': class_counts.get(class_name, 0),
            })

    return dataset_info


def collect_model_info(model):
    """
    收集模型的详细信息
    
    Args:
        model: 模型对象
    
    Returns:
        model_info: 模型信息字典
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    trainable_param_names = [
        name for name, param in model.named_parameters() if param.requires_grad
    ]
    
    model_info = {
        'model_type': type(model).__name__,
        'total_params': total_params,
        'trainable_params': trainable_params,
        'trainable_ratio': 100 * trainable_params / total_params if total_params > 0 else 0,
        'trainable_param_names': trainable_param_names,
    }
    
    return model_info


# =============================================================================
# Loss Functions
# =============================================================================

class SigLipLoss(nn.Module):
    def forward(self, image_embeds, text_embeds, logit_scale, logit_bias, class_labels=None):
        image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
        text_embeds  = text_embeds  / text_embeds.norm(dim=-1, keepdim=True)

        logits = image_embeds @ text_embeds.T
        logits = logits * logit_scale.exp() + logit_bias

        N      = logits.shape[0]

        # 如果提供了 class_labels，使用基于类别的标签矩阵
        # 这样可以正确处理 BATCH_SIZE > 1 时的情况
        if class_labels is not None:
            labels_row = class_labels.unsqueeze(1)
            labels_col = class_labels.unsqueeze(0)
            # 同类的即为 +1，不同类的即为 -1
            labels = torch.where(labels_row == labels_col, 1.0, -1.0).to(logits.device)
        else:
            # 兼容旧代码：如果没提供 class_labels，使用对角矩阵
            labels = 2 * torch.eye(N, device=logits.device) - 1

        loss = -nn.functional.logsigmoid(labels * logits).mean()

        return loss


# =============================================================================
# Dataset
# =============================================================================

class GroupedDataset(Dataset):
    def __init__(self, image_root, text_root, use_augmentation=False,
                 augmentation_config=None, is_training=True):
        self.image_root       = image_root
        self.text_root        = text_root
        self.use_augmentation = use_augmentation and is_training

        def extract_number(name):
            match = re.search(r'\d+', name)
            return int(match.group()) if match else 0

        self.classes = sorted(
            [d for d in os.listdir(image_root)
             if os.path.isdir(os.path.join(image_root, d))],
            key=extract_number
        )
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        self.img_dict = {}
        self.txt_dict = {}

        for c in self.classes:
            img_dir = os.path.join(image_root, c)
            txt_dir = os.path.join(text_root, c)

            self.img_dict[c] = sorted([
                os.path.join(img_dir, f)
                for f in os.listdir(img_dir)
                if f.lower().endswith('.jpg')
            ])
            self.txt_dict[c] = sorted([
                os.path.join(txt_dir, f)
                for f in os.listdir(txt_dir)
                if f.endswith('.txt')
            ])

        self.num_classes           = len(self.classes)
        self.num_samples_per_class = len(next(iter(self.img_dict.values())))
        self.length                = self.num_samples_per_class

        print(f"Dataset loaded: {self.num_classes} classes, "
              f"{self.num_samples_per_class} samples per class")

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        images = []
        texts  = []
        labels = []

        for c in self.classes:
            rand_idx = np.random.randint(0, len(self.img_dict[c]))
            # 使用with语句确保图像文件句柄被正确关闭
            with Image.open(self.img_dict[c][rand_idx]) as img_file:
                img = img_file.convert('RGB')
                img.load()  # 确保像素数据加载到内存
            with open(self.txt_dict[c][rand_idx], 'r', encoding='utf-8') as f:
                text = f.read().strip()

            images.append(img)
            texts.append(text)
            labels.append(self.class_to_idx[c])

        perm   = np.random.permutation(self.num_classes)
        images = [images[i] for i in perm]
        texts  = [texts[i]  for i in perm]
        labels = [labels[i] for i in perm]

        return {
            'P': images,
            'T': texts,
            'L': torch.tensor(labels, dtype=torch.long)
        }


class SimpleDataset(Dataset):
    """
    简单数据集：每次返回单个样本，支持train/val/test三份划分
    避免GroupedDataset的同类别文本共享问题
    """
    def __init__(self, image_root, text_root, use_augmentation=False,
                 augmentation_config=None, is_training=True,
                 val_ratio=0.2, test_ratio=0.2, split='train'):
        """
        Args:
            val_ratio: 验证集比例
            test_ratio: 测试集比例
            split: 'train', 'val', 或 'test'
        """
        self.image_root = image_root
        self.text_root = text_root
        self.use_augmentation = use_augmentation and is_training
        self.val_ratio = val_ratio
        self.test_ratio = test_ratio
        self.split = split

        # 设置数据增强
        if self.use_augmentation and augmentation_config:
            self.augment_fn = SigLIPAugmentation(
                is_training=True,
                augment_config=augmentation_config
            )
        else:
            self.augment_fn = None

        # 提取数字排序
        def extract_number(name):
            match = re.search(r'\d+', name)
            return int(match.group()) if match else 0

        # 加载所有类别
        self.classes = sorted(
            [d for d in os.listdir(image_root)
             if os.path.isdir(os.path.join(image_root, d))],
            key=extract_number
        )
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        # 收集所有样本
        all_samples = []
        for c in self.classes:
            img_dir = os.path.join(image_root, c)
            txt_dir = os.path.join(text_root, c)

            img_files = sorted([
                f for f in os.listdir(img_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.webp'))
            ])

            for img_file in img_files:
                base_name = os.path.splitext(img_file)[0]
                txt_file = base_name + '.txt'
                img_path = os.path.join(img_dir, img_file)
                txt_path = os.path.join(txt_dir, txt_file)

                if os.path.exists(txt_path):
                    all_samples.append({
                        'class': c,
                        'image_path': img_path,
                        'text_path': txt_path
                    })

        # 划分数据集
        self.samples = self._split_samples(all_samples)

        print(f"SimpleDataset ({split}): {len(self.samples)} samples from {len(self.classes)} classes")

    def _split_samples(self, all_samples):
        """按类别划分数据集，保持类别分布"""
        split_samples = []

        # 按类别分组
        class_samples = {}
        for sample in all_samples:
            c = sample['class']
            if c not in class_samples:
                class_samples[c] = []
            class_samples[c].append(sample)

        # 对每个类别进行划分
        for samples in class_samples.values():
            n_total = len(samples)
            n_val = int(n_total * self.val_ratio)
            n_test = int(n_total * self.test_ratio)
            n_train = n_total - n_val - n_test

            # 打乱索引
            indices = np.random.permutation(n_total)

            if self.split == 'train':
                selected_indices = indices[:n_train]
            elif self.split == 'val':
                selected_indices = indices[n_train:n_train + n_val]
            else:  # test
                selected_indices = indices[n_train + n_val:]

            split_samples.extend([samples[i] for i in selected_indices])

        return split_samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # 加载图像
        with Image.open(sample['image_path']) as img_file:
            image = img_file.convert('RGB')
            image.load()

        # 应用数据增强
        if self.augment_fn is not None:
            image = self.augment_fn(image)

        # 加载文本
        with open(sample['text_path'], 'r', encoding='utf-8') as f:
            text = f.read().strip()

        return {
            'image': image,
            'text': text,
            'label': self.class_to_idx[sample['class']],
            'class': sample['class']
        }


def make_collate_fn(processor, config, use_augmentation=False, augmentation_config=None):
    """
    [FIX 1] 使用完整 processor 一次性调用，而不是分开调用 image_processor 和 tokenizer。
    naflex 模型需要 spatial_shapes，只有完整 processor 调用才会自动生成该字段。
    分开调用 processor.image_processor() 不会产生 spatial_shapes，导致 model forward 报错。
    """
    augment_fn = None
    if use_augmentation and augmentation_config:
        augment_fn = SigLIPAugmentation(is_training=True, augment_config=augmentation_config)

    def collate_fn(batch):
        all_images = [img  for item in batch for img  in item['P']]
        all_texts  = [text for item in batch for text in item['T']]
        labels     = torch.stack([item['L'] for item in batch]).view(-1)

        if augment_fn is not None:
            all_images = [augment_fn(img) for img in all_images]

        # [FIX 1] 用完整 processor 一次调用
        # naflex processor 在处理图像时会自动计算并返回 spatial_shapes
        inputs = processor(
            text=all_texts,
            images=all_images,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=config.MAX_TEXT_LENGTH
        )

        # attention_mask 兜底（部分 tokenizer 不返回）
        if 'attention_mask' in inputs:
            attention_mask = inputs['attention_mask']
        else:
            attention_mask = (inputs['input_ids'] != 0).long()

        return {
            'pixel_values':          inputs['pixel_values'],
            'input_ids':             inputs['input_ids'],
            'attention_mask':        attention_mask,
            'spatial_shapes':        inputs.get('spatial_shapes'),        # naflex 必需
            'pixel_attention_mask':  inputs.get('pixel_attention_mask'),  # 可选
            'L':                     labels
        }

    return collate_fn


# =============================================================================
# Model Setup
# =============================================================================

def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    """
    从checkpoint加载模型和训练状态

    Args:
        checkpoint_path: checkpoint文件路径
        model: 模型实例
        optimizer: 优化器实例（可选）
        scheduler: 学习率调度器实例（可选）

    Returns:
        dict: 包含epoch, loss等信息
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint文件不存在: {checkpoint_path}")

    print(f"\n从checkpoint加载: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # 加载模型权重
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"  ✓ 已加载模型权重")
    else:
        print(f"  ⚠️  警告: checkpoint中没有找到model_state_dict")

    # 加载optimizer状态
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        print(f"  ✓ 已加载Optimizer状态")
    elif optimizer is not None:
        print(f"  ⚠️  警告: checkpoint中没有找到optimizer_state_dict")

    # 加载scheduler状态（如果有的话）
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        print(f"  ✓ 已加载Scheduler状态")

    # 提取训练信息
    info = {
        'start_epoch': 0,
        'previous_loss': None
    }

    if 'epoch' in checkpoint:
        info['start_epoch'] = checkpoint['epoch'] + 1  # 从下一个epoch继续
        print(f"  ✓ 从Epoch {info['start_epoch']}继续训练 (checkpoint保存于Epoch {checkpoint['epoch']})")
    else:
        print(f"  ⚠️  警告: checkpoint中没有找到epoch信息")

    if 'loss' in checkpoint:
        info['previous_loss'] = checkpoint['loss']
        print(f"  ✓ Checkpoint的Loss: {checkpoint['loss']:.4f}")

    if 'lr' in checkpoint:
        print(f"  ✓ Checkpoint的学习率: {checkpoint['lr']:.2e}")

    return info


def setup_model(config):
    print(f"Loading model with AutoModel: {config.SIGLIP_MODEL}")
    print(f"Device: {config.DEVICE}")

    # 使用 AutoModel 和 AutoProcessor，自动识别模型类型
    model     = AutoModel.from_pretrained(config.SIGLIP_MODEL)
    processor = AutoProcessor.from_pretrained(config.SIGLIP_MODEL)
    model     = model.to(config.DEVICE)

    for param in model.parameters():
        param.requires_grad = False

    if config.FINETUNE_STRATEGY == "proj_only":
        if config.TRAIN_VISUAL_PROJ and hasattr(model, 'visual_projection'):
            model.visual_projection.weight.requires_grad = True
        if config.TRAIN_TEXT_PROJ and hasattr(model, 'text_projection'):
            model.text_projection.weight.requires_grad = True

    elif config.FINETUNE_STRATEGY == "last_n_blocks":
        print(f"\nFine-tuning last {config.NUM_LAST_VISUAL_BLOCKS} visual blocks")
        print(f"Fine-tuning last {config.NUM_LAST_TEXT_BLOCKS} text blocks")

        for layer in model.vision_model.encoder.layers[-config.NUM_LAST_VISUAL_BLOCKS:]:
            for param in layer.parameters():
                param.requires_grad = True

        for layer in model.text_model.encoder.layers[-config.NUM_LAST_TEXT_BLOCKS:]:
            for param in layer.parameters():
                param.requires_grad = True

        if config.TRAIN_VISUAL_PROJ and hasattr(model, 'visual_projection'):
            model.visual_projection.weight.requires_grad = True
        if config.TRAIN_TEXT_PROJ and hasattr(model, 'text_projection'):
            model.text_projection.weight.requires_grad = True

        model.logit_scale.requires_grad = True
        model.logit_bias.requires_grad  = True

    elif config.FINETUNE_STRATEGY == "all":
        print("\nFine-tuning entire model (all layers)")
        for param in model.parameters():
            param.requires_grad = True

    else:
        raise ValueError(f"Unknown FINETUNE_STRATEGY: {config.FINETUNE_STRATEGY}")

    print("\nTrainable parameters:")
    trainable_total = 0
    total_params    = 0
    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            print(f"  - {name}")
            trainable_total += param.numel()
    print(f"\nTotal trainable: {trainable_total:,} / Total: {total_params:,} "
          f"({100 * trainable_total / total_params:.1f}%)")

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LEARNING_RATE,
        betas=(0.9, 0.98),
        eps=1e-6,
        weight_decay=config.WEIGHT_DECAY
    )

    if config.SCHEDULER_TYPE == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.EPOCHS, eta_min=config.MIN_LR
        )
        print(f"\nUsing Cosine Annealing LR: {config.LEARNING_RATE} -> {config.MIN_LR} "
              f"over {config.EPOCHS} epochs")

    elif config.SCHEDULER_TYPE == "warmup_cosine":
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                optim.lr_scheduler.LinearLR(
                    optimizer, start_factor=0.1, total_iters=config.WARMUP_EPOCHS
                ),
                optim.lr_scheduler.CosineAnnealingLR(
                    optimizer,
                    T_max=config.EPOCHS - config.WARMUP_EPOCHS,
                    eta_min=config.MIN_LR
                )
            ],
            milestones=[config.WARMUP_EPOCHS]
        )
        print(f"\nUsing Warmup ({config.WARMUP_EPOCHS} epochs) + Cosine Annealing LR")

    elif config.SCHEDULER_TYPE == "step":
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=config.EPOCHS // 3, gamma=0.1
        )

    elif config.SCHEDULER_TYPE == "exponential":
        scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.99)

    else:
        scheduler = None

    loss_fn = SigLipLoss()

    return model, processor, optimizer, scheduler, loss_fn


# =============================================================================
# Checkpoint & Early Stopping
# =============================================================================

class CheckpointManager:
    def __init__(self, model_dir, model_name, max_checkpoints=5):
        self.model_dir       = model_dir
        self.model_name      = model_name
        self.max_checkpoints = max_checkpoints
        self.saved_epochs    = []
        os.makedirs(model_dir, exist_ok=True)

    def save(self, model, optimizer, epoch, loss, lr=None, scheduler=None):
        checkpoint_path = os.path.join(
            self.model_dir, f"{self.model_name}_epoch_{epoch}.pt"
        )
        checkpoint_data = {
            'epoch':                epoch,
            'model_state_dict':     model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss':                 loss,
            'lr':                   lr,
        }

        # 保存scheduler状态（如果存在）
        if scheduler is not None:
            checkpoint_data['scheduler_state_dict'] = scheduler.state_dict()

        torch.save(checkpoint_data, checkpoint_path)
        self.saved_epochs.append(epoch)
        print(f"  ✓ Checkpoint saved: {checkpoint_path}")

        if self.max_checkpoints > 0 and len(self.saved_epochs) > self.max_checkpoints:
            self._cleanup_old_checkpoints()

    def _cleanup_old_checkpoints(self):
        while len(self.saved_epochs) > self.max_checkpoints:
            oldest   = self.saved_epochs.pop(0)
            old_path = os.path.join(self.model_dir, f"{self.model_name}_epoch_{oldest}.pt")
            if os.path.exists(old_path):
                os.remove(old_path)
                print(f"  ✓ Removed old checkpoint: epoch_{oldest}")

    def save_best_loss(self, model, optimizer, epoch, loss, lr=None, scheduler=None):
        best_path = os.path.join(self.model_dir, f"{self.model_name}_best_loss.pt")
        checkpoint_data = {
            'epoch':                epoch,
            'model_state_dict':     model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss':                 loss,
            'lr':                   lr,
        }

        # 保存scheduler状态（如果存在）
        if scheduler is not None:
            checkpoint_data['scheduler_state_dict'] = scheduler.state_dict()

        torch.save(checkpoint_data, best_path)
        print(f"  ★ Best loss model saved: {best_path} (loss: {loss:.4f})")

    def save_best_eval(self, model, optimizer, epoch, eval_accuracy, loss, lr=None, scheduler=None):
        best_path = os.path.join(self.model_dir, f"{self.model_name}_best_eval.pt")
        checkpoint_data = {
            'epoch':                epoch,
            'model_state_dict':     model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'eval_accuracy':        eval_accuracy,
            'loss':                 loss,
            'lr':                   lr,
        }

        # 保存scheduler状态（如果存在）
        if scheduler is not None:
            checkpoint_data['scheduler_state_dict'] = scheduler.state_dict()

        torch.save(checkpoint_data, best_path)
        print(f"  ★ Best eval model saved: {best_path} (accuracy: {eval_accuracy:.2%})")

    def get_saved_epochs(self):
        return self.saved_epochs.copy()


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0, mode='min'):
        self.patience   = patience
        self.min_delta  = min_delta
        self.mode       = mode
        self.counter    = 0
        self.best_score = None
        self.early_stop = False
        self.best_epoch = 0

    def __call__(self, metric, epoch):
        if self.best_score is None:
            self.best_score = metric
            self.best_epoch = epoch
            return False

        improved = (metric < self.best_score - self.min_delta) if self.mode == 'min' \
                   else (metric > self.best_score + self.min_delta)

        if improved:
            self.best_score = metric
            self.best_epoch = epoch
            self.counter    = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
            return False

    def get_best_info(self):
        return self.best_score, self.best_epoch


# =============================================================================
# Logging
# =============================================================================

def plot_loss_curve(loss_history, lr_history, config, current_epoch=None, current_loss=None,
                    accuracy_history=None, accuracy_epochs=None):
    os.makedirs(config.MODEL_DIR, exist_ok=True)

    save_path_png    = os.path.join(config.MODEL_DIR, "loss_curve.png")
    save_path_lr_png = os.path.join(config.MODEL_DIR, "lr_curve.png")
    save_path_acc_png = os.path.join(config.MODEL_DIR, "accuracy_curve.png")
    save_path_txt    = os.path.join(config.MODEL_DIR, "training_log.txt")

    plt.figure(figsize=(10, 6))
    plt.plot(loss_history, linewidth=0.5)
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title(f'SigLIP2 Training Loss '
              f'(Epoch {current_epoch if current_epoch is not None else "?"})')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path_png, dpi=150)
    plt.close()

    if lr_history:
        plt.figure(figsize=(10, 6))
        plt.plot(range(len(lr_history)), lr_history, linewidth=2, color='orange')
        plt.xlabel('Epoch')
        plt.ylabel('Learning Rate')
        plt.title('Learning Rate Schedule')
        plt.grid(True, alpha=0.3)
        plt.yscale('log')
        plt.tight_layout()
        plt.savefig(save_path_lr_png, dpi=150)
        plt.close()

    # 绘制准确率曲线
    if accuracy_history is not None and accuracy_epochs is not None and len(accuracy_history) > 0:
        plt.figure(figsize=(10, 6))
        plt.plot(accuracy_epochs, [acc * 100 for acc in accuracy_history],
                linewidth=2, color='green', marker='o', markersize=4)
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.title(f'SigLIP2 Evaluation Accuracy '
                  f'(Best: {max(accuracy_history)*100:.1f}%)')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path_acc_png, dpi=150)
        plt.close()

    if current_epoch is not None and current_loss is not None:
        if not os.path.exists(save_path_txt):
            with open(save_path_txt, 'w', encoding='utf-8') as f:
                f.write("# SigLIP2 Training Log\n")
                f.write(f"# Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# Config: Epochs={config.EPOCHS}, LR={config.LEARNING_RATE}, "
                        f"Scheduler={config.SCHEDULER_TYPE}, Model={config.SIGLIP_MODEL}\n")
                f.write("#" + "=" * 60 + "\n")
                f.write("# Format: epoch, avg_loss, min_loss, max_loss, learning_rate, epoch_complete_time\n")

        with open(save_path_txt, 'a', encoding='utf-8') as f:
            min_loss   = min(loss_history)
            max_loss   = max(loss_history)
            current_lr = lr_history[-1] if lr_history else "N/A"
            complete_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            
            if current_lr == "N/A":
                f.write(f"{current_epoch}, {current_loss:.6f}, "
                        f"{min_loss:.6f}, {max_loss:.6f}, N/A, {complete_time}\n")
            else:
                f.write(f"{current_epoch}, {current_loss:.6f}, "
                        f"{min_loss:.6f}, {max_loss:.6f}, {current_lr:.6e}, {complete_time}\n")


def save_training_summary(loss_history, lr_history, config, final_epoch,
                          accuracy_history=None, accuracy_epochs=None):
    timestamp     = datetime.now().strftime('%Y%m%d_%H%M%S')
    save_path_txt = os.path.join(config.MODEL_DIR, f"loss_log_complete_{timestamp}.txt")

    with open(save_path_txt, 'w', encoding='utf-8') as f:
        f.write("# Complete SigLIP2 Training Log\n")
        f.write(f"# Generated at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"# Model: {config.SIGLIP_MODEL}\n")
        f.write(f"# Total epochs: {final_epoch + 1}\n")
        f.write(f"# Total iterations: {len(loss_history)}\n")
        f.write(f"# Config: LR={config.LEARNING_RATE}, Scheduler={config.SCHEDULER_TYPE}\n")
        f.write("#" + "=" * 60 + "\n\n")
        f.write(f"Final loss: {loss_history[-1]:.6f}\n")
        f.write(f"Min loss:   {min(loss_history):.6f}\n")
        f.write(f"Max loss:   {max(loss_history):.6f}\n")
        f.write(f"Avg loss:   {np.mean(loss_history):.6f}\n")
        if accuracy_history and len(accuracy_history) > 0:
            f.write(f"\n# Evaluation Accuracy\n")
            f.write(f"Best accuracy: {max(accuracy_history):.2%}\n")
            f.write(f"Final accuracy: {accuracy_history[-1]:.2%}\n")
        f.write("\n# Format: iteration_index, loss_value\n")
        for i, loss in enumerate(loss_history):
            f.write(f"{i}, {loss:.6f}\n")
        if lr_history:
            f.write("\n# Learning Rate History\n")
            for ep, lr in enumerate(lr_history):
                f.write(f"{ep}, {lr:.6e}\n")
        if accuracy_history and accuracy_epochs:
            f.write("\n# Evaluation Accuracy History\n")
            f.write("# Format: epoch, accuracy\n")
            for ep, acc in zip(accuracy_epochs, accuracy_history):
                f.write(f"{ep}, {acc:.6f}\n")

    print(f"Complete training log saved to: {save_path_txt}")


# =============================================================================
# Training Loop
# =============================================================================

def train_one_epoch(model, optimizer, loss_fn,
                    dataloader, epoch, config):
    model.train()
    epoch_losses = []
    current_lr   = optimizer.param_groups[0]['lr']

    for batch_idx, batch in enumerate(dataloader):
        optimizer.zero_grad()

        pixel_values   = batch['pixel_values'].to(config.DEVICE)
        input_ids      = batch['input_ids'].to(config.DEVICE)
        labels         = batch['labels'].to(config.DEVICE)  # SimpleDataset使用'labels'

        # [FIX 1] 传入 spatial_shapes 和 pixel_attention_mask（naflex 必需）
        model_inputs = {
            'input_ids':      input_ids,
            'pixel_values':   pixel_values,
        }

        # 动态添加 attention_mask（如果存在）
        if 'attention_mask' in batch:
            model_inputs['attention_mask'] = batch['attention_mask'].to(config.DEVICE)

        spatial_shapes       = batch.get('spatial_shapes')
        pixel_attention_mask = batch.get('pixel_attention_mask')

        if spatial_shapes is not None:
            model_inputs['spatial_shapes'] = spatial_shapes.to(config.DEVICE)
        if pixel_attention_mask is not None:
            model_inputs['pixel_attention_mask'] = pixel_attention_mask.to(config.DEVICE)

        outputs = model(**model_inputs)

        # [FIX 2] 使用 image_embeds（经过 visual_projection），和测试脚本保持一致
        # 不能用 vision_outputs.pooler_output，否则投影层白训练
        image_embeds = outputs.image_embeds  # [N, D]
        text_embeds  = outputs.text_embeds   # [N, D]

        loss = loss_fn(
            image_embeds, text_embeds,
            model.logit_scale, model.logit_bias, labels
        )

        loss.backward()

        optimizer.step()

        loss_value = loss.item()
        epoch_losses.append(loss_value)

        if batch_idx % 10 == 0:
            print(f"[Epoch {epoch:3d}][Batch {batch_idx:3d}] "
                  f"Loss: {loss_value:.4f} "
                  f"LR: {current_lr:.2e}")

    return epoch_losses


# =============================================================================
# Classification Evaluation
# =============================================================================

def compute_and_save_class_centers(model, processor, train_dataset, config, epoch):
    """
    计算并保存每个类别的中心向量（使用图像编码的均值）

    策略：读取每个类别所有训练图片，使用图像编码器编码，计算均值作为类别中心
    同时处理 graph_info.json：复制到评估目录并更新特征中心

    Args:
        model: 当前训练的模型
        processor: processor
        train_dataset: 训练数据集（用于获取类别信息和图片路径）
        config: 配置
        epoch: 当前epoch

    Returns:
        class_centers: dict {class_name: center_vector}
    """
    model.eval()

    print(f"\n{'='*60}")
    print(f"【计算类别中心向量（图像编码均值）】Epoch {epoch}")
    print(f"{'='*60}")

    # 从训练集获取类别列表和图片根目录
    class_list = sorted(train_dataset.classes, key=lambda x: int(re.search(r'\d+', x).group()) if re.search(r'\d+', x) else 0)
    image_root = train_dataset.image_root

    # 只使用训练集的样本，避免数据泄露
    train_samples = train_dataset.samples

    print(f"发现 {len(class_list)} 个类别")
    print(f"图片根目录: {image_root}")

    class_centers = {}

    # 批量处理图片
    batch_size = 32

    with torch.no_grad():
        for category in class_list:
            # 从训练集样本中筛选该类别
            category_samples = [s for s in train_samples if s['class'] == category]
            if len(category_samples) == 0:
                print(f"  警告: 类别 {category} 在训练集中没有样本")
                continue

            print(f"  处理类别 {category}: {len(category_samples)} 张训练图片", end="", flush=True)

            # 批量编码图片
            features_list = []
            for i in range(0, len(category_samples), batch_size):
                batch_samples = category_samples[i:i + batch_size]
                batch_images = []

                # 加载图片
                for sample in batch_samples:
                    try:
                        with Image.open(sample['image_path']) as img:
                            img = img.convert('RGB')
                            img.load()
                        batch_images.append(img)
                    except Exception as e:
                        print(f"    警告: 无法加载图片 {sample['image_path']}: {e}")
                        continue

                if len(batch_images) == 0:
                    continue

                # 使用 processor 预处理
                inputs = processor(
                    images=batch_images,
                    return_tensors="pt"
                )
                pixel_values = inputs['pixel_values'].to(config.DEVICE)

                # 【修复】使用 vision_model 获取特征，然后手动 L2 归一化
                # SigLIP 没有 visual_projection 层，image_embeds 就是 pooler_output 归一化后的结果
                vision_outputs = model.vision_model(pixel_values=pixel_values)
                image_embeds = vision_outputs.pooler_output  # [B, D]

                # L2归一化（与训练时的 outputs.image_embeds 一致）
                image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)

                # 转为numpy并保存
                features_list.append(image_embeds.cpu().numpy())

                if (i // batch_size + 1) % 5 == 0:
                    print(f"  {min(i + batch_size, len(category_samples))}/{len(category_samples)}", end="", flush=True)

            # 计算该类别的中心向量（均值）
            if len(features_list) > 0:
                features = np.vstack(features_list)  # [N, D]
                center = np.mean(features, axis=0)    # [D,]
                center = center / np.linalg.norm(center)  # L2归一化

                class_centers[category] = center
                print(f"  ✓ 类别 {category} 中心特征计算完成 (特征维度: {center.shape})")
            else:
                print(f"  ✗ 类别 {category} 没有有效的特征")

    # 处理 graph_info.json
    print(f"\n{'='*60}")
    print(f"【处理 graph_info.json】")
    print(f"{'='*60}")

    # 1. 定位原始 graph_info.json 文件
    # IMAGE_ROOT 格式: /path/to/data/image_train
    # graph_info.json 应该在 /path/to/data/graph_info.json
    data_dir = os.path.dirname(image_root)  # 获取父目录
    original_graph_path = os.path.join(data_dir, "graph_info.json")

    if not os.path.exists(original_graph_path):
        print(f"  ⚠️  警告: 未找到原始 graph_info.json: {original_graph_path}")
        print(f"  跳过 graph_info.json 的处理")
        model.train()
        return class_centers

    print(f"  ✓ 找到原始 graph_info.json: {original_graph_path}")

    # 2. 创建评估结果目录
    eval_dir = os.path.join(config.MODEL_DIR, 'classification_viz')
    os.makedirs(eval_dir, exist_ok=True)

    # 3. 复制 graph_info.json 并重命名
    graph_copy_path = os.path.join(eval_dir, f'graph_info_epoch{epoch}.json')
    import shutil
    shutil.copy2(original_graph_path, graph_copy_path)
    print(f"  ✓ 已复制 graph_info.json 到: {graph_copy_path}")

    # 4. 读取并更新 graph_info.json，添加特征中心
    try:
        with open(graph_copy_path, 'r', encoding='utf-8') as f:
            graph_data = json.load(f)

        nodes = graph_data.get('nodes', [])

        # 为每个节点添加/更新 center_feature_siglip2
        updated_count = 0
        for node in nodes:
            node_id = node.get('node_id')
            if node_id is None:
                continue

            # 根据 node_id 匹配类别名称
            # node_id 可能是字符串 "001" 或整数 1，都需要转换为 category_1
            try:
                # 提取数字部分（兼容字符串和整数）
                if isinstance(node_id, str):
                    # 从字符串中提取数字，如 "001" -> 1
                    node_id_int = int(re.search(r'\d+', node_id).group())
                else:
                    node_id_int = int(node_id)

                category_name = f"category_{node_id_int}"

                if category_name in class_centers:
                    # 直接添加/更新 center_feature_siglip2 字段
                    node['center_feature_siglip2'] = class_centers[category_name].tolist()
                    updated_count += 1
                else:
                    print(f"  ⚠️  节点 {node_id}: 未找到类别 {category_name}")
            except Exception as e:
                print(f"  ✗ 节点 {node_id}: 处理失败 - {e}")

        print(f"  ✓ 已更新 {updated_count}/{len(nodes)} 个节点的特征中心")

        # 保存更新后的 graph_info.json（使用紧凑格式）
        # 先将特征向量转为紧凑 JSON 字符串
        temp_data = json.loads(json.dumps(graph_data))
        for node in temp_data.get('nodes', []):
            if 'center_feature_siglip2' in node:
                node['center_feature_siglip2'] = json.dumps(
                    node['center_feature_siglip2'],
                    separators=(',', ':')
                )

        # 保存到文件
        with open(graph_copy_path, 'w', encoding='utf-8') as f:
            json.dump(temp_data, f, indent=2, ensure_ascii=False)

        print(f"✓ graph_info.json 已更新并保存: {graph_copy_path}")
        print(f"  特征字段: center_feature_siglip2")

    except Exception as e:
        print(f"  ✗ 更新 graph_info.json 失败: {e}")
        import traceback
        traceback.print_exc()

    model.train()
    return class_centers


def evaluate_with_class_centers(model, processor, test_dataset, class_centers, config, epoch):
    """
    使用类别中心向量进行分类评估（图像特征 vs 图像中心）

    评估策略：
    - 测试图像：使用图像编码器编码得到 image_embeds
    - 类别中心：使用图像编码器编码训练集图片得到的均值特征
    - 匹配：计算图像特征与类别中心的余弦相似度

    Args:
        model: 模型
        processor: processor
        test_dataset: 测试数据集
        class_centers: 类别中心向量 {class_name: center_vector}（图像特征均值）
        config: 配置
        epoch: 当前epoch

    Returns:
        metrics: 评估指标
    """
    model.eval()

    print(f"\n{'='*60}")
    print(f"【分类评估】Epoch {epoch}")
    print(f"测试集大小: {len(test_dataset)}")
    print(f"类别中心数: {len(class_centers)}")
    print(f"{'='*60}\n")

    # 获取类别列表（保持顺序）
    class_list = sorted(class_centers.keys())
    num_classes = len(class_list)

    # 统计
    correct = 0
    total = 0
    per_class_correct = {cls: 0 for cls in class_list}
    per_class_total = {cls: 0 for cls in class_list}

    # 混淆矩阵：{(true_class, pred_class): count}
    confusion_matrix = {(true_cls, pred_cls): 0 for true_cls in class_list for pred_cls in class_list}

    # 错误样本收集（用于错误分析）
    error_samples = []

    # 用于可视化的数据（按类别存储以确保均衡采样）
    samples_per_class = {cls: [] for cls in class_list}
    max_samples_per_class = 3

    batch_size = 32
    num_samples = len(test_dataset)

    with torch.no_grad():
        for start_idx in range(0, num_samples, batch_size):
            end_idx = min(start_idx + batch_size, num_samples)

            batch_samples = []
            batch_images = []
            batch_true_classes = []

            for idx in range(start_idx, end_idx):
                sample = test_dataset[idx]
                batch_samples.append(sample)
                batch_images.append(sample['image'])
                batch_true_classes.append(sample['class'])

            # 使用 processor 预处理
            inputs = processor(
                images=batch_images,
                return_tensors="pt"
            )

            pixel_values = inputs['pixel_values'].to(config.DEVICE)

            # 【修复】使用 vision_model 获取特征，然后手动 L2 归一化
            # SigLIP 没有 visual_projection 层，image_embeds 就是 pooler_output 归一化后的结果
            vision_outputs = model.vision_model(pixel_values=pixel_values)
            image_embeds = vision_outputs.pooler_output  # [B, D]

            # L2归一化（确保与类别中心的相似度计算正确）
            image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)

            # 计算与所有类别中心的相似度
            for i, (vec, true_cls) in enumerate(zip(image_embeds.cpu(), batch_true_classes)):
                vec_np = vec.numpy()

                # 计算与每个类中心的相似度
                similarities = {}
                for cls, center in class_centers.items():
                    sim = np.dot(vec_np, center)
                    similarities[cls] = sim

                # 预测类别
                pred_cls = max(similarities.items(), key=lambda x: x[1])[0]

                # 统计
                total += 1
                per_class_total[true_cls] += 1

                # 更新混淆矩阵
                confusion_matrix[(true_cls, pred_cls)] += 1

                if pred_cls == true_cls:
                    correct += 1
                    per_class_correct[true_cls] += 1
                else:
                    # 保存错误样本（用于错误分析）
                    error_samples.append({
                        'true_class': true_cls,
                        'pred_class': pred_cls,
                        'similarities': similarities,
                        'sample_idx': start_idx + i
                    })

                # 保存用于可视化的样本（每个类别均衡采样）
                if len(samples_per_class[true_cls]) < max_samples_per_class:
                    samples_per_class[true_cls].append({
                        'image': batch_images[i],
                        'true_class': true_cls,
                        'pred_class': pred_cls,
                        'similarities': similarities,
                        'correct': pred_cls == true_cls
                    })

    # 计算指标
    accuracy = correct / total if total > 0 else 0
    per_class_accuracy = {
        cls: per_class_correct[cls] / per_class_total[cls] if per_class_total[cls] > 0 else 0
        for cls in class_list
    }

    metrics = {
        'accuracy': accuracy,
        'correct': correct,
        'total': total,
        'per_class_accuracy': per_class_accuracy,
        'num_classes': num_classes
    }

    # 打印结果
    print(f"  总体准确率: {accuracy:.1%} ({correct}/{total})")
    print(f"\n  各类别准确率:")
    for cls in class_list:
        acc = per_class_accuracy[cls]
        cnt = per_class_total[cls]
        print(f"    {cls}: {acc:.1%} ({per_class_correct[cls]}/{cnt})")

    # 生成可视化
    save_dir = os.path.join(config.MODEL_DIR, 'classification_viz')
    os.makedirs(save_dir, exist_ok=True)

    # 合并所有类别的样本（确保均衡表示）
    visualization_samples = []
    for cls in class_list:
        visualization_samples.extend(samples_per_class[cls])

    try:
        plot_classification_results(
            visualization_samples, class_list, metrics, save_dir, epoch
        )
        print(f"\n  ✓ 分类可视化已保存（共{len(visualization_samples)}个样本，每个类别最多{max_samples_per_class}个）")
    except Exception as e:
        print(f"  ⚠️  可视化失败: {e}")
        import traceback
        traceback.print_exc()

    # 保存结果到JSON
    result_file = os.path.join(save_dir, f'results_epoch_{epoch}.json')

    # 构建混淆矩阵（2D数组格式）
    confusion_matrix_2d = []
    for true_cls in class_list:
        row = [confusion_matrix[(true_cls, pred_cls)] for pred_cls in class_list]
        confusion_matrix_2d.append(row)

    # 转换 error_samples 中的 numpy 类型为 Python 原生类型
    error_samples_serializable = []
    for sample in error_samples[:50]:  # 最多保存50个错误样本
        # 转换 similarities 字典中的 numpy 类型
        similarities_serializable = {
            k: float(v) for k, v in sample['similarities'].items()
        }
        error_samples_serializable.append({
            'true_class': sample['true_class'],
            'pred_class': sample['pred_class'],
            'similarities': similarities_serializable,
            'sample_idx': int(sample['sample_idx'])
        })

    # 确保所有类型都是 JSON 可序列化的
    result_data = {
        'epoch': int(epoch),
        'timestamp': datetime.now().isoformat(),
        'metrics': {
            'accuracy': float(accuracy),
            'correct': int(correct),
            'total': int(total),
            'num_classes': int(num_classes),
            'per_class_accuracy': {
                k: float(v) if not isinstance(v, str) else v
                for k, v in per_class_accuracy.items()
            }
        },
        'confusion_matrix': {
            'classes': list(class_list),  # 确保是 list
            'matrix': [[int(x) for x in row] for row in confusion_matrix_2d]
        },
        'error_analysis': {
            'total_errors': int(total - correct),
            'error_samples': error_samples_serializable
        }
    }

    with open(result_file, 'w') as f:
        json.dump(result_data, f, indent=2, cls=NumpyEncoder)

    print(f"  ✓ 结果已保存: {result_file}")
    print(f"  错误分析：{total - correct} 个错误样本（已保存前{min(len(error_samples), 50)}个）")

    # 绘制混淆矩阵
    try:
        plot_confusion_matrix(
            np.array(confusion_matrix_2d),
            class_list,
            save_dir,
            epoch
        )
    except Exception as e:
        print(f"  ⚠️  混淆矩阵绘制失败: {e}")
        import traceback
        traceback.print_exc()

    model.train()
    print(f"{'='*60}\n")

    return metrics


def plot_confusion_matrix(confusion_matrix_2d, class_list, save_dir, epoch):
    """
    绘制混淆矩阵热力图

    Args:
        confusion_matrix_2d: 2D混淆矩阵数组 [num_classes, num_classes]
        class_list: 类别列表
        save_dir: 保存目录
        epoch: 当前epoch
    """
    import seaborn as sns

    num_classes = len(class_list)

    # 创建图形
    plt.figure(figsize=(10, 8))

    # 归一化（按行）
    cm_normalized = confusion_matrix_2d.astype('float') / confusion_matrix_2d.sum(axis=1)[:, np.newaxis]

    # 绘制热力图
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2f',
        cmap='Blues',
        xticklabels=class_list,
        yticklabels=class_list,
        cbar_kws={'label': 'Normalized Count'}
    )

    plt.xlabel('Predicted Class', fontsize=12)
    plt.ylabel('True Class', fontsize=12)
    plt.title(f'Confusion Matrix - Epoch {epoch}', fontsize=14, fontweight='bold')
    plt.tight_layout()

    # 保存
    save_path = os.path.join(save_dir, f'epoch_{epoch:03d}_confusion_matrix.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"  ✓ 混淆矩阵已保存: {save_path}")


def plot_classification_results(samples, class_list, metrics, save_dir, epoch):
    """
    可视化分类结果 - 展示每个测试样本与所有类别中心的相似度
    """
    if not samples:
        print("  没有可视化样本")
        return

    num_samples = len(samples)
    num_classes = len(class_list)

    # 创建子图
    fig, axes = plt.subplots(num_samples, 2, figsize=(14, num_samples * 2.5))
    if num_samples == 1:
        axes = axes.reshape(1, -1)

    for idx, sample in enumerate(samples):
        # 左列：显示图像
        ax_img = axes[idx, 0]
        ax_img.imshow(sample['image'])
        ax_img.axis('off')

        # 标题：真实类别 vs 预测类别
        true_cls = sample['true_class']
        pred_cls = sample['pred_class']
        correct = sample['correct']

        status = "✓" if correct else "✗"
        color = "green" if correct else "red"
        title = f"{status} True: {true_cls} | Pred: {pred_cls}"
        ax_img.set_title(title, fontsize=10, fontweight='bold', color=color)

        # 右列：相似度柱状图
        ax_bar = axes[idx, 1]

        similarities = sample['similarities']

        # 按照类别序号排序（不按相似度）
        classes_sorted = class_list
        values_sorted = [similarities[cls] for cls in class_list]

        # 根据是否正确设置颜色
        colors = []
        for cls in classes_sorted:
            if cls == true_cls:
                colors.append('green')  # 真实类别
            elif cls == pred_cls:
                colors.append('red')    # 错误预测类别
            else:
                colors.append('lightgray')  # 其他类别

        bars = ax_bar.barh(range(len(classes_sorted)), values_sorted, color=colors, alpha=0.7, edgecolor='black')

        # 添加数值标签
        for i, (cls, val) in enumerate(zip(classes_sorted, values_sorted)):
            ax_bar.text(val + 0.01, i, f'{val:.3f}', va='center', fontsize=8)

        ax_bar.set_yticks(range(len(classes_sorted)))
        ax_bar.set_yticklabels(classes_sorted)
        ax_bar.set_xlabel('Cosine Similarity', fontsize=9)
        ax_bar.set_xlim(-0.2, 1.0)
        ax_bar.grid(True, alpha=0.3, axis='x')

        # 高亮真实类别和预测类别
        if true_cls in similarities:
            true_idx = list(classes_sorted).index(true_cls)
            ax_bar.axhline(true_idx - 0.5, color='green', linestyle='--', linewidth=1, alpha=0.5)

    plt.suptitle(f'Classification Results - Epoch {epoch} (Acc: {metrics["accuracy"]:.1%})',
                fontsize=13, fontweight='bold', y=1.0)
    plt.tight_layout()

    save_path = os.path.join(save_dir, f'epoch_{epoch:03d}_classification.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"    {save_path}")


# =============================================================================
# Main
# =============================================================================

def main():
    # 解析命令行参数
    args = parse_args()

    # 创建配置并使用命令行参数覆盖
    config = Config()

    # 使用命令行参数覆盖Config
    if args.epochs:
        config.EPOCHS = args.epochs
    if args.batch_size:
        config.BATCH_SIZE = args.batch_size
    if args.learning_rate:
        config.LEARNING_RATE = args.learning_rate
    if args.weight_decay:
        config.WEIGHT_DECAY = args.weight_decay
    if args.warmup_epochs:
        config.WARMUP_EPOCHS = args.warmup_epochs
    if args.min_lr:
        config.MIN_LR = args.min_lr
    if args.save_every_n_epochs:
        config.SAVE_EVERY_N_EPOCHS = args.save_every_n_epochs
    if args.max_checkpoints:
        config.MAX_CHECKPOINTS = args.max_checkpoints
    if args.eval_every_n_epochs:
        config.EVAL_EVERY_N_EPOCHS = args.eval_every_n_epochs
    if args.val_ratio is not None:
        config.VAL_RATIO = args.val_ratio
    if args.test_ratio is not None:
        config.TEST_RATIO = args.test_ratio
    if args.patience:
        config.PATIENCE = args.patience
    if args.siglip_model:
        config.SIGLIP_MODEL = args.siglip_model
    if args.max_text_length:
        config.MAX_TEXT_LENGTH = args.max_text_length
    if args.finetune_strategy:
        config.FINETUNE_STRATEGY = args.finetune_strategy
    if args.num_last_visual_blocks:
        config.NUM_LAST_VISUAL_BLOCKS = args.num_last_visual_blocks
    if args.num_last_text_blocks:
        config.NUM_LAST_TEXT_BLOCKS = args.num_last_text_blocks
    if args.image_root:
        config.IMAGE_ROOT = args.image_root
    if args.text_root:
        config.TEXT_ROOT = args.text_root
    if args.model_dir:
        config.MODEL_DIR = args.model_dir
    if args.model_name:
        config.MODEL_NAME = args.model_name
    if args.resume_from_checkpoint:
        config.RESUME_FROM_CHECKPOINT = args.resume_from_checkpoint
    if args.no_augmentation:
        config.USE_AUGMENTATION = False
    elif args.use_augmentation:
        config.USE_AUGMENTATION = True
    if args.device:
        config.DEVICE = args.device

    print("=" * 60)
    print("SigLIP2 Fine-tuning")
    print("Using AutoModel and AutoProcessor for Universal Compatibility")
    print("=" * 60)
    print(f"Model:           {config.SIGLIP_MODEL}")
    print(f"Epochs:          {config.EPOCHS}")
    print(f"Batch size:      {config.BATCH_SIZE}")
    print(f"Learning rate:   {config.LEARNING_RATE}")
    print(f"Scheduler:       {config.SCHEDULER_TYPE}")
    print(f"Max text length: {config.MAX_TEXT_LENGTH}")
    print(f"Early stopping:  {config.EARLY_STOPPING}")
    if config.EARLY_STOPPING:
        print(f"  Patience:      {config.PATIENCE}")
    print("=" * 60)
    print()

    model, processor, optimizer, scheduler, loss_fn = setup_model(config)
    print()

    print("Loading dataset...")
    # 创建训练集、验证集和测试集
    train_dataset = SimpleDataset(
        image_root=config.IMAGE_ROOT,
        text_root=config.TEXT_ROOT,
        use_augmentation=config.USE_AUGMENTATION,
        augmentation_config=config.AUGMENTATION_CONFIG,
        is_training=True,
        val_ratio=config.VAL_RATIO,
        test_ratio=config.TEST_RATIO,
        split='train'
    )

    val_dataset = SimpleDataset(
        image_root=config.IMAGE_ROOT,
        text_root=config.TEXT_ROOT,
        use_augmentation=False,
        is_training=False,
        val_ratio=config.VAL_RATIO,
        test_ratio=config.TEST_RATIO,
        split='val'
    )

    test_dataset = SimpleDataset(
        image_root=config.IMAGE_ROOT,
        text_root=config.TEXT_ROOT,
        use_augmentation=False,
        is_training=False,
        val_ratio=config.VAL_RATIO,
        test_ratio=config.TEST_RATIO,
        split='test'
    )

    print(f"\n✅ 数据集划分完成:")
    print(f"  训练集: {len(train_dataset)} 样本")
    print(f"  验证集: {len(val_dataset)} 样本")
    print(f"  测试集: {len(test_dataset)} 样本")
    print(f"  划分比例: 训练{1-config.VAL_RATIO-config.TEST_RATIO:.1%} / "
          f"验证{config.VAL_RATIO:.1%} / 测试{config.TEST_RATIO:.1%}")
    print(f"  评估间隔: 每{config.EVAL_EVERY_N_EPOCHS}个epoch评估一次")
    print()

    # 为SimpleDataset创建特殊的collate_fn
    def simple_collate_fn(batch):
        images = [item['image'] for item in batch]
        texts = [item['text'] for item in batch]
        labels = torch.tensor([item['label'] for item in batch], dtype=torch.long)

        inputs = processor(
            text=texts,
            images=images,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
            max_length=config.MAX_TEXT_LENGTH
        )

        # 构建 result 字典，包含 inputs 的所有内容
        result = {k: v for k, v in inputs.items()}
        result['labels'] = labels

        # 【修复】确保 spatial_shapes 被传递（naflex模型需要）
        if 'spatial_shapes' not in result:
            result['spatial_shapes'] = None

        return result

    dataloader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        drop_last=True,
        pin_memory=(config.DEVICE != "cpu"),
        collate_fn=simple_collate_fn,
        num_workers=4
    )
    print()

    # ========== 新增：收集并保存训练配置 ==========
    print("Collecting training configuration...")
    dataset_info = collect_dataset_info(train_dataset, config.IMAGE_ROOT, config.TEXT_ROOT)
    model_info = collect_model_info(model)

    save_training_config(config, dataset_info, model_info, config.MODEL_DIR)
    print()
    # ==========================================

    checkpoint_manager = CheckpointManager(
        model_dir=config.MODEL_DIR,
        model_name=config.MODEL_NAME,
        max_checkpoints=config.MAX_CHECKPOINTS
    )

    early_stopping = None
    if config.EARLY_STOPPING:
        early_stopping = EarlyStopping(
            patience=config.PATIENCE, min_delta=config.MIN_DELTA, mode='max'
        )
        print(f"Early stopping enabled (patience={config.PATIENCE} evaluations, "
              f"min_delta={config.MIN_DELTA}, tracking evaluation accuracy)")

    print(f"Checkpoint saving: Every {config.SAVE_EVERY_N_EPOCHS} epochs, "
          f"max {config.MAX_CHECKPOINTS}")

    # ========== 从checkpoint恢复训练 ==========
    start_epoch = 0
    start_best_loss = float('inf')
    resume_info = None

    if config.RESUME_FROM_CHECKPOINT:
        try:
            resume_info = load_checkpoint(
                config.RESUME_FROM_CHECKPOINT,
                model,
                optimizer,
                scheduler
            )
            start_epoch = resume_info.get('start_epoch', 0)

            # 如果是resume training，需要调整early stopping的best loss
            if resume_info.get('previous_loss') is not None:
                start_best_loss = resume_info['previous_loss']

            print(f"\n✓ 成功从checkpoint恢复训练")

        except Exception as e:
            print(f"\n✗ 加载checkpoint失败: {e}")
            print(f"将从头开始训练")
            start_epoch = 0
    # =========================================

    print("-" * 60)
    if start_epoch > 0:
        print(f"继续训练 (从Epoch {start_epoch}开始)")
    else:
        print("Starting training...")
    print("-" * 60)

    start_time   = time.time()
    loss_history = []
    lr_history   = []
    accuracy_history = []  # 记录评估准确率
    accuracy_epochs   = []  # 记录评估的epoch
    best_loss    = start_best_loss

    # 修改epoch循环的起始点
    for epoch in range(start_epoch, config.EPOCHS):
        epoch_losses = train_one_epoch(
            model, optimizer, loss_fn,
            dataloader, epoch, config
        )
        loss_history.extend(epoch_losses)

        current_lr = optimizer.param_groups[0]['lr']
        lr_history.append(current_lr)

        if scheduler is not None:
            scheduler.step()

        avg_loss = np.mean(epoch_losses)
        is_best  = avg_loss < best_loss
        if is_best:
            best_loss = avg_loss

        if (epoch + 1) % config.SAVE_EVERY_N_EPOCHS == 0 or epoch == 0:
            print(f"\n[Checkpoint]")
            checkpoint_manager.save(model, optimizer, epoch, avg_loss, current_lr, scheduler)

        if is_best:
            checkpoint_manager.save_best_loss(model, optimizer, epoch, avg_loss, current_lr, scheduler)

        marker = " ★ BEST_LOSS" if is_best else ""
        print(f"Epoch {epoch} completed. Avg loss: {avg_loss:.4f}, "
              f"LR: {current_lr:.2e}{marker}")

        print("-" * 60)

        # 分类评估（每N个epoch评估一次）
        if epoch % config.EVAL_EVERY_N_EPOCHS == 0:
            try:
                print(f"\n🔍 开始分类评估 (Epoch {epoch})...")

                # 1. 计算并保存类别中心向量（使用训练集）
                class_centers = compute_and_save_class_centers(
                    model, processor, train_dataset, config, epoch
                )

                # 2. 使用测试集进行分类评估
                metrics = evaluate_with_class_centers(
                    model, processor, test_dataset, class_centers, config, epoch
                )

                print(f"✅ 分类评估完成 (准确率: {metrics['accuracy']:.1%})")

                # 记录准确率历史
                accuracy_history.append(metrics['accuracy'])
                accuracy_epochs.append(epoch)
                
                # 早停逻辑: 基于评估准确率
                if early_stopping is not None:
                    should_stop = early_stopping(metrics['accuracy'], epoch)
                    if should_stop:
                        best_score, best_epoch = early_stopping.get_best_info()
                        print(f"\n{'='*60}")
                        print(f"Early stopping triggered!")
                        print(f"Best accuracy: {best_score:.1%} at epoch {best_epoch}")
                        print(f"{'='*60}\n")
                        break
                    if early_stopping.counter > 0:
                        print(f"  → Early stopping accuracy counter: {early_stopping.counter}/{config.PATIENCE}")
                    else:
                        print(f"  ★ New best accuracy: {early_stopping.best_score:.1%}!")
                        # 保存最佳验证准确率的模型
                        checkpoint_manager.save_best_eval(
                            model, optimizer, epoch, metrics['accuracy'],
                            avg_loss, current_lr, scheduler
                        )

            except Exception as e:
                import traceback
                print(f"⚠️  分类评估失败: {e}")
                print(f"错误详情:\n{traceback.format_exc()}")
        
        plot_loss_curve(loss_history, lr_history, config, epoch, avg_loss,
                       accuracy_history, accuracy_epochs)

    elapsed = time.time() - start_time
    print()
    print("=" * 60)
    print("Training completed!")
    print(f"Total time:   {elapsed:.2f}s ({elapsed/60:.2f} min)")
    print(f"Total epochs: {epoch + 1}")
    print(f"Best loss:    {best_loss:.4f}")
    print(f"Final loss:   {loss_history[-1]:.4f}")
    if accuracy_history:
        print(f"Best accuracy: {max(accuracy_history):.2%}")
        print(f"Final accuracy: {accuracy_history[-1]:.2%}")
    print("=" * 60)
    print(f"\nSaved checkpoints: {checkpoint_manager.get_saved_epochs()}")

    # ========== 保存最佳模型的 graph_info.json ==========
    print(f"\n{'='*60}")
    print(f"【保存最佳模型的 graph_info.json】")
    print(f"{'='*60}")

    # 1. 保存 graph_info_best_loss.json
    best_loss_path = os.path.join(config.MODEL_DIR, f"{config.MODEL_NAME}_best_loss.pt")
    if os.path.exists(best_loss_path):
        print(f"\n处理 graph_info_best_loss.json...")
        try:
            # 加载最佳 loss 模型
            checkpoint = torch.load(best_loss_path, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"  ✓ 已加载模型: {best_loss_path}")
            print(f"  - Epoch: {checkpoint['epoch']}")
            print(f"  - Loss: {checkpoint['loss']:.4f}")

            # 重新计算类别中心
            class_centers = compute_and_save_class_centers(
                model, processor, train_dataset, config, 'best_loss'
            )

            # 重命名文件
            eval_dir = os.path.join(config.MODEL_DIR, 'classification_viz')
            src_file = os.path.join(eval_dir, 'graph_info_epochbest_loss.json')
            dst_file = os.path.join(eval_dir, 'graph_info_best_loss.json')
            if os.path.exists(src_file):
                os.rename(src_file, dst_file)
                print(f"  ✓ 已保存: {dst_file}")
        except Exception as e:
            print(f"  ✗ 处理失败: {e}")

    # 2. 保存 graph_info_best_eval.json（如果有评估结果）
    best_eval_path = os.path.join(config.MODEL_DIR, f"{config.MODEL_NAME}_best_eval.pt")
    if os.path.exists(best_eval_path) and accuracy_history:
        print(f"\n处理 graph_info_best_eval.json...")
        try:
            # 加载最佳 eval 模型
            checkpoint = torch.load(best_eval_path, map_location='cpu')
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"  ✓ 已加载模型: {best_eval_path}")
            print(f"  - Epoch: {checkpoint['epoch']}")
            print(f"  - Accuracy: {checkpoint['eval_accuracy']:.2%}")

            # 重新计算类别中心
            class_centers = compute_and_save_class_centers(
                model, processor, train_dataset, config, 'best_eval'
            )

            # 重命名文件
            eval_dir = os.path.join(config.MODEL_DIR, 'classification_viz')
            src_file = os.path.join(eval_dir, 'graph_info_epochbest_eval.json')
            dst_file = os.path.join(eval_dir, 'graph_info_best_eval.json')
            if os.path.exists(src_file):
                os.rename(src_file, dst_file)
                print(f"  ✓ 已保存: {dst_file}")
        except Exception as e:
            print(f"  ✗ 处理失败: {e}")

    print(f"\n{'='*60}")
    print("所有 graph_info.json 文件已保存完成")
    print(f"{'='*60}")
    # ==================================================

    plot_loss_curve(loss_history, lr_history, config,
                    current_epoch=epoch, current_loss=loss_history[-1],
                    accuracy_history=accuracy_history, accuracy_epochs=accuracy_epochs)
    save_training_summary(loss_history, lr_history, config, epoch,
                         accuracy_history, accuracy_epochs)

    print("\nDone!")


if __name__ == "__main__":
    main()