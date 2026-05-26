"""
LAST-ViT CLIP Fine-tuning (Path A)
===================================

Replaces SigLIP2 with OpenCLIP ViT-B/16 + LAST-ViT frequency-domain token selection.
Loads openai_b_16.pt pre-trained weights from LAST-ViT (CVPR 2026).

Architecture:
  - Vision: ViT-B/16 with LAST-ViT freq-domain token selection (dense_vit)
  - Text:   CLIP text transformer (12 layers, 512 dim)
  - Proj:   visual: 768->512, text: 512->512
  - Loss:   SigLip (same as original script)

Reference: https://github.com/ChengShiest/LAST-ViT
           "Vision Transformers Need More Than Registers" (CVPR 2026)
"""

import contextlib
import os
import re
import time
import json
import argparse
from datetime import datetime

import numpy as np
import torch
from torch import nn, optim
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns


# =============================================================================
# Custom JSON Encoder
# =============================================================================

class NumpyEncoder(json.JSONEncoder):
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
# Image Augmentation  (same as original)
# =============================================================================

from torchvision import transforms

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
            aug_transforms.append(
                transforms.ColorJitter(
                    brightness=self.config['brightness'],
                    contrast=self.config['contrast'],
                    saturation=self.config['saturation'],
                    hue=self.config['hue']
                )
            )
        self.augment_transform = transforms.Compose(aug_transforms) if aug_transforms else None

    def __call__(self, image):
        if self.augment_transform is not None:
            image = self.augment_transform(image)
        return image


# =============================================================================
# Model Components  —  OpenCLIP ViT-B/16 + LAST-ViT
# =============================================================================

class QuickGELU(nn.Module):
    """OpenCLIP-style GELU approximation."""
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    """
    OpenCLIP-style transformer block.
    Compatible with both vision (full attention) and text (causal mask) usage.
    """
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
    """
    Wraps a list of ResidualAttentionBlocks so we can pass attn_mask
    through the entire stack (needed for text encoder's causal mask).
    """
    def __init__(self, blocks):
        super().__init__()
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x, attn_mask=None):
        for block in self.blocks:
            x = block(x, attn_mask=attn_mask)
        return x


class LASTViTVisionEncoder(nn.Module):
    """
    ViT-B/16 vision encoder with LAST-ViT frequency-domain token selection.

    Architecture matches OpenCLIP's VisualTransformer exactly,
    except the final CLS token is replaced by the LAST-ViT
    frequency-domain selection mechanism (as described in the paper).

    Weight naming matches OpenCLIP for direct checkpoint loading.
    """
    def __init__(self, embed_dim=512, image_size=224, patch_size=16,
                 width=768, layers=12, heads=12, mlp_ratio=4.0):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.grid_size = image_size // patch_size
        self.width = width

        scale = width ** -0.5

        # Patch embedding
        self.conv1 = nn.Conv2d(3, width, kernel_size=patch_size, stride=patch_size, bias=False)

        # Positional + class embeddings
        num_patches = self.grid_size * self.grid_size
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn(num_patches + 1, width))

        self.ln_pre = nn.LayerNorm(width)
        self.transformer = nn.Sequential(*[
            ResidualAttentionBlock(width, heads, mlp_ratio)
            for _ in range(layers)
        ])
        self.ln_post = nn.LayerNorm(width)

        # Visual projection: 768 -> 512
        self.proj = nn.Parameter(scale * torch.randn(width, embed_dim))

        # LAST-ViT: cached Gaussian kernel (computed lazily on first forward)
        self.register_buffer('_cached_gaussian', None, persistent=False)

    def _build_gaussian_kernel(self, device):
        """Build the 1D Gaussian kernel used in LAST-ViT frequency selection."""
        w = self.width
        kernel = torch.exp(-0.5 * (torch.arange(-w // 2 + 1, w // 2 + 1, device=device).float() / (w ** 0.5)) ** 2)
        kernel = kernel / kernel.max()
        return kernel.unsqueeze(0).unsqueeze(0)  # [1, 1, w]

    def forward(self, x):
        # Patch embedding: [B, 3, 224, 224] -> [B, 768, 14, 14] -> [B, 196, 768]
        x = self.conv1(x)
        B, C, H, W = x.shape
        x = x.reshape(B, C, H * W).permute(0, 2, 1).contiguous()

        # CLS token + positional embedding
        cls_token = self.class_embedding.view(1, 1, -1).expand(B, -1, -1)
        x = torch.cat([cls_token, x], dim=1)  # [B, 197, 768]
        x = x + self.positional_embedding.unsqueeze(0)

        # Transformer encoder
        x = self.ln_pre(x)
        x = self.transformer(x)  # [B, 197, 768]

        # ===== LAST-ViT: Frequency-domain token selection =====
        # Instead of taking the CLS token directly, we:
        # 1. FFT each patch token's feature vector
        # 2. Apply Gaussian low-pass filter
        # 3. IFFT to get smoothed version
        # 4. Compute ratio of original / |original - smoothed|
        # 5. Select top-1 patch per channel
        # 6. Average selected patches → global representation
        if self._cached_gaussian is None or self._cached_gaussian.device != x.device:
            self._cached_gaussian = self._build_gaussian_kernel(x.device)

        x_dtype = x.dtype
        x_detach = x[:, 1:].float()  # FP32 required for FFT (cuFFT half-precision constraint)
        x_freq = torch.fft.fft(x_detach, dim=-1)
        x_freq = torch.fft.fftshift(x_freq, dim=-1)
        x_freq = x_freq * self._cached_gaussian
        x_freq = torch.fft.ifftshift(x_freq, dim=-1)
        x_smooth = torch.fft.ifft(x_freq, dim=-1).real           # [B, 196, 768]

        # Importance score: higher = more discriminative
        diff = x_detach / torch.abs(x_smooth - x_detach).clamp(min=1e-8)
        _, indices = torch.topk(diff, k=1, dim=1, largest=True)  # [B, 1, 768]
        sel_p = torch.gather(x_detach, 1, indices)               # [B, 1, 768]
        x = torch.mean(sel_p, dim=1).to(x_dtype)                  # [B, 768]
        # ===== END LAST-ViT =====

        # Post-layernorm + projection
        x = self.ln_post(x)
        if self.proj is not None:
            x = x @ self.proj  # [B, 512]

        return x


class CLIPTextEncoder(nn.Module):
    """
    CLIP text transformer (12 layers, 512 dim, 8 heads).
    Matches OpenCLIP's TextTransformer exactly.
    Uses causal attention mask.
    """
    def __init__(self, embed_dim=512, vocab_size=49408, max_text_length=77,
                 width=512, layers=12, heads=8, mlp_ratio=4.0):
        super().__init__()
        self.max_text_length = max_text_length
        self.width = width

        scale = width ** -0.5

        self.token_embedding = nn.Embedding(vocab_size, width)
        self.positional_embedding = nn.Parameter(scale * torch.randn(max_text_length, width))

        # Transformer blocks wrapped for causal mask passthrough
        blocks = [ResidualAttentionBlock(width, heads, mlp_ratio) for _ in range(layers)]
        self.transformer = TransformerWithMask(blocks)

        self.ln_final = nn.LayerNorm(width)
        self.text_projection = nn.Parameter(scale * torch.randn(width, embed_dim))

        # Causal mask: upper triangle = -inf
        mask = torch.full((max_text_length, max_text_length), float('-inf'))
        mask.triu_(diagonal=1)
        self.register_buffer('attn_mask', mask, persistent=False)

    def forward(self, input_ids, attention_mask=None):
        # Token + positional embedding
        x = self.token_embedding(input_ids)                    # [B, L, D]
        x = x + self.positional_embedding[:x.shape[1]].unsqueeze(0)

        # Causal mask
        causal_mask = self.attn_mask[:x.shape[1], :x.shape[1]]

        # Transformer
        x = self.transformer(x, attn_mask=causal_mask)         # [B, L, D]

        # Take [EOS] token (the last non-padded token)
        if attention_mask is not None:
            eos_idx = attention_mask.sum(dim=1) - 1
        else:
            eos_idx = (input_ids != 0).sum(dim=1) - 1
        eos_idx = eos_idx.clamp(min=0)
        x = x[torch.arange(x.shape[0], device=x.device), eos_idx]

        # Final LN + projection
        x = self.ln_final(x)
        if self.text_projection is not None:
            x = x @ self.text_projection                        # [B, 512]

        return x


class LASTViTCLIP(nn.Module):
    """
    Full CLIP model with LAST-ViT vision encoder.
    Compatible with openai_b_16.pt checkpoint.
    """
    def __init__(self, embed_dim=512,
                 vision_width=768, vision_layers=12, vision_heads=12,
                 text_width=512, text_layers=12, text_heads=8,
                 vocab_size=49408, max_text_length=77):
        super().__init__()
        self.embed_dim = embed_dim

        self.vision_encoder = LASTViTVisionEncoder(
            embed_dim=embed_dim,
            width=vision_width, layers=vision_layers, heads=vision_heads,
        )
        self.text_encoder = CLIPTextEncoder(
            embed_dim=embed_dim,
            width=text_width, layers=text_layers, heads=text_heads,
            vocab_size=vocab_size, max_text_length=max_text_length,
        )

        # Learnable temperature and bias (SigLip)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.logit_bias  = nn.Parameter(torch.zeros([]))

    def encode_image(self, pixel_values):
        return self.vision_encoder(pixel_values)

    def encode_text(self, input_ids, attention_mask=None):
        return self.text_encoder(input_ids, attention_mask)

    def forward(self, pixel_values, input_ids, attention_mask=None, **kwargs):
        image_embeds = self.vision_encoder(pixel_values)
        text_embeds  = self.text_encoder(input_ids, attention_mask)
        return type('Output', (), {
            'image_embeds': image_embeds,
            'text_embeds':  text_embeds,
        })()


# =============================================================================
# Weight Loading
# =============================================================================

def load_lastvit_clip_checkpoint(model, checkpoint_path):
    """
    Load openai_b_16.pt into LASTViTCLIP model.
    Handles 'module.' DataParallel prefix and OpenCLIP naming.
    """
    print(f"\nLoading pre-trained weights: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    raw_sd = checkpoint['state_dict'] if 'state_dict' in checkpoint else checkpoint

    # Build mapping: OpenCLIP name -> our model name
    mapping = {}
    for key in raw_sd.keys():
        if key.startswith('module.'):
            key_no_prefix = key[7:]  # strip 'module.'
        else:
            key_no_prefix = key

        # Top-level params (logit_scale lives at model root, not inside text_encoder)
        if key_no_prefix in ('logit_scale', 'logit_bias'):
            new_key = key_no_prefix
        # Vision: 'visual.xxx' -> 'vision_encoder.xxx'
        #  'visual.transformer.resblocks.N.xxx' -> 'vision_encoder.transformer.N.xxx'
        elif key_no_prefix.startswith('visual.'):
            new_key = 'vision_encoder.' + key_no_prefix[7:]
            new_key = new_key.replace(
                'vision_encoder.transformer.resblocks.',
                'vision_encoder.transformer.'
            )
        # Text: 'xxx' -> 'text_encoder.xxx'
        #  'transformer.resblocks.N.xxx' -> 'text_encoder.transformer.blocks.N.xxx'
        else:
            new_key = 'text_encoder.' + key_no_prefix
            new_key = new_key.replace(
                'text_encoder.transformer.resblocks.',
                'text_encoder.transformer.blocks.'
            )

        # OpenCLIP names MLP layers as c_fc / c_proj; our model uses sequential indices 0 / 2
        new_key = new_key.replace('.mlp.c_fc.', '.mlp.0.')
        new_key = new_key.replace('.mlp.c_proj.', '.mlp.2.')

        mapping[key] = new_key

    # Build state dict
    new_sd = {}
    matched, skipped = 0, 0
    for src_key, dst_key in mapping.items():
        if dst_key in model.state_dict():
            if raw_sd[src_key].shape == model.state_dict()[dst_key].shape:
                new_sd[dst_key] = raw_sd[src_key]
                matched += 1
            else:
                print(f"  ⚠ Shape mismatch: {dst_key}: "
                      f"{raw_sd[src_key].shape} vs {model.state_dict()[dst_key].shape}")
                skipped += 1
        else:
            skipped += 1

    # Load and check
    missing, unexpected = model.load_state_dict(new_sd, strict=False)
    loaded_logit_scale = raw_sd.get('module.logit_scale', raw_sd.get('logit_scale'))
    if loaded_logit_scale is not None:
        model.logit_scale.data.copy_(loaded_logit_scale)

    print(f"  ✓ Loaded {matched}/{matched + skipped} parameters")
    if len(missing) > 0:
        print(f"  ⚠ Missing keys (not in checkpoint): {[k for k in missing if 'cached' not in k][:5]}")
    if len(unexpected) > 0:
        print(f"  ✓ Unexpected keys (loaded into model): {len(unexpected)} "
              f"(these are new LAST-ViT params, expected)")

    return model


# =============================================================================
# Loss Function  (same SigLipLoss as original)
# =============================================================================

class SigLipLoss(nn.Module):
    def forward(self, image_embeds, text_embeds, logit_scale, logit_bias, class_labels=None):
        image_embeds = image_embeds / image_embeds.norm(dim=-1, keepdim=True)
        text_embeds  = text_embeds  / text_embeds.norm(dim=-1, keepdim=True)

        logits = image_embeds @ text_embeds.T
        logits = logits * logit_scale.exp() + logit_bias

        N = logits.shape[0]

        if class_labels is not None:
            labels = torch.where(
                class_labels.unsqueeze(1) == class_labels.unsqueeze(0),
                1.0, -1.0
            ).to(logits.device)
        else:
            labels = 2 * torch.eye(N, device=logits.device) - 1

        loss = -nn.functional.logsigmoid(labels * logits).mean()
        return loss


# =============================================================================
# Dataset  (same as original)
# =============================================================================

class GroupedDataset(Dataset):
    def __init__(self, image_root, text_root, use_augmentation=False,
                 augmentation_config=None, is_training=True):
        self.image_root = image_root
        self.text_root  = text_root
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
                os.path.join(img_dir, f) for f in os.listdir(img_dir)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ])
            self.txt_dict[c] = sorted([
                os.path.join(txt_dir, f) for f in os.listdir(txt_dir)
                if f.endswith('.txt')
            ])

        self.num_classes = len(self.classes)
        self.num_samples_per_class = len(next(iter(self.img_dict.values())))
        self.length = self.num_samples_per_class

        print(f"GroupedDataset: {self.num_classes} classes, "
              f"{self.num_samples_per_class} samples/class")

    def __len__(self):
        return self.length

    def __getitem__(self, _):
        images, texts, labels = [], [], []
        for c in self.classes:
            rand_idx = np.random.randint(0, len(self.img_dict[c]))
            with Image.open(self.img_dict[c][rand_idx]) as f:
                img = f.convert('RGB')
                img.load()
            with open(self.txt_dict[c][rand_idx], 'r', encoding='utf-8') as f:
                text = f.read().strip()
            images.append(img)
            texts.append(text)
            labels.append(self.class_to_idx[c])

        perm = np.random.permutation(self.num_classes)
        return {
            'P': [images[i] for i in perm],
            'T': [texts[i]  for i in perm],
            'L': torch.tensor([labels[i] for i in perm], dtype=torch.long),
        }


class SimpleDataset(Dataset):
    def __init__(self, image_root, text_root, use_augmentation=False,
                 augmentation_config=None, is_training=True,
                 val_ratio=0.2, test_ratio=0.2, split='train'):
        self.image_root = image_root
        self.text_root  = text_root
        self.use_augmentation = use_augmentation and is_training
        self.val_ratio  = val_ratio
        self.test_ratio = test_ratio
        self.split      = split

        if self.use_augmentation and augmentation_config:
            self.augment_fn = SigLIPAugmentation(is_training=True, augment_config=augmentation_config)
        else:
            self.augment_fn = None

        def extract_number(name):
            match = re.search(r'\d+', name)
            return int(match.group()) if match else 0

        self.classes = sorted(
            [d for d in os.listdir(image_root)
             if os.path.isdir(os.path.join(image_root, d))],
            key=extract_number
        )
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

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
                        'class': c, 'image_path': img_path, 'text_path': txt_path
                    })

        self.samples = self._split_samples(all_samples)
        print(f"SimpleDataset ({split}): {len(self.samples)} samples, {len(self.classes)} classes")

    def _split_samples(self, all_samples):
        class_samples = {}
        for s in all_samples:
            class_samples.setdefault(s['class'], []).append(s)

        split_samples = []
        for samples in class_samples.values():
            n = len(samples)
            n_val  = int(n * self.val_ratio)
            n_test = int(n * self.test_ratio)
            idx = np.random.permutation(n)
            if self.split == 'train':
                sel = idx[:n - n_val - n_test]
            elif self.split == 'val':
                sel = idx[n - n_val - n_test:n - n_test]
            else:
                sel = idx[n - n_test:]
            split_samples.extend([samples[i] for i in sel])
        return split_samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        with Image.open(sample['image_path']) as f:
            image = f.convert('RGB')
            image.load()
        if self.augment_fn is not None:
            image = self.augment_fn(image)
        with open(sample['text_path'], 'r', encoding='utf-8') as f:
            text = f.read().strip()
        return {
            'image': image,
            'text':  text,
            'label': self.class_to_idx[sample['class']],
            'class': sample['class'],
        }


# =============================================================================
# Configuration  (model path -> openai_b_16.pt)
# =============================================================================

def parse_args():
    parser = argparse.ArgumentParser(description='LAST-ViT CLIP Fine-tuning')

    # Training
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--weight_decay', type=float, default=0.01)
    parser.add_argument('--warmup_epochs', type=int, default=2)
    parser.add_argument('--min_lr', type=float, default=1e-7)

    # Checkpoint / eval
    parser.add_argument('--save_every_n_epochs', type=int, default=1)
    parser.add_argument('--max_checkpoints', type=int, default=5)
    parser.add_argument('--eval_every_n_epochs', type=int, default=10)

    # Data split
    parser.add_argument('--val_ratio', type=float, default=0.05)
    parser.add_argument('--test_ratio', type=float, default=0.1)

    # Early stopping
    parser.add_argument('--early_stopping', action='store_true', default=True)
    parser.add_argument('--patience', type=int, default=5)

    # Model — LAST-ViT CLIP
    parser.add_argument('--checkpoint_path', type=str,
                        default='/home/kewei/openai_model/openai_b_16.pt',
                        help='Path to LAST-ViT openai_b_16.pt pre-trained weights')
    parser.add_argument('--max_text_length', type=int, default=64)

    # Fine-tune strategy
    parser.add_argument('--finetune_strategy', type=str, default='last_n_blocks',
                        choices=['proj_only', 'last_n_blocks', 'all'])
    parser.add_argument('--num_last_visual_blocks', type=int, default=4)
    parser.add_argument('--num_last_text_blocks', type=int, default=1)

    # Data paths
    parser.add_argument('--image_root', type=str, default='')
    parser.add_argument('--text_root',  type=str, default='')
    parser.add_argument('--model_dir',  type=str, default='')
    parser.add_argument('--model_name', type=str, default='model_lastvit_clip')

    # Resume
    parser.add_argument('--resume_from_checkpoint', type=str, default='')

    # Augmentation
    parser.add_argument('--use_augmentation', action='store_true', default=True)
    parser.add_argument('--no_augmentation',  action='store_true')

    # AMP
    parser.add_argument('--use_amp', action='store_true', default=True)
    parser.add_argument('--no_amp',  action='store_true')

    # Device
    parser.add_argument('--device', type=str, default='cuda:0' if torch.cuda.is_available() else 'cpu')

    return parser.parse_args()


class Config:
    EPOCHS        = 200
    BATCH_SIZE    = 64
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY  = 0.01

    SCHEDULER_TYPE = "warmup_cosine"
    WARMUP_EPOCHS  = 2
    MIN_LR         = 1e-7

    SAVE_EVERY_N_EPOCHS = 18
    MAX_CHECKPOINTS     = 5

    EARLY_STOPPING = True
    PATIENCE       = 5
    MIN_DELTA      = 1e-4

    VAL_RATIO  = 0.05
    TEST_RATIO = 0.1
    EVAL_EVERY_N_EPOCHS = 10

    # Model
    CHECKPOINT_PATH  = "/home/kewei/openai_model/openai_b_16.pt"
    MAX_TEXT_LENGTH  = 64

    # Fine-tuning
    FINETUNE_STRATEGY      = "last_n_blocks"
    NUM_LAST_VISUAL_BLOCKS = 4
    NUM_LAST_TEXT_BLOCKS   = 1

    # Data
    IMAGE_ROOT = "/home/kewei/siglip2_train/train_data/task_pencilbag_supple/image_train"
    TEXT_ROOT  = "/home/kewei/siglip2_train/train_data/task_pencilbag_supple/text_train"
    MODEL_DIR  = "/home/kewei/siglip2_train/train_data/task_pencilbag_supple/lastvit_clip_output_v4_t1_fp16"
    MODEL_NAME = "model_lastvit_clip"

    RESUME_FROM_CHECKPOINT = ""

    DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"

    USE_AUGMENTATION = True
    USE_AMP = True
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
        return {a: getattr(self, a) for a in dir(self)
                if not a.startswith('_') and a.isupper() and not callable(getattr(self, a))}


# =============================================================================
# Collate function
# =============================================================================

def make_collate_fn(processor=None, use_augmentation=False, augmentation_config=None, 
                    max_text_length=64, image_size=224):
    """
    Collate function that handles image + text preprocessing for CLIP.
    processor is optional — we handle preprocessing in collate_fn directly.
    """
    from torchvision.transforms import functional as F, InterpolationMode

    augment_fn = None
    if use_augmentation and augmentation_config:
        augment_fn = SigLIPAugmentation(is_training=True, augment_config=augmentation_config)

    def _preprocess_image(img):
        """CLIP standard preprocessing: Resize(224) CenterCrop(224) ToTensor Normalize."""
        if augment_fn is not None:
            img = augment_fn(img)
        img = F.resize(img, [image_size, image_size], interpolation=InterpolationMode.BICUBIC)
        img = F.to_tensor(img)
        img = F.normalize(img, mean=[0.48145466, 0.4578275, 0.40821073],
                          std=[0.26862954, 0.26130258, 0.27577711])
        return img

    def _tokenize(texts):
        """Simple whitespace-based tokenizer for CLIP. Falls back to HF tokenizer if available."""
        try:
            from transformers import AutoTokenizer
            import os
            _HF_CACHE = os.path.expanduser(
                "~/.cache/huggingface/hub/models--openai--clip-vit-base-patch16"
            )
            _SNAPSHOTS = os.path.join(_HF_CACHE, "snapshots")
            if os.path.exists(_SNAPSHOTS):
                _SNAPSHOT_DIRS = os.listdir(_SNAPSHOTS)
                if _SNAPSHOT_DIRS:
                    _TOKENIZER_PATH = os.path.join(_SNAPSHOTS, _SNAPSHOT_DIRS[0])
                    tokenizer = AutoTokenizer.from_pretrained(_TOKENIZER_PATH)
                    return tokenizer(
                        texts, return_tensors="pt", padding="max_length",
                        truncation=True, max_length=max_text_length
                    )
            raise FileNotFoundError("CLIP tokenizer cache not found")
        except Exception as e:
            print(f"[WARN] HF tokenizer error: {e}, using simple fallback")
            # Fallback: simple whitespace tokenizer
            # Build a minimal embedding lookup
            chars = sorted(set(''.join(texts).lower()))
            stoi = {c: i+1 for i, c in enumerate(chars)}
            stoi['<PAD>'] = 0
            stoi['<EOS>'] = len(stoi)
            batch_ids = []
            for t in texts:
                ids = [stoi.get(c, 0) for c in t.lower()[:max_text_length-1]]
                ids = ids + [stoi['<EOS>']]
                ids = ids + [0] * (max_text_length - len(ids))
                batch_ids.append(ids)
            return {
                'input_ids': torch.tensor(batch_ids, dtype=torch.long),
                'attention_mask': (torch.tensor(batch_ids, dtype=torch.long) != 0).long(),
            }

    def collate_fn(batch):
        all_images = [img for item in batch for img in item['P']]
        all_texts  = [t   for item in batch for t   in item['T']]
        labels     = torch.stack([item['L'] for item in batch]).view(-1)

        images_tensor = torch.stack([_preprocess_image(img) for img in all_images])
        tokenized = _tokenize(all_texts)

        return {
            'pixel_values':   images_tensor,
            'input_ids':      tokenized['input_ids'],
            'attention_mask': tokenized['attention_mask'],
            'labels':         labels,
        }

    return collate_fn


def simple_collate_fn(max_text_length=64, image_size=224):
    """
    Collate function for SimpleDataset (individual samples).
    Uses HF tokenizer or simple fallback.
    """
    from torchvision.transforms import functional as F, InterpolationMode

    def _preprocess_image(img):
        img = F.resize(img, [image_size, image_size], interpolation=InterpolationMode.BICUBIC)
        img = F.to_tensor(img)
        img = F.normalize(img, mean=[0.48145466, 0.4578275, 0.40821073],
                          std=[0.26862954, 0.26130258, 0.27577711])
        return img

    def _tokenize(texts):
        try:
            from transformers import AutoTokenizer
            import os
            _HF_CACHE = os.path.expanduser(
                "~/.cache/huggingface/hub/models--openai--clip-vit-base-patch16"
            )
            _SNAPSHOTS = os.path.join(_HF_CACHE, "snapshots")
            if os.path.exists(_SNAPSHOTS):
                _SNAPSHOT_DIRS = os.listdir(_SNAPSHOTS)
                if _SNAPSHOT_DIRS:
                    _TOKENIZER_PATH = os.path.join(_SNAPSHOTS, _SNAPSHOT_DIRS[0])
                    tokenizer = AutoTokenizer.from_pretrained(_TOKENIZER_PATH)
                    return tokenizer(
                        texts, return_tensors="pt", padding="max_length",
                        truncation=True, max_length=max_text_length
                    )
            raise FileNotFoundError("CLIP tokenizer cache not found")
        except Exception as e:
            import warnings
            warnings.warn(f"HF tokenizer error: {e}, using simple fallback")
            batch_ids = []
            max_len = max_text_length
            for t in texts:
                ids = [ord(c) % 256 for c in t[:max_len-1]]
                ids = ids + [0] * (max_len - len(ids))
                batch_ids.append(ids)
            return {
                'input_ids': torch.tensor(batch_ids, dtype=torch.long),
                'attention_mask': (torch.tensor(batch_ids, dtype=torch.long) != 0).long(),
            }

    def collate_fn(batch):
        images = [item['image'] for item in batch]
        texts  = [item['text'] for item in batch]
        labels = torch.tensor([item['label'] for item in batch], dtype=torch.long)

        pixel_values = torch.stack([_preprocess_image(img) for img in images])
        tokenized = _tokenize(texts)

        return {
            'pixel_values':   pixel_values,
            'input_ids':      tokenized['input_ids'],
            'attention_mask': tokenized['attention_mask'],
            'labels':         labels,
        }

    return collate_fn


# =============================================================================
# Configuration Logging
# =============================================================================

def save_training_config(config, dataset_info, model_info, save_dir):
    os.makedirs(save_dir, exist_ok=True)
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    data = {
        'metadata': {
            'timestamp': timestamp,
            'datetime': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'script_name': os.path.basename(__file__),
        },
        'training_parameters': config.to_dict(),
        'dataset_info': dataset_info,
        'model_info': model_info,
    }

    with open(os.path.join(save_dir, "training_config.json"), 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"✓ Config saved: {os.path.join(save_dir, 'training_config.json')}")


def collect_dataset_info(dataset, image_root, text_root):
    if hasattr(dataset, 'num_classes') and hasattr(dataset, 'img_dict'):
        info = {
            'dataset_type': 'GroupedDataset',
            'num_classes': dataset.num_classes,
            'samples_per_class': dataset.num_samples_per_class,
            'total_samples': dataset.num_classes * dataset.num_samples_per_class,
            'dataset_length': len(dataset),
            'class_details': []
        }
        for c in dataset.classes:
            info['class_details'].append({
                'name': c, 'index': dataset.class_to_idx[c],
                'num_images': len(dataset.img_dict.get(c, [])),
                'num_texts':  len(dataset.txt_dict.get(c, [])),
            })
    else:
        info = {
            'dataset_type': 'SimpleDataset',
            'num_classes': len(dataset.classes),
            'total_samples': len(dataset.samples),
            'dataset_length': len(dataset),
            'class_details': []
        }
        counts = {}
        for s in dataset.samples:
            counts[s['class']] = counts.get(s['class'], 0) + 1
        for c in dataset.classes:
            info['class_details'].append({
                'name': c, 'index': dataset.class_to_idx[c],
                'num_samples': counts.get(c, 0),
            })
    return info


def collect_model_info(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        'model_type': type(model).__name__,
        'total_params': total,
        'trainable_params': trainable,
        'trainable_ratio': 100 * trainable / total if total > 0 else 0,
        'trainable_param_names': [
            n for n, p in model.named_parameters() if p.requires_grad
        ],
    }


# =============================================================================
# Model Setup
# =============================================================================

def setup_model(config):
    print(f"Building LASTViTCLIP model...")
    print(f"Pre-trained weights: {config.CHECKPOINT_PATH}")
    print(f"AMP (FP16 mixed precision): {'ON' if config.USE_AMP else 'OFF'}")

    model = LASTViTCLIP(embed_dim=512, max_text_length=config.MAX_TEXT_LENGTH)
    model = model.to(config.DEVICE)

    # Load pre-trained weights
    load_lastvit_clip_checkpoint(model, config.CHECKPOINT_PATH)

    # Freeze all parameters initially
    for param in model.parameters():
        param.requires_grad = False

    # Fine-tune strategy
    if config.FINETUNE_STRATEGY == "proj_only":
        model.vision_encoder.proj.requires_grad = True
        model.text_encoder.text_projection.requires_grad = True

    elif config.FINETUNE_STRATEGY == "last_n_blocks":
        print(f"\nFine-tuning last {config.NUM_LAST_VISUAL_BLOCKS} visual blocks")
        print(f"Fine-tuning last {config.NUM_LAST_TEXT_BLOCKS} text blocks")

        # Unfreeze last N visual transformer blocks
        vis_blocks = list(model.vision_encoder.transformer.children())
        for block in vis_blocks[-config.NUM_LAST_VISUAL_BLOCKS:]:
            for param in block.parameters():
                param.requires_grad = True

        # Unfreeze last N text transformer blocks
        txt_blocks = list(model.text_encoder.transformer.blocks.children())
        for block in txt_blocks[-config.NUM_LAST_TEXT_BLOCKS:]:
            for param in block.parameters():
                param.requires_grad = True

        # Unfreeze projections
        model.vision_encoder.proj.requires_grad = True
        model.text_encoder.text_projection.requires_grad = True

        # Unfreeze logit scale/bias
        model.logit_scale.requires_grad = True
        model.logit_bias.requires_grad  = True

    elif config.FINETUNE_STRATEGY == "all":
        print("\nFine-tuning entire model")
        for param in model.parameters():
            param.requires_grad = True

    # Print trainable params
    print("\nTrainable parameters:")
    trainable_total = 0
    total_params = 0
    for name, param in model.named_parameters():
        total_params += param.numel()
        if param.requires_grad:
            print(f"  - {name}")
            trainable_total += param.numel()
    print(f"\nTotal trainable: {trainable_total:,} / {total_params:,} "
          f"({100 * trainable_total / total_params:.1f}%)")

    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=config.LEARNING_RATE, betas=(0.9, 0.98), eps=1e-6,
        weight_decay=config.WEIGHT_DECAY
    )

    if config.SCHEDULER_TYPE == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config.EPOCHS, eta_min=config.MIN_LR
        )
    elif config.SCHEDULER_TYPE == "warmup_cosine":
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1,
                                            total_iters=config.WARMUP_EPOCHS),
                optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=config.EPOCHS - config.WARMUP_EPOCHS,
                    eta_min=config.MIN_LR
                ),
            ],
            milestones=[config.WARMUP_EPOCHS]
        )
        print(f"\nWarmup ({config.WARMUP_EPOCHS} epochs) + Cosine Annealing LR")
    else:
        scheduler = None

    scaler = GradScaler() if config.USE_AMP else None

    loss_fn = SigLipLoss()
    return model, optimizer, scheduler, scaler, loss_fn


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    print(f"\nResuming from: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location='cpu')

    if 'model_state_dict' in ckpt:
        model.load_state_dict(ckpt['model_state_dict'])
    if optimizer is not None and 'optimizer_state_dict' in ckpt:
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
    if scheduler is not None and 'scheduler_state_dict' in ckpt:
        scheduler.load_state_dict(ckpt['scheduler_state_dict'])

    info = {'start_epoch': 0, 'previous_loss': None}
    if 'epoch' in ckpt:
        info['start_epoch'] = ckpt['epoch'] + 1
        print(f"  Resuming from epoch {info['start_epoch']}")
    if 'loss' in ckpt:
        info['previous_loss'] = ckpt['loss']
        print(f"  Previous loss: {ckpt['loss']:.4f}")
    return info


# =============================================================================
# Checkpoint & Early Stopping
# =============================================================================

class CheckpointManager:
    def __init__(self, model_dir, model_name, max_checkpoints=5):
        self.model_dir = model_dir
        self.model_name = model_name
        self.max_checkpoints = max_checkpoints
        self.saved_epochs = []
        os.makedirs(model_dir, exist_ok=True)

    def save(self, model, optimizer, epoch, loss, lr=None, scheduler=None):
        path = os.path.join(self.model_dir, f"{self.model_name}_epoch_{epoch}.pt")
        data = {'epoch': epoch, 'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(), 'loss': loss, 'lr': lr}
        if scheduler is not None:
            data['scheduler_state_dict'] = scheduler.state_dict()
        torch.save(data, path)
        self.saved_epochs.append(epoch)
        print(f"  ✓ Saved: {path}")
        if self.max_checkpoints > 0 and len(self.saved_epochs) > self.max_checkpoints:
            oldest = self.saved_epochs.pop(0)
            old_path = os.path.join(self.model_dir, f"{self.model_name}_epoch_{oldest}.pt")
            if os.path.exists(old_path):
                os.remove(old_path)

    def save_best_loss(self, model, optimizer, epoch, loss, lr=None, scheduler=None):
        path = os.path.join(self.model_dir, f"{self.model_name}_best_loss.pt")
        data = {'epoch': epoch, 'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(), 'loss': loss, 'lr': lr}
        if scheduler is not None:
            data['scheduler_state_dict'] = scheduler.state_dict()
        torch.save(data, path)
        print(f"  ★ Best loss: {path} (loss: {loss:.4f})")

    def save_best_eval(self, model, optimizer, epoch, accuracy, loss, lr=None, scheduler=None):
        path = os.path.join(self.model_dir, f"{self.model_name}_best_eval.pt")
        data = {'epoch': epoch, 'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'eval_accuracy': accuracy, 'loss': loss, 'lr': lr}
        if scheduler is not None:
            data['scheduler_state_dict'] = scheduler.state_dict()
        torch.save(data, path)
        print(f"  ★ Best eval: {path} (accuracy: {accuracy:.2%})")


class EarlyStopping:
    def __init__(self, patience=10, min_delta=0.0, mode='min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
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
            self.counter = 0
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
    
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history, linewidth=0.5)
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title(f'LAST-ViT CLIP Training Loss (Epoch {current_epoch or "?"})')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(config.MODEL_DIR, "loss_curve.png"), dpi=150)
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
        plt.savefig(os.path.join(config.MODEL_DIR, "lr_curve.png"), dpi=150)
        plt.close()

    if accuracy_history and accuracy_epochs and len(accuracy_history) > 0:
        plt.figure(figsize=(10, 6))
        plt.plot(accuracy_epochs, [a * 100 for a in accuracy_history],
                 linewidth=2, color='green', marker='o', markersize=4)
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy (%)')
        plt.title(f'LAST-ViT CLIP Evaluation (Best: {max(accuracy_history)*100:.1f}%)')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(config.MODEL_DIR, "accuracy_curve.png"), dpi=150)
        plt.close()

    txt_path = os.path.join(config.MODEL_DIR, "training_log.txt")
    if current_epoch is not None and current_loss is not None:
        mode = 'a' if os.path.exists(txt_path) else 'w'
        with open(txt_path, mode, encoding='utf-8') as f:
            if mode == 'w':
                f.write("# LAST-ViT CLIP Training Log\n")
                f.write(f"# Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
                f.write(f"# Config: Epochs={config.EPOCHS}, LR={config.LEARNING_RATE}, "
                        f"Scheduler={config.SCHEDULER_TYPE}\n")
            f.write(f"{current_epoch}, {current_loss:.6f}, "
                    f"{min(loss_history):.6f}, {max(loss_history):.6f}, "
                    f"{lr_history[-1] if lr_history else 'N/A':.6e}, "
                    f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")


# =============================================================================
# Training Loop
# =============================================================================

def train_one_epoch(model, optimizer, scaler, loss_fn, dataloader, epoch, config):
    model.train()
    epoch_losses = []
    current_lr = optimizer.param_groups[0]['lr']

    for batch_idx, batch in enumerate(dataloader):
        optimizer.zero_grad()

        pixel_values   = batch['pixel_values'].to(config.DEVICE)
        input_ids      = batch['input_ids'].to(config.DEVICE)
        labels         = batch['labels'].to(config.DEVICE)

        use_amp = scaler is not None
        with autocast() if use_amp else contextlib.nullcontext():
            outputs = model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                attention_mask=batch.get('attention_mask', None).to(config.DEVICE)
                if batch.get('attention_mask') is not None else None,
            )

            loss = loss_fn(
                outputs.image_embeds, outputs.text_embeds,
                model.logit_scale, model.logit_bias, labels
            )

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        loss_value = loss.item()
        epoch_losses.append(loss_value)

        if batch_idx % 10 == 0:
            print(f"[Epoch {epoch:3d}][Batch {batch_idx:3d}] "
                  f"Loss: {loss_value:.4f} LR: {current_lr:.2e}")

    return epoch_losses


# =============================================================================
# Evaluation (same as original: class centers from vision features)
# =============================================================================

def compute_and_save_class_centers(model, processor, train_dataset, config, epoch):
    """
    Compute class centers using vision encoder features (no text needed).
    model = LASTViTCLIP, but we only use vision_encoder for evaluation.
    processor = None (handled inline).
    """
    from torchvision.transforms import functional as F, InterpolationMode

    model.eval()

    print(f"\n{'='*60}")
    print(f"【计算类别中心】Epoch {epoch}")
    print(f"{'='*60}")

    class_list = sorted(train_dataset.classes,
                        key=lambda x: int(re.search(r'\d+', x).group()) if re.search(r'\d+', x) else 0)
    image_root = train_dataset.image_root
    train_samples = train_dataset.samples

    def _preprocess(img):
        img = F.resize(img, [224, 224], interpolation=InterpolationMode.BICUBIC)
        img = F.to_tensor(img)
        img = F.normalize(img, mean=[0.48145466, 0.4578275, 0.40821073],
                          std=[0.26862954, 0.26130258, 0.27577711])
        return img

    class_centers = {}
    batch_size = 32

    with torch.no_grad():
        for category in class_list:
            cat_samples = [s for s in train_samples if s['class'] == category]
            if len(cat_samples) == 0:
                continue
            print(f"  {category}: {len(cat_samples)} images", end="", flush=True)

            features = []
            for i in range(0, len(cat_samples), batch_size):
                batch = cat_samples[i:i + batch_size]
                images = []
                for s in batch:
                    try:
                        with Image.open(s['image_path']) as f:
                            img = f.convert('RGB')
                            img.load()
                        images.append(_preprocess(img))
                    except Exception:
                        continue
                if not images:
                    continue

                pixel_values = torch.stack(images).to(device=config.DEVICE, dtype=next(model.parameters()).dtype)
                embeds = model.vision_encoder(pixel_values)  # [B, 512]
                embeds = embeds / embeds.norm(dim=-1, keepdim=True)
                features.append(embeds.cpu().numpy())

            if features:
                feats = np.vstack(features)
                center = np.mean(feats, axis=0)
                center = center / np.linalg.norm(center)
                class_centers[category] = center
                print(f"  ✓")
            else:
                print(f"  ✗ no valid images")

    # Update graph_info.json (same as original)
    data_dir = os.path.dirname(image_root)
    original_graph = os.path.join(data_dir, "graph_info.json")
    if os.path.exists(original_graph):
        eval_dir = os.path.join(config.MODEL_DIR, 'classification_viz')
        os.makedirs(eval_dir, exist_ok=True)
        import shutil
        graph_copy = os.path.join(eval_dir, f'graph_info_epoch{epoch}.json')
        shutil.copy2(original_graph, graph_copy)

        with open(graph_copy, 'r', encoding='utf-8') as f:
            graph_data = json.load(f)
        nodes = graph_data.get('nodes', [])
        updated = 0
        for node in nodes:
            nid = node.get('node_id')
            if nid is None:
                continue
            try:
                nid_int = int(re.search(r'\d+', str(nid)).group())
                cat_name = f"category_{nid_int}"
                if cat_name in class_centers:
                    node['center_feature_lastvit'] = class_centers[cat_name].tolist()
                    updated += 1
            except Exception:
                pass
        print(f"  graph_info: updated {updated}/{len(nodes)} nodes")

        # Compact format for features
        for node in graph_data.get('nodes', []):
            if 'center_feature_lastvit' in node:
                node['center_feature_lastvit'] = json.dumps(
                    node['center_feature_lastvit'], separators=(',', ':'))

        with open(graph_copy, 'w', encoding='utf-8') as f:
            json.dump(graph_data, f, indent=2, ensure_ascii=False)
        print(f"  ✓ Saved: {graph_copy}")

    model.train()
    return class_centers


def evaluate_with_class_centers(model, processor, test_dataset, class_centers, config, epoch):
    from torchvision.transforms import functional as F, InterpolationMode

    model.eval()

    print(f"\n{'='*60}")
    print(f"【分类评估】Epoch {epoch}")
    print(f"测试集: {len(test_dataset)}, 类别中心: {len(class_centers)}")
    print(f"{'='*60}")

    def _preprocess(img):
        img = F.resize(img, [224, 224], interpolation=InterpolationMode.BICUBIC)
        img = F.to_tensor(img)
        img = F.normalize(img, mean=[0.48145466, 0.4578275, 0.40821073],
                          std=[0.26862954, 0.26130258, 0.27577711])
        return img

    class_list = sorted(class_centers.keys())
    correct, total = 0, 0
    per_class_correct = {c: 0 for c in class_list}
    per_class_total   = {c: 0 for c in class_list}
    confusion_matrix  = {(t, p): 0 for t in class_list for p in class_list}
    error_samples     = []
    samples_per_class = {c: [] for c in class_list}
    max_per_class     = 3

    batch_size = 32
    with torch.no_grad():
        for start in range(0, len(test_dataset), batch_size):
            end = min(start + batch_size, len(test_dataset))
            images, true_classes = [], []
            for idx in range(start, end):
                sample = test_dataset[idx]
                images.append(_preprocess(sample['image']))
                true_classes.append(sample['class'])

            if not images:
                continue
            pixel_values = torch.stack(images).to(device=config.DEVICE, dtype=next(model.parameters()).dtype)
            embeds = model.vision_encoder(pixel_values)
            embeds = embeds / embeds.norm(dim=-1, keepdim=True)

            for vec, true_cls in zip(embeds.cpu().numpy(), true_classes):
                sims = {c: float(np.dot(vec, center)) for c, center in class_centers.items()}
                pred_cls = max(sims, key=sims.get)

                total += 1
                per_class_total[true_cls] += 1
                confusion_matrix[(true_cls, pred_cls)] += 1

                if pred_cls == true_cls:
                    correct += 1
                    per_class_correct[true_cls] += 1
                elif len(error_samples) < 50:
                    error_samples.append({
                        'true_class': true_cls, 'pred_class': pred_cls,
                        'similarities': sims, 'sample_idx': start + len(error_samples)
                    })

                if len(samples_per_class[true_cls]) < max_per_class:
                    samples_per_class[true_cls].append({
                        'true_class': true_cls, 'pred_class': pred_cls,
                        'similarities': sims, 'correct': pred_cls == true_cls
                    })

    accuracy = correct / total if total > 0 else 0
    per_class_acc = {c: per_class_correct[c] / per_class_total[c] if per_class_total[c] > 0 else 0
                     for c in class_list}

    print(f"  Accuracy: {accuracy:.1%} ({correct}/{total})")
    for c in class_list:
        print(f"    {c}: {per_class_acc[c]:.1%} ({per_class_correct[c]}/{per_class_total[c]})")

    # Save results
    save_dir = os.path.join(config.MODEL_DIR, 'classification_viz')
    os.makedirs(save_dir, exist_ok=True)

    # Confusion matrix
    cm_2d = np.array([[confusion_matrix[(t, p)] for p in class_list] for t in class_list])
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_2d.astype(float) / cm_2d.sum(axis=1, keepdims=True).clip(min=1),
                annot=True, fmt='.2f', cmap='Blues',
                xticklabels=class_list, yticklabels=class_list)
    plt.xlabel('Predicted'); plt.ylabel('True')
    plt.title(f'Confusion Matrix - Epoch {epoch}')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'epoch_{epoch:03d}_confusion_matrix.png'), dpi=150)
    plt.close()

    # Result JSON
    result = {
        'epoch': int(epoch),
        'accuracy': float(accuracy),
        'correct': int(correct), 'total': int(total),
        'per_class_accuracy': {k: float(v) for k, v in per_class_acc.items()},
        'confusion_matrix': {
            'classes': list(class_list),
            'matrix': [[int(x) for x in row] for row in cm_2d.tolist()]
        },
        'error_analysis': {
            'total_errors': int(total - correct),
            'error_samples': [{
                'true_class': e['true_class'], 'pred_class': e['pred_class'],
                'similarities': {k: float(v) for k, v in e['similarities'].items()}
            } for e in error_samples[:50]]
        }
    }
    with open(os.path.join(save_dir, f'results_epoch_{epoch}.json'), 'w') as f:
        json.dump(result, f, indent=2, cls=NumpyEncoder)

    model.train()
    return {'accuracy': accuracy, 'correct': correct, 'total': total,
            'per_class_accuracy': per_class_acc, 'num_classes': len(class_list)}


# =============================================================================
# Main
# =============================================================================

def main():
    args = parse_args()
    config = Config()

    # Apply CLI overrides
    for attr in ['epochs', 'batch_size', 'learning_rate', 'weight_decay',
                 'warmup_epochs', 'min_lr', 'save_every_n_epochs', 'max_checkpoints',
                 'eval_every_n_epochs', 'val_ratio', 'test_ratio', 'patience']:
        val = getattr(args, attr, None)
        if val is not None:
            setattr(config, attr.upper(), val)
    for attr in ['checkpoint_path', 'max_text_length', 'finetune_strategy',
                 'num_last_visual_blocks', 'num_last_text_blocks',
                 'image_root', 'text_root', 'model_dir', 'model_name',
                 'resume_from_checkpoint', 'device']:
        val = getattr(args, attr, None)
        if val:
            setattr(config, attr.upper(), val)
    if args.no_augmentation:
        config.USE_AUGMENTATION = False
    elif args.use_augmentation:
        config.USE_AUGMENTATION = True
    if args.no_amp:
        config.USE_AMP = False
    elif args.use_amp:
        config.USE_AMP = True

    print("=" * 60)
    print("LAST-ViT CLIP Fine-tuning (Path A)")
    print("=" * 60)
    print(f"Checkpoint:  {config.CHECKPOINT_PATH}")
    print(f"Epochs:      {config.EPOCHS}")
    print(f"Batch size:  {config.BATCH_SIZE}")
    print(f"Learning rate: {config.LEARNING_RATE}")
    print(f"Strategy:    {config.FINETUNE_STRATEGY} "
          f"(vis={config.NUM_LAST_VISUAL_BLOCKS}, txt={config.NUM_LAST_TEXT_BLOCKS})")
    print(f"Device:      {config.DEVICE}")
    print("=" * 60)

    # Setup model
    model, optimizer, scheduler, scaler, loss_fn = setup_model(config)
    print()

    # Datasets
    print("Loading datasets...")
    train_dataset = SimpleDataset(
        config.IMAGE_ROOT, config.TEXT_ROOT,
        use_augmentation=config.USE_AUGMENTATION,
        augmentation_config=config.AUGMENTATION_CONFIG,
        is_training=True,
        val_ratio=config.VAL_RATIO, test_ratio=config.TEST_RATIO, split='train'
    )
    val_dataset = SimpleDataset(
        config.IMAGE_ROOT, config.TEXT_ROOT,
        use_augmentation=False, is_training=False,
        val_ratio=config.VAL_RATIO, test_ratio=config.TEST_RATIO, split='val'
    )
    test_dataset = SimpleDataset(
        config.IMAGE_ROOT, config.TEXT_ROOT,
        use_augmentation=False, is_training=False,
        val_ratio=config.VAL_RATIO, test_ratio=config.TEST_RATIO, split='test'
    )

    print(f"\nTrain: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")

    # Save config
    dataset_info = collect_dataset_info(train_dataset, config.IMAGE_ROOT, config.TEXT_ROOT)
    model_info   = collect_model_info(model)
    save_training_config(config, dataset_info, model_info, config.MODEL_DIR)

    # DataLoader
    collate_fn = simple_collate_fn(max_text_length=config.MAX_TEXT_LENGTH)
    train_loader = DataLoader(
        train_dataset, batch_size=config.BATCH_SIZE, shuffle=True,
        num_workers=4, pin_memory=(config.DEVICE != 'cpu'),
        drop_last=True, collate_fn=collate_fn
    )

    # Resume
    start_epoch = 0
    if config.RESUME_FROM_CHECKPOINT:
        info = load_checkpoint(config.RESUME_FROM_CHECKPOINT, model, optimizer, scheduler)
        start_epoch = info['start_epoch']

    # Training state
    ckpt_mgr = CheckpointManager(config.MODEL_DIR, config.MODEL_NAME, config.MAX_CHECKPOINTS)
    early_stopping = EarlyStopping(patience=config.PATIENCE, min_delta=config.MIN_DELTA, mode='min')
    loss_history = []
    lr_history = []
    accuracy_history = []
    accuracy_epochs = []
    best_loss = float('inf')

    print(f"\n{'='*60}")
    print(f"Starting training from epoch {start_epoch}")
    print(f"{'='*60}\n")

    for epoch in range(start_epoch, config.EPOCHS):
        epoch_losses = train_one_epoch(model, optimizer, scaler, loss_fn, train_loader, epoch, config)
        avg_loss = np.mean(epoch_losses)
        loss_history.extend(epoch_losses)
        current_lr = optimizer.param_groups[0]['lr']
        lr_history.append(current_lr)

        print(f"\n>>> Epoch {epoch} complete — Avg Loss: {avg_loss:.4f}, LR: {current_lr:.2e}")

        # Save checkpoint
        if epoch % config.SAVE_EVERY_N_EPOCHS == 0:
            ckpt_mgr.save(model, optimizer, epoch, avg_loss, current_lr, scheduler)

        # Save FP16 checkpoint at epoch 10 for deployment
        if epoch == 10:
            fp16_path = os.path.join(config.MODEL_DIR, f"{config.MODEL_NAME}_epoch_10_fp16.pt")
            fp16_state = {k: v.half() for k, v in model.state_dict().items()}
            torch.save({'model_state_dict': fp16_state, 'epoch': epoch}, fp16_path)
            print(f"  ✓ FP16 epoch 10 checkpoint: {fp16_path}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            ckpt_mgr.save_best_loss(model, optimizer, epoch, avg_loss, current_lr, scheduler)

        # Update LR
        if scheduler is not None:
            scheduler.step()

        # Evaluation
        if epoch % config.EVAL_EVERY_N_EPOCHS == 0 and epoch > 0:
            print(f"\n{'='*60}")
            print(f"Running evaluation at epoch {epoch}...")
            class_centers = compute_and_save_class_centers(
                model, None, train_dataset, config, epoch
            )
            if class_centers and len(test_dataset) > 0:
                metrics = evaluate_with_class_centers(
                    model, None, test_dataset, class_centers, config, epoch
                )
                accuracy_history.append(metrics['accuracy'])
                accuracy_epochs.append(epoch)

        # Plot
        plot_loss_curve(loss_history, lr_history, config, epoch, avg_loss,
                        accuracy_history, accuracy_epochs)

        # Early stopping
        if config.EARLY_STOPPING:
            if early_stopping(avg_loss, epoch):
                print(f"\nEarly stopping triggered at epoch {epoch} "
                      f"(best loss: {early_stopping.best_score:.4f} @ epoch {early_stopping.best_epoch})")
                break

    # Final summary
    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Best loss: {best_loss:.4f}")
    if accuracy_history:
        print(f"Best accuracy: {max(accuracy_history):.1%} @ epoch {accuracy_epochs[accuracy_history.index(max(accuracy_history))]}")
    print(f"Model saved to: {config.MODEL_DIR}")

    # Export FP16 model for efficient deployment
    if config.USE_AMP:
        fp16_path = os.path.join(config.MODEL_DIR, f"{config.MODEL_NAME}_fp16.pt")
        print(f"\nExporting FP16 model → {fp16_path}")
        model.eval().half()

        # Compute class centers using FP16 model (ensures graph_info matches FP16 weights)
        print(f"\nComputing class centers with FP16 model...")
        compute_and_save_class_centers(model, None, train_dataset, config, "fp16")

        # Save FP16 checkpoint
        torch.save({'model_state_dict': model.state_dict()}, fp16_path)
        print(f"  ✓ FP16 model exported ({os.path.getsize(fp16_path) / 1024 / 1024:.1f} MB)")

    print(f"{'='*60}")


if __name__ == '__main__':
    main()
