#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DGS-Net 场景6 推理脚本（昇腾 NPU 版）
- CLIP(ViT-L/14) + LoRA，纯 transformer，整个模型放 NPU（无 torch.fft 坑）
- 预处理复用作者的 PatchSelectionTransform + ImageNet 归一化
- 输出 JSONL：每行 {"image_name": "xxx.png", "is_generated": "1"/"0"}

必须在 DGS-Net-main 目录下运行（CLIPModel 内部用相对路径加载 step1 权重）

用法：
  python3 infer_s6.py --model_path ./checkpoints/model_epoch_step2.pth \
                      --image_dir /data/s6_sample/example-s6/image \
                      --output /data/result.jsonl
"""
import os
import sys
import json
import random
import argparse

# ---- 先解析“我们自己的”参数，剩下的留给仓库的 TestOptions ----
_my = argparse.ArgumentParser(add_help=False)
_my.add_argument("--image_dir", required=True)
_my.add_argument("--output", default="/data/result.jsonl")
_my.add_argument("--batch_size", type=int, default=32)
_my.add_argument("--num_workers", type=int, default=8)
_my.add_argument("--thresh", type=float, default=0.5)
_my_args, _remaining = _my.parse_known_args()
sys.argv = [sys.argv[0]] + _remaining   # 余下参数(如 --model_path)交给 TestOptions

import torch
import torch_npu                                   # 注册 NPU 后端
from torch_npu.contrib import transfer_to_npu      # .cuda()->.npu()
import numpy as np
import torchvision.transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image, ImageFile
ImageFile.LOAD_TRUNCATED_IMAGES = True

from options.test_options import TestOptions
from models.clip_models import CLIPModel
from data.PatchSelectionTransform import PatchSelectionTransform

# 固定随机种子（PatchSelectionTransform 内部有 random.shuffle，保证可复现）
SEED = 100
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".webp")


class ImageDirDataset(Dataset):
    def __init__(self, image_dir):
        self.files = sorted(f for f in os.listdir(image_dir)
                            if f.lower().endswith(EXTS))
        self.image_dir = image_dir
        # 与作者测试预处理一致
        self.tf = T.Compose([
            PatchSelectionTransform(patch_size=32, num_patches=49),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        fname = self.files[idx]
        path = os.path.join(self.image_dir, fname)
        try:
            img = Image.open(path).convert("RGB")
            t = self.tf(img)
        except Exception as e:
            print("[WARN] read/transform fail", fname, e, flush=True)
            t = torch.zeros(3, 224, 224)
        return t, fname


def main():
    opt = TestOptions().parse(print_options=False)
    print("[INFO] backbone =", opt.backbone, "| model_path =", opt.model_path, flush=True)

    # ---- 构建模型（初始化会加载 CLIP 主干 + step1 权重）----
    model = CLIPModel(opt)
    sd = torch.load(opt.model_path, map_location="cpu")
    if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
        sd = sd["model"]
    try:
        model.load_state_dict(sd, strict=True)
    except Exception as e:
        print("[WARN] strict 加载失败，改 strict=False：", e, flush=True)
        model.load_state_dict(sd, strict=False)
    model = model.eval().npu()

    # ---- 数据 ----
    ds = ImageDirDataset(_my_args.image_dir)
    n = len(ds)
    print("[INFO] found", n, "images, start inference ...", flush=True)
    if n == 0:
        print("[ERROR] no images in", _my_args.image_dir, flush=True)
        sys.exit(1)
    dl = DataLoader(ds, batch_size=_my_args.batch_size, shuffle=False,
                    num_workers=_my_args.num_workers, drop_last=False)

    # ---- 推理 ----
    n_gen = 0
    done = 0
    with open(_my_args.output, "w", encoding="utf-8") as fout:
        with torch.no_grad():
            for imgs, fnames in dl:
                imgs = imgs.npu()
                out = model(imgs)
                logits = out[0] if isinstance(out, (tuple, list)) else out
                probs = torch.sigmoid(logits).flatten().float().cpu().tolist()
                for fname, p in zip(fnames, probs):
                    is_gen = "1" if p > _my_args.thresh else "0"
                    if is_gen == "1":
                        n_gen += 1
                    fout.write(json.dumps(
                        {"image_name": fname, "is_generated": is_gen},
                        ensure_ascii=False) + "\n")
                done += len(fnames)
                print("  progress", done, "/", n, end="\r", flush=True)

    print("\n[DONE] written to", _my_args.output)
    print("[STAT] total", done, "generated(1):", n_gen, "real(0):", done - n_gen)


if __name__ == "__main__":
    main()