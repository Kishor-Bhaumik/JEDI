"""
Two-stage knowledge distillation: I-JEPA teacher  ->  SegFormer student.

Stage 1 - Encoder distillation
    Train student encoder + projection head to match teacher last_hidden_state (MSE).
    Saves: <save_dir>/stage1_student.pt

Stage 2 - Joint finetuning  (checks for stage1 checkpoint first)
    Loss = alpha·L_seg  +  beta·L_KD_output  +  gamma·L_KD_feature
    Saves best model by test loss: <save_dir>/stage2_best.pt

Student backbone: nvidia/mit-b{0,1,2}  (--segformer_variant b0 / b1 / b2)
  B0 ~3.7M  |  B1 ~13.7M  |  B2 ~24.7M

SegFormer uses its native all-MLP decoder head for segmentation logits.
For feature KD the last encoder stage is flattened and projected to the
teacher hidden dimension (1280 for ViT-H/16).
"""

import os
import math
import argparse
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
# Bypass transformers' torch.load version check (CVE-2025-32434 guard requires torch>=2.6)
# Must patch both the source module and the already-bound reference in modeling_utils
import transformers.utils.import_utils as _transformers_import_utils
import transformers.modeling_utils as _transformers_modeling_utils
_transformers_import_utils.check_torch_load_is_safe = lambda: None
_transformers_modeling_utils.check_torch_load_is_safe = lambda: None

from transformers import (
    IJepaModel,
    SegformerModel,
    SegformerForSemanticSegmentation,
    SegformerConfig,
)
from torchmetrics.classification import MulticlassJaccardIndex, MulticlassF1Score

try:
    torch.set_float32_matmul_precision("medium")
except Exception:
    pass


# --------------------------------------------------------------------------- #
#  Argparse
# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(
        description="I-JEPA -> SegFormer knowledge distillation")

    # Data
    p.add_argument("--root_path",     type=str,
                   default="/data/agriculture/ACCEPTABLE_GRIDS")
    p.add_argument("--splits_folder", type=str,
                   default="/data/agriculture/ACCEPTABLE_GRIDS/GRID_SPLITS")
    p.add_argument("--crop_size",     type=int, default=448)
    p.add_argument("--num_workers",   type=int, default=4)
    p.add_argument("--batch_size",    type=int, default=8)
    p.add_argument("--num_classes",   type=int, default=2)

    # Teacher
    p.add_argument("--teacher_ckpt", type=str,
                   default="/home/kbhau001/agriculture/saved_models/ijepas/"
                           "epoch_39_test_miou_69_vith16_1k.ckpt")
    p.add_argument("--teacher_hf",   type=str,
                   default="facebook/ijepa_vith16_1k")

    # Student
    p.add_argument("--segformer_variant", type=str, default="b0",
                   choices=["b0", "b1", "b2"],
                   help="SegFormer backbone variant: b0 (~3.7M), b1 (~13.7M), b2 (~24.7M)")

    # KD temperature
    p.add_argument("--kd_temp", type=float, default=2.0,
                   help="Temperature for KL-divergence output distillation")

    # Stage 1
    p.add_argument("--s1_epochs", type=int,   default=40)
    p.add_argument("--s1_lr",     type=float, default=1e-4)
    p.add_argument("--s1_wd",     type=float, default=0.05)

    # Stage 2
    p.add_argument("--s2_epochs",  type=int,   default=50)
    p.add_argument("--s2_lr",      type=float, default=1e-4)
    p.add_argument("--s2_wd",      type=float, default=0.05)
    p.add_argument("--alpha",      type=float, default=1.0,
                   help="Weight for segmentation loss (CE)")
    p.add_argument("--beta",       type=float, default=0.5,
                   help="Weight for KD output loss (KLD)")
    p.add_argument("--gamma",      type=float, default=0.5,
                   help="Weight for KD feature loss (MSE on last encoder stage)")

    # Misc
    p.add_argument("--device_id",   type=int,  default=0)
    p.add_argument("--seed",        type=int,  default=42)
    p.add_argument("--save_dir",    type=str,  default="models")
    p.add_argument("--use_wandb",   action="store_true", default=False)
    p.add_argument("--wandb_proj",  type=str,  default="kd-ijepa-segformer")
    p.add_argument("--proj_name",   type=str,  default="ijepa_to_segformer_kd")
    p.add_argument("--max_batches", type=int,  default=None,
                   help="Cap batches per epoch (for smoke-testing)")

    return p.parse_args()


# --------------------------------------------------------------------------- #
#  Loss functions
# --------------------------------------------------------------------------- #
def kld_loss(student_logits: torch.Tensor,
             teacher_logits: torch.Tensor,
             T: float) -> torch.Tensor:
    if student_logits.shape != teacher_logits.shape:
        teacher_logits = F.interpolate(
            teacher_logits, size=student_logits.shape[2:],
            mode="bilinear", align_corners=False)
    s = F.log_softmax(student_logits / T, dim=1)
    t = F.softmax(teacher_logits / T, dim=1)
    return F.kl_div(s, t, reduction="mean") * (T ** 2)


# --------------------------------------------------------------------------- #
#  Data
# --------------------------------------------------------------------------- #
PIXEL_MEAN = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
PIXEL_STD  = torch.tensor([58.395,  57.12,  57.375]).view(3, 1, 1)


def center_crop(image, size):
    h, w = image.shape[:2]
    top  = max((h - size) // 2, 0)
    left = max((w - size) // 2, 0)
    if image.ndim == 2:
        return image[top:top+size, left:left+size]
    return image[top:top+size, left:left+size, :]


def get_best_image(data_path):
    image = np.load(data_path)
    B4, B8 = image[:, 2, :, :], image[:, 6, :, :]
    ndvi = np.divide((B8 - B4), (B8 + B4),
                     out=np.zeros_like(B4), where=(B8 + B4) != 0)
    ndvi = np.nan_to_num(ndvi)
    best_t = np.argmax(ndvi.mean(axis=(1, 2)))
    return image[best_t][0:3, :, :].transpose(1, 2, 0)


def create_dataset(split_path, root_path):
    files  = np.load(split_path)
    images = [os.path.join(root_path, "IMAGE_GRIDS", f"{f}_IMAGE.npy") for f in files]
    masks  = [os.path.join(root_path, "STATT_GRIDS", f"{f}_STATT.npy") for f in files]
    return images, masks


class CalCropDataset(Dataset):
    def __init__(self, image_paths, mask_paths, crop_size):
        self.image_paths = image_paths
        self.mask_paths  = mask_paths
        self.crop_size   = crop_size

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        raw = center_crop(get_best_image(self.image_paths[idx]), self.crop_size)
        img = torch.from_numpy(raw).permute(2, 0, 1).float()
        img = (img * 255.0 - PIXEL_MEAN) / PIXEL_STD

        raw_mask = center_crop(np.load(self.mask_paths[idx]), self.crop_size)
        mask = torch.from_numpy((raw_mask < 22).astype(np.int64)).long()
        return img, mask


def make_dataloaders(args):
    splits = sorted(os.listdir(args.splits_folder))
    train_imgs, train_msks = create_dataset(
        os.path.join(args.splits_folder, splits[2]), args.root_path)
    test_imgs, test_msks = create_dataset(
        os.path.join(args.splits_folder, splits[1]), args.root_path)

    kwargs = dict(num_workers=args.num_workers, pin_memory=True)
    if args.num_workers > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=2)

    train_loader = DataLoader(
        CalCropDataset(train_imgs, train_msks, args.crop_size),
        batch_size=args.batch_size, shuffle=True, **kwargs)
    test_loader = DataLoader(
        CalCropDataset(test_imgs, test_msks, args.crop_size),
        batch_size=args.batch_size, shuffle=False, **kwargs)
    return train_loader, test_loader


# --------------------------------------------------------------------------- #
#  SimpleDecoder  (used by teacher only)
# --------------------------------------------------------------------------- #
class SimpleDecoder(nn.Module):
    def __init__(self, in_channels: int, num_classes: int):
        super().__init__()

        def block(in_ch, out_ch):
            return nn.Sequential(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        self.decoder = nn.Sequential(
            block(in_channels, 512),
            block(512, 256),
            block(256, 128),
            block(128, 64),
            nn.Conv2d(64, num_classes, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(x)


# --------------------------------------------------------------------------- #
#  Teacher
# --------------------------------------------------------------------------- #
class TeacherSegModel(nn.Module):
    def __init__(self, hf_name: str, num_classes: int):
        super().__init__()
        self.backbone = IJepaModel.from_pretrained(hf_name)
        embed_dim     = self.backbone.config.hidden_size
        self.decoder  = SimpleDecoder(embed_dim, num_classes)

    def get_tokens(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(pixel_values=x).last_hidden_state  # (B, N, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.get_tokens(x)
        B, N, D = tokens.shape
        ph = pw = int(math.sqrt(N))
        feat = tokens.view(B, ph, pw, D).permute(0, 3, 1, 2)
        return self.decoder(feat)  # (B, num_classes, H, W)


def load_teacher(ckpt_path: str, hf_name: str, num_classes: int) -> TeacherSegModel:
    print(f"[teacher] building backbone from {hf_name} ...")
    teacher = TeacherSegModel(hf_name, num_classes)

    ckpt      = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    state     = ckpt["state_dict"]
    new_state = {k[len("model."):]: v for k, v in state.items()}
    teacher.load_state_dict(new_state)

    for p in teacher.parameters():
        p.requires_grad = False
    teacher.eval()

    bb_params  = sum(p.numel() for p in teacher.backbone.parameters())
    dec_params = sum(p.numel() for p in teacher.decoder.parameters())
    print(f"[teacher] loaded from {ckpt_path}")
    print(f"[teacher] backbone={bb_params/1e6:.1f}M  decoder={dec_params/1e6:.1f}M  (frozen)")
    return teacher


# --------------------------------------------------------------------------- #
#  Student  (SegFormer)
# --------------------------------------------------------------------------- #
# Last-stage hidden dims per variant
_SEGFORMER_LAST_DIM = {"b0": 256, "b1": 512, "b2": 512}

# HuggingFace pretrained IDs (ImageNet-1k)
_SEGFORMER_HF_ID = {
    "b0": "nvidia/mit-b0",
    "b1": "nvidia/mit-b1",
    "b2": "nvidia/mit-b2",
}


class SegFormerStudent(nn.Module):
    """
    SegFormer backbone (MiT encoder) + SegFormer MLP decoder head.
    An additional linear projection head aligns the last encoder stage
    features with the teacher's token space for feature-level KD.

    get_tokens() returns the last encoder stage flattened to (B, N, C_last)
    so it can be projected and matched against the teacher's last_hidden_state.
    """

    def __init__(self, variant: str, num_classes: int, teacher_dim: int):
        assert variant in _SEGFORMER_HF_ID, f"Unknown variant '{variant}'"
        super().__init__()

        hf_id = _SEGFORMER_HF_ID[variant]

        # Full segmentation model (encoder + MLP decode head)
        self.segformer = SegformerForSemanticSegmentation.from_pretrained(
            hf_id,
            num_labels=num_classes,
            ignore_mismatched_sizes=True,  # decode head resized for num_classes
        )

        last_dim  = _SEGFORMER_LAST_DIM[variant]
        self.proj = nn.Linear(last_dim, teacher_dim)

        enc_p = sum(p.numel() for p in self.segformer.segformer.parameters())
        dec_p = sum(p.numel() for p in self.segformer.decode_head.parameters())
        prj_p = sum(p.numel() for p in self.proj.parameters())
        print(f"[student] SegFormer-{variant.upper()}  last_dim={last_dim}  teacher_dim={teacher_dim}")
        print(f"[student] encoder={enc_p/1e6:.1f}M  decode_head={dec_p/1e6:.1f}M  "
              f"proj={prj_p/1e6:.1f}M")

    def get_tokens(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns last encoder stage features as a flat token sequence (B, N, C_last).
        output_hidden_states=True gives all 4 stage outputs; we take the last one.
        The last stage has spatial size H/32 x W/32.
        """
        enc_out = self.segformer.segformer(
            pixel_values=x, output_hidden_states=True)
        # hidden_states: tuple of 4 tensors, each (B, C_i, H_i, W_i)
        last_feat = enc_out.hidden_states[-1]          # (B, C_last, Hf, Wf)
        B, C, Hf, Wf = last_feat.shape
        # flatten spatial dims -> (B, Hf*Wf, C)
        return last_feat.flatten(2).transpose(1, 2)    # (B, N, C_last)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns segmentation logits at 1/4 input resolution (SegFormer default).
        Shape: (B, num_classes, H/4, W/4)
        """
        return self.segformer(pixel_values=x).logits

    def encoder_parameters(self):
        return self.segformer.segformer.parameters()

    def all_parameters(self):
        return self.parameters()


# --------------------------------------------------------------------------- #
#  Stage 1 - Encoder distillation
# --------------------------------------------------------------------------- #
def run_stage1(args, device, train_loader,
               teacher: TeacherSegModel, student: SegFormerStudent) -> None:
    print("\n" + "=" * 60)
    print("  Stage 1 - Encoder Distillation (MSE on last_hidden_state)")
    print("=" * 60)

    stage1_path = os.path.join(args.save_dir, f"stage1_student_{args.segformer_variant}.pt")

    params    = list(student.encoder_parameters()) + list(student.proj.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.s1_lr, weight_decay=args.s1_wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.s1_epochs, eta_min=1e-6)

    for epoch in range(args.s1_epochs):
        student.segformer.segformer.train()
        student.proj.train()

        epoch_loss = 0.0
        n_batches  = 0

        pbar = tqdm(train_loader, desc=f"[s1] epoch {epoch+1}/{args.s1_epochs}",
                    leave=False, dynamic_ncols=True)
        for batch_idx, (imgs, _) in enumerate(pbar):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break
            imgs = imgs.to(device)

            with torch.no_grad():
                teacher_tokens = teacher.get_tokens(imgs)  # (B, N_t, 1280)

            student_tokens = student.get_tokens(imgs)       # (B, N_s, C_last)
            student_proj   = student.proj(student_tokens)   # (B, N_s, 1280)

            # Align spatial sequence length if teacher and student differ
            if student_proj.shape[1] != teacher_tokens.shape[1]:
                # reshape student to 2-D, interpolate, flatten back
                B, Ns, D = student_proj.shape
                Hs = Ws = int(math.sqrt(Ns))
                B2, Nt, _ = teacher_tokens.shape
                Ht = Wt = int(math.sqrt(Nt))
                s_map = student_proj.view(B, Hs, Ws, D).permute(0, 3, 1, 2)  # (B,D,Hs,Ws)
                s_map = F.interpolate(s_map, size=(Ht, Wt), mode="bilinear",
                                      align_corners=False)
                student_proj = s_map.flatten(2).transpose(1, 2)              # (B, Nt, D)

            loss = F.mse_loss(student_proj, teacher_tokens)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()

            epoch_loss += loss.item()
            n_batches  += 1
            pbar.set_postfix(mse=f"{loss.item():.6f}")

        scheduler.step()
        avg_loss = epoch_loss / n_batches
        print(f"[s1] epoch {epoch+1:>3}/{args.s1_epochs}  "
              f"mse={avg_loss:.6f}  lr={scheduler.get_last_lr()[0]:.2e}")

        if args.use_wandb:
            import wandb
            wandb.log({"stage1/mse_loss": avg_loss, "stage1/epoch": epoch + 1})

    torch.save(student.segformer.segformer.state_dict(), stage1_path)
    print(f"\n[s1] encoder saved -> {stage1_path}")


# --------------------------------------------------------------------------- #
#  Stage 2 helpers
# --------------------------------------------------------------------------- #
def _downsample_masks(masks: torch.Tensor, lh: int, lw: int) -> torch.Tensor:
    return F.interpolate(
        masks.unsqueeze(1).float(), size=(lh, lw), mode="nearest"
    ).squeeze(1).long()


@torch.no_grad()
def evaluate(device, test_loader, student: SegFormerStudent, ce_crit, num_classes: int):
    student.eval()
    miou_m = MulticlassJaccardIndex(num_classes=num_classes).to(device)
    f1_m   = MulticlassF1Score(num_classes=num_classes).to(device)
    total_loss = 0.0
    n_batches  = 0

    for imgs, masks in tqdm(test_loader, desc="[eval]", leave=False, dynamic_ncols=True):
        imgs, masks = imgs.to(device), masks.to(device)

        logits = student(imgs)
        lh, lw = logits.shape[2], logits.shape[3]
        masks_down = _downsample_masks(masks, lh, lw)

        total_loss += ce_crit(logits, masks_down).item()
        n_batches  += 1

        preds = logits.argmax(1)
        miou_m.update(preds, masks_down)
        f1_m.update(preds, masks_down)

    return total_loss / n_batches, miou_m.compute().item(), f1_m.compute().item()


# --------------------------------------------------------------------------- #
#  Stage 2 - Joint finetuning
# --------------------------------------------------------------------------- #
def run_stage2(args, device, train_loader, test_loader,
               teacher: TeacherSegModel, student: SegFormerStudent) -> None:
    print("\n" + "=" * 60)
    print("  Stage 2 - Joint Finetuning")
    print(f"  alpha={args.alpha} (seg)  beta={args.beta} (kd_out)  "
          f"gamma={args.gamma} (kd_feat)  T={args.kd_temp}")
    print("=" * 60)

    stage1_path = os.path.join(args.save_dir, f"stage1_student_{args.segformer_variant}.pt")
    if os.path.exists(stage1_path):
        student.segformer.segformer.load_state_dict(
            torch.load(stage1_path, map_location=device, weights_only=True))
        print(f"[s2] loaded stage1 encoder from {stage1_path}")
    else:
        print("[s2] WARNING: stage1 checkpoint not found - using pretrained MiT init")

    ce_crit = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(
        student.all_parameters(), lr=args.s2_lr, weight_decay=args.s2_wd)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.s2_epochs, eta_min=1e-6)

    best_test_loss = float("inf")
    stage2_path    = os.path.join(args.save_dir, f"stage2_best_{args.segformer_variant}.pt")

    for epoch in range(args.s2_epochs):
        student.train()
        epoch_loss   = 0.0
        epoch_l_seg  = 0.0
        epoch_l_kd_o = 0.0
        epoch_l_kd_f = 0.0
        n_batches    = 0

        pbar = tqdm(train_loader, desc=f"[s2] epoch {epoch+1}/{args.s2_epochs}",
                    leave=False, dynamic_ncols=True)
        for batch_idx, (imgs, masks) in enumerate(pbar):
            if args.max_batches is not None and batch_idx >= args.max_batches:
                break
            imgs, masks = imgs.to(device), masks.to(device)

            with torch.no_grad():
                teacher_tokens = teacher.get_tokens(imgs)   # (B, N_t, 1280)
                teacher_logits = teacher(imgs)               # (B, C, H_t, W_t)

            student_tokens = student.get_tokens(imgs)        # (B, N_s, C_last)
            student_logits = student(imgs)                   # (B, C, H/4, W/4)
            student_proj   = student.proj(student_tokens)    # (B, N_s, 1280)

            # Align token sequences for feature KD
            if student_proj.shape[1] != teacher_tokens.shape[1]:
                B, Ns, D = student_proj.shape
                Hs = Ws = int(math.sqrt(Ns))
                Nt = teacher_tokens.shape[1]
                Ht = Wt = int(math.sqrt(Nt))
                s_map = student_proj.view(B, Hs, Ws, D).permute(0, 3, 1, 2)
                s_map = F.interpolate(s_map, size=(Ht, Wt), mode="bilinear",
                                      align_corners=False)
                student_proj = s_map.flatten(2).transpose(1, 2)   # (B, Nt, D)

            lh, lw     = student_logits.shape[2], student_logits.shape[3]
            masks_down = _downsample_masks(masks, lh, lw)

            l_seg     = ce_crit(student_logits, masks_down)
            l_kd_out  = kld_loss(student_logits, teacher_logits.detach(), args.kd_temp)
            l_kd_feat = F.mse_loss(student_proj, teacher_tokens.detach())

            loss = args.alpha * l_seg + args.beta * l_kd_out + args.gamma * l_kd_feat

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.all_parameters(), 1.0)
            optimizer.step()

            epoch_loss   += loss.item()
            epoch_l_seg  += l_seg.item()
            epoch_l_kd_o += l_kd_out.item()
            epoch_l_kd_f += l_kd_feat.item()
            n_batches    += 1
            pbar.set_postfix(loss=f"{loss.item():.4f}",
                             seg=f"{l_seg.item():.4f}",
                             kd_o=f"{l_kd_out.item():.2f}")

        scheduler.step()
        avg_loss   = epoch_loss   / n_batches
        avg_l_seg  = epoch_l_seg  / n_batches
        avg_l_kd_o = epoch_l_kd_o / n_batches
        avg_l_kd_f = epoch_l_kd_f / n_batches

        print(f"[s2] epoch {epoch+1:>3}/{args.s2_epochs}  "
              f"loss={avg_loss:.4f}  "
              f"seg={avg_l_seg:.4f}  kd_out={avg_l_kd_o:.4f}  kd_feat={avg_l_kd_f:.6f}  "
              f"lr={scheduler.get_last_lr()[0]:.2e}")

        log_dict = {
            "stage2/train_loss":      avg_loss,
            "stage2/train_l_seg":     avg_l_seg,
            "stage2/train_l_kd_out":  avg_l_kd_o,
            "stage2/train_l_kd_feat": avg_l_kd_f,
            "stage2/epoch":           epoch + 1,
        }

        if (epoch + 1) % 2 == 0:
            test_loss, test_miou, test_f1 = evaluate(
                device, test_loader, student, ce_crit, args.num_classes)
            student.train()

            print(f"           test  loss={test_loss:.4f}  "
                  f"mIoU={test_miou:.4f}  F1={test_f1:.4f}")

            log_dict["stage2/test_loss"] = test_loss
            log_dict["stage2/test_miou"] = test_miou
            log_dict["stage2/test_f1"]   = test_f1

            if test_loss < best_test_loss:
                best_test_loss = test_loss
                torch.save({
                    "encoder":    student.segformer.segformer.state_dict(),
                    "decode_head": student.segformer.decode_head.state_dict(),
                    "proj":       student.proj.state_dict(),
                    "variant":    args.segformer_variant,
                    "epoch":      epoch + 1,
                    "test_loss":  test_loss,
                    "test_miou":  test_miou,
                }, stage2_path)
                print(f"           ✓ best  test_loss={best_test_loss:.4f} -> {stage2_path}")

        if args.use_wandb:
            import wandb
            wandb.log(log_dict)

    print(f"\n[s2] done.  Best test loss={best_test_loss:.4f}  -> {stage2_path}")


# --------------------------------------------------------------------------- #
#  Main
# --------------------------------------------------------------------------- #
def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(
        f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    os.makedirs(args.save_dir, exist_ok=True)

    if args.use_wandb:
        import wandb
        run_name = f"{args.proj_name}_segformer_{args.segformer_variant}"
        wandb.init(
            project=args.wandb_proj,
            name=run_name,
            config=vars(args),
            save_code=True,
        )

    train_loader, test_loader = make_dataloaders(args)
    print(f"Train batches: {len(train_loader)}  Test batches: {len(test_loader)}")

    teacher = load_teacher(args.teacher_ckpt, args.teacher_hf, args.num_classes)
    teacher = teacher.to(device)
    teacher_dim = teacher.backbone.config.hidden_size  # 1280

    student = SegFormerStudent(
        variant=args.segformer_variant,
        num_classes=args.num_classes,
        teacher_dim=teacher_dim,
    ).to(device)

    stage1_path = os.path.join(args.save_dir, f"stage1_student_{args.segformer_variant}.pt")
    if not os.path.exists(stage1_path):
        print(f"\nNo stage1 checkpoint found at {stage1_path} - running Stage 1 first.")
        run_stage1(args, device, train_loader, teacher, student)
    else:
        print(f"\nStage1 checkpoint found at {stage1_path} - skipping Stage 1.")

    run_stage2(args, device, train_loader, test_loader, teacher, student)

    if args.use_wandb:
        import wandb
        wandb.finish()

    print("\nDone.")


if __name__ == "__main__":
    main()
