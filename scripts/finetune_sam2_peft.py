"""Parameter-Efficient Fine-Tuning (PEFT) for Meta SAM 2.1 Mask Decoder.

Freezes the heavy SAM 2.1 image encoder and prompt encoder, and fine-tunes only
the lightweight mask decoder on 20-50 labeled (image, binary_mask) pairs using
Dice + BCE loss.

Expected dataset structure:
    dataset_dir/
      images/   (*.jpg, *.png)
      masks/    (matching filenames, white=part, black=background)

Usage:
    python scripts/finetune_sam2_peft.py --data-dir datasets/my_part --epochs 25
"""

import argparse
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import SAM


def _collect_pairs(data_dir: Path) -> List[Tuple[Path, Path]]:
    img_dir = data_dir / "images"
    mask_dir = data_dir / "masks"
    if not img_dir.exists() or not mask_dir.exists():
        raise FileNotFoundError(f"Expected 'images/' and 'masks/' inside {data_dir}")

    pairs: List[Tuple[Path, Path]] = []
    for img_path in sorted(img_dir.iterdir()):
        if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
            continue
        for ext in (".png", ".jpg", ".jpeg", ".bmp"):
            cand = mask_dir / f"{img_path.stem}{ext}"
            if cand.exists():
                pairs.append((img_path, cand))
                break
    if not pairs:
        raise RuntimeError(f"No matching (image, mask) pairs found in {data_dir}")
    return pairs


def _dice_bce_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    bce = F.binary_cross_entropy_with_logits(logits, target)
    probs = torch.sigmoid(logits)
    inter = (probs * target).sum(dim=(1, 2))
    union = probs.sum(dim=(1, 2)) + target.sum(dim=(1, 2)) + 1e-6
    dice = 1.0 - (2.0 * inter / union).mean()
    return 0.5 * bce + 0.5 * dice


def train_peft_mask_decoder(
    data_dir: str,
    base_weights: str = "weights/sam2.1_t.pt",
    output_weights: str = "weights/sam2_part_finetuned.pt",
    epochs: int = 25,
    lr: float = 1e-4,
) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = _collect_pairs(Path(data_dir))
    print(f"[*] Found {len(pairs)} labeled pairs in {data_dir} (device: {device})")

    sam = SAM(base_weights)
    nn_model = sam.model.to(device)

    # Freeze image encoder & prompt encoder; train only mask decoder
    trainable_params = []
    for name, param in nn_model.named_parameters():
        if "mask_decoder" in name:
            param.requires_grad = True
            trainable_params.append(param)
        else:
            param.requires_grad = False

    if not trainable_params:
        raise RuntimeError("No 'mask_decoder' parameters found in SAM model.")

    n_train = sum(p.numel() for p in trainable_params)
    n_total = sum(p.numel() for p in nn_model.parameters())
    print(f"[*] PEFT trainable parameters: {n_train:,} / {n_total:,} ({100.0 * n_train / n_total:.1f}%)")

    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=1e-4)
    imgsz = 1024

    for epoch in range(1, epochs + 1):
        nn_model.train()
        total_loss = 0.0
        for img_path, mask_path in pairs:
            bgr = cv2.imread(str(img_path))
            gt = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if bgr is None or gt is None:
                continue

            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            inp = cv2.resize(rgb, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR)
            gt_rs = cv2.resize(gt, (imgsz, imgsz), interpolation=cv2.INTER_NEAREST)
            ys, xs = np.where(gt_rs > 127)
            if len(xs) < 10:
                continue

            box = torch.tensor(
                [[[float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]]],
                device=device,
            )
            img_t = torch.from_numpy(inp).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0
            gt_t = torch.from_numpy((gt_rs > 127).astype(np.float32)).unsqueeze(0).to(device)

            optimizer.zero_grad()
            with torch.no_grad():
                feats = nn_model.image_encoder(img_t)
            # Forward through SAM prompt + mask decoder
            pred_masks, _ = nn_model.forward_masks(feats, bboxes=box)
            pred_up = F.interpolate(pred_masks[:, :1], size=(imgsz, imgsz), mode="bilinear", align_corners=False)
            loss = _dice_bce_loss(pred_up[:, 0], gt_t)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())

        avg_loss = total_loss / max(1, len(pairs))
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(f"    Epoch {epoch:02d}/{epochs} | Dice+BCE Loss: {avg_loss:.4f}")

    out_path = Path(output_weights)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sam.save(str(out_path))
    print(f"[+] Saved PEFT fine-tuned SAM 2.1 weights to {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="PEFT fine-tuning for SAM 2.1 mask decoder")
    parser.add_argument("--data-dir", required=True, help="Folder containing images/ and masks/")
    parser.add_argument("--base-weights", default="weights/sam2.1_t.pt")
    parser.add_argument("--output-weights", default="weights/sam2_part_finetuned.pt")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    train_peft_mask_decoder(
        data_dir=args.data_dir,
        base_weights=args.base_weights,
        output_weights=args.output_weights,
        epochs=args.epochs,
        lr=args.lr,
    )
