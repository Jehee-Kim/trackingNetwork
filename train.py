"""
학습 스크립트 - Method 1 (Triplet) & Method 2 (CrossView) 모두 지원
"""

import os
import argparse
import random
import numpy as np
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
from torch.utils.tensorboard import SummaryWriter

from dataset import build_dataloaders, PRID2011Dataset, GalleryQueryDataset
from models.baseline_triplet import build_triplet_model
from models.cross_view_transformer import build_cross_view_model
from evaluate import compute_cmc_map
from torch.utils.data import DataLoader


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ─── Training Steps ───────────────────────────────────────────────────────────

def train_step_triplet(model, criterion, batch, device):
    """Method 1: Triplet Loss 학습 스텝"""
    anchor = batch["anchor"].to(device)
    positive = batch["positive"].to(device)
    negative = batch["negative"].to(device)
    labels = batch["label"].to(device)

    # 세 이미지 모두 하나의 배치로 합쳐서 forward
    imgs = torch.cat([anchor, positive, negative], dim=0)  # (3B, C, H, W)
    all_labels = torch.cat([labels, labels, labels], dim=0)

    logits, feat_bn = model(imgs)
    loss, id_loss, tri_loss = criterion(logits, feat_bn, all_labels)

    return loss, {"id_loss": id_loss.item(), "tri_loss": tri_loss.item()}


def train_step_crossview(model, criterion, batch, device):
    """Method 2: Cross-View Transformer 학습 스텝"""
    img_a = batch["anchor"].to(device)      # cam_a
    img_b = batch["positive"].to(device)    # cam_b (positive)
    img_b_neg = batch["negative"].to(device)
    labels = batch["label"].to(device)

    B = img_a.size(0)

    # Positive 쌍 (같은 사람)
    match_logit_pos, embed_a_pos, embed_b_pos = model(img_a, img_b)
    # Negative 쌍 (다른 사람)
    match_logit_neg, embed_a_neg, embed_b_neg = model(img_a, img_b_neg)

    # 합쳐서 loss 계산
    match_logit = torch.cat([match_logit_pos, match_logit_neg])
    embed_a = torch.cat([embed_a_pos, embed_a_neg])
    embed_b = torch.cat([embed_b_pos, embed_b_neg])
    is_same = torch.cat([
        torch.ones(B, device=device),
        torch.zeros(B, device=device)
    ])
    all_labels = torch.cat([labels, labels])

    loss, bce, tri, id_l = criterion(match_logit, embed_a, embed_b,
                                      all_labels, is_same)
    return loss, {"bce": bce.item(), "tri": tri.item(), "id": id_l.item()}


# ─── Main Train Loop ──────────────────────────────────────────────────────────

def train(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── DataLoaders ──
    train_loader, val_loader, query_loader, gallery_loader = build_dataloaders(
        args.data_root, args.batch_size, args.num_workers, args.seed
    )
    num_classes = len(train_loader.dataset.active_ids)
    print(f"Num classes: {num_classes}")

    # ── Model ──
    if args.method == "triplet":
        model, criterion = build_triplet_model(num_classes)
        train_step = train_step_triplet
    else:  # crossview
        model, criterion = build_cross_view_model(num_classes)
        criterion = criterion.to(device)
        train_step = train_step_crossview

    model = model.to(device)

    # ── Optimizer: 백본 / 나머지 다른 lr ──
    backbone_params = list(model.feat_extractor.parameters()) \
        if args.method == "crossview" \
        else list(model.backbone.parameters())
    other_params = [p for p in model.parameters()
                    if not any(p is bp for bp in backbone_params)]

    optimizer = optim.AdamW([
        {"params": backbone_params, "lr": args.lr * 0.1},
        {"params": other_params, "lr": args.lr},
    ], weight_decay=args.weight_decay)

    # ── Scheduler: Warmup + Cosine ──
    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + np.cos(np.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler()  # Mixed Precision
    ###################@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
    start_epoch = 10
    #################@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@
    global_step = 0

    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model"])

        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        if "scheduler" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler"])

        start_epoch = ckpt["epoch"] + 1
        global_step = (start_epoch - 1) * len(train_loader)

        print(f"Resumed from {args.resume}, start epoch: {start_epoch}")


    # ── Logging ──
    writer = SummaryWriter(args.log_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    best_rank1 = 0.0
    #global_step = 0
    # ── Train Loop ──
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        if args.method == "crossview":
            criterion.train()

        epoch_loss = 0.0
        for batch_idx, batch in enumerate(train_loader):
            optimizer.zero_grad()

            with autocast():
                loss, metrics = train_step(model, criterion, batch, device)

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            epoch_loss += loss.item()
            global_step += 1
            
            if batch_idx % 50 == 0:
                lr = optimizer.param_groups[1]["lr"]
                metric_str = " | ".join(f"{k}: {v:.4f}"
                                        for k, v in metrics.items())
                print(f"Epoch {epoch:03d} [{batch_idx:4d}/{len(train_loader)}] "
                    f"Loss: {loss.item():.4f} | {metric_str} | LR: {lr:.6f}")

            writer.add_scalar("train/loss", loss.item(), global_step)
            for k, v in metrics.items():
                writer.add_scalar(f"train/{k}", v, global_step)

        torch.save({
            "epoch": epoch,
            "model": model.state_dict(),
            "method": args.method,
            "num_classes": num_classes,
            "train_ids": train_loader.dataset.active_ids,
        }, save_dir / f"epoch_{epoch:03d}_{args.method}.pth")


        # ── Evaluation ──
        if epoch % args.eval_every == 0:
            rank1, rank5, mAP = evaluate(
                model, query_loader, gallery_loader, device, args.method
            )
            print(f"\n[Eval] Epoch {epoch:03d} | "
                  f"Rank-1: {rank1:.2f}% | Rank-5: {rank5:.2f}% | "
                  f"mAP: {mAP:.2f}%\n")
            writer.add_scalar("eval/rank1", rank1, epoch)
            writer.add_scalar("eval/rank5", rank5, epoch)
            writer.add_scalar("eval/mAP", mAP, epoch)

            if rank1 > best_rank1:
                best_rank1 = rank1
                torch.save({
                    "epoch": epoch,
                    "model": model.state_dict(),
                    "rank1": rank1,
                    "mAP": mAP,
                    "method": args.method,
                    "num_classes": num_classes,
                    "train_ids": train_loader.dataset.active_ids,
                }, save_dir / f"best_{args.method}.pth")
                print(f"  ★ Best model saved (Rank-1: {rank1:.2f}%)")

    writer.close()
    print(f"\nTraining done. Best Rank-1: {best_rank1:.2f}%")


def evaluate(model, query_loader, gallery_loader, device, method):
    """Gallery/Query Feature 추출 → CMC & mAP 계산"""
    model.eval()

    def extract_features(loader, cam_id):
        feats, labels = [], []
        with torch.no_grad():
            for imgs, lbl, _ in loader:
                imgs = imgs.to(device)
                if method == "triplet":
                    feat = model(imgs, return_feat=True)
                else:
                    feat = model.extract_feature(imgs, cam_id=cam_id)
                feats.append(feat.cpu())
                labels.append(lbl)
        return torch.cat(feats), torch.cat(labels)

    q_feats, q_labels = extract_features(query_loader, cam_id=0)    # cam_a
    g_feats, g_labels = extract_features(gallery_loader, cam_id=1)  # cam_b

    rank1, rank5, mAP = compute_cmc_map(q_feats, q_labels, g_feats, g_labels)
    return rank1, rank5, mAP


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", default="/home/knuvi/Multi-scene-detection/dataset/prid_2011/multi_shot",type=str, required=False,
                        help="PRID 2011 데이터셋 경로 (prid_2011/ 폴더)")
    parser.add_argument("--method", type=str, default="crossview",
                        choices=["triplet", "crossview"],
                        help="학습 방법 선택")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--eval_every", type=int, default=2)
    parser.add_argument("--num_workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_dir", type=str, default="runs/")
    parser.add_argument("--save_dir", type=str, default="checkpoints/")
    parser.add_argument("--resume", type=str, default=None)
    args = parser.parse_args()
    train(args)
