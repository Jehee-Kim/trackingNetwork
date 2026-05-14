"""
추론 스크립트: 두 카메라 뷰에서 동일 객체 매칭

사용법:
  # 단일 쌍 매칭
  python inference.py --ckpt checkpoints/best_crossview.pth \
    --img_a cam_a/person_001/0001.png \
    --img_b cam_b/person_001/0001.png

  # 갤러리 전체 검색
  python inference.py --ckpt checkpoints/best_crossview.pth \
    --query cam_a/person_001/0001.png \
    --gallery_dir cam_b/ \
    --top_k 5
"""

import argparse
import torch
import torch.nn.functional as F
from pathlib import Path
from PIL import Image
import torchvision.transforms as T
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from models.baseline_triplet import TripletReIDModel
from models.cross_view_transformer import CrossViewTransformer


TRANSFORM = T.Compose([
    T.Resize((256, 128)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])


def load_model(ckpt_path, device):
    """체크포인트에서 모델 로드"""
    ckpt = torch.load(ckpt_path, map_location=device)
    method = ckpt.get("method", "crossview")
    num_classes = ckpt["num_classes"]

    if method == "triplet":
        model = TripletReIDModel(num_classes)
    else:
        model = CrossViewTransformer(num_classes)

    model.load_state_dict(ckpt["model"])
    model = model.to(device).eval()
    print(f"Loaded {method} model from {ckpt_path} "
          f"(Rank-1: {ckpt.get('rank1', 'N/A'):.2f}%)")
    return model, method


def load_image(path):
    img = Image.open(path).convert("RGB")
    return TRANSFORM(img).unsqueeze(0)  # (1, 3, H, W)


@torch.no_grad()
def extract_feat(model, method, img_tensor, cam_id, device):
    img_tensor = img_tensor.to(device)
    if method == "triplet":
        return model(img_tensor, return_feat=True)
    else:
        return model.extract_feature(img_tensor, cam_id=cam_id)


@torch.no_grad()
def match_pair(model, method, img_a, img_b, device):
    """두 이미지 매칭 스코어 계산"""
    img_a, img_b = img_a.to(device), img_b.to(device)

    if method == "crossview":
        # Cross-View Transformer: 직접 매칭 스코어
        match_logit, _, _ = model(img_a, img_b)
        score = torch.sigmoid(match_logit).item()
    else:
        # Triplet: cosine similarity
        feat_a = model(img_a, return_feat=True)
        feat_b = model(img_b, return_feat=True)
        score = F.cosine_similarity(feat_a, feat_b).item()
        score = (score + 1) / 2  # [-1,1] → [0,1]

    return score


def build_gallery_features(model, method, gallery_dir, device, cam_id=1):
    """갤러리 디렉토리에서 모든 이미지의 피처 추출"""
    gallery_dir = Path(gallery_dir)
    feats, paths = [], []

    img_files = sorted(gallery_dir.rglob("*.png")) + \
                sorted(gallery_dir.rglob("*.jpg"))

    print(f"Building gallery from {len(img_files)} images...")
    for img_path in img_files:
        img = load_image(img_path).to(device)
        feat = extract_feat(model, method, img, cam_id, device)
        feats.append(feat.cpu())
        paths.append(img_path)

    feats = torch.cat(feats, dim=0)  # (G, D)
    print(f"Gallery built: {len(paths)} images, feat dim={feats.shape[1]}")
    return feats, paths


def search_gallery(query_feat, gallery_feats, gallery_paths, top_k=5):
    """쿼리와 가장 유사한 갤러리 이미지 검색"""
    # Cosine similarity
    sims = F.cosine_similarity(
        query_feat.unsqueeze(0), gallery_feats, dim=1
    )  # (G,)
    top_idx = sims.argsort(descending=True)[:top_k]
    results = [(gallery_paths[i], sims[i].item()) for i in top_idx]
    return results


def visualize_results(query_path, results, save_path=None):
    """검색 결과 시각화"""
    n = len(results) + 1
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 5))
    fig.suptitle("Multi-View Re-ID Results", fontsize=14, fontweight="bold")

    # Query
    axes[0].imshow(Image.open(query_path).convert("RGB"))
    axes[0].set_title("Query\n(cam_a)", fontsize=10, color="blue",
                       fontweight="bold")
    axes[0].axis("off")
    rect = mpatches.FancyBboxPatch(
        (0, 0), 1, 1, transform=axes[0].transAxes,
        boxstyle="round,pad=0.02", linewidth=3, edgecolor="blue",
        facecolor="none"
    )
    axes[0].add_patch(rect)

    # Gallery results
    for i, (img_path, score) in enumerate(results):
        ax = axes[i + 1]
        ax.imshow(Image.open(img_path).convert("RGB"))

        # 색상: score >= 0.7 → 초록(match), 아니면 빨강
        color = "green" if score >= 0.7 else "red"
        label = "✓ Match" if score >= 0.7 else "✗ Non-match"
        ax.set_title(f"Rank-{i+1}\n{label}\nSim: {score:.3f}",
                     fontsize=9, color=color, fontweight="bold")
        ax.axis("off")

        rect = mpatches.FancyBboxPatch(
            (0, 0), 1, 1, transform=ax.transAxes,
            boxstyle="round,pad=0.02", linewidth=3, edgecolor=color,
            facecolor="none"
        )
        ax.add_patch(rect)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, bbox_inches="tight", dpi=150)
        print(f"Result saved to {save_path}")
    plt.show()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True,
                        help="체크포인트 경로")
    parser.add_argument("--img_a", default=None,
                        help="cam_a 이미지 경로 (단일 쌍 매칭용)")
    parser.add_argument("--img_b", default=None,
                        help="cam_b 이미지 경로 (단일 쌍 매칭용)")
    parser.add_argument("--query", default=None,
                        help="쿼리 이미지 경로 (갤러리 검색용)")
    parser.add_argument("--gallery_dir", default=None,
                        help="갤러리 디렉토리 (cam_b/ 폴더)")
    parser.add_argument("--top_k", type=int, default=5,
                        help="검색 결과 상위 K개")
    parser.add_argument("--threshold", type=float, default=0.7,
                        help="매칭 판단 임계값")
    parser.add_argument("--save_fig", default=None,
                        help="결과 이미지 저장 경로")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, method = load_model(args.ckpt, device)

    # ── Mode 1: 단일 쌍 매칭 ──
    if args.img_a and args.img_b:
        img_a = load_image(args.img_a)
        img_b = load_image(args.img_b)
        score = match_pair(model, method, img_a, img_b, device)

        print(f"\n{'='*40}")
        print(f"  Matching Score: {score:.4f}")
        if score >= args.threshold:
            print(f"  → SAME PERSON (score ≥ {args.threshold})")
        else:
            print(f"  → DIFFERENT PERSON (score < {args.threshold})")
        print(f"{'='*40}\n")

    # ── Mode 2: 갤러리 검색 ──
    elif args.query and args.gallery_dir:
        query_img = load_image(args.query).to(device)
        query_feat = extract_feat(model, method, query_img, cam_id=0, device=device)

        gallery_feats, gallery_paths = build_gallery_features(
            model, method, args.gallery_dir, device, cam_id=1
        )
        results = search_gallery(query_feat.cpu(), gallery_feats,
                                  gallery_paths, args.top_k)

        print(f"\nTop-{args.top_k} Results:")
        for rank, (path, score) in enumerate(results, 1):
            status = "✓" if score >= args.threshold else "✗"
            print(f"  Rank-{rank}: {path.name} | Score: {score:.4f} {status}")

        visualize_results(args.query, results, args.save_fig)
    else:
        print("Usage:\n"
              "  단일 쌍: --img_a A --img_b B\n"
              "  갤러리 검색: --query Q --gallery_dir DIR")


if __name__ == "__main__":
    main()
