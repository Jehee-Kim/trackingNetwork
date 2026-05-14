"""
평가 지표: CMC Curve & mAP
- CMC (Cumulative Match Characteristic): Rank-1, 5, 10 정확도
- mAP (mean Average Precision): 검색 품질 종합 지표
"""

import torch
import numpy as np


def compute_cmc_map(query_feats, query_labels,
                    gallery_feats, gallery_labels,
                    max_rank=20):
    """
    Args:
        query_feats: (Q, D) L2-normalized query features
        query_labels: (Q,) query identity labels
        gallery_feats: (G, D) L2-normalized gallery features
        gallery_labels: (G,) gallery identity labels
        max_rank: 최대 CMC rank
    
    Returns:
        rank1, rank5, mAP (%)
    """
    Q = query_feats.size(0)
    G = gallery_feats.size(0)

    # 거리 행렬 (cosine distance = 1 - cosine_similarity for normalized feats)
    dist_mat = 1.0 - torch.mm(query_feats, gallery_feats.T)  # (Q, G)
    dist_mat = dist_mat.numpy()

    all_cmc = np.zeros(max_rank)
    all_ap = []

    for q_idx in range(Q):
        q_label = query_labels[q_idx].item()
        dist = dist_mat[q_idx]              # (G,)

        # 거리 순 정렬
        sorted_idx = np.argsort(dist)
        sorted_labels = gallery_labels.numpy()[sorted_idx]

        # 매칭 여부
        matches = (sorted_labels == q_label).astype(np.float32)

        if matches.sum() == 0:
            continue  # 해당 query의 gallery가 없으면 스킵

        # CMC
        cmc = matches.cumsum()
        cmc[cmc > 1] = 1
        all_cmc += cmc[:max_rank]

        # Average Precision
        num_rel = matches.sum()
        tmp_cmc = matches.cumsum()
        tmp_cmc = tmp_cmc / (np.arange(G) + 1.0)  # precision at each position
        ap = (tmp_cmc * matches).sum() / num_rel
        all_ap.append(ap)

    all_cmc /= Q
    mAP = np.mean(all_ap) * 100

    rank1 = all_cmc[0] * 100
    rank5 = all_cmc[4] * 100 if max_rank >= 5 else 0.0
    rank10 = all_cmc[9] * 100 if max_rank >= 10 else 0.0

    return rank1, rank5, mAP


def print_cmc_table(query_feats, query_labels,
                    gallery_feats, gallery_labels):
    """CMC 전체 테이블 출력"""
    Q = query_feats.size(0)
    G = gallery_feats.size(0)
    dist_mat = 1.0 - torch.mm(query_feats, gallery_feats.T)
    dist_mat = dist_mat.numpy()

    all_cmc = np.zeros(20)
    all_ap = []

    for q_idx in range(Q):
        q_label = query_labels[q_idx].item()
        dist = dist_mat[q_idx]
        sorted_idx = np.argsort(dist)
        sorted_labels = gallery_labels.numpy()[sorted_idx]
        matches = (sorted_labels == q_label).astype(np.float32)

        if matches.sum() == 0:
            continue

        cmc = matches.cumsum()
        cmc[cmc > 1] = 1
        all_cmc += cmc[:20]

        num_rel = matches.sum()
        tmp_cmc = matches.cumsum() / (np.arange(G) + 1.0)
        ap = (tmp_cmc * matches).sum() / num_rel
        all_ap.append(ap)

    all_cmc /= Q
    mAP = np.mean(all_ap) * 100

    print("\n" + "="*50)
    print("  CMC Evaluation Results")
    print("="*50)
    for r in [1, 5, 10, 20]:
        if r <= 20:
            print(f"  Rank-{r:2d}: {all_cmc[r-1]*100:.2f}%")
    print(f"  mAP   : {mAP:.2f}%")
    print("="*50 + "\n")
    return all_cmc, mAP
