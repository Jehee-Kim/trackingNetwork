"""
Method 1: ResNet50 + Triplet Loss + ID Loss
- ResNet50 백본 (ImageNet pretrained)
- Triplet Loss: 같은 사람은 가깝게, 다른 사람은 멀게
- ID Loss (Cross-Entropy): 분류기로 identity 학습
- BN Neck: 임베딩 정규화

현재 CLIP+cosine 대비 개선점:
1. 도메인 파인튜닝 (보행자 이미지에 최적화)
2. Hard Triplet Mining (어려운 샘플 위주 학습)
3. ID Loss 결합으로 discriminative feature 강화
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


class BNNeck(nn.Module):
    """Batch Normalization Neck - 임베딩 공간 정규화"""

    def __init__(self, feat_dim):
        super().__init__()
        self.bn = nn.BatchNorm1d(feat_dim)
        self.bn.bias.requires_grad_(False)  # no bias in BN Neck

    def forward(self, x):
        return self.bn(x)


class TripletReIDModel(nn.Module):
    """
    ResNet50 기반 Re-ID 모델
    
    Architecture:
        ResNet50 (pretrained) → GAP → 2048d
        → BN Neck → 2048d feature (retrieval용)
        → FC → num_classes (학습 시 ID Loss용)
    """

    def __init__(self, num_classes, feat_dim=2048, pretrained=True):
        super().__init__()
        self.num_classes = num_classes

        # Backbone
        backbone = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        )
        # GAP까지만 사용
        self.backbone = nn.Sequential(*list(backbone.children())[:-1])  # (B, 2048, 1, 1)

        # BN Neck
        self.feat_dim = feat_dim
        self.bn_neck = BNNeck(feat_dim)

        # ID Classifier (학습 시만 사용)
        self.classifier = nn.Linear(feat_dim, num_classes, bias=False)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.classifier.weight, std=0.001)

    def forward(self, x, return_feat=False):
        """
        Args:
            x: (B, 3, H, W)
            return_feat: True면 BN Neck 이후 feature 반환 (추론용)
        Returns:
            training: (logits, feat_bn)
            inference: feat_bn (L2 normalized)
        """
        feat = self.backbone(x).flatten(1)       # (B, 2048)
        feat_bn = self.bn_neck(feat)             # (B, 2048)

        if not self.training or return_feat:
            return F.normalize(feat_bn, p=2, dim=1)

        logits = self.classifier(feat_bn)        # (B, num_classes)
        return logits, feat_bn


class TripletLoss(nn.Module):
    """
    Hard Triplet Loss with Batch Hard Mining
    배치 내에서 가장 어려운 positive/negative 쌍을 찾아 학습
    """

    def __init__(self, margin=0.3):
        super().__init__()
        self.margin = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, feats, labels):
        """
        Args:
            feats: (B, D) L2 normalized features
            labels: (B,) identity labels
        """
        B = feats.size(0)

        # Pairwise distance matrix
        dist = torch.cdist(feats, feats, p=2)  # (B, B)

        # Mask: positive/negative pairs
        labels = labels.view(-1, 1)
        is_pos = labels.eq(labels.T).float()    # (B, B)
        is_neg = labels.ne(labels.T).float()    # (B, B)

        # Hard positive: 같은 id 중 가장 먼 쌍
        dist_ap = (dist * is_pos).max(dim=1)[0]  # (B,)

        # Hard negative: 다른 id 중 가장 가까운 쌍
        dist_an = (dist + is_pos * 1e9).min(dim=1)[0]  # (B,)

        # Triplet Loss
        y = torch.ones(B, device=feats.device)
        loss = self.ranking_loss(dist_an, dist_ap, y)
        return loss


class CombinedLoss(nn.Module):
    """Triplet Loss + ID Loss (Cross-Entropy)"""

    def __init__(self, margin=0.3, ce_weight=1.0, triplet_weight=1.0,
                 label_smooth=0.1):
        super().__init__()
        self.triplet_loss = TripletLoss(margin)
        self.ce_weight = ce_weight
        self.triplet_weight = triplet_weight
        self.label_smooth = label_smooth

    def forward(self, logits, feat_bn, labels):
        """
        Args:
            logits: (B, num_classes) - ID classifier 출력
            feat_bn: (B, D) - BN Neck 출력 (raw, not normalized)
            labels: (B,) - identity labels
        """
        # ID Loss with label smoothing
        num_classes = logits.size(1)
        smooth_labels = torch.zeros_like(logits)
        smooth_labels.fill_(self.label_smooth / (num_classes - 1))
        smooth_labels.scatter_(1, labels.unsqueeze(1),
                               1.0 - self.label_smooth)
        id_loss = (-smooth_labels * F.log_softmax(logits, dim=1)).sum(dim=1).mean()

        # Triplet Loss
        feat_norm = F.normalize(feat_bn, p=2, dim=1)
        tri_loss = self.triplet_loss(feat_norm, labels)

        total = self.ce_weight * id_loss + self.triplet_weight * tri_loss
        return total, id_loss, tri_loss


def build_triplet_model(num_classes, pretrained=True):
    """모델 & 손실함수 빌드"""
    model = TripletReIDModel(num_classes, pretrained=pretrained)
    criterion = CombinedLoss(margin=0.3, ce_weight=1.0, triplet_weight=1.0)
    return model, criterion
