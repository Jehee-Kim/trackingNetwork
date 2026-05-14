"""
Method 2: Cross-View Transformer for Multi-Camera Re-ID
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
핵심 아이디어:
  카메라 A와 카메라 B의 이미지를 동시에 보면서
  Cross-Attention으로 "같은 사람인가?" 를 직접 판단

Architecture:
  ┌─────────┐    ┌─────────┐
  │  cam_A  │    │  cam_B  │
  │  image  │    │  image  │
  └────┬────┘    └────┬────┘
       │              │
  ┌────▼──────────────▼────┐
  │   Shared ViT Encoder   │   (patch embeddings)
  └────┬──────────────┬────┘
       │              │
  ┌────▼────┐    ┌────▼────┐
  │ feat_A  │    │ feat_B  │
  └────┬────┘    └────┬────┘
       │    Cross     │
  ┌────▼──────────────▼────┐
  │  Cross-View Attention  │   A→B, B→A 상호 어텐션
  └────────────┬───────────┘
               │
  ┌────────────▼───────────┐
  │   Matching Head        │   유사도 스코어 출력
  └────────────────────────┘

장점:
  - 두 카메라 뷰를 동시에 고려 → 뷰 간 차이 보정
  - Cross-Attention: A의 어느 부분이 B와 매칭되는지 학습
  - Camera Embedding: 카메라 ID를 명시적으로 구분
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import math


# ─── Patch Feature Extractor ─────────────────────────────────────────────────

class PatchFeatureExtractor(nn.Module):
    """
    ResNet50에서 Spatial Feature Map 추출 (패치 형태)
    GAP 대신 feature map의 각 위치를 "패치 토큰"으로 사용
    """

    def __init__(self, pretrained=True, out_dim=256):
        super().__init__()
        backbone = models.resnet50(
            weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        )
        # layer3까지만 사용 (stride 16, 1024ch)
        self.layer0 = nn.Sequential(backbone.conv1, backbone.bn1,
                                    backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3   # (B, 1024, H/16, W/16)

        # 채널 축소
        self.proj = nn.Sequential(
            nn.Conv2d(1024, out_dim, 1, bias=False),
            nn.BatchNorm2d(out_dim),
            nn.GELU(),
        )
        self.out_dim = out_dim

    def forward(self, x):
        """
        Returns:
            patches: (B, N, out_dim), N = H'*W' (패치 수)
        """
        x = self.layer0(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)           # (B, 1024, H', W')
        x = self.proj(x)             # (B, out_dim, H', W')
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # (B, H'*W', C)
        return x, (H, W)


# ─── Positional Encoding ──────────────────────────────────────────────────────

class PositionalEncoding2D(nn.Module):
    """2D Sinusoidal Positional Encoding"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, patches, hw):
        H, W = hw
        B, N, C = patches.shape
        assert N == H * W

        # Row/col 인덱스
        y_ids = torch.arange(H, device=patches.device).float()
        x_ids = torch.arange(W, device=patches.device).float()

        # Sinusoidal encoding
        half = C // 2
        div = torch.exp(torch.arange(0, half, 2, device=patches.device).float()
                        * (-math.log(10000.0) / half))

        y_enc = torch.zeros(H, half, device=patches.device)
        y_enc[:, 0::2] = torch.sin(y_ids.unsqueeze(1) * div)
        y_enc[:, 1::2] = torch.cos(y_ids.unsqueeze(1) * div)

        x_enc = torch.zeros(W, half, device=patches.device)
        x_enc[:, 0::2] = torch.sin(x_ids.unsqueeze(1) * div)
        x_enc[:, 1::2] = torch.cos(x_ids.unsqueeze(1) * div)

        # Combine: (H, W, C)
        pos = torch.cat([
            y_enc.unsqueeze(1).expand(H, W, half),
            x_enc.unsqueeze(0).expand(H, W, half),
        ], dim=-1).view(N, C)

        return patches + pos.unsqueeze(0)


# ─── Camera-Aware Token ───────────────────────────────────────────────────────

class CameraEmbedding(nn.Module):
    """카메라 ID를 임베딩으로 추가 (cam_a=0, cam_b=1)"""

    def __init__(self, num_cameras=2, dim=256):
        super().__init__()
        self.embedding = nn.Embedding(num_cameras, dim)

    def forward(self, patches, cam_id):
        """
        Args:
            patches: (B, N, D)
            cam_id: int or (B,) tensor
        """
        if isinstance(cam_id, int):
            cam_id = torch.full((patches.size(0),), cam_id,
                                dtype=torch.long, device=patches.device)
        cam_emb = self.embedding(cam_id).unsqueeze(1)  # (B, 1, D)
        return patches + cam_emb


# ─── Cross-View Attention Block ───────────────────────────────────────────────

class CrossViewAttentionBlock(nn.Module):
    """
    두 뷰 간 Cross-Attention + Self-Attention
    
    각 뷰가 상대방 뷰를 쿼리로 사용하여 매칭 정보 수집
    """

    def __init__(self, dim=256, num_heads=8, ff_dim=512, dropout=0.1):
        super().__init__()
        # Self-Attention (각 뷰 내부)
        self.self_attn_a = nn.MultiheadAttention(dim, num_heads,
                                                  dropout=dropout,
                                                  batch_first=True)
        self.self_attn_b = nn.MultiheadAttention(dim, num_heads,
                                                  dropout=dropout,
                                                  batch_first=True)

        # Cross-Attention (A→B, B→A)
        self.cross_attn_a2b = nn.MultiheadAttention(dim, num_heads,
                                                      dropout=dropout,
                                                      batch_first=True)
        self.cross_attn_b2a = nn.MultiheadAttention(dim, num_heads,
                                                      dropout=dropout,
                                                      batch_first=True)

        # Feed-Forward
        self.ff_a = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, dim),
            nn.Dropout(dropout),
        )
        self.ff_b = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, dim),
            nn.Dropout(dropout),
        )

        # Layer Norms
        self.norm_a1 = nn.LayerNorm(dim)
        self.norm_b1 = nn.LayerNorm(dim)
        self.norm_a2 = nn.LayerNorm(dim)
        self.norm_b2 = nn.LayerNorm(dim)

    def forward(self, feat_a, feat_b):
        """
        Args:
            feat_a, feat_b: (B, N, D)
        Returns:
            updated feat_a, feat_b: (B, N, D)
        """
        # Self-Attention
        a_sa, _ = self.self_attn_a(feat_a, feat_a, feat_a)
        feat_a = self.norm_a1(feat_a + a_sa)

        b_sa, _ = self.self_attn_b(feat_b, feat_b, feat_b)
        feat_b = self.norm_b1(feat_b + b_sa)

        # Cross-Attention: A queries B (A가 B에서 매칭 정보 수집)
        a_ca, _ = self.cross_attn_a2b(feat_a, feat_b, feat_b)
        feat_a = self.norm_a2(feat_a + a_ca)

        # Cross-Attention: B queries A
        b_ca, _ = self.cross_attn_b2a(feat_b, feat_a, feat_a)
        feat_b = self.norm_b2(feat_b + b_ca)

        # Feed-Forward
        feat_a = feat_a + self.ff_a(feat_a)
        feat_b = feat_b + self.ff_b(feat_b)

        return feat_a, feat_b


# ─── Matching Head ────────────────────────────────────────────────────────────

class MatchingHead(nn.Module):
    """
    Cross-View Feature에서 매칭 스코어 & 임베딩 추출
    
    두 가지 출력:
    1. similarity_score: 직접 매칭 확률 (binary classification용)
    2. embedding: 검색용 임베딩 벡터
    """

    def __init__(self, dim=256):
        super().__init__()
        # GAP 후 결합
        self.embed_head = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.BatchNorm1d(dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        # 매칭 여부 직접 분류
        self.match_head = nn.Sequential(
            nn.Linear(dim * 4, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 1),
        )

    def forward(self, feat_a, feat_b):
        """
        Args:
            feat_a, feat_b: (B, N, D) - Cross-Attention 적용된 피처
        Returns:
            match_logit: (B,) - 매칭 스코어
            embed_a, embed_b: (B, D) - 검색용 임베딩
        """
        # Global Average Pooling
        g_a = feat_a.mean(dim=1)   # (B, D)
        g_b = feat_b.mean(dim=1)   # (B, D)

        # 임베딩
        embed_a = self.embed_head(torch.cat([g_a, g_b], dim=1))
        embed_b = self.embed_head(torch.cat([g_b, g_a], dim=1))

        # 매칭 스코어: [a, b, a-b, a*b]
        diff = g_a - g_b
        prod = g_a * g_b
        match_feat = torch.cat([g_a, g_b, diff, prod], dim=1)
        match_logit = self.match_head(match_feat).squeeze(1)

        return match_logit, embed_a, embed_b


# ─── Full Cross-View Transformer ──────────────────────────────────────────────

class CrossViewTransformer(nn.Module):
    """
    PRID 2011 Multi-View Re-ID 메인 모델
    
    사용법:
    - 학습 시: forward(img_a, img_b) → match_logit + triplet loss
    - 추론 시: extract_feature(img) → embedding
    """

    def __init__(self, num_classes, feat_dim=256, num_heads=8,
                 num_layers=3, pretrained=True):
        super().__init__()
        self.feat_extractor = PatchFeatureExtractor(pretrained, out_dim=feat_dim)
        self.pos_encoding = PositionalEncoding2D(feat_dim)
        self.cam_embedding = CameraEmbedding(num_cameras=2, dim=feat_dim)

        # N개의 Cross-View Attention Block 쌓기
        self.cross_blocks = nn.ModuleList([
            CrossViewAttentionBlock(feat_dim, num_heads, feat_dim * 2)
            for _ in range(num_layers)
        ])

        self.matching_head = MatchingHead(feat_dim)

        # ID Loss용 Classifier (학습 시)
        self.classifier = nn.Linear(feat_dim, num_classes, bias=False)

        self.feat_dim = feat_dim

    def encode(self, x, cam_id):
        """단일 이미지 → 패치 피처"""
        patches, hw = self.feat_extractor(x)
        patches = self.pos_encoding(patches, hw)
        patches = self.cam_embedding(patches, cam_id)
        return patches

    def forward(self, img_a, img_b):
        """
        학습 시 사용: 쌍 입력 → 매칭 스코어 & 임베딩
        
        Args:
            img_a: (B, 3, H, W) - cam_a 이미지
            img_b: (B, 3, H, W) - cam_b 이미지
        Returns:
            match_logit: (B,) - 두 이미지가 같은 사람일 확률 logit
            embed_a, embed_b: (B, D) - ID Loss용 임베딩
        """
        feat_a = self.encode(img_a, cam_id=0)  # (B, N, D)
        feat_b = self.encode(img_b, cam_id=1)  # (B, N, D)

        # Cross-View Attention 통과
        for block in self.cross_blocks:
            feat_a, feat_b = block(feat_a, feat_b)

        # 매칭 헤드
        match_logit, embed_a, embed_b = self.matching_head(feat_a, feat_b)

        return match_logit, embed_a, embed_b

    @torch.no_grad()
    def extract_feature(self, x, cam_id=0):
        """
        추론 시 사용: 단일 이미지 → 임베딩 (갤러리/쿼리 구축용)
        
        Args:
            x: (B, 3, H, W)
            cam_id: 0=cam_a, 1=cam_b
        Returns:
            feat: (B, D) L2-normalized
        """
        patches, hw = self.feat_extractor(x)
        patches = self.pos_encoding(patches, hw)
        patches = self.cam_embedding(patches, cam_id)

        # Self-Attention만 통과 (쌍 없이)
        for block in self.cross_blocks:
            sa_a, _ = block.self_attn_a(patches, patches, patches)
            patches = block.norm_a1(patches + sa_a)
            patches = patches + block.ff_a(patches)

        feat = patches.mean(dim=1)  # GAP
        return F.normalize(feat, p=2, dim=1)


# ─── Cross-View Loss ──────────────────────────────────────────────────────────

class CrossViewLoss(nn.Module):
    """
    Cross-View Transformer 학습용 복합 손실
    
    1. Binary Matching Loss: 같은 쌍/다른 쌍 분류
    2. Triplet Loss: 임베딩 공간 학습
    3. ID Loss: Identity 분류
    """

    def __init__(self, num_classes, margin=0.3, weights=(1.0, 1.0, 0.5)):
        super().__init__()
        self.bce_weight, self.triplet_weight, self.id_weight = weights
        self.margin = margin
        self.classifier = nn.Linear(256, num_classes, bias=False)

    def forward(self, match_logit, embed_a, embed_b, labels, is_same):
        """
        Args:
            match_logit: (B,) - 매칭 스코어
            embed_a, embed_b: (B, D) - 임베딩
            labels: (B,) - identity labels
            is_same: (B,) float - 같은 사람이면 1, 아니면 0
        """
        # 1. Binary Matching Loss
        bce_loss = F.binary_cross_entropy_with_logits(
            match_logit, is_same.float()
        )

        # 2. Triplet Loss (embed_a를 anchor로)
        B, D = embed_a.shape
        dist = torch.cdist(embed_a, embed_b, p=2)  # (B, B)
        pos_dist = dist.diag()  # (B,) - 같은 사람 거리

        # Hard negative: 다른 사람 중 가장 가까운
        mask = torch.eye(B, device=embed_a.device).bool()
        dist_masked = dist.masked_fill(mask, float('inf'))
        neg_dist = dist_masked.min(dim=1)[0]

        triplet_loss = F.relu(pos_dist - neg_dist + self.margin).mean()

        # 3. ID Loss
        id_loss_a = F.cross_entropy(self.classifier(embed_a), labels)
        id_loss_b = F.cross_entropy(self.classifier(embed_b), labels)
        id_loss = (id_loss_a + id_loss_b) / 2

        total = (self.bce_weight * bce_loss +
                 self.triplet_weight * triplet_loss +
                 self.id_weight * id_loss)

        return total, bce_loss, triplet_loss, id_loss


def build_cross_view_model(num_classes, pretrained=True):
    """Cross-View Transformer 모델 & 손실 빌드"""
    model = CrossViewTransformer(
        num_classes=num_classes,
        feat_dim=256,
        num_heads=8,
        num_layers=3,
        pretrained=pretrained,
    )
    criterion = CrossViewLoss(
        num_classes=num_classes,
        margin=0.3,
        weights=(1.0, 1.0, 0.5),
    )
    return model, criterion
