"""
PRID 2011 Dataset Loader
- cam_a: person 001~200 (각 최대 119장)
- cam_b: person 001~100 (각 최대 119장)
- Overlap: person 001~100 (두 카메라에 모두 존재)
"""

import os
import random
from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T


class PRID2011Dataset(Dataset):
    """
    Triplet Loss 학습용 Dataset
    각 샘플: (anchor_img, positive_img, negative_img)
    - anchor: cam_a의 person i
    - positive: cam_b의 person i (same identity, different camera)
    - negative: cam_b의 person j (different identity)
    """

    def __init__(self, root_dir, split="train", transform=None,
                 train_ids=None, val_ids=None):
        """
        Args:
            root_dir: prid_2011/ 폴더 경로
            split: 'train' | 'val' | 'test'
            transform: torchvision transforms
            train_ids: 학습에 사용할 person id 리스트 (None이면 자동 분할)
            val_ids: 검증에 사용할 person id 리스트
        """
        self.root_dir = Path(root_dir)
        self.split = split
        self.transform = transform or self._default_transform(split)

        self.cam_a_dir = self.root_dir / "cam_a"
        self.cam_b_dir = self.root_dir / "cam_b"

        # cam_b에만 있는 사람(001~100)이 overlap
        self.overlap_ids = self._get_overlap_ids()

        # train/val/test 분할
        if train_ids is None:
            train_ids, val_ids = self._auto_split(self.overlap_ids)

        self.id_map = {"train": train_ids, "val": val_ids, "test": val_ids}
        self.active_ids = self.id_map[split]

        # 각 id별 이미지 경로 캐싱
        self.cam_a_imgs = self._load_image_paths(self.cam_a_dir, self.active_ids)
        self.cam_b_imgs = self._load_image_paths(self.cam_b_dir, self.active_ids)

        # Triplet 인덱스 사전 생성
        self.triplets = self._build_triplets()

        print(f"[{split}] {len(self.active_ids)} identities, "
              f"{len(self.triplets)} triplets")

    def _get_overlap_ids(self):
        """cam_a, cam_b 모두에 존재하는 person id 반환"""
        a_ids = {p.name for p in self.cam_a_dir.iterdir() if p.is_dir()}
        b_ids = {p.name for p in self.cam_b_dir.iterdir() if p.is_dir()}
        overlap = sorted(a_ids & b_ids)
        return overlap  # e.g. ['person_001', ..., 'person_100']

    def _auto_split(self, ids, train_ratio=0.7):
        """70/30 train/val 분할"""
        ids = list(ids)
        random.shuffle(ids)
        n = int(len(ids) * train_ratio)
        return ids[:n], ids[n:]

    def _load_image_paths(self, cam_dir, ids):
        """id -> [img_path, ...] 딕셔너리"""
        result = {}
        for pid in ids:
            folder = cam_dir / pid
            if folder.exists():
                imgs = sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg"))
                if imgs:
                    result[pid] = imgs
        return result

    def _build_triplets(self):
        """(anchor_id, positive_id, negative_id) 리스트 생성"""
        triplets = []
        valid_ids = [pid for pid in self.active_ids
                     if pid in self.cam_a_imgs and pid in self.cam_b_imgs]

        for pid in valid_ids:
            neg_candidates = [p for p in valid_ids if p != pid]
            if not neg_candidates:
                continue
            # anchor 이미지마다 triplet 구성
            for anchor_path in self.cam_a_imgs[pid]:
                neg_id = random.choice(neg_candidates)
                triplets.append((pid, pid, neg_id, anchor_path))

        return triplets

    def __len__(self):
        return len(self.triplets)

    def __getitem__(self, idx):
        pid, pos_pid, neg_pid, anchor_path = self.triplets[idx]

        # Anchor: cam_a
        anchor_img = self._load_img(anchor_path)

        # Positive: cam_b, same id
        pos_path = random.choice(self.cam_b_imgs[pos_pid])
        positive_img = self._load_img(pos_path)

        # Negative: cam_b, different id
        neg_path = random.choice(self.cam_b_imgs[neg_pid])
        negative_img = self._load_img(neg_path)

        label = self.active_ids.index(pid)

        return {
            "anchor": anchor_img,
            "positive": positive_img,
            "negative": negative_img,
            "label": torch.tensor(label, dtype=torch.long),
        }

    def _load_img(self, path):
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img

    @staticmethod
    def _default_transform(split):
        if split == "train":
            return T.Compose([
                T.Resize((256, 128)),
                T.RandomHorizontalFlip(),
                T.ColorJitter(
                    brightness=0.2,
                    contrast=0.2,
                    saturation=0.2,
                    hue=0.05
                ),
                T.ToTensor(),
                T.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
                T.RandomErasing(p=0.5, scale=(0.02, 0.33)),
            ])
        else:
            return T.Compose([
                T.Resize((256, 128)),
                T.ToTensor(),
                T.Normalize(
                    mean=[0.485, 0.456, 0.406],
                    std=[0.229, 0.224, 0.225]
                ),
            ])

class GalleryQueryDataset(Dataset):
    """평가용: Query(cam_a) vs Gallery(cam_b)"""

    def __init__(self, root_dir, ids, cam="a", transform=None):
        self.root_dir = Path(root_dir)
        self.transform = transform or PRID2011Dataset._default_transform("val")
        cam_dir = self.root_dir / f"cam_{cam}"

        self.samples = []  # (img_path, label_idx, person_id)
        for idx, pid in enumerate(sorted(ids)):
            folder = cam_dir / pid
            if folder.exists():
                for img_path in sorted(folder.glob("*.png")) + \
                                sorted(folder.glob("*.jpg")):
                    self.samples.append((img_path, idx, pid))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label, pid = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label, pid


def build_dataloaders(root_dir, batch_size=32, num_workers=4, seed=42):
    """Train/Val DataLoader 빌드"""
    random.seed(seed)
    torch.manual_seed(seed)

    # Dataset 생성 (train/val 분할 공유)
    train_ds = PRID2011Dataset(root_dir, split="train")
    val_ds = PRID2011Dataset(root_dir, split="val",
                             train_ids=train_ds.active_ids,
                             val_ids=train_ds.id_map["val"])

    # Gallery/Query용 (평가)
    val_ids = train_ds.id_map["val"]
    query_ds = GalleryQueryDataset(root_dir, val_ids, cam="a")
    gallery_ds = GalleryQueryDataset(root_dir, val_ids, cam="b")

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              shuffle=True, num_workers=num_workers,
                              pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size,
                            shuffle=False, num_workers=num_workers)
    query_loader = DataLoader(query_ds, batch_size=64,
                              shuffle=False, num_workers=num_workers)
    gallery_loader = DataLoader(gallery_ds, batch_size=64,
                                shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, query_loader, gallery_loader
