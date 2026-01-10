#!/usr/bin/env python3

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import numpy as np
import cv2
import pickle
from pathlib import Path
import logging
from tqdm import tqdm
import json
import argparse
import warnings
from typing import Tuple, Dict, Optional, List
from scipy.spatial.transform import Rotation
from collections import OrderedDict
import psutil
import time

warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', message='.*torch.cpu.amp.autocast.*')

def setup_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    return logger

logger = setup_logger("DeepVO")

class MemoryMonitor:
    @staticmethod
    def get_ram_usage() -> Dict[str, float]:
        process = psutil.Process()
        mem_info = process.memory_info()
        total_ram = psutil.virtual_memory().total
        available_ram = psutil.virtual_memory().available
        
        return {
            'used_gb': mem_info.rss / (1024**3),
            'available_gb': available_ram / (1024**3),
            'total_gb': total_ram / (1024**3),
            'percent': psutil.virtual_memory().percent
        }
    
    @staticmethod
    def log_ram_usage() -> None:
        mem = MemoryMonitor.get_ram_usage()
        logger.info(
            f"RAM: {mem['used_gb']:.2f}GB / {mem['total_gb']:.2f}GB "
            f"({mem['percent']:.1f}%) | Available: {mem['available_gb']:.2f}GB"
        )

def matrix_to_6d(T: np.ndarray) -> np.ndarray:
    if T.shape != (4, 4):
        return np.zeros(6, dtype=np.float32)
    
    try:
        translation = T[:3, 3].astype(np.float32)
        R = T[:3, :3]
        det = np.linalg.det(R)
        
        if abs(det - 1.0) > 0.1:
            return np.zeros(6, dtype=np.float32)
        
        if not np.all(np.isfinite(R)):
            return np.zeros(6, dtype=np.float32)
        
        rotation = Rotation.from_matrix(R)
        euler_angles = rotation.as_euler('xyz', degrees=False).astype(np.float32)
        
        pose_6d = np.concatenate([translation, euler_angles])
        
        if not np.all(np.isfinite(pose_6d)):
            return np.zeros(6, dtype=np.float32)
        
        return pose_6d
    except:
        return np.zeros(6, dtype=np.float32)

class PoseNormalizer:
    def __init__(self):
        self.trans_scale = 1.0
        self.rot_scale = np.pi
        self.fit_done = False
    
    def fit(self, poses_6d_list: List[np.ndarray]) -> None:
        all_poses = np.vstack(poses_6d_list)
        
        trans = all_poses[:, :3]
        rot = all_poses[:, 3:6]
        
        trans_max = np.max(np.abs(trans))
        rot_max = np.max(np.abs(rot))
        
        self.trans_scale = max(trans_max, 1.0)
        self.rot_scale = max(rot_max, np.pi)
        
        logger.info(f"\nPose Normalizer Statistics:")
        logger.info(f"   Translation scale: {self.trans_scale:.4f} m")
        logger.info(f"   Rotation scale: {self.rot_scale:.4f} rad ({np.degrees(self.rot_scale):.2f}°)")
        logger.info(f"   Trans range: [{trans.min():.4f}, {trans.max():.4f}]")
        logger.info(f"   Rot range: [{rot.min():.4f}, {rot.max():.4f}]\n")
        
        self.fit_done = True
    
    def normalize(self, pose_6d: np.ndarray) -> np.ndarray:
        if not self.fit_done:
            raise RuntimeError("Normalizer not fitted!")
        
        normalized = pose_6d.copy()
        normalized[:3] /= self.trans_scale
        normalized[3:6] /= self.rot_scale
        
        return np.clip(normalized, -1.0, 1.0)
    
    def denormalize(self, pose_6d_norm: np.ndarray) -> np.ndarray:
        if not self.fit_done:
            raise RuntimeError("Normalizer not fitted!")
        
        denormalized = pose_6d_norm.copy()
        denormalized[:3] *= self.trans_scale
        denormalized[3:6] *= self.rot_scale
        
        return denormalized

class FeatureExtractor(nn.Module):
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        mobilenet = models.mobilenet_v2(weights='DEFAULT' if pretrained else None)
        self.features = mobilenet.features
        self.output_dim = 1280
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        return x

class FeatureFusion(nn.Module):
    def __init__(self, input_dim: int = 1280, output_dim: int = 512) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim * 2, 1024)
        self.bn1 = nn.BatchNorm1d(1024)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(0.3)
        self.fc2 = nn.Linear(1024, output_dim)
        self.bn2 = nn.BatchNorm1d(output_dim)
        self.relu2 = nn.ReLU(inplace=True)
        self.output_dim = output_dim
    
    def forward(self, feat1: torch.Tensor, feat2: torch.Tensor) -> torch.Tensor:
        fused = torch.cat([feat1, feat2], dim=1)
        x = self.fc1(fused)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        return x

class TemporalProcessor(nn.Module):
    def __init__(self, input_dim: int = 512, hidden_dim: int = 256) -> None:
        super().__init__()
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            dropout=0.2
        )
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=4,
            dropout=0.2,
            batch_first=True
        )
        self.layernorm = nn.LayerNorm(hidden_dim)
        self.output_dim = hidden_dim
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)
        gru_out, _ = self.gru(x)
        attn_out, _ = self.attention(gru_out, gru_out, gru_out)
        attn_out = self.layernorm(attn_out + gru_out)
        return attn_out[:, -1, :]

class PoseRegressor(nn.Module):
    def __init__(self, input_dim: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(0.2)
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(0.2)
        self.fc3 = nn.Linear(64, 6)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.bn1(x)
        x = self.relu1(x)
        x = self.dropout1(x)
        x = self.fc2(x)
        x = self.bn2(x)
        x = self.relu2(x)
        x = self.dropout2(x)
        x = self.fc3(x)
        return x

class PoseNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        logger.info("\nBuilding PoseNet\n")
        
        self.feature_extractor = FeatureExtractor(pretrained=True)
        self.feature_fusion = FeatureFusion(
            input_dim=self.feature_extractor.output_dim,
            output_dim=512
        )
        self.temporal_processor = TemporalProcessor(
            input_dim=self.feature_fusion.output_dim,
            hidden_dim=256
        )
        self.pose_regressor = PoseRegressor(
            input_dim=self.temporal_processor.output_dim
        )
        
        logger.info(f"FeatureExtractor: MobileNetV2 (1280 features)")
        logger.info(f"FeatureFusion: 2560 → 1024 → 512")
        logger.info(f"TemporalProcessor: GRU (512 → 256) + MultiheadAttention")
        logger.info(f"PoseRegressor: 256 → 128 → 64 → 6")
        
        total_params = sum(p.numel() for p in self.parameters())
        logger.info(f"Total parameters: {total_params:,}\n")
    
    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        feat1 = self.feature_extractor(img1)
        feat2 = self.feature_extractor(img2)
        fused = self.feature_fusion(feat1, feat2)
        temporal = self.temporal_processor(fused)
        pose = self.pose_regressor(temporal)
        return pose

class FrameCache:
    def __init__(self, max_memory_gb: float = 20.0):
        self.cache = OrderedDict()
        self.max_memory_bytes = max_memory_gb * (1024 ** 3)
        self.current_size_bytes = 0
        self.hits = 0
        self.misses = 0
    
    def get(self, key: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        if key in self.cache:
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        return None
    
    def put(self, key: str, frame1: np.ndarray, frame2: np.ndarray) -> None:
        frame_size = frame1.nbytes + frame2.nbytes
        
        while self.current_size_bytes + frame_size > self.max_memory_bytes and self.cache:
            removed_key, (removed_f1, removed_f2) = self.cache.popitem(last=False)
            self.current_size_bytes -= removed_f1.nbytes + removed_f2.nbytes
        
        if key not in self.cache:
            self.cache[key] = (frame1.copy(), frame2.copy())
            self.current_size_bytes += frame_size
        else:
            self.cache.move_to_end(key)
    
    def get_stats(self) -> Dict[str, float]:
        total_requests = self.hits + self.misses
        hit_rate = self.hits / total_requests if total_requests > 0 else 0.0
        return {
            'hits': self.hits,
            'misses': self.misses,
            'hit_rate': hit_rate,
            'size_gb': self.current_size_bytes / (1024 ** 3),
            'num_frames': len(self.cache)
        }

class CarlaLazyDataset(Dataset):
    def __init__(
        self,
        root_dir: str = r'E:\CARLA_DATASET',
        towns: Optional[List[str]] = None,
        img_size: Tuple[int, int] = (256, 128),
        normalizer: Optional[PoseNormalizer] = None,
        cache_size_gb: float = 20.0,
        debug: bool = False
    ):
        self.root_dir = Path(root_dir)
        self.img_size = img_size
        self.samples = []
        self.normalizer = normalizer
        self.debug = debug
        self.frame_cache = FrameCache(max_memory_gb=cache_size_gb)
        
        if towns is None:
            towns = ['TOWN01_augmented', 'TOWN02_augmented', 'TOWN03_augmented', 'TOWN04_augmented']
        
        logger.info(f"\nLoading CARLA Dataset (LAZY + CACHE MODE)")
        logger.info(f"   Root: {self.root_dir}")
        logger.info(f"   Image size: {img_size}")
        logger.info(f"   Cache size: {cache_size_gb:.1f} GB\n")
        
        total_valid = 0
        
        for town_name in towns:
            town_dir = self.root_dir / town_name
            if not town_dir.exists():
                continue
            
            logger.info(f"Loading {town_name}")
            
            video_dirs = sorted([
                d for d in town_dir.iterdir()
                if d.is_dir() and d.name.startswith('video_')
            ])
            
            valid_count = 0
            broken_count = 0
            
            for video_dir in video_dirs:
                try:
                    gt_path = video_dir / 'ground_truth.pkl'
                    if not gt_path.exists():
                        broken_count += 1
                        continue
                    
                    with open(gt_path, 'rb') as f:
                        gt_data = pickle.load(f)
                    
                    poses_list = gt_data.get('poses', [])
                    if not poses_list:
                        broken_count += 1
                        continue
                    
                    poses_6d = np.array([
                        matrix_to_6d(np.array(p, dtype=np.float32))
                        for p in poses_list
                    ], dtype=np.float32)
                    
                    if np.all(poses_6d == 0):
                        broken_count += 1
                        continue
                    
                    meta_path = video_dir / 'metadata.json'
                    if not meta_path.exists():
                        broken_count += 1
                        continue
                    
                    with open(meta_path, 'r') as f:
                        metadata = json.load(f)
                    
                    npz_path = video_dir / 'original_frames.npz'
                    if npz_path.exists():
                        npz_data = np.load(npz_path, allow_pickle=False)
                        frame1_shape = npz_data['frame1'].shape
                        indices = np.array(npz_data['indices'], dtype=np.int32)
                        npz_data.close()
                        
                        if len(frame1_shape) == 4 and frame1_shape[-1] == 3 and frame1_shape[0] >= 1:
                            self.samples.append({
                                'video_name': video_dir.name,
                                'town': town_name,
                                'poses_6d': poses_6d,
                                'npz_path': npz_path,
                                'indices': indices,
                                'metadata': metadata,
                                'augmentation': 'original'
                            })
                            valid_count += 1
                    
                    for aug_idx in range(3):
                        aug_path = video_dir / f'augmented_{aug_idx}_frames.npz'
                        
                        if aug_path.exists():
                            try:
                                aug_data = np.load(aug_path, allow_pickle=False)
                                aug_frame1_shape = aug_data['frame1'].shape
                                aug_indices = np.array(aug_data['indices'], dtype=np.int32)
                                aug_data.close()
                                
                                if len(aug_frame1_shape) == 4 and aug_frame1_shape[-1] == 3 and aug_frame1_shape[0] >= 1:
                                    self.samples.append({
                                        'video_name': video_dir.name,
                                        'town': town_name,
                                        'poses_6d': poses_6d,
                                        'npz_path': aug_path,
                                        'indices': aug_indices,
                                        'metadata': metadata,
                                        'augmentation': f'augmented_{aug_idx}'
                                    })
                                    valid_count += 1
                            except:
                                pass
                
                except:
                    broken_count += 1
            
            logger.info(f"   Valid: {valid_count:3d} | Broken: {broken_count:3d}")
            total_valid += valid_count
        
        self.frame_pairs = []
        for sample_idx, sample in enumerate(self.samples):
            num_pairs = len(sample['indices'])
            for pair_idx in range(num_pairs):
                self.frame_pairs.append((sample_idx, pair_idx))
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Dataset initialized: {total_valid} sources, {len(self.frame_pairs):,} pairs")
        logger.info(f"RAM: ~200 MB (metadata only) + up to {cache_size_gb:.1f}GB (cache)")
        logger.info(f"{'='*80}\n")
    
    def __len__(self) -> int:
        return len(self.frame_pairs)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample_idx, pair_idx = self.frame_pairs[idx]
        sample = self.samples[sample_idx]
        
        cache_key = f"{sample['npz_path']}:{pair_idx}"
        
        cached = self.frame_cache.get(cache_key)
        if cached is not None:
            frame1, frame2 = cached
        else:
            npz_data = np.load(sample['npz_path'], allow_pickle=False)
            frame1 = np.array(npz_data['frame1'][pair_idx], dtype=np.uint8)
            frame2 = np.array(npz_data['frame2'][pair_idx], dtype=np.uint8)
            npz_data.close()
            
            self.frame_cache.put(cache_key, frame1, frame2)
        
        frame_index = int(sample['indices'][pair_idx])
        
        frame1 = cv2.resize(frame1, self.img_size)
        frame2 = cv2.resize(frame2, self.img_size)
        
        img1 = torch.from_numpy(frame1).permute(2, 0, 1).float() / 255.0
        img2 = torch.from_numpy(frame2).permute(2, 0, 1).float() / 255.0
        
        pose_6d = sample['poses_6d'][frame_index] if frame_index < len(sample['poses_6d']) else np.zeros(6)
        
        if self.normalizer:
            pose_6d = self.normalizer.normalize(pose_6d)
        
        pose = torch.from_numpy(pose_6d).float()
        
        return {'image1': img1, 'image2': img2, 'pose_gt': pose}

def train_epoch(model, dataloader, optimizer, criterion, device, dataset) -> float:
    model.train()
    total_loss = 0.0
    
    pbar = tqdm(dataloader, desc="Train", ncols=80)
    for batch in pbar:
        img1 = batch['image1'].to(device)
        img2 = batch['image2'].to(device)
        pose = batch['pose_gt'].to(device)
        
        optimizer.zero_grad()
        
        pred_pose = model(img1, img2)
        loss = criterion(pred_pose, pose)
        
        if not torch.isfinite(loss):
            logger.error("NaN loss detected")
            return float('nan')
        
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        
        total_loss += loss.item()
        pbar.set_postfix({'loss': f'{loss.item():.6f}'})
    
    return total_loss / len(dataloader)

def validate(model, dataloader, criterion, device, normalizer: PoseNormalizer) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_rmse = 0.0
    
    with torch.no_grad():
        pbar = tqdm(dataloader, desc="Val", ncols=80)
        for batch in pbar:
            img1 = batch['image1'].to(device)
            img2 = batch['image2'].to(device)
            pose_norm = batch['pose_gt'].to(device)
            
            pred_pose_norm = model(img1, img2)
            loss = criterion(pred_pose_norm, pose_norm)
            
            if not torch.isfinite(loss):
                continue
            
            pred_pose = normalizer.denormalize(pred_pose_norm.cpu().numpy())
            pose_gt = normalizer.denormalize(pose_norm.cpu().numpy())
            
            rmse = np.sqrt(np.mean((pred_pose[:, :3] - pose_gt[:, :3]) ** 2))
            
            total_loss += loss.item()
            total_rmse += rmse
    
    return {
        'loss': total_loss / len(dataloader),
        'rmse': total_rmse / len(dataloader)
    }

def train_model(model, train_loader, val_loader, num_epochs, learning_rate, checkpoint_dir, normalizer, dataset):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    criterion = nn.MSELoss()
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=max(1, num_epochs // 3), gamma=0.5)
    
    Path(checkpoint_dir).mkdir(exist_ok=True)
    
    best_val_loss = float('inf')
    patience = 5
    patience_counter = 0
    
    logger.info("\n" + "="*80)
    logger.info("Training Started (LAZY + CACHE OPTIMIZED)")
    logger.info("="*80)
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"Learning rate: {learning_rate}")
    logger.info("="*80 + "\n")
    
    for epoch in range(num_epochs):
        MemoryMonitor.log_ram_usage()
        
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device, dataset)
        
        if not np.isfinite(train_loss):
            logger.error("NaN training loss. Stopping.")
            break
        
        val_metrics = validate(model, val_loader, criterion, device, normalizer)
        
        cache_stats = dataset.frame_cache.get_stats()
        
        logger.info(
            f"Epoch {epoch+1:3d}/{num_epochs} | "
            f"Train: {train_loss:.6f} | "
            f"Val: {val_metrics['loss']:.6f} | "
            f"RMSE: {val_metrics['rmse']:.6f}m | "
            f"Cache hit: {cache_stats['hit_rate']*100:.1f}% ({cache_stats['num_frames']} frames)"
        )
        
        scheduler.step()
        
        if val_metrics['loss'] < best_val_loss:
            best_val_loss = val_metrics['loss']
            patience_counter = 0
            torch.save(model.state_dict(), f"{checkpoint_dir}/best.pth")
            logger.info("Saved best model")
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            logger.info("\nEarly stopping")
            break
    
    logger.info("\n" + "="*80)
    logger.info("Training completed!")
    logger.info("="*80)
    
    cache_stats = dataset.frame_cache.get_stats()
    logger.info(f"\nFinal Cache Statistics:")
    logger.info(f"   Hit rate: {cache_stats['hit_rate']*100:.1f}%")
    logger.info(f"   Cache size: {cache_stats['size_gb']:.2f} GB")
    logger.info(f"   Frames cached: {cache_stats['num_frames']}\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--root-dir', type=str, default=r'E:\CARLA_DATASET')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--cache-size-gb', type=float, default=20.0, help='Cache size in GB')
    parser.add_argument('--debug', action='store_true')
    
    args = parser.parse_args()
    
    logger.info("\n" + "="*80)
    logger.info("DeepVO - LAZY LOADING + SMART CACHING")
    logger.info("="*80)
    logger.info(f"num_workers: {args.num_workers} (parallel loading)")
    logger.info(f"pin_memory: True (faster GPU transfer)")
    logger.info(f"prefetch_factor: 2 (prefetch batches)")
    logger.info(f"cache_size: {args.cache_size_gb} GB (frame caching)")
    logger.info("="*80)
    
    MemoryMonitor.log_ram_usage()
    
    model = PoseNet()
    
    dataset = CarlaLazyDataset(
        root_dir=args.root_dir,
        img_size=(256, 128),
        normalizer=None,
        cache_size_gb=args.cache_size_gb,
        debug=args.debug
    )
    
    if len(dataset) == 0:
        logger.error("Dataset empty!")
        return
    
    logger.info("\nComputing pose statistics...")
    normalizer = PoseNormalizer()
    all_poses = [sample['poses_6d'] for sample in dataset.samples]
    normalizer.fit(all_poses)
    
    dataset = CarlaLazyDataset(
        root_dir=args.root_dir,
        img_size=(256, 128),
        normalizer=normalizer,
        cache_size_gb=args.cache_size_gb,
        debug=False
    )
    
    train_size = int(0.8 * len(dataset))
    train_data, val_data = torch.utils.data.random_split(
        dataset,
        [train_size, len(dataset) - train_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(
        train_data,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        prefetch_factor=2
    )
    
    val_loader = DataLoader(
        val_data,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True
    )
    
    logger.info(f"\nTrain: {len(train_data):,} | Val: {len(val_data):,}\n")
    
    train_model(model, train_loader, val_loader, args.epochs, args.lr, args.checkpoint_dir, normalizer, dataset)

if __name__ == '__main__':
    main()
