#!/usr/bin/env python3
"""
Why better then train_deepvo_2024.py?
Download: Full in-MEMORY
Dataset: One city at a time
Training : Transfer learning between cities
Memory: 10-20 GB (the whole city in RAM) + 80GB SWAP
Speed: 2x faster (no I/O)
Model: PoseNet + TemporalProcessor + BatchNorm(momentum=0.1)
"""
    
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

class CarlaSingleTownDataset(Dataset):
    def __init__(
        self,
        root_dir: str = r'E:\CARLA_DATASET',
        town_name: str = 'TOWN01_augmented',
        img_size: Tuple[int, int] = (256, 128),
        normalizer: Optional[PoseNormalizer] = None,
        debug: bool = False
    ):
        self.root_dir = Path(root_dir)
        self.img_size = img_size
        self.samples = []
        self.normalizer = normalizer
        self.debug = debug
        self.town_name = town_name
        
        logger.info(f"\nLoading CARLA Dataset (IN-MEMORY MODE)")
        logger.info(f"   Town: {town_name}")
        logger.info(f"   Root: {self.root_dir}")
        logger.info(f"   Image size: {img_size}\n")
        
        town_dir = self.root_dir / town_name
        if not town_dir.exists():
            logger.error(f"Directory not found: {town_name}")
            return
        
        logger.info(f"Loading frames into memory...")
        
        video_dirs = sorted([
            d for d in town_dir.iterdir()
            if d.is_dir() and d.name.startswith('video_')
        ])
        
        valid_count = 0
        broken_count = 0
        
        pbar = tqdm(video_dirs, desc="Loading videos", ncols=80)
        for video_dir in pbar:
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
                    frame1 = np.array(npz_data['frame1'], dtype=np.uint8)
                    frame2 = np.array(npz_data['frame2'], dtype=np.uint8)
                    indices = np.array(npz_data['indices'], dtype=np.int32)
                    npz_data.close()
                    
                    if frame1.shape[0] >= 1 and len(frame1.shape) == 4 and frame1.shape[-1] == 3:
                        self.samples.append({
                            'video_name': video_dir.name,
                            'town': town_name,
                            'poses_6d': poses_6d,
                            'frame1': frame1,
                            'frame2': frame2,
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
                            aug_frame1 = np.array(aug_data['frame1'], dtype=np.uint8)
                            aug_frame2 = np.array(aug_data['frame2'], dtype=np.uint8)
                            aug_indices = np.array(aug_data['indices'], dtype=np.int32)
                            aug_data.close()
                            
                            if aug_frame1.shape[0] >= 1 and len(aug_frame1.shape) == 4 and aug_frame1.shape[-1] == 3:
                                self.samples.append({
                                    'video_name': video_dir.name,
                                    'town': town_name,
                                    'poses_6d': poses_6d,
                                    'frame1': aug_frame1,
                                    'frame2': aug_frame2,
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
        
        self.frame_pairs = []
        for sample_idx, sample in enumerate(self.samples):
            num_pairs = len(sample['frame1'])
            for pair_idx in range(num_pairs):
                self.frame_pairs.append((sample_idx, pair_idx))
        
        logger.info(f"\n{'='*80}")
        logger.info(f"Dataset loaded: {valid_count} sources, {len(self.frame_pairs):,} pairs")
        logger.info(f"All frames loaded into RAM")
        logger.info(f"{'='*80}\n")
    
    def __len__(self) -> int:
        return len(self.frame_pairs)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        sample_idx, pair_idx = self.frame_pairs[idx]
        sample = self.samples[sample_idx]
        
        frame1 = sample['frame1'][pair_idx]
        frame2 = sample['frame2'][pair_idx]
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

def train_epoch(model, dataloader, optimizer, criterion, device) -> float:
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

def train_model(model, train_loader, val_loader, num_epochs, learning_rate, checkpoint_dir, normalizer, town_name):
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
    logger.info(f"Training Started on {town_name}")
    logger.info("="*80)
    logger.info(f"Device: {device}")
    if torch.cuda.is_available():
        logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    logger.info(f"Learning rate: {learning_rate}")
    logger.info("="*80 + "\n")
    
    start_time = time.time()
    
    for epoch in range(num_epochs):
        MemoryMonitor.log_ram_usage()
        
        epoch_start = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        
        if not np.isfinite(train_loss):
            logger.error("NaN training loss. Stopping.")
            break
        
        val_metrics = validate(model, val_loader, criterion, device, normalizer)
        
        epoch_time = time.time() - epoch_start
        
        logger.info(
            f"Epoch {epoch+1:3d}/{num_epochs} | "
            f"Train: {train_loss:.6f} | "
            f"Val: {val_metrics['loss']:.6f} | "
            f"RMSE: {val_metrics['rmse']:.6f}m | "
            f"Time: {epoch_time/60:.1f}min"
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
    
    total_time = (time.time() - start_time) / 3600
    
    logger.info("\n" + "="*80)
    logger.info("Training completed!")
    logger.info("="*80)
    logger.info(f"\nTraining Statistics for {town_name}:")
    logger.info(f"   Total time: {total_time:.2f} hours")
    logger.info(f"   Best val loss: {best_val_loss:.6f}")
    
    stats = {
        'town_name': town_name,
        'total_time_hours': total_time,
        'best_val_loss': best_val_loss,
        'timestamp': time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    stats_file = Path(checkpoint_dir) / f'{town_name}_stats.json'
    with open(stats_file, 'w') as f:
        json.dump(stats, f, indent=2)
    
    logger.info(f"   Stats saved to: {stats_file}\n")

def main():
    TOWN_NAME = 'TOWN01_augmented'
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--root-dir', type=str, default=r'E:\CARLA_DATASET')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints')
    parser.add_argument('--num-workers', type=int, default=4)
    parser.add_argument('--debug', action='store_true')
    
    args = parser.parse_args()
    
    logger.info("\n" + "="*80)
    logger.info("DeepVO - TRAINING BY TOWN (IN-MEMORY MODE)")
    logger.info("="*80)
    logger.info(f"CURRENT TOWN: {TOWN_NAME}")
    logger.info(f"num_workers: {args.num_workers}")
    logger.info(f"batch_size: {args.batch_size}")
    logger.info(f"epochs: {args.epochs}")
    logger.info("="*80)
    
    MemoryMonitor.log_ram_usage()
    
    model = PoseNet()
    
    checkpoint_path = Path(args.checkpoint_dir) / 'best.pth'
    if checkpoint_path.exists():
        logger.info(f"\nLoading best model from {checkpoint_path}")
        model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
        logger.info("Model loaded successfully!\n")
    else:
        logger.info(f"\nNo previous model found at {checkpoint_path}")
        logger.info("Training from scratch...\n")
    
    dataset = CarlaSingleTownDataset(
        root_dir=args.root_dir,
        town_name=TOWN_NAME,
        img_size=(256, 128),
        normalizer=None,
        debug=args.debug
    )
    
    if len(dataset) == 0:
        logger.error("Dataset empty!")
        return
    
    logger.info("\nComputing pose statistics...")
    normalizer = PoseNormalizer()
    all_poses = [sample['poses_6d'] for sample in dataset.samples]
    normalizer.fit(all_poses)
    
    dataset.normalizer = normalizer
    logger.info("Normalizer applied to dataset\n")
    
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
    
    train_model(model, train_loader, val_loader, args.epochs, args.lr, args.checkpoint_dir, normalizer, TOWN_NAME)

if __name__ == '__main__':
    main()
