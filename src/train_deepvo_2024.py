#!/usr/bin/env python3
"""
MODEL ARCHITECTURE (detailed by sublayer):

DeepVO2024
├── FeatureExtractor (MobileNetV2)
│   ├── Conv2d (32 filters, 3x3)
│   ├── BatchNorm2d
│   ├── Inverted Residuals x18
│   └── Conv2d (1280 features)
│
├── FeatureFusion (слияние 1280*2 → 512)
│   ├── Linear (2560 → 1024)
│   ├── ReLU
│   ├── Dropout (0.3)
│   ├── Linear (1024 → 512)
│   └── ReLU
│
├── TemporalProcessor (512 → 256)
│   ├── GRU
│   │   ├── input_size: 512
│   │   ├── hidden_size: 256
│   │   └── num_layers: 1
│   ├── MultiheadAttention
│   │   ├── embed_dim: 256
│   │   ├── num_heads: 4
│   │   └── dropout: 0.2
│   └── LayerNorm
│
└── PoseRegressor (256 → 6)
    ├── Linear (256 → 128)
    ├── ReLU
    ├── Dropout (0.2)
    ├── Linear (128 → 64)
    ├── ReLU
    ├── Dropout (0.2)
    └── Linear (64 → 6)

"""

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models
import numpy as np
import cv2
from pathlib import Path
import logging
from tqdm import tqdm
import json
from datetime import datetime
import argparse
from typing import Tuple, Dict, Optional, List
import sys


def setup_logger(name: str) -> logging.Logger:
    """Create a logger."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    if logger.handlers:
        return logger
    
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    return logger

logger = setup_logger("DeepVO_FineTune")

class FeatureExtractor(nn.Module):
    """
    Feature extractor based on MobileNetV2.
    
    Input: [B, 3, H, W]
    Output: [B, 1280]
    """
    
    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        logger.info("FeatureExtractor (MobileNetV2):")
        
        mobilenet = models.mobilenet_v2(weights='DEFAULT' if pretrained else None)
        logger.info("      ├─ Conv2d (3 → 32, kernel=3x3)")
        logger.info("      ├─ BatchNorm2d")
        logger.info("      ├─ Inverted Residuals ×18")
        logger.info("      ├─ Final Conv (960 → 1280)")
        logger.info("      └─ AdaptiveAvgPool2d")
        
        self.features = mobilenet.features
        self.output_dim = 1280
        
        logger.info(f"Parameters: {sum(p.numel() for p in self.features.parameters()):,}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        return x


class FeatureFusion(nn.Module):
    """
    Merging features from two frames.
    
    Input: feat1=[B, 1280], feat2=[B, 1280]
    Output: [B, 512]
    """
    
    def __init__(self, input_dim: int = 1280, output_dim: int = 512) -> None:
        super().__init__()
        logger.info("FeatureFusion (1280×2 → 512):")
        logger.info(f"      ├─ Concatenate([B, 1280], [B, 1280]) → [B, 2560]")
        logger.info(f"      ├─ Linear (2560 → 1024)")
        logger.info(f"      ├─ BatchNorm1d (1024)")
        logger.info(f"      ├─ ReLU")
        logger.info(f"      ├─ Dropout (0.3)")
        logger.info(f"      ├─ Linear (1024 → 512)")
        logger.info(f"      ├─ BatchNorm1d (512)")
        logger.info(f"      └─ ReLU")
        
        self.fc1 = nn.Linear(input_dim * 2, 1024)
        self.bn1 = nn.BatchNorm1d(1024)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(0.3)
        
        self.fc2 = nn.Linear(1024, output_dim)
        self.bn2 = nn.BatchNorm1d(output_dim)
        self.relu2 = nn.ReLU(inplace=True)
        
        self.output_dim = output_dim
        
        total_params = sum(p.numel() for p in self.parameters())
        logger.info(f"Parametrs: {total_params:,}")
    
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
    """
    Temporary processor for processing sequences.
    
    Input: [B, 512] or [B, 1, 512]
    Output: [B, 256]
    """
    
    def __init__(self, input_dim: int = 512, hidden_dim: int = 256) -> None:
        super().__init__()
        logger.info("TemporalProcessor (512 → 256):")
        logger.info(f"      ├─ GRU")
        logger.info(f"      │   ├─ input_size: {input_dim}")
        logger.info(f"      │   ├─ hidden_size: {hidden_dim}")
        logger.info(f"      │   ├─ num_layers: 1")
        logger.info(f"      │   └─ dropout: 0.2")
        logger.info(f"      ├─ MultiheadAttention")
        logger.info(f"      │   ├─ embed_dim: {hidden_dim}")
        logger.info(f"      │   ├─ num_heads: 4 (head_dim = {hidden_dim//4})")
        logger.info(f"      │   └─ dropout: 0.2")
        logger.info(f"      └─ LayerNorm ({hidden_dim})")
        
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
        
        gru_params = sum(p.numel() for p in self.gru.parameters())
        attn_params = sum(p.numel() for p in self.attention.parameters())
        ln_params = sum(p.numel() for p in self.layernorm.parameters())
        logger.info(f"Parameters: GRU={gru_params:,}, Attention={attn_params:,}, LayerNorm={ln_params:,}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            x = x.unsqueeze(1)  # [B, 512] → [B, 1, 512]
        
        gru_out, _ = self.gru(x)  # [B, T, 256]
        
        attn_out, _ = self.attention(gru_out, gru_out, gru_out)  # [B, T, 256]
        
        attn_out = self.layernorm(attn_out + gru_out)
        
        return attn_out[:, -1, :]  # [B, 256]


class PoseRegressor(nn.Module):
    """
    Regressor for predicting posture (6D: x, y, z, roll, pitch, yaw).
    
    Input: [B, 256]
    Output: [B, 6]
    """
    
    def __init__(self, input_dim: int = 256) -> None:
        super().__init__()
        logger.info("PoseRegressor (256 → 6):")
        logger.info(f"      ├─ Linear (256 → 128)")
        logger.info(f"      ├─ BatchNorm1d (128)")
        logger.info(f"      ├─ ReLU")
        logger.info(f"      ├─ Dropout (0.2)")
        logger.info(f"      ├─ Linear (128 → 64)")
        logger.info(f"      ├─ BatchNorm1d (64)")
        logger.info(f"      ├─ ReLU")
        logger.info(f"      ├─ Dropout (0.2)")
        logger.info(f"      └─ Linear (64 → 6)  # x, y, z, roll, pitch, yaw")
        
        self.fc1 = nn.Linear(input_dim, 128)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu1 = nn.ReLU(inplace=True)
        self.dropout1 = nn.Dropout(0.2)
        
        self.fc2 = nn.Linear(128, 64)
        self.bn2 = nn.BatchNorm1d(64)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout2 = nn.Dropout(0.2)
        
        self.fc3 = nn.Linear(64, 6)
        
        total_params = sum(p.numel() for p in self.parameters())
        logger.info(f"Parameters: {total_params:,}")
    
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


class DeepVO2024Light(nn.Module):
    """
    DeepVO 2024 
    """
    
    def __init__(self, pretrained_backbone: bool = True) -> None:
        super().__init__()
        logger.info("\nBuilding the DeepVO2024 model by sublayers::\n")
        
        # 1: 
        self.feature_extractor = FeatureExtractor(pretrained=pretrained_backbone)
        logger.info()
        
        # 2: 
        self.feature_fusion = FeatureFusion(
            input_dim=self.feature_extractor.output_dim,
            output_dim=512
        )
        logger.info()
        
        # 3: 
        self.temporal_processor = TemporalProcessor(
            input_dim=self.feature_fusion.output_dim,
            hidden_dim=256
        )
        logger.info()
        
        # 4:
        self.pose_regressor = PoseRegressor(
            input_dim=self.temporal_processor.output_dim
        )
        logger.info()
        
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        logger.info("=" * 100)
        logger.info("!!!The model was built successfully!!!")
        logger.info("=" * 100)
        logger.info(f"Total parameters: {total_params:,}")
        logger.info(f"Trainable parameters: {trainable_params:,}")
        logger.info("=" * 100)
    
    def forward(self, img1: torch.Tensor, img2: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through all layers of the model.
        
        Args:
            img1: [B, 3, H, W] - first frame
            img2: [B, 3, H, W] - second frame
        
        Returns:
            pose: [B, 6] - predicted pose
        """
        feat1 = self.feature_extractor(img1)  # [B, 1280]
        feat2 = self.feature_extractor(img2)  # [B, 1280]
        
        fused = self.feature_fusion(feat1, feat2)  # [B, 512]
        
        temporal = self.temporal_processor(fused)  # [B, 256]
        
        pose = self.pose_regressor(temporal)  # [B, 6]
        
        return pose


class CarlaDataset(Dataset):
    """Dataset for CARLA videos with frames.npz and metadata.json."""
    
    def __init__(self, dataset_dir: str, img_size: Tuple[int, int] = (512, 256)):
        self.dataset_dir = Path(dataset_dir)
        self.img_size = img_size
        self.samples = []
        
        logger.info(f"Dataset scanning: {self.dataset_dir}")
        
        video_dirs = sorted([d for d in self.dataset_dir.iterdir() 
                            if d.is_dir() and d.name.startswith('video_')])
        
        logger.info(f"Video folders found: {len(video_dirs)}")
        
        for video_dir in video_dirs:
            frames_file = video_dir / "frames.npz"
            metadata_file = video_dir / "metadata.json"
            
            if not frames_file.exists() or not metadata_file.exists():
                logger.warning(f"{video_dir.name}: отсутствуют frames.npz или metadata.json")
                continue
            
            try:
                npz_data = np.load(frames_file)
                frames = npz_data['frames']  # Shape: [T, H, W, 3]
                
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                
                poses = np.array(metadata.get('poses', []))
                
                if len(frames) < 2:
                    logger.warning(f" {video_dir.name}: There are too few frames({len(frames)})")
                    continue
                
                if len(poses) != len(frames):
                    logger.warning(f"  {video_dir.name}: number of poses ({len(poses)}) != количество кадров ({len(frames)})")
                    poses = np.pad(poses, ((0, len(frames) - len(poses)), (0, 0)), mode='edge')
                
                self.samples.append({
                    'video_name': video_dir.name,
                    'frames': frames,
                    'poses': poses
                })
                
                logger.info(f"{video_dir.name}: {len(frames)} personnel, {len(poses)} поз")
                
            except Exception as e:
                logger.warning(f"  {video_dir.name}: download error - {e}")
                continue
        
        logger.info(f"Video uploaded: {len(self.samples)}")
        
        self.frame_pairs = []
        for video_idx, video_data in enumerate(self.samples):
            frames = video_data['frames']
            poses = video_data['poses']
            
            for frame_idx in range(len(frames) - 1):
                self.frame_pairs.append({
                    'video_idx': video_idx,
                    'frame_idx': frame_idx
                })
        
        logger.info(f"Pairs of frames have been created: {len(self.frame_pairs)}")
    
    def __len__(self) -> int:
        return len(self.frame_pairs)
    
    def __getitem__(self, idx: int) -> Dict:
        pair_info = self.frame_pairs[idx]
        video_idx = pair_info['video_idx']
        frame_idx = pair_info['frame_idx']
        
        video_data = self.samples[video_idx]
        frames = video_data['frames']
        poses = video_data['poses']
        
        frame1 = frames[frame_idx]
        frame2 = frames[frame_idx + 1]
        
        frame1 = cv2.resize(frame1, self.img_size)
        frame2 = cv2.resize(frame2, self.img_size)
        
        img1 = torch.from_numpy(frame1).permute(2, 0, 1).float() / 255.0
        img2 = torch.from_numpy(frame2).permute(2, 0, 1).float() / 255.0
        
        pose = poses[frame_idx]
        
        if isinstance(pose, np.ndarray):
            pose_tensor = torch.from_numpy(pose).float()
        else:
            pose_tensor = torch.tensor(pose, dtype=torch.float32)
        
        if pose_tensor.numel() < 6:
            pose_tensor = torch.nn.functional.pad(pose_tensor, (0, 6 - pose_tensor.numel()))
        elif pose_tensor.numel() > 6:
            pose_tensor = pose_tensor[:6]
        
        return {
            'image1': img1,
            'image2': img2,
            'pose_gt': pose_tensor
        }

class DeepVOFineTuner:
    """Fine-tuner for the DeepVO model."""
    
    def __init__(self, config: Dict):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if torch.cuda.is_available():
            logger.info(f"Device: cuda")
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
        else:
            logger.info("Device: cpu (slow!)")
        
        Path('checkpoints').mkdir(exist_ok=True)
        Path('results').mkdir(exist_ok=True)
        self.history = {'train_loss': [], 'val_loss': [], 'val_mae': []}
    
    def load_checkpoint(self, checkpoint_path: str) -> nn.Module:
        """Upload a pre-trained model."""
        logger.info(f"\n Uploading a checkpoint: {checkpoint_path}")
        
        if not Path(checkpoint_path).exists():
            logger.warning(f"The checkpoint was not found: {checkpoint_path}")
            logger.info("Initializing a new model")
            model = DeepVO2024Light(pretrained_backbone=True)
            return model.to(self.device)
        
        model = DeepVO2024Light(pretrained_backbone=True)
        
        try:
            state_dict = torch.load(checkpoint_path, map_location=self.device)
            model.load_state_dict(state_dict)
            logger.info(f"The model was successfully uploaded from {checkpoint_path}")
        except Exception as e:
            logger.warning(f"Couldn't upload completely: {e}")
            logger.info("Partial download attempt...")
            
            try:
                state_dict = torch.load(checkpoint_path, map_location=self.device)
                model.load_state_dict(state_dict, strict=False)
                logger.info(f"The model is partially loaded")
            except Exception as e2:
                logger.error(f"Download error: {e2}")
                logger.info("Initialization from ImageNet is used.")
        
        return model.to(self.device)
    
    def freeze_backbone(self, model: nn.Module) -> None:
        """Freeze all layers except PoseRegressor."""
        logger.info("\nFreezing the backbone layers...")
        
        for name, param in model.named_parameters():
            if any(x in name for x in ['feature_extractor', 'feature_fusion', 'temporal_processor']):
                param.requires_grad = False
        
        for name, param in model.named_parameters():
            if 'pose_regressor' in name:
                param.requires_grad = True
        
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        logger.info(f"Trainable parameters: {trainable_params:,} из {total_params:,}")
    
    def create_discriminative_optimizer(self, model: nn.Module, base_lr: float) -> optim.Optimizer:
        """Create an optimizer with different LRS for different layers."""
        logger.info(f"\nDiscriminative Fine-tuning with base LR={base_lr}")
        
        param_groups = []
        
        feature_extractor_params = list(model.feature_extractor.parameters())
        if feature_extractor_params:
            param_groups.append({
                'params': feature_extractor_params,
                'lr': base_lr * 0.001,
                'name': 'FeatureExtractor'
            })
        
        feature_fusion_params = list(model.feature_fusion.parameters())
        if feature_fusion_params:
            param_groups.append({
                'params': feature_fusion_params,
                'lr': base_lr * 0.01,
                'name': 'FeatureFusion'
            })
        
        temporal_params = list(model.temporal_processor.parameters())
        if temporal_params:
            param_groups.append({
                'params': temporal_params,
                'lr': base_lr * 0.1,
                'name': 'TemporalProcessor'
            })
        
        pose_params = list(model.pose_regressor.parameters())
        if pose_params:
            param_groups.append({
                'params': pose_params,
                'lr': base_lr,
                'name': 'PoseRegressor'
            })
        
        for group in param_groups:
            if group['params']:
                logger.info(f"  {group['name']}: {len(group['params'])} parameters, LR={group['lr']}")
        
        optimizer = optim.Adam(
            [g for g in param_groups if g['params']],
            lr=base_lr,
            weight_decay=1e-4
        )
        
        return optimizer
    
    def load_data(self) -> Tuple[DataLoader, DataLoader]:
        """Upload a dataset."""
        logger.info(f"\nUploading a dataset from {self.config['dataset_dir']}")
        
        dataset = CarlaDataset(self.config['dataset_dir'])
        
        if len(dataset) == 0:
            logger.error("The dataset is empty! Check the folder and file structure.")
            raise RuntimeError("Датасет пуст")
        
        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        
        train_data, val_data = torch.utils.data.random_split(dataset, [train_size, val_size])
        
        train_loader = DataLoader(
            train_data,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=0,
            pin_memory=True
        )
        val_loader = DataLoader(
            val_data,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )
        
        logger.info(f"  Train: {len(train_data)} samples")
        logger.info(f"  Val: {len(val_data)} samples")
        
        return train_loader, val_loader
    
    def train_epoch(self, model: nn.Module, train_loader: DataLoader,
                   optimizer: optim.Optimizer, criterion: nn.Module) -> float:
        """Teach one epoch."""
        model.train()
        total_loss = 0.0
        
        pbar = tqdm(train_loader, desc="Training", ncols=100)
        
        for batch in pbar:
            image1 = batch['image1'].to(self.device)
            image2 = batch['image2'].to(self.device)
            pose_gt = batch['pose_gt'].to(self.device)
            
            pose_pred = model(image1, image2)
            
            loss = criterion(pose_pred, pose_gt)
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            pbar.set_postfix({'loss': f'{loss.item():.6f}'})
        
        avg_loss = total_loss / len(train_loader)
        return avg_loss
    
    def validate(self, model: nn.Module, val_loader: DataLoader,
                criterion: nn.Module) -> Tuple[float, float]:
        model.eval()
        total_loss = 0.0
        total_mae = 0.0
        
        with torch.no_grad():
            pbar = tqdm(val_loader, desc="Validation", ncols=100)
            
            for batch in pbar:
                image1 = batch['image1'].to(self.device)
                image2 = batch['image2'].to(self.device)
                pose_gt = batch['pose_gt'].to(self.device)
                
                pose_pred = model(image1, image2)
                loss = criterion(pose_pred, pose_gt)
            
                mae = torch.mean(torch.abs(pose_pred[:, :3] - pose_gt[:, :3]))
                
                total_loss += loss.item()
                total_mae += mae.item()
        
        avg_loss = total_loss / len(val_loader)
        avg_mae = total_mae / len(val_loader)
        
        return avg_loss, avg_mae
    
    def finetune(self):
        """The main function of fine-tuning."""
        logger.info("\n" + "=" * 100)
        logger.info("FINE-TUNING DeepVO 2024")
        logger.info("=" * 100)
        
        model = self.load_checkpoint(self.config['checkpoint'])
        
        if self.config['freeze_backbone']:
            self.freeze_backbone(model)
        
        try:
            train_loader, val_loader = self.load_data()
        except Exception as e:
            logger.error(f"Error when uploading data: {e}")
            return
        
        if self.config['discriminative']:
            optimizer = self.create_discriminative_optimizer(model, self.config['learning_rate'])
        else:
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            logger.info(f"\nMore common Fine-tuning с LR={self.config['learning_rate']}")
            logger.info(f"Trainable parameters: {sum(p.numel() for p in trainable_params):,}")
            
            optimizer = optim.Adam(
                trainable_params,
                lr=self.config['learning_rate'],
                weight_decay=1e-4
            )
        
        criterion = nn.MSELoss()
        
        scheduler = optim.lr_scheduler.StepLR(
            optimizer,
            step_size=max(1, self.config['epochs'] // 3),
            gamma=0.5
        )
        
        best_val_loss = float('inf')
        patience = 5
        patience_counter = 0
        
        logger.info(f"\n The beginning of fine tuning on{self.config['epochs']} epochs\n")
        
        for epoch in range(self.config['epochs']):
            train_loss = self.train_epoch(model, train_loader, optimizer, criterion)
            val_loss, val_mae = self.validate(model, val_loader, criterion)
            
            logger.info(
                f"Epoch {epoch+1:3d}/{self.config['epochs']} | "
                f"Train Loss: {train_loss:.6f} | "
                f"Val Loss: {val_loss:.6f} | "
                f"Val MAE: {val_mae:.6f} m"
            )
            
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['val_mae'].append(val_mae)
            
            scheduler.step()
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                
                checkpoint_name = f"deepvo_best.pth"
                checkpoint_path = Path('checkpoints') / checkpoint_name
                torch.save(model.state_dict(), checkpoint_path)
                logger.info(f"The best model is saved: {checkpoint_path}")
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                logger.info(f"\nEarly stopping after {epoch+1}")
                break
        
        logger.info("\n" + "=" * 80)
        logger.info("Fine-tuning is completed!")
        logger.info("=" * 80)


def main():
    parser = argparse.ArgumentParser(
        description='Fine-tuning for DeepVO 2024',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument('--checkpoint', type=str, 
                       default='checkpoints/deepvo_2024.pth',
                       help='The path to the checkpoint of the model')
    parser.add_argument('--dataset-dir', type=str,
                       default=r'E:\CARLA_DATASET',
                       help='Dataset folder for further training')
    parser.add_argument('--epochs', type=int, default=20,
                       help='The number of epochs (by default: 20)')
    parser.add_argument('--batch-size', type=int, default=8,
                       help='Batch size (default: 8)')
    parser.add_argument('--lr', type=float, default=1e-4,
                       help='Learning rate (by default: 1e-4)')
    parser.add_argument('--freeze-backbone', action='store_true',
                       help='Freeze Feature Extractor, Fusion и Temporal слои')
    parser.add_argument('--discriminative', action='store_true',
                       help='Use discriminative learning rates')
    
    args = parser.parse_args()
    
    config = {
        'checkpoint': args.checkpoint,
        'dataset_dir': args.dataset_dir,
        'epochs': args.epochs,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'freeze_backbone': args.freeze_backbone,
        'discriminative': args.discriminative,
    }
    
    logger.info("\n" + "=" * 80)
    logger.info("CONFIGURATION FINE-TUNING")
    logger.info("=" * 80)
    logger.info(f"Checkpoint: {config['checkpoint']}")
    logger.info(f"Dataset: {config['dataset_dir']}")
    logger.info(f"Epochs: {config['epochs']}")
    logger.info(f"Batch Size: {config['batch_size']}")
    logger.info(f"Learning Rate: {config['learning_rate']}")
    logger.info(f"Freeze Backbone: {config['freeze_backbone']}")
    logger.info(f"Discriminative: {config['discriminative']}")
    
    tuner = DeepVOFineTuner(config)
    tuner.finetune()


if __name__ == '__main__':
    main()
