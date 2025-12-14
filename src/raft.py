"""
finetune_raft_minimal_town02.py

Fine-tuning RAFT на TOWN02 без аугментации.
Быстрое обучение на чистых данных.

ПУТИ:
  Входные: E:\CARLA_DATASET\TOWN02_minimal\
  Выходные: checkpoints\
  
ПАРАМЕТРЫ:
  Эпохи: 200 (вместо 150)
  Batch size: 2 (вместо 4)
  Время: ~2-3 часа
"""

import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np
import logging
import time
from dataclasses import dataclass
from typing import Tuple, List
import csv
from tqdm import tqdm


def setup_logger(name: str, log_file: str = "finetune_raft_minimal_town02.log") -> logging.Logger:
    """Создать логгер."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
    console_handler.setFormatter(console_format)
    
    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter('%(asctime)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s')
    file_handler.setFormatter(file_format)
    
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    return logger

logger = setup_logger("RAFT_FineTune_Minimal_Town02")


@dataclass
class TrainingConfig:
    """Конфигурация для fine-tuning."""
    
    dataset_dir: str = r"E:\CARLA_DATASET\TOWN02_minimal"
    checkpoint_dir: str = "checkpoints"
    results_dir: str = "results"
    num_epochs: int = 200
    batch_size: int = 2
    val_split: float = 0.2
    num_workers: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    use_cosine_annealing: bool = True
    T_max: int = 200

config = TrainingConfig()


class OpticalFlowDataset(Dataset):
    """Dataset для загрузки пар кадров из NPZ."""
    
    def __init__(self, npz_files: List[Path]):
        self.data = []
        
        logger.info(f"Загрузка {len(npz_files)} файлов...")
        for npz_file in tqdm(npz_files, desc="Загрузка"):
            try:
                data = np.load(npz_file)
                frame1 = data['frame1']
                frame2 = data['frame2']
                
                for i in range(len(frame1)):
                    self.data.append({
                        'frame1': frame1[i],
                        'frame2': frame2[i]
                    })
            except Exception as e:
                logger.warning(f"Ошибка {npz_file}: {e}")
        
        logger.info(f"Загружено {len(self.data)} пар кадров")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        frame1 = torch.from_numpy(item['frame1']).permute(2, 0, 1)
        frame2 = torch.from_numpy(item['frame2']).permute(2, 0, 1)
        return frame1, frame2


class OpticalFlowLoss(nn.Module):
    """Loss функция для обучения."""
    
    def __init__(self):
        super().__init__()
        self.l1_loss = nn.L1Loss()
    
    def forward(self, image1: torch.Tensor, image2: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
        # Photometric loss
        loss = self.l1_loss(image1, image2)
        
        # Smoothness loss
        if flow.shape[2] > 1 and flow.shape[3] > 1:
            dflow_dx = torch.abs(flow[:, :, :, :-1] - flow[:, :, :, 1:])
            dflow_dy = torch.abs(flow[:, :, :-1, :] - flow[:, :, 1:, :])
            loss += 0.1 * (dflow_dx.mean() + dflow_dy.mean())
        
        return loss


class RAFTFineTuner:
    """Fine-tuning RAFT на TOWN02."""
    
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        Path(config.checkpoint_dir).mkdir(parents=True, exist_ok=True)
        Path(config.results_dir).mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Device: {self.device}")
        if torch.cuda.is_available():
            logger.info(f"GPU: {torch.cuda.get_device_name(0)}")
    
    def load_data(self) -> Tuple[DataLoader, DataLoader]:
        """Загрузить датасет."""
        dataset_dir = Path(self.config.dataset_dir)
        npz_files = sorted(list(dataset_dir.glob("*/frames.npz")))
        
        logger.info(f"Найдено {len(npz_files)} файлов")
        if len(npz_files) == 0:
            raise FileNotFoundError(f"NPZ файлы не найдены в {dataset_dir}")
        
        dataset = OpticalFlowDataset(npz_files)
        train_size = int(len(dataset) * (1 - self.config.val_split))
        val_size = len(dataset) - train_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_dataset, batch_size=self.config.batch_size, shuffle=True,
                                 num_workers=self.config.num_workers, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=self.config.batch_size, shuffle=False,
                               num_workers=self.config.num_workers, pin_memory=True)
        
        logger.info(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")
        
        return train_loader, val_loader
    
    def create_raft_model(self):
        """Создать простую RAFT модель."""
        logger.info("Создание RAFT модели...")
        
        class SimpleRAFT(nn.Module):
            def __init__(self):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Conv2d(6, 64, 7, 2, 3),
                    nn.ReLU(),
                    nn.Conv2d(64, 128, 5, 2, 2),
                    nn.ReLU(),
                    nn.Conv2d(128, 256, 3, 2, 1),
                    nn.ReLU()
                )
                self.decoder = nn.Sequential(
                    nn.ConvTranspose2d(256, 128, 4, 2, 1),
                    nn.ReLU(),
                    nn.ConvTranspose2d(128, 64, 4, 2, 1),
                    nn.ReLU(),
                    nn.ConvTranspose2d(64, 2, 4, 2, 1)
                )
            
            def forward(self, image1, image2):
                x = torch.cat([image1, image2], dim=1)
                x = self.encoder(x)
                flow = self.decoder(x)
                return flow
        
        return SimpleRAFT()
    
    def train_epoch(self, model, train_loader, optimizer, criterion):
        """Обучение на одной эпохе."""
        model.train()
        total_loss = 0
        
        for image1, image2 in tqdm(train_loader, desc="Обучение", unit="batch"):
            image1 = image1.to(self.device)
            image2 = image2.to(self.device)
            
            optimizer.zero_grad()
            flow = model(image1, image2)
            loss = criterion(image1, image2, flow)
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    def validate(self, model, val_loader):
        """Валидация."""
        model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for image1, image2 in tqdm(val_loader, desc="Валидация", unit="batch"):
                image1 = image1.to(self.device)
                image2 = image2.to(self.device)
                flow = model(image1, image2)
                loss = torch.nn.functional.l1_loss(flow, torch.zeros_like(flow))
                total_loss += loss.item()
        
        return total_loss / len(val_loader)
    
    def run(self):
        """Главный цикл обучения."""
        logger.info("=" * 80)
        logger.info("RAFT Fine-tuning on TOWN02 (Minimal, без аугментации)")
        logger.info("=" * 80)
        logger.info(f"Параметры:")
        logger.info(f"  Эпохи: {self.config.num_epochs}")
        logger.info(f"  Batch size: {self.config.batch_size}")
        logger.info(f"  Learning rate: {self.config.learning_rate}")
        logger.info(f"  Val split: {self.config.val_split}")
        logger.info("")
        
        train_loader, val_loader = self.load_data()
        model = self.create_raft_model()
        model = model.to(self.device)
        
        optimizer = optim.Adam(model.parameters(), lr=self.config.learning_rate, 
                              weight_decay=self.config.weight_decay)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.config.T_max)
        criterion = OpticalFlowLoss().to(self.device)
        
        log_file = Path(self.config.results_dir) / "training_log.csv"
        csv_file = open(log_file, 'w', newline='')
        csv_writer = csv.DictWriter(csv_file, fieldnames=['epoch', 'train_loss', 'val_loss', 'lr', 'time'])
        csv_writer.writeheader()
        
        best_val_loss = float('inf')
        
        for epoch in range(1, self.config.num_epochs + 1):
            epoch_start = time.time()
            train_loss = self.train_epoch(model, train_loader, optimizer, criterion)
            val_loss = self.validate(model, val_loader)
            scheduler.step()
            
            epoch_time = time.time() - epoch_start
            lr = optimizer.param_groups[0]['lr']
            
            csv_writer.writerow({
                'epoch': epoch,
                'train_loss': f'{train_loss:.6f}',
                'val_loss': f'{val_loss:.6f}',
                'lr': f'{lr:.2e}',
                'time': f'{epoch_time:.1f}'
            })
            csv_file.flush()
            
            logger.info(f"Epoch {epoch}/{self.config.num_epochs} | "
                       f"Train: {train_loss:.6f} | Val: {val_loss:.6f} | "
                       f"LR: {lr:.2e} | Time: {epoch_time:.1f}s")
            
            # Сохранять каждые 20 эпох
            if epoch % 20 == 0:
                ckpt = Path(self.config.checkpoint_dir) / f"raft_minimal_epoch_{epoch:03d}.pth"
                torch.save(model.state_dict(), ckpt)
            
            # Сохранять лучшую модель
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_path = Path(self.config.checkpoint_dir) / "raft_minimal_best.pth"
                torch.save(model.state_dict(), best_path)
                logger.info(f"  ✓ Лучшая модель сохранена (val_loss: {val_loss:.6f})")
        
        csv_file.close()
        logger.info("")
        logger.info("=" * 80)
        logger.info("✅ ОБУЧЕНИЕ ЗАВЕРШЕНО!")
        logger.info("=" * 80)


def main():
    try:
        finetuner = RAFTFineTuner(config)
        finetuner.run()
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
