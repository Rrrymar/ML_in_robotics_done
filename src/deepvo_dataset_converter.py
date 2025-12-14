"""
deepvo_dataset_converter.py

Конвертер RAFT датасетов (NPZ) → DeepVO Dataset
Совместим с обоими: TOWN02_minimal и TOWN02_augmented

ИСПОЛЬЗОВАНИЕ:
  from deepvo_dataset_converter import DeepVODatasetFromRaft
  
  # Загрузить минимальный датасет
  dataset = DeepVODatasetFromRaft("E:\\CARLA_DATASET\\TOWN02_minimal")
  print(f"Загружено {len(dataset)} пар кадров")
  
  # Или расширенный
  dataset_aug = DeepVODatasetFromRaft("E:\\CARLA_DATASET\\TOWN02_augmented", 
                                       use_augmented=True)
"""

import numpy as np
from pathlib import Path
import torch
from torch.utils.data import Dataset, DataLoader
import pickle
import logging
from typing import Tuple, Optional, Dict, List
from dataclasses import dataclass


def setup_logger(name: str) -> logging.Logger:
    """Создать логгер."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    
    logger.addHandler(handler)
    return logger

logger = setup_logger("DeepVO_Dataset_Converter")


@dataclass
class DeepVOSample:
    """Один сэмпл для DeepVO обучения."""
    image1: torch.Tensor       
    image2: torch.Tensor       
    pose_gt: torch.Tensor      
    flow: Optional[torch.Tensor] = None  


class DeepVODatasetFromRaft(Dataset):
    """
    Загрузить RAFT датасет (NPZ) для обучения DeepVO.
    
    Совместим с:
    - TOWN02_minimal: только frames.npz
    - TOWN02_augmented: все версии аугментации
    
    Автоматически:
    - Преобразует формат кадров: [N,H,W,3] → [H,W,3] → [3,H,W]
    - Загружает GT позы из ground_truth.pkl
    - Конвертирует позы в 6D формат (x,y,z,roll,pitch,yaw)
    """
    
    def __init__(
        self,
        dataset_dir: str,
        use_augmented: bool = False,
        load_flow: bool = False,
        normalize: bool = True
    ):
        """
        Args:
            dataset_dir: Путь к TOWN02_minimal или TOWN02_augmented
            use_augmented: Загружать ли все версии аугментации
            load_flow: Загружать ли optical flow (если есть)
            normalize: Нормализовать ли кадры [0,255]→[0,1]
        """
        self.dataset_dir = Path(dataset_dir)
        self.use_augmented = use_augmented
        self.load_flow = load_flow
        self.normalize = normalize
        
        self.data = []
        self.poses = {}
        
        logger.info(f"Инициализация DeepVO датасета из {dataset_dir}")
        logger.info(f"Использовать аугментацию: {use_augmented}")
        
        self._load_datasets()
        logger.info(f"Загружено {len(self.data)} пар кадров")
    
    def _load_datasets(self):
        """Загрузить все NPZ файлы из датасета."""
        video_dirs = sorted([d for d in self.dataset_dir.iterdir() if d.is_dir()])
        
        logger.info(f"Найдено видео: {len(video_dirs)}")
        
        for video_dir in video_dirs:
            # Загрузить GT позы
            pose_file = video_dir / "ground_truth.pkl"
            if pose_file.exists():
                with open(pose_file, 'rb') as f:
                    gt_data = pickle.load(f)
                    self.poses[video_dir.name] = gt_data.get('poses', [])
            
            # Загрузить NPZ файлы
            if self.use_augmented:
                npz_files = sorted(video_dir.glob("*frames.npz"))
            else:
                npz_files = [video_dir / "frames.npz"]
            
            for npz_file in npz_files:
                if not npz_file.exists():
                    logger.warning(f"NPZ файл не найден: {npz_file}")
                    continue
                
                try:
                    self._load_npz_file(npz_file, video_dir.name)
                except Exception as e:
                    logger.error(f"Ошибка загрузки {npz_file}: {e}")
    
    def _load_npz_file(self, npz_file: Path, video_name: str):
        """Загрузить один NPZ файл."""
        data = np.load(npz_file)
        frame1 = data['frame1']  # [N, H, W, 3]
        frame2 = data['frame2']  # [N, H, W, 3]
        
        gt_poses = self.poses.get(video_name, [])
        
        for idx in range(len(frame1)):
            f1 = torch.from_numpy(frame1[idx]).permute(2, 0, 1).float()
            f2 = torch.from_numpy(frame2[idx]).permute(2, 0, 1).float()
            
            if self.normalize:
                if f1.max() > 1.0:
                    f1 = f1 / 255.0
                    f2 = f2 / 255.0
            
            # Получить GT позу
            pose_6d = torch.zeros(6)
            if idx < len(gt_poses):
                pose_6d = self._extract_pose_6d(gt_poses[idx])
            
            self.data.append({
                'frame1': f1,
                'frame2': f2,
                'pose': pose_6d,
                'video': video_name,
                'npz_file': npz_file.name
            })
    
    def _extract_pose_6d(self, pose_matrix) -> torch.Tensor:
        """
        Извлечь 6D позу (x,y,z,roll,pitch,yaw) из 4×4 матрицы.
        
        Args:
            pose_matrix: 4×4 SE(3) матрица или список [x,y,z,r,p,y]
        
        Returns:
            torch.Tensor [6] - (x,y,z,roll,pitch,yaw)
        """
        if isinstance(pose_matrix, np.ndarray):
            if pose_matrix.shape == (4, 4):
                x, y, z = pose_matrix[0, 3], pose_matrix[1, 3], pose_matrix[2, 3]
                
                R = pose_matrix[:3, :3]
                roll = np.arctan2(R[2, 1], R[2, 2])
                pitch = np.arcsin(-R[2, 0])
                yaw = np.arctan2(R[1, 0], R[0, 0])
                
                return torch.tensor([x, y, z, roll, pitch, yaw], dtype=torch.float32)
            elif len(pose_matrix) == 6:
                return torch.tensor(pose_matrix, dtype=torch.float32)
        
        return torch.zeros(6, dtype=torch.float32)
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict:
        item = self.data[idx]
        
        return {
            'image1': item['frame1'],
            'image2': item['frame2'],
            'pose_gt': item['pose'],
            'video': item['video'],
            'npz_file': item['npz_file']
        }


class DeepVODataLoader:
    """Удобный wrapper для создания DataLoader для DeepVO."""
    
    @staticmethod
    def create_loaders(
        dataset_dir: str,
        batch_size: int = 1,
        val_split: float = 0.2,
        num_workers: int = 4,
        use_augmented: bool = False
    ) -> Tuple[DataLoader, DataLoader]:
        """
        Создать train и val DataLoaders.
        
        Args:
            dataset_dir: Путь к датасету
            batch_size: Размер батча
            val_split: Доля валидационных данных
            num_workers: Количество рабочих процессов
            use_augmented: Использовать ли аугментированные версии
        
        Returns:
            (train_loader, val_loader)
        """
        logger.info("Создание DataLoaders...")
        
        dataset = DeepVODatasetFromRaft(
            dataset_dir,
            use_augmented=use_augmented
        )
        
        train_size = int(len(dataset) * (1 - val_split))
        val_size = len(dataset) - train_size
        
        train_dataset, val_dataset = torch.utils.data.random_split(
            dataset,
            [train_size, val_size]
        )
        
        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True
        )
        
        logger.info(f"Train: {len(train_dataset)} | Val: {len(val_dataset)}")
        
        return train_loader, val_loader


def example_minimal_dataset():
    """Пример: загрузить минимальный датасет для DeepVO."""
    logger.info("\n" + "="*80)
    logger.info("ПРИМЕР 1: Минимальный датасет")
    logger.info("="*80)
    
    dataset = DeepVODatasetFromRaft(
        r"E:\CARLA_DATASET\TOWN02_minimal",
        use_augmented=False
    )
    
    print(f"\nДатасет загружен: {len(dataset)} пар кадров")
    
    sample = dataset[0]
    print(f"\nСэмпл #0:")
    print(f"  image1 shape: {sample['image1'].shape}")
    print(f"  image2 shape: {sample['image2'].shape}")
    print(f"  pose_gt: {sample['pose_gt']}")
    print(f"  video: {sample['video']}")


def example_augmented_dataset():
    """Пример: загрузить расширенный датасет для DeepVO."""
    logger.info("\n" + "="*80)
    logger.info("ПРИМЕР 2: Расширенный датасет")
    logger.info("="*80)
    
    dataset = DeepVODatasetFromRaft(
        r"E:\CARLA_DATASET\TOWN02_augmented",
        use_augmented=True  
    )
    
    print(f"\nДатасет загружен: {len(dataset)} пар кадров")
    
    print(f"\nПримеры из разных версий:")
    for i in [0, 5000, 15000, 25000]:
        if i < len(dataset):
            sample = dataset[i]
            print(f"  [{i}] {sample['npz_file']}")


def example_dataloader():
    """Пример: создать DataLoaders для обучения DeepVO."""
    logger.info("\n" + "="*80)
    logger.info("ПРИМЕР 3: Создание DataLoaders")
    logger.info("="*80)
    
    train_loader, val_loader = DeepVODataLoader.create_loaders(
        r"E:\CARLA_DATASET\TOWN02_minimal",
        batch_size=1,
        val_split=0.2,
        num_workers=0,  
        use_augmented=False
    )
    
    print(f"\nTrain DataLoader: {len(train_loader)} батчей")
    print(f"Val DataLoader: {len(val_loader)} батчей")
    
    batch = next(iter(train_loader))
    print(f"\nБатч из train_loader:")
    print(f"  image1 shape: {batch['image1'].shape}")
    print(f"  image2 shape: {batch['image2'].shape}")
    print(f"  pose_gt shape: {batch['pose_gt'].shape}")


def main():
    """Главная функция для демонстрации."""
    
    print("\n Все примеры готовы к использованию!")


if __name__ == "__main__":
    main()
