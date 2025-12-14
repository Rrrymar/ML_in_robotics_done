"""
raft_augmented_town01.py

Обработка видео датасета TOWN01 из CARLA с аугментацией для fine-tuning RAFT.
Специализировано ТОЛЬКО для TOWN01 (50 видео по 200 кадров).

ПУТИ:
  Входные: E:\CARLA_DATASET\TOWN01\
  Выходные: E:\CARLA_DATASET\TOWN01_augmented\
"""

import os
import sys
import cv2
import numpy as np
import random
import logging
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass
import time
from tqdm import tqdm
import json
import shutil
import pickle


def setup_logger(name: str, log_file: str = "raft_augmented_dataset_TOWN01.log") -> logging.Logger:
    """Создать логгер с выводом в консоль и файл."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.DEBUG)
    
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    console_handler.setFormatter(console_format)
    
    file_handler = logging.FileHandler(log_file, mode='w', encoding='utf-8')
    file_handler.setLevel(logging.DEBUG)
    file_format = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s'
    )
    file_handler.setFormatter(file_format)
    
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)
    
    return logger

logger = setup_logger("RAFT_Augmented_Town01")


@dataclass
class Config:
    """Конфигурация для обработки TOWN01."""
    
    root_dataset: str = r"E:\CARLA_DATASET\TOWN01"
    output_dir: str = r"E:\CARLA_DATASET\TOWN01_augmented"
    town: str = "TOWN01"
    expected_videos: int = 50
    frames_per_video: int = 200
    expected_frame_pairs: int = 199
    augment_prob: float = 0.8
    num_augmented_versions: int = 3
    video_format: str = "mp4"
    height: int = 480
    width: int = 640
    channels: int = 3
    brightness_delta: float = 0.3
    contrast_delta: float = 0.3
    saturation_delta: float = 0.3
    hue_delta: int = 20
    blur_kernels: List[int] = None
    gaussian_noise_std: float = 0.02
    rotation_angle: float = 5.0
    
    def __post_init__(self):
        if self.blur_kernels is None:
            self.blur_kernels = [3, 5, 7]

config = Config()


class OpticalFlowAugmentation:
    """7 методов аугментации для пар кадров."""
    
    def __init__(self, config: Config):
        self.config = config
        self.augmentations = [
            'brightness', 'contrast', 'saturation', 'hue',
            'blur', 'noise', 'rotation'
        ]
        logger.info(f"OpticalFlowAugmentation инициализирована с {len(self.augmentations)} методами")
    
    def apply_same_augmentation(
        self, 
        img1: np.ndarray, 
        img2: np.ndarray,
        apply_prob: float = 0.8
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Выбрать ОДНУ случайную аугментацию и применить к обоим кадрам."""
        if random.random() > apply_prob:
            return img1, img2
        
        aug_name = random.choice(self.augmentations)
        
        if aug_name == 'brightness':
            return self.brightness_aug(img1, img2)
        elif aug_name == 'contrast':
            return self.contrast_aug(img1, img2)
        elif aug_name == 'saturation':
            return self.saturation_aug(img1, img2)
        elif aug_name == 'hue':
            return self.hue_aug(img1, img2)
        elif aug_name == 'blur':
            return self.blur_aug(img1, img2)
        elif aug_name == 'noise':
            return self.gaussian_noise(img1, img2)
        elif aug_name == 'rotation':
            return self.rotation_aug(img1, img2)
    
    def brightness_aug(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Яркость: I' = I × α, α ∈ [0.7, 1.3]"""
        alpha = np.random.uniform(1 - self.config.brightness_delta, 1 + self.config.brightness_delta)
        img1_aug = np.clip(img1 * alpha, 0, 1)
        img2_aug = np.clip(img2 * alpha, 0, 1)
        return img1_aug, img2_aug
    
    def contrast_aug(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Контраст: I' = μ + α(I - μ)"""
        alpha = np.random.uniform(1 - self.config.contrast_delta, 1 + self.config.contrast_delta)
        mu1 = np.mean(img1)
        img1_aug = np.clip(mu1 + alpha * (img1 - mu1), 0, 1)
        mu2 = np.mean(img2)
        img2_aug = np.clip(mu2 + alpha * (img2 - mu2), 0, 1)
        return img1_aug, img2_aug
    
    def saturation_aug(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Насыщенность в HSV: S' = S × α"""
        alpha = np.random.uniform(1 - self.config.saturation_delta, 1 + self.config.saturation_delta)
        img1_hsv = cv2.cvtColor((img1 * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32) / 255
        img2_hsv = cv2.cvtColor((img2 * 255).astype(np.uint8), cv2.COLOR_RGB2HSV).astype(np.float32) / 255
        img1_hsv[:, :, 1] = np.clip(img1_hsv[:, :, 1] * alpha, 0, 1)
        img2_hsv[:, :, 1] = np.clip(img2_hsv[:, :, 1] * alpha, 0, 1)
        img1_aug = cv2.cvtColor((img1_hsv * 255).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255
        img2_aug = cv2.cvtColor((img2_hsv * 255).astype(np.uint8), cv2.COLOR_HSV2RGB).astype(np.float32) / 255
        return img1_aug, img2_aug
    
    def hue_aug(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Оттенок: H' = (H + shift) % 180"""
        shift = np.random.randint(-self.config.hue_delta, self.config.hue_delta + 1)
        img1_hsv = cv2.cvtColor((img1 * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        img2_hsv = cv2.cvtColor((img2 * 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        img1_hsv[:, :, 0] = (img1_hsv[:, :, 0] + shift) % 180
        img2_hsv[:, :, 0] = (img2_hsv[:, :, 0] + shift) % 180
        img1_aug = cv2.cvtColor(img1_hsv, cv2.COLOR_HSV2RGB).astype(np.float32) / 255
        img2_aug = cv2.cvtColor(img2_hsv, cv2.COLOR_HSV2RGB).astype(np.float32) / 255
        return img1_aug, img2_aug
    
    def blur_aug(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Размытие: GaussianBlur(I, kernel)"""
        kernel_size = random.choice(self.config.blur_kernels)
        img1_uint8 = (img1 * 255).astype(np.uint8)
        img2_uint8 = (img2 * 255).astype(np.uint8)
        img1_aug = cv2.GaussianBlur(img1_uint8, (kernel_size, kernel_size), 0).astype(np.float32) / 255
        img2_aug = cv2.GaussianBlur(img2_uint8, (kernel_size, kernel_size), 0).astype(np.float32) / 255
        return img1_aug, img2_aug
    
    def gaussian_noise(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Гаусс шум: I' = I + N(0, σ)"""
        noise1 = np.random.normal(0, self.config.gaussian_noise_std, img1.shape)
        noise2 = np.random.normal(0, self.config.gaussian_noise_std, img2.shape)
        img1_aug = np.clip(img1 + noise1, 0, 1)
        img2_aug = np.clip(img2 + noise2, 0, 1)
        return img1_aug, img2_aug
    
    def rotation_aug(self, img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Поворот: I' = rotate(I, θ)"""
        angle = np.random.uniform(-self.config.rotation_angle, self.config.rotation_angle)
        h, w = img1.shape[:2]
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img1_uint8 = (img1 * 255).astype(np.uint8)
        img2_uint8 = (img2 * 255).astype(np.uint8)
        img1_aug = cv2.warpAffine(img1_uint8, M, (w, h)).astype(np.float32) / 255
        img2_aug = cv2.warpAffine(img2_uint8, M, (w, h)).astype(np.float32) / 255
        return img1_aug, img2_aug


class CarlaOpticalFlowDatasetTown01:
    """Управление TOWN01 датасетом для RAFT fine-tuning."""
    
    def __init__(self, config: Config):
        self.config = config
        self.augmentor = OpticalFlowAugmentation(config)
        self.root_dataset = Path(config.root_dataset)
        self.output_dir = Path(config.output_dir)
        
        if not self.root_dataset.exists():
            raise FileNotFoundError(f"Датасет TOWN01 не найден: {self.root_dataset}")
        
        self.output_dir.mkdir(parents=True, exist_ok=True)
        logger.info(f"CarlaOpticalFlowDatasetTown01 инициализирована")
        logger.info(f"Входные данные: {self.root_dataset}")
        logger.info(f"Выходные данные: {self.output_dir}")
    
    def collect_videos(self) -> List[Path]:
        """Найти все видео в TOWN01."""
        videos = sorted(list(self.root_dataset.glob("video_*")))
        logger.info(f"Найдено видео в TOWN01: {len(videos)}")
        return videos
    
    def load_video_frames(self, video_dir: Path) -> np.ndarray:
        """Загрузить все кадры из RGB.mp4 видео."""
        video_path = video_dir / f"rgb.{self.config.video_format}"
        
        if not video_path.exists():
            raise FileNotFoundError(f"Видео не найдено: {video_path}")
        
        cap = cv2.VideoCapture(str(video_path))
        frames = []
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_float = frame_rgb.astype(np.float32) / 255.0
            frames.append(frame_float)
        
        cap.release()
        frames = np.array(frames, dtype=np.float32)
        return frames
    
    def save_frame_pair(
        self,
        frames: np.ndarray,
        output_dir: Path,
        version: str = "original",
        augmented: bool = False
    ) -> None:
        """Создать пары кадров и сохранить в NPZ."""
        output_dir.mkdir(parents=True, exist_ok=True)
        
        frame1_list = []
        frame2_list = []
        indices_list = []
        
        for i in range(len(frames) - 1):
            f1 = frames[i]
            f2 = frames[i + 1]
            
            if augmented:
                f1, f2 = self.augmentor.apply_same_augmentation(f1, f2, apply_prob=self.config.augment_prob)
            
            frame1_list.append(f1)
            frame2_list.append(f2)
            indices_list.append(i)
        
        filename = f"{version}_frames.npz"
        filepath = output_dir / filename
        
        np.savez_compressed(
            str(filepath),
            frame1=np.array(frame1_list, dtype=np.float32),
            frame2=np.array(frame2_list, dtype=np.float32),
            indices=np.array(indices_list, dtype=np.int64)
        )
    
    def process_town(self) -> dict:
        """Обработать все видео в 3."""
        stats = {
            'total_videos': 0,
            'successful_videos': 0,
            'failed_videos': 0,
            'total_pairs': 0,
            'total_time': 0
        }
        
        videos = self.collect_videos()
        
        for video_dir in tqdm(videos, desc="TOWN01 обработка", unit="видео"):
            start_time = time.time()
            
            try:
                frames = self.load_video_frames(video_dir)
                out_video_dir = self.output_dir / video_dir.name
                out_video_dir.mkdir(parents=True, exist_ok=True)
                
                self.save_frame_pair(frames, out_video_dir, version="original", augmented=False)
                
                for aug_idx in range(self.config.num_augmented_versions):
                    version_name = f"augmented_{aug_idx}"
                    self.save_frame_pair(frames, out_video_dir, version=version_name, augmented=True)
                
                metadata_src = video_dir / "metadata.json"
                if metadata_src.exists():
                    shutil.copy(metadata_src, out_video_dir / "metadata.json")
                
                ground_truth_src = video_dir / "ground_truth.pkl"
                if ground_truth_src.exists():
                    shutil.copy(ground_truth_src, out_video_dir / "ground_truth.pkl")
                
                elapsed = time.time() - start_time
                stats['total_videos'] += 1
                stats['successful_videos'] += 1
                stats['total_pairs'] += (len(frames) - 1) * (1 + self.config.num_augmented_versions)
                stats['total_time'] += elapsed
                
            except Exception as e:
                logger.error(f"Ошибка обработки {video_dir.name}: {e}")
                stats['total_videos'] += 1
                stats['failed_videos'] += 1
        
        return stats


def main():
    """Главная функция для обработки TOWN01."""
    
    logger.info("=" * 80)
    logger.info("RAFT Augmented Dataset - TOWN01 Only")
    logger.info("=" * 80)
    
    try:
        dataset = CarlaOpticalFlowDatasetTown01(config)
        logger.info("Начало обработки TOWN01...")
        start_time = time.time()
        
        stats = dataset.process_town()
        elapsed = time.time() - start_time
        
        logger.info("")
        logger.info("=" * 80)
        logger.info("РЕЗУЛЬТАТЫ ОБРАБОТКИ TOWN01:")
        logger.info("=" * 80)
        logger.info(f"Всего видео обработано: {stats['total_videos']}")
        logger.info(f"Успешно: {stats['successful_videos']}")
        logger.info(f"Ошибок: {stats['failed_videos']}")
        logger.info(f"Всего пар кадров: {stats['total_pairs']}")
        logger.info(f"Общее время: {elapsed / 60:.1f} минут")
        logger.info("")
        logger.info("✅ ОБРАБОТКА ЗАВЕРШЕНА!" if stats['successful_videos'] == config.expected_videos else "⚠️  Обработка с ошибками")
        
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
