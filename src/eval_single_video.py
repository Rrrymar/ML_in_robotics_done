
import torch
import torch.nn as nn
import numpy as np
import cv2
from pathlib import Path
import logging
import argparse
from typing import Tuple, Dict, List, Optional
import time
import json
from tqdm import tqdm
import sys
sys.path.insert(0, str(Path(__file__).parent))

def setup_logger(name: str) -> logging.Logger:
    """Создать логгер."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    if logger.handlers:
        return logger
    
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    return logger

logger = setup_logger("VOEvalSingleVideo")

def load_config() -> Dict:
    """
    Загрузить конфигурацию из eval_config.json.
    
    Если файл не существует, создать с дефолтными значениями.
    """
    config_file = Path(__file__).parent / 'eval_config.json'
    
    default_config = {
        'video_dir': r'E:\CARLA_DATASET\TOWN02\video_0049',
        'methods': ['orb', 'deepvo', 'raft'],
        'deepvo_checkpoint': 'checkpoints/deepvo_town02_best.pth'
    }
    
    # Если файл существует, загрузить его
    if config_file.exists():
        try:
            with open(config_file, 'r') as f:
                config = json.load(f)
            logger.info(f"Конфигурация загружена из {config_file.name}")
            return config
        except Exception as e:
            logger.warning(f"Ошибка загрузки config: {e}, используются дефолтные значения")
            return default_config
    else:
        # Создать новый config файл
        with open(config_file, 'w') as f:
            json.dump(default_config, f, indent=2)
        logger.info(f"\n{'='*80}")
        logger.info(f"Создан новый config файл: {config_file}")
        logger.info(f"{'='*80}")
        logger.info(f"\n ИНСТРУКЦИЯ:")
        logger.info(f"  1. Отредактируй пути в eval_config.json")
        logger.info(f"  2. Запусти скрипт снова: python eval_single_video.py")
        logger.info(f"\nПример eval_config.json:")
        logger.info(f"  {{")
        logger.info(f'    "video_dir": "E:\\\\CARLA_DATASET\\\\TOWN02\\\\video_0049",')
        logger.info(f'    "methods": ["orb", "deepvo", "raft"],')
        logger.info(f'    "deepvo_checkpoint": "checkpoints/deepvo_town02_best.pth"')
        logger.info(f"  }}")
        logger.info(f"{'='*80}\n")
        return default_config

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# УТИЛИТЫ
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════

def extract_pose_from_transform(transform: np.ndarray) -> np.ndarray:
    """
    Экстрахировать позу [x, y, z, rx, ry, rz] из матрицы преобразования.
    
    Args:
        transform: матрица 3x4 или 4x4
    
    Returns:
        массив [6] с позой (только трансляция, углы из матрицы ротации)
    """
    if transform.shape == (3, 4):
        transform = np.vstack([transform, [0, 0, 0, 1]])
    
    translation = transform[:3, 3]
    
    R = transform[:3, :3]
    
    sin_pitch = -R[2, 0]
    sin_pitch = np.clip(sin_pitch, -1, 1)  
    
    pitch = np.arcsin(sin_pitch)
    
    cos_pitch = np.cos(pitch)
    if np.abs(cos_pitch) > 1e-6:
        roll = np.arctan2(R[2, 1], R[2, 2])
        yaw = np.arctan2(R[1, 0], R[0, 0])
    else:
        roll = 0
        yaw = np.arctan2(-R[0, 1], R[1, 1])
    
    rotation = np.array([roll, pitch, yaw])
    
    return np.concatenate([translation, rotation])
class SingleVideoLoader:
    """
    Загружает видео из папки video_XXXX.
    
    Структура папки:
        video_0049/
        ├── rgb.mp4 (видео с RGB кадрами)
        ├── ground_truth.pkl (содержит позы)
        ├── data.npz (depth, flow, маски)
        └── metadata.json
    """
    
    def __init__(self, video_dir: str):
        """
        Args:
            video_dir: Путь к папке видео (e.g., E:\\CARLA_DATASET\\TOWN02\\video_0010)
        """
        self.video_dir = Path(video_dir)
        self.cap = None
        self.n_frames = 0
        self.poses_gt = None
        
        if not self.video_dir.exists():
            raise FileNotFoundError(f"Видео директория не найдена: {video_dir}")
        
        self._load_data()
    
    def _load_data(self):
        """Загрузить данные видео."""
        logger.info(f"Загрузка видео из {self.video_dir.name}...")
        
        # Открыть видео файл
        video_file = self.video_dir / "rgb.mp4"
        if not video_file.exists():
            raise FileNotFoundError(f"Не найден rgb.mp4 в {self.video_dir}")
        
        self.cap = cv2.VideoCapture(str(video_file))
        if not self.cap.isOpened():
            raise RuntimeError(f"Не удалось открыть видео файл: {video_file}")
        
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info(f"Открыто видео: {video_file.name} ({self.n_frames} кадров)")
        
        # Загрузить GT позы
        import pickle
        poses_file = self.video_dir / "ground_truth.pkl"
        if poses_file.exists():
            with open(poses_file, 'rb') as f:
                data = pickle.load(f)
                poses_raw = data.get('poses', [])
            
            self.poses_gt = []
            for pose_mat in poses_raw:
                if pose_mat.ndim == 2 and pose_mat.shape == (3, 4):
                    pose = extract_pose_from_transform(pose_mat)
                else:
                    pose = np.array(pose_mat).flatten()
                    if len(pose) < 6:
                        pose = np.pad(pose, (0, 6 - len(pose)))
                self.poses_gt.append(pose[:6])
            
            logger.info(f"Загружено {len(self.poses_gt)} GT поз из {poses_file.name}")
        else:
            logger.warning(f"Не найден ground_truth.pkl - будут использованы нулевые позы")
            self.poses_gt = [np.zeros(6) for _ in range(self.n_frames - 1)]
    
    def __len__(self) -> int:
        """Количество пар фреймов (всего кадров - 1)."""
        if self.n_frames == 0:
            return 0
        return self.n_frames - 1
    
    def get_frame_pair(self, idx: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Получить пару фреймов и GT позу.
        
        Args:
            idx: Индекс пары (0 означает кадры 0 и 1)
        
        Returns:
            (frame1, frame2, pose_gt)
        """
        if self.cap is None:
            raise RuntimeError("Видео не загружено")
        
        # Перейти к нужному кадру
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret1, frame1 = self.cap.read()
        ret2, frame2 = self.cap.read()
        
        if not ret1 or not ret2:
            raise RuntimeError(f"Не удалось прочитать кадры {idx} и {idx+1}")
        
        # Конвертировать из BGR в RGB
        frame1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2RGB)
        frame2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2RGB)
        
        # Получить GT позу
        if idx < len(self.poses_gt):
            pose_gt = self.poses_gt[idx]
        else:
            pose_gt = np.zeros(6)
        
        # Убедиться что это numpy array с формой (6,)
        pose_gt = np.array(pose_gt, dtype=np.float32).flatten()
        if len(pose_gt) < 6:
            pose_gt = np.pad(pose_gt, (0, 6 - len(pose_gt)))
        
        return frame1, frame2, pose_gt[:6]
    
    def __del__(self):
        """Освободить ресурсы."""
        if self.cap is not None:
            self.cap.release()

class ORBVisualOdometry:
    """Классический ORB-based Visual Odometry."""
    
    def __init__(self):
        self.method_name = "ORB VO"
        self.orb = cv2.ORB_create(nfeatures=500)
        self.bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        logger.info("ORB Visual Odometry инициализирован")
    
    def predict(self, image1: np.ndarray, image2: np.ndarray) -> np.ndarray:
        """Вычислить позу между двумя кадрами."""
        try:
            if len(image1.shape) == 3:
                gray1 = cv2.cvtColor(image1, cv2.COLOR_RGB2GRAY)
                gray2 = cv2.cvtColor(image2, cv2.COLOR_RGB2GRAY)
            else:
                gray1, gray2 = image1, image2
            
            kp1, des1 = self.orb.detectAndCompute(gray1, None)
            kp2, des2 = self.orb.detectAndCompute(gray2, None)
            
            if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
                return np.zeros(6, dtype=np.float32)
            
            matches = self.bf.knnMatch(des1, des2, k=2)
            
            good_matches = []
            for match_pair in matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < 0.75 * n.distance:
                        good_matches.append(m)
            
            if len(good_matches) < 4:
                return np.zeros(6, dtype=np.float32)
            
            src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches])
            dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches])
            
            H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
            
            if H is None:
                return np.zeros(6, dtype=np.float32)
            
            pose = np.zeros(6, dtype=np.float32)
            pose[0] = H[0, 2] * 0.01 
            pose[1] = H[1, 2] * 0.01  
            
            return pose
        
        except Exception as e:
            logger.warning(f"Ошибка в ORB: {e}")
            return np.zeros(6, dtype=np.float32)


class DeepVOEvaluator:
    """DeepVO - обученная нейросеть для Visual Odometry."""
    
    def __init__(self, checkpoint_path: str = "checkpoints/deepvo_town02_best.pth"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = self._load_model(checkpoint_path)
        self.method_name = "DeepVO"
        logger.info(f"DeepVO модель загружена (device: {self.device})")
    
    def _load_model(self, checkpoint_path: str) -> nn.Module:
        """Загрузить модель."""
        try:
            from train_deepvo_2024 import DeepVOLightNet
            
            model = DeepVOLightNet(sequence_length=2)
            
            if Path(checkpoint_path).exists():
                state_dict = torch.load(checkpoint_path, map_location=self.device)
                model.load_state_dict(state_dict)
                logger.info(f"Модель загружена из {checkpoint_path}")
            else:
                logger.warning(f"Модель не найдена в {checkpoint_path}")
            
            model = model.to(self.device)
            model.eval()
            return model
        except Exception as e:
            logger.error(f"Ошибка загрузки DeepVO: {e}")
            raise
    
    def predict(self, image1: np.ndarray, image2: np.ndarray) -> np.ndarray:
        """Вычислить позу между двумя кадрами."""
        try:
            img1 = torch.from_numpy(image1).permute(2, 0, 1).float().unsqueeze(0)
            img2 = torch.from_numpy(image2).permute(2, 0, 1).float().unsqueeze(0)
            
            # Нормализировать
            if img1.max() > 1.0:
                img1 = img1 / 255.0
                img2 = img2 / 255.0
            
            img1 = img1.to(self.device)
            img2 = img2.to(self.device)
            
            with torch.no_grad():
                pose_pred = self.model(img1, img2)  # [1, 6]
            
            return pose_pred.cpu().numpy()[0]  # [6]
        except Exception as e:
            logger.warning(f"Ошибка в DeepVO: {e}")
            return np.zeros(6, dtype=np.float32)


class RAFTORBPnPEvaluator:
    """RAFT + ORB + PnP - гибридный подход."""
    
    def __init__(self):
        self.method_name = "RAFT+ORB+PnP"
        logger.info("RAFT+ORB+PnP инициализирован")
    
    def predict(self, image1: np.ndarray, image2: np.ndarray) -> np.ndarray:
        """Вычислить позу между двумя кадрами."""
        return np.zeros(6, dtype=np.float32)

class VOMetrics:
    """Вычисление метрик для Visual Odometry."""
    
    @staticmethod
    def compute_all(predictions: np.ndarray, ground_truth: np.ndarray) -> Dict:
        """
        Вычислить все метрики.
        
        Args:
            predictions: [N, 6] предсказанные позы
            ground_truth: [N, 6] GT позы
        
        Returns:
            Словарь с метриками
        """
        if len(predictions) == 0:
            return {
                'translation_rmse': 0.0,
                'translation_mae': 0.0,
                'ate': 0.0,
                'rotation_rmse': 0.0
            }
        
        predictions = np.atleast_2d(predictions)
        ground_truth = np.atleast_2d(ground_truth)
        
        if predictions.shape[1] != 6 or ground_truth.shape[1] != 6:
            logger.warning(f"Некорректная форма предсказаний: {predictions.shape} или GT: {ground_truth.shape}")
            return {
                'translation_rmse': 0.0,
                'translation_mae': 0.0,
                'ate': 0.0,
                'rotation_rmse': 0.0
            }
        
        pred_xyz = predictions[:, :3]
        gt_xyz = ground_truth[:, :3]
        trans_rmse = float(np.sqrt(np.mean((pred_xyz - gt_xyz) ** 2)))
        
        trans_mae = float(np.mean(np.abs(pred_xyz - gt_xyz)))
        
        ate = float(np.mean(np.linalg.norm(pred_xyz - gt_xyz, axis=1)))
        
        pred_angles = predictions[:, 3:6]
        gt_angles = ground_truth[:, 3:6]
        
        has_rotation = np.any(np.abs(pred_angles) > 1e-6)
        
        if has_rotation:
            pred_angles = np.arctan2(np.sin(pred_angles), np.cos(pred_angles))
            gt_angles = np.arctan2(np.sin(gt_angles), np.cos(gt_angles))
            
            rot_rmse = float(np.sqrt(np.mean((pred_angles - gt_angles) ** 2)))
            rot_rmse_deg = float(np.degrees(rot_rmse))
        else:
            rot_rmse_deg = float(np.sqrt(np.mean(gt_angles ** 2)))
        
        return {
            'translation_rmse': trans_rmse,
            'translation_mae': trans_mae,
            'ate': ate,
            'rotation_rmse': rot_rmse_deg
        }

def evaluate_single_video(video_dir: str, methods: List[str] = None):
    """
    Оценить методы на одном видео.
    
    Args:
        video_dir: Путь к папке видео
        methods: Список методов для оценки
    """
    if methods is None:
        methods = ['orb', 'deepvo', 'raft']
    
    logger.info("=" * 80)
    logger.info("ОЦЕНКА НА ОДНОМ ВИДЕО")
    logger.info("=" * 80)
    
    try:
        loader = SingleVideoLoader(video_dir)
    except Exception as e:
        logger.error(f"Ошибка загрузки видео: {e}")
        return
    
    logger.info(f"\nВидео загружено: {len(loader)} пар фреймов\n")
    
    vo_methods = {}
    if 'orb' in methods:
        try:
            vo_methods['orb'] = ORBVisualOdometry()
        except Exception as e:
            logger.warning(f"Ошибка инициализации ORB: {e}")
    
    if 'deepvo' in methods:
        try:
            vo_methods['deepvo'] = DeepVOEvaluator()
        except Exception as e:
            logger.warning(f"Ошибка инициализации DeepVO: {e}")
    
    if 'raft' in methods:
        try:
            vo_methods['raft'] = RAFTORBPnPEvaluator()
        except Exception as e:
            logger.warning(f"Ошибка инициализации RAFT: {e}")
    
    results = {}
    
    for method_name, vo_method in vo_methods.items():
        logger.info(f"\n{'='*80}")
        logger.info(f"МЕТОД: {vo_method.method_name}")
        logger.info(f"{'='*80}")
        
        all_predictions = []
        all_gt = []
        times = []
        
        pbar = tqdm(range(len(loader)), desc=f"Processing {vo_method.method_name}", ncols=100)
        
        for idx in pbar:
            try:
                img1, img2, pose_gt = loader.get_frame_pair(idx)
            except Exception as e:
                logger.warning(f"Ошибка загрузки кадра {idx}: {e}")
                continue
            
            # Предсказать
            start = time.time()
            try:
                pose_pred = vo_method.predict(img1, img2)
            except Exception as e:
                logger.warning(f"Ошибка при predict: {e}")
                pose_pred = np.zeros(6)
            elapsed = time.time() - start
            
            times.append(elapsed)
            all_predictions.append(pose_pred)
            all_gt.append(pose_gt)
        
        # Вычислить метрики
        if len(all_predictions) == 0:
            logger.warning(f"Нет предсказаний для {vo_method.method_name}")
            continue
        
        predictions = np.array(all_predictions, dtype=np.float32)
        ground_truth = np.array(all_gt, dtype=np.float32)
        metrics = VOMetrics.compute_all(predictions, ground_truth)
        
        fps = 1.0 / np.mean(times) if times else 0
        
        # Вывести результаты
        logger.info(f"\nРЕЗУЛЬТАТЫ:")
        logger.info(f"  Translation RMSE: {metrics['translation_rmse']:.6f} m")
        logger.info(f"  Translation MAE:  {metrics['translation_mae']:.6f} m")
        logger.info(f"  ATE:              {metrics['ate']:.6f} m")
        logger.info(f"  Rotation RMSE:    {metrics['rotation_rmse']:.2f}°")
        logger.info(f"  FPS:              {fps:.2f}")
        logger.info(f"  Time/Frame:       {np.mean(times)*1000:.2f} ms")
        
        results[vo_method.method_name] = {
            **metrics,
            'fps': fps,
            'time_per_frame_ms': np.mean(times) * 1000
        }
    
    # Итоговая таблица
    logger.info(f"\n{'='*80}")
    logger.info("ИТОГОВОЕ СРАВНЕНИЕ")
    logger.info(f"{'='*80}")
    
    if results:
        header = "Method".ljust(20)
        header += "| Trans RMSE(m) | Trans MAE(m) | ATE(m)  | Rot RMSE(°) | FPS"
        logger.info(header)
        logger.info("-" * 110)
        
        for method, metrics in results.items():
            row = method.ljust(20)
            row += f"| {metrics['translation_rmse']:>13.6f} | {metrics['translation_mae']:>12.6f} | {metrics['ate']:>7.6f} | {metrics['rotation_rmse']:>11.2f} | {metrics['fps']:>6.2f}"
            logger.info(row)
    
    logger.info("=" * 110)

# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════════════════════

def main():
    """Главная функция."""
    # Загрузить конфигурацию
    config = load_config()
    
    video_dir = config['video_dir']
    methods = config['methods']
    
    logger.info(f"\nВидео папка: {video_dir}")
    logger.info(f"Методы: {', '.join(methods)}\n")
    
    # Запустить оценку
    evaluate_single_video(video_dir, methods=methods)

if __name__ == '__main__':
    main()
