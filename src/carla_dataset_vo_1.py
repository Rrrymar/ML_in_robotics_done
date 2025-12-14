"""

CARLA DATASET GENERATOR - Visual Odometry Edition

==================================================

Генератор видеоданных из CARLA симулятора.

"""

import carla
import cv2
import numpy as np
import logging
from typing import Optional, Tuple, Dict, List
from pathlib import Path
import time
import json
import pickle
import socket

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def check_carla_ready(host: str = 'localhost', port: int = 2000, timeout: int = 30) -> bool:
    """
    Проверить, готов ли CARLA к подключению.
    
    Args:
        host: адрес CARLA
        port: порт CARLA
        timeout: максимальное время ожидания в секундах
        
    Returns:
        True если CARLA готов, False если нет
    """
    start_time = time.time()
    while time.time() - start_time < timeout:
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.settimeout(2)
            result = sock.connect_ex((host, port))
            sock.close()
            if result == 0:
                logger.info(f"[OK] CARLA готов на {host}:{port}")
                return True
            logger.info(f"Ожидание CARLA... ({int(time.time() - start_time)}/{timeout}s)")
            time.sleep(1)
        except Exception as e:
            logger.info(f"Ожидание CARLA... ({int(time.time() - start_time)}/{timeout}s)")
            time.sleep(1)
    
    logger.error(f"CARLA не готов после {timeout} секунд!")
    return False


class CARLADatasetVO:
    """Генератор видеоданных для Visual Odometry из CARLA."""

    def __init__(self, host: str = 'localhost', port: int = 2000,
                 image_width: int = 640, image_height: int = 480,
                 sync_mode: bool = True) -> None:
        """
        Подключиться к CARLA серверу.
        
        Args:
            host: адрес CARLA сервера
            port: порт CARLA сервера
            image_width: ширина изображения
            image_height: высота изображения
            sync_mode: синхронный или асинхронный режим
        """
        self.host = host
        self.port = port
        self.image_width = image_width
        self.image_height = image_height
        self.sync_mode = sync_mode
        self.frame_count = 0

        # Проверить готовность CARLA
        logger.info(f"Проверка готовности CARLA на {host}:{port}...")
        if not check_carla_ready(host, port, timeout=30):
            raise RuntimeError(
                f"CARLA не запущен или не доступен на {host}:{port}\n"
                f"Запустите: \"C:\\CarlaSim\\CarlaUE4.exe\""
            )

        # Подключение к CARLA
        try:
            logger.info(f"Подключение к CARLA на {host}:{port}...")
            self.client = carla.Client(host, port)
            self.client.set_timeout(20.0)  # Увеличить timeout
            logger.info("[OK] Клиент создан")
        except Exception as e:
            logger.error(f"Ошибка создания клиента: {e}")
            raise

        try:
            logger.info("Получение мира...")
            self.world = self.client.get_world()
            logger.info("[OK] Мир получен")
        except Exception as e:
            logger.error(f"Ошибка получения мира: {e}")
            raise

        try:
            logger.info("Получение карты...")
            self.map = self.world.get_map()
            logger.info("[OK] Карта получена")
        except Exception as e:
            logger.error(f"Ошибка получения карты: {e}")
            raise

        # Матрица калибровки камеры (для стандартной HD камеры)
        # fx = fy = f (фокусное расстояние в пиксельях)
        # Для 90° FOV: f = width / (2 * tan(45°))
        fx = fy = self.image_width / (2 * np.tan(np.radians(90 / 2)))
        self.camera_matrix = np.array([
            [fx, 0, self.image_width / 2],
            [0, fy, self.image_height / 2],
            [0, 0, 1]
        ], dtype=np.float32)
        self.dist_coeffs = np.zeros(5, dtype=np.float32)
        logger.info(f"Калибровка: fx={fx:.2f}, fy={fy:.2f}")

        # Установить синхронный режим для воспроизводимости
        if sync_mode:
            try:
                logger.info("Установка синхронного режима...")
                settings = self.world.get_settings()
                settings.synchronous_mode = True
                settings.fixed_delta_seconds = 1.0 / 20  # 20 FPS
                self.world.apply_settings(settings)
                logger.info("[OK] Синхронный режим включен (20 FPS)")
            except Exception as e:
                logger.warning(f"Ошибка установки синхронного режима: {e}")

        # Список спавненных объектов
        self.actor_list = []
        self.sensors = {}
        self.sensor_data = {}

    def setup_vehicle_with_cameras(self, start_transform: Optional[carla.Transform] = None) -> carla.Vehicle:
        """
        Создать автомобиль и приставить камеры (RGB, Depth, OpticalFlow).
        
        Args:
            start_transform: начальное положение (опционально)
            
        Returns:
            Объект vehicle
        """
        # Выбрать точку спавна
        if start_transform is None:
            spawn_points = self.map.get_spawn_points()
            if len(spawn_points) > 0:
                start_transform = np.random.choice(spawn_points)

        # Создать автомобиль
        logger.info("Создание автомобиля...")
        blueprint_library = self.world.get_blueprint_library()
        vehicle_bp = blueprint_library.filter('vehicle.tesla.model3')[0]
        vehicle = self.world.spawn_actor(vehicle_bp, start_transform)
        self.actor_list.append(vehicle)
        logger.info(f"[OK] Автомобиль создан: {start_transform.location}")

        # Трансформ камеры (спереди, на уровне груди)
        camera_transform = carla.Transform(carla.Location(x=0.5, z=1.2))

        # ===== RGB КАМЕРА =====
        logger.info("Установка RGB камеры...")
        rgb_bp = blueprint_library.find('sensor.camera.rgb')
        rgb_bp.set_attribute('image_size_x', str(self.image_width))
        rgb_bp.set_attribute('image_size_y', str(self.image_height))
        rgb_bp.set_attribute('fov', '90')
        rgb_camera = self.world.spawn_actor(rgb_bp, camera_transform, attach_to=vehicle)
        self.actor_list.append(rgb_camera)
        self.sensors['rgb'] = rgb_camera
        rgb_camera.listen(lambda img: self._on_rgb_frame(img))
        logger.info("[OK] RGB камера установлена")

        # ===== DEPTH КАМЕРА =====
        logger.info("Установка Depth камеры...")
        depth_bp = blueprint_library.find('sensor.camera.depth')
        depth_bp.set_attribute('image_size_x', str(self.image_width))
        depth_bp.set_attribute('image_size_y', str(self.image_height))
        depth_bp.set_attribute('fov', '90')
        depth_camera = self.world.spawn_actor(depth_bp, camera_transform, attach_to=vehicle)
        self.actor_list.append(depth_camera)
        self.sensors['depth'] = depth_camera
        depth_camera.listen(lambda img: self._on_depth_frame(img))
        logger.info("[OK] Depth камера установлена")

        # ===== OPTICAL FLOW КАМЕРА =====
        try:
            logger.info("Установка Optical Flow камеры...")
            flow_bp = blueprint_library.find('sensor.camera.optical_flow')
            flow_bp.set_attribute('image_size_x', str(self.image_width))
            flow_bp.set_attribute('image_size_y', str(self.image_height))
            flow_bp.set_attribute('fov', '90')
            flow_camera = self.world.spawn_actor(flow_bp, camera_transform, attach_to=vehicle)
            self.actor_list.append(flow_camera)
            self.sensors['flow'] = flow_camera
            flow_camera.listen(lambda img: self._on_flow_frame(img))
            logger.info("[OK] Optical Flow камера установлена")
        except:
            logger.warning("[!] Optical Flow камера не доступна (будет вычислен из RGB)")
            self.sensors['flow'] = None

        # ===== SEMANTIC SEGMENTATION (для маски динамики) =====
        try:
            logger.info("Установка Segmentation камеры...")
            seg_bp = blueprint_library.find('sensor.camera.semantic_segmentation')
            seg_bp.set_attribute('image_size_x', str(self.image_width))
            seg_bp.set_attribute('image_size_y', str(self.image_height))
            seg_bp.set_attribute('fov', '90')
            seg_camera = self.world.spawn_actor(seg_bp, camera_transform, attach_to=vehicle)
            self.actor_list.append(seg_camera)
            self.sensors['segmentation'] = seg_camera
            seg_camera.listen(lambda img: self._on_segmentation_frame(img))
            logger.info("[OK] Segmentation камера установлена")
        except:
            logger.warning("[!] Segmentation камера не доступна")
            self.sensors['segmentation'] = None

        return vehicle

    # ===== CALLBACKS =====

    def _on_rgb_frame(self, image: carla.Image) -> None:
        """Обработка RGB кадра. ИСПРАВЛЕНО: 4 канала (RGBA), не 8!"""
        try:
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            # Правильная форма: (height, width, 4) для RGBA
            array = np.reshape(array, (self.image_height, self.image_width, 4))
            # Убрать альфа-канал, оставить BGR
            array = array[:, :, :3]
            array = cv2.cvtColor(array, cv2.COLOR_RGB2BGR)
            self.sensor_data['rgb'] = array
        except Exception as e:
            logger.debug(f"Ошибка обработки RGB: {e}")

    def _on_depth_frame(self, image: carla.Image) -> None:
        """Обработка Depth кадра. ИСПРАВЛЕНО: 4 канала (RGBA), не 8!"""
        try:
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            # Правильная форма: (height, width, 4) для RGBA
            array = np.reshape(array, (self.image_height, self.image_width, 4))
            # Конвертировать в глубину (первые 3 канала содержат нормализованную глубину)
            array = array[:, :, :3].astype(np.float32) / 255.0
            array = array * 1000.0  # Умножить на максимальную глубину (1000 метров)
            self.sensor_data['depth'] = array
        except Exception as e:
            logger.debug(f"Ошибка обработки Depth: {e}")

    def _on_flow_frame(self, image: carla.Image) -> None:
        """Обработка Optical Flow кадра. ИСПРАВЛЕНО: 4 канала (RGBA), не 8!"""
        try:
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            # Правильная форма: (height, width, 4) для RGBA
            array = np.reshape(array, (self.image_height, self.image_width, 4))
            # R, G каналы содержат компоненты потока
            flow = array[:, :, :2].astype(np.float32)
            self.sensor_data['flow'] = flow
        except Exception as e:
            logger.debug(f"Ошибка обработки Flow: {e}")

    def _on_segmentation_frame(self, image: carla.Image) -> None:
        """Обработка Semantic Segmentation кадра. ИСПРАВЛЕНО: 4 канала (RGBA), не 8!"""
        try:
            array = np.frombuffer(image.raw_data, dtype=np.dtype("uint8"))
            # Правильная форма: (height, width, 4) для RGBA
            array = np.reshape(array, (self.image_height, self.image_width, 4))
            # Красный канал содержит ID класса
            labels = array[:, :, 2]  # Использовать третий канал как индекс
            self.sensor_data['segmentation'] = labels
        except Exception as e:
            logger.debug(f"Ошибка обработки Segmentation: {e}")

    # ===== ОСНОВНЫЕ МЕТОДЫ =====

    def compute_optical_flow_from_rgb(self, prev_frame: np.ndarray, curr_frame: np.ndarray) -> np.ndarray:
        """
        Вычислить оптический поток из двух RGB кадров.
        
        Args:
            prev_frame: предыдущий кадр (BGR)
            curr_frame: текущий кадр (BGR)
            
        Returns:
            Оптический поток (H, W, 2) формата [u, v]
        """
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)

        # Использовать Farneback алгоритм
        flow = cv2.calcOpticalFlowFarneback(
            prev_gray, curr_gray,
            None,  # pFlow
            0.5,   # pyr_scale
            3,     # levels
            15,    # winsize
            3,     # iterations
            5,     # poly_n
            1.2,   # poly_sigma
            0      # flags
        )
        return flow

    def get_dynamic_mask(self, optical_flow: np.ndarray, threshold: float = 1.0) -> np.ndarray:
        """
        Получить маску динамических объектов из оптического потока.
        
        Args:
            optical_flow: оптический поток (H, W, 2)
            threshold: порог для детекции динамики (пиксели)
            
        Returns:
            Бинарная маска (H, W), 1 = динамика, 0 = статика
        """
        # Вычислить величину потока
        magnitude = np.sqrt(optical_flow[..., 0]**2 + optical_flow[..., 1]**2)

        # Применить порог
        dynamic_mask = (magnitude > threshold).astype(np.uint8)

        # Морфологическая фильтрация для удаления шума
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        dynamic_mask = cv2.morphologyEx(dynamic_mask, cv2.MORPH_OPEN, kernel)
        dynamic_mask = cv2.morphologyEx(dynamic_mask, cv2.MORPH_CLOSE, kernel)

        return dynamic_mask

    def set_vehicle_autopilot(self, vehicle: carla.Vehicle, enabled: bool = True) -> None:
        """Включить/отключить автопилот."""
        vehicle.set_autopilot(enabled)
        logger.info(f"Автопилот: {'включен' if enabled else 'отключен'}")

    def spawn_dynamic_objects(self, n_vehicles: int = 10, n_pedestrians: int = 5, 
                             max_retries: int = 3) -> Dict:
        """
        Спавнить динамические объекты в сцене.
        
        Args:
            n_vehicles: количество машин
            n_pedestrians: количество пешеходов
            max_retries: максимальное количество попыток спавна при коллизии
            
        Returns:
            Словарь со списками объектов
        """
        blueprint_library = self.world.get_blueprint_library()
        spawn_points = self.map.get_spawn_points()

        vehicles = []
        pedestrians = []

        # Спавнить машины
        logger.info(f"Спавнение {n_vehicles} автомобилей...")
        vehicle_bps = blueprint_library.filter('vehicle.*')
        
        for i in range(min(n_vehicles, len(spawn_points))):
            for attempt in range(max_retries):
                try:
                    bp = np.random.choice(vehicle_bps)
                    spawn_point = spawn_points[np.random.randint(0, len(spawn_points))]
                    vehicle = self.world.spawn_actor(bp, spawn_point)
                    vehicle.set_autopilot(True)
                    self.actor_list.append(vehicle)
                    vehicles.append(vehicle)
                    break
                except RuntimeError as e:
                    if attempt < max_retries - 1:
                        continue
                    else:
                        break

        logger.info(f"[OK] Спавнено {len(vehicles)} автомобилей")

        # Спавнить пешеходов
        logger.info(f"Спавнение {n_pedestrians} пешеходов...")
        pedestrian_bps = blueprint_library.filter('walker.pedestrian.*')
        
        for i in range(min(n_pedestrians, len(spawn_points))):
            for attempt in range(max_retries):
                try:
                    bp = np.random.choice(pedestrian_bps)
                    spawn_point = spawn_points[np.random.randint(0, len(spawn_points))]
                    pedestrian = self.world.spawn_actor(bp, spawn_point)
                    self.actor_list.append(pedestrian)
                    pedestrians.append(pedestrian)
                    break
                except RuntimeError as e:
                    if attempt < max_retries - 1:
                        continue
                    else:
                        break

        logger.info(f"[OK] Спавнено {len(pedestrians)} пешеходов")

        return {'vehicles': vehicles, 'pedestrians': pedestrians}

    def get_vehicle_pose(self, vehicle: carla.Vehicle) -> np.ndarray:
        """
        Получить позу автомобиля в формате матрицы (4, 4).
        
        Args:
            vehicle: объект автомобиля
            
        Returns:
            Матрица трансформации T_world_cam (4, 4)
        """
        transform = vehicle.get_transform()

        # Углы Эйлера в градусах
        pitch = np.radians(transform.rotation.pitch)
        roll = np.radians(transform.rotation.roll)
        yaw = np.radians(transform.rotation.yaw)

        # Матрица поворота (ZYX порядок, как в CARLA)
        Rz = np.array([
            [np.cos(yaw), -np.sin(yaw), 0],
            [np.sin(yaw), np.cos(yaw), 0],
            [0, 0, 1]
        ])

        Ry = np.array([
            [np.cos(pitch), 0, np.sin(pitch)],
            [0, 1, 0],
            [-np.sin(pitch), 0, np.cos(pitch)]
        ])

        Rx = np.array([
            [1, 0, 0],
            [0, np.cos(roll), -np.sin(roll)],
            [0, np.sin(roll), np.cos(roll)]
        ])

        R = Rz @ Ry @ Rx

        # Матрица трансформации
        T = np.eye(4, dtype=np.float32)
        T[:3, :3] = R
        T[0, 3] = transform.location.x
        T[1, 3] = transform.location.y
        T[2, 3] = transform.location.z

        return T

    def collect_sequence(self, n_frames: int = 200,
                        output_dir: Optional[str] = None) -> Dict:
        """
        Собрать последовательность кадров с ground truth.
        
        ⚠️  КРИТИЧНО: все объекты удаляются в finally блоке!
        
        Args:
            n_frames: количество кадров
            output_dir: папка для сохранения (опционально)
            
        Returns:
            Словарь с датасетом
        """
        # Создать сцену
        logger.info("=" * 80)
        logger.info("ИНИЦИАЛИЗАЦИЯ СЦЕНЫ")
        logger.info("=" * 80)
        vehicle = self.setup_vehicle_with_cameras()
        self.spawn_dynamic_objects(n_vehicles=10, n_pedestrians=5)
        self.set_vehicle_autopilot(vehicle, enabled=True)

        # Пропустить кадры для инициализации
        logger.info("Инициализация сенсоров (10 кадров)...")
        for _ in range(10):
            self.world.tick()

        logger.info("=" * 80)
        logger.info(f"СБОР {n_frames} КАДРОВ")
        logger.info("=" * 80)

        # Хранилище данных
        rgb_frames = []
        depth_frames = []
        flow_frames = []
        dynamic_masks = []
        ground_truth_poses = []
        timestamps = []
        prev_rgb = None

        try:
            for frame_idx in range(n_frames):
                # Tick симуляции
                self.world.tick()

                # Получить RGB кадр
                if 'rgb' not in self.sensor_data:
                    continue

                rgb_frame = self.sensor_data['rgb'].copy()
                rgb_frames.append(rgb_frame)

                # Получить Depth кадр
                if 'depth' in self.sensor_data:
                    depth_frames.append(self.sensor_data['depth'].copy())

                # Получить/вычислить Optical Flow
                if prev_rgb is not None:
                    if 'flow' in self.sensor_data and self.sensor_data['flow'] is not None:
                        flow = self.sensor_data['flow'].copy()
                    else:
                        flow = self.compute_optical_flow_from_rgb(prev_rgb, rgb_frame)
                    flow_frames.append(flow)

                    # Получить маску динамики
                    dynamic_mask = self.get_dynamic_mask(flow, threshold=1.0)
                    dynamic_masks.append(dynamic_mask)

                # Получить Ground Truth позу
                pose = self.get_vehicle_pose(vehicle)
                ground_truth_poses.append(pose)

                # Timestamp
                timestamps.append(time.time())

                prev_rgb = rgb_frame.copy()

                if (frame_idx + 1) % 50 == 0:
                    logger.info(f" [PROGRESS] {frame_idx + 1}/{n_frames} кадров")

        finally:
            # ✅ КРИТИЧНО: очистить ВСЕ объекты перед выходом
            logger.info("Очистка объектов сцены...")
            self.cleanup()

        logger.info("=" * 80)
        logger.info(f"[OK] RGB кадры: {len(rgb_frames)}")
        logger.info(f"[OK] Depth кадры: {len(depth_frames)}")
        logger.info(f"[OK] Optical Flow: {len(flow_frames)}")
        logger.info(f"[OK] Маски динамики: {len(dynamic_masks)}")
        logger.info("=" * 80)

        # Сохранить если указана папка
        if output_dir:
            self._save_dataset(
                rgb_frames, depth_frames, flow_frames, dynamic_masks,
                ground_truth_poses, timestamps, output_dir
            )

        return {
            'rgb_frames': rgb_frames,
            'depth_frames': depth_frames,
            'flow_frames': flow_frames,
            'dynamic_masks': dynamic_masks,
            'ground_truth_poses': ground_truth_poses,
            'timestamps': timestamps,
            'camera_matrix': self.camera_matrix,
            'dist_coeffs': self.dist_coeffs
        }

    def _save_dataset(self, rgb_frames: List, depth_frames: List, flow_frames: List,
                      dynamic_masks: List, poses: List, timestamps: List, output_dir: str) -> None:
        """Сохранить датасет на диск."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        logger.info("=" * 80)
        logger.info(f"СОХРАНЕНИЕ ДАТАСЕТА в {output_path}")
        logger.info("=" * 80)

        # Сохранить RGB видео
        if rgb_frames:
            logger.info("Сохранение RGB видео...")
            video_path = output_path / 'rgb.mp4'
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(str(video_path), fourcc, 20,
                                (self.image_width, self.image_height))
            for frame in rgb_frames:
                out.write(frame)
            out.release()
            logger.info(f"[OK] RGB видео: {video_path}")

        # Сохранить данные в NPZ (NumPy compressed)
        logger.info("Сохранение Depth + Flow + маски...")
        npz_path = output_path / 'data.npz'
        np.savez_compressed(
            str(npz_path),
            depth=np.array(depth_frames, dtype=np.float32) if depth_frames else None,
            flow=np.array(flow_frames, dtype=np.float32) if flow_frames else None,
            dynamic_masks=np.array(dynamic_masks, dtype=np.uint8) if dynamic_masks else None
        )
        logger.info(f"[OK] Данные: {npz_path}")

        # Сохранить Ground Truth и калибровку
        logger.info("Сохранение Ground Truth...")
        gt_path = output_path / 'ground_truth.pkl'
        with open(gt_path, 'wb') as f:
            pickle.dump({
                'poses': poses,
                'timestamps': timestamps,
                'camera_matrix': self.camera_matrix,
                'dist_coeffs': self.dist_coeffs,
                'image_width': self.image_width,
                'image_height': self.image_height
            }, f)
        logger.info(f"[OK] Ground Truth: {gt_path}")

        # Сохранить метаданные в JSON
        logger.info("Сохранение метаданных...")
        meta_path = output_path / 'metadata.json'
        with open(meta_path, 'w') as f:
            json.dump({
                'n_frames': len(rgb_frames),
                'image_size': [self.image_width, self.image_height],
                'fps': 20,
                'has_depth': len(depth_frames) > 0,
                'has_flow': len(flow_frames) > 0,
                'has_dynamic_masks': len(dynamic_masks) > 0
            }, f, indent=2)
        logger.info(f"[OK] Метаданные: {meta_path}")
        logger.info("=" * 80)

    def cleanup(self) -> None:
        """Удалить все спавненные объекты и сенсоры."""
        logger.info("Очистка объектов...")

        # Отключить слушатели сенсоров
        for sensor in self.sensors.values():
            if sensor is not None:
                try:
                    sensor.stop()
                except:
                    pass

        # Удалить ВСЕ объекты со сцены
        for actor in self.actor_list:
            try:
                actor.destroy()
            except:
                pass

        self.actor_list.clear()
        self.sensors.clear()
        self.sensor_data.clear()

        logger.info("[OK] Очистка завершена")

    def __del__(self) -> None:
        """Деструктор."""
        try:
            self.cleanup()
        except:
            pass


# ============================================================================
# ПРИМЕРЫ ИСПОЛЬЗОВАНИЯ
# ============================================================================

def example_collect_dataset():
    """Пример: собрать датасет."""
    try:
        dataset_gen = CARLADatasetVO(sync_mode=True)
        sequence = dataset_gen.collect_sequence(
            n_frames=500,
            output_dir='carla_vo_dataset'
        )
        logger.info(f"Датасет содержит: {len(sequence['rgb_frames'])} кадров")
    except Exception as e:
        logger.error(f"Ошибка при сборе датасета: {e}")
        import traceback
        traceback.print_exc()


def example_single_sequence():
    """Пример: одна последовательность для тестирования."""
    try:
        dataset_gen = CARLADatasetVO()
        sequence = dataset_gen.collect_sequence(n_frames=100)

        # Вывести информацию о датасете
        print(f"RGB кадры: {len(sequence['rgb_frames'])}x{sequence['rgb_frames'][0].shape}")
        print(f"Optical Flow: {len(sequence['flow_frames'])}x{sequence['flow_frames'][0].shape}")
        print(f"Динамические маски: {len(sequence['dynamic_masks'])}")
        print(f"GT позы: {len(sequence['ground_truth_poses'])}")

    except Exception as e:
        logger.error(f"Ошибка: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    logger.info("")
    logger.info("=" * 80)
    logger.info("CARLA DATASET VO GENERATOR v1.2 (FIXED - Image Reshape Error)")
    logger.info("=" * 80)
    logger.info("")

    try:
        example_collect_dataset()
        logger.info("")
        logger.info("=" * 80)
        logger.info("[OK] УСПЕШНО!")
        logger.info("=" * 80)
    except Exception as e:
        logger.error(f"Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()