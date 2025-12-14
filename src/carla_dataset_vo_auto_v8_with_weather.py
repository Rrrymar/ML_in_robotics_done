"""
Последовательность (по полной таблице):
  Видео 1-5:     Sunny (Ясный день)
  Видео 6-10:    Cloudy (Облачно)
  Видео 11-15:   Rainy (Дождь)
  Видео 16-20:   Heavy Rain (Сильный дождь)
  Видео 21-25:   Light Rain (Легкий дождь)
  Видео 26-30:   Night (Ночь)
  Видео 31-35:   Night Rain (Ночь с дождем)
  Видео 36-40:   Night Heavy Rain (Ночь, сильный дождь)
  Видео 41-45:   Sunset (Закат)
  Видео 46-50:   Foggy (Туман)
  И так далее...

═════════════════════════════════════════════════════════════════════════════

"""

import sys
import time
import argparse
import logging
from pathlib import Path
import subprocess
import gc
from typing import List, Tuple
import random
import os
import tempfile

from carla_dataset_vo_1 import CARLADatasetVO

DRIVE_C = Path('C:/') # CARLA здесь
DRIVE_E = Path('E:/') # Видео здесь

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

WEATHER_SEQUENCE = [
    'sunny',           # Видео 1-5: Ясный день
    'cloudy',          # Видео 6-10: Облачно
    'rainy',           # Видео 11-15: Дождь
    'heavy_rain',      # Видео 16-20: Сильный дождь
    'light_rain',      # Видео 21-25: Легкий дождь
    'night',           # Видео 26-30: Ночь
    'night_rain',      # Видео 31-35: Ночь с дождем
    'night_heavy_rain', # Видео 36-40: Ночь, сильный дождь
    'sunset',          # Видео 41-45: Закат
    'foggy',           # Видео 46-50: Туман
]

WEATHER_PRESETS = {
    'sunny': {
        'cloudiness': 0.0,
        'precipitation': 0.0,
        'precipitation_deposits': 0.0,
        'wind_intensity': 10.0,
        'sun_altitude_angle': 60.0,
        'fog_distance': 750000.0,
        'fog_falloff': 0.1,
        'wetness': 0.0,
    },
    'cloudy': {
        'cloudiness': 50.0,
        'precipitation': 0.0,
        'precipitation_deposits': 0.0,
        'wind_intensity': 20.0,
        'sun_altitude_angle': 45.0,
        'fog_distance': 500000.0,
        'fog_falloff': 0.1,
        'wetness': 0.0,
    },
    'rainy': {
        'cloudiness': 80.0,
        'precipitation': 50.0,
        'precipitation_deposits': 50.0,
        'wind_intensity': 30.0,
        'sun_altitude_angle': 20.0,
        'fog_distance': 300000.0,
        'fog_falloff': 0.1,
        'wetness': 50.0,
    },
    'heavy_rain': {
        'cloudiness': 100.0,
        'precipitation': 100.0,
        'precipitation_deposits': 100.0,
        'wind_intensity': 50.0,
        'sun_altitude_angle': 10.0,
        'fog_distance': 150000.0,
        'fog_falloff': 0.1,
        'wetness': 100.0,
    },
    'light_rain': {
        'cloudiness': 30.0,
        'precipitation': 20.0,
        'precipitation_deposits': 10.0,
        'wind_intensity': 10.0,
        'sun_altitude_angle': 50.0,
        'fog_distance': 600000.0,
        'fog_falloff': 0.1,
        'wetness': 20.0,
    },
    'night': {
        'cloudiness': 20.0,
        'precipitation': 0.0,
        'precipitation_deposits': 0.0,
        'wind_intensity': 15.0,
        'sun_altitude_angle': -30.0,
        'fog_distance': 400000.0,
        'fog_falloff': 0.1,
        'wetness': 0.0,
    },
    'night_rain': {
        'cloudiness': 80.0,
        'precipitation': 50.0,
        'precipitation_deposits': 50.0,
        'wind_intensity': 30.0,
        'sun_altitude_angle': -30.0,
        'fog_distance': 200000.0,
        'fog_falloff': 0.1,
        'wetness': 50.0,
    },
    'night_heavy_rain': {
        'cloudiness': 100.0,
        'precipitation': 100.0,
        'precipitation_deposits': 100.0,
        'wind_intensity': 50.0,
        'sun_altitude_angle': -40.0,
        'fog_distance': 100000.0,
        'fog_falloff': 0.1,
        'wetness': 100.0,
    },
    'sunset': {
        'cloudiness': 30.0,
        'precipitation': 0.0,
        'precipitation_deposits': 0.0,
        'wind_intensity': 15.0,
        'sun_altitude_angle': 10.0,
        'fog_distance': 500000.0,
        'fog_falloff': 0.1,
        'wetness': 0.0,
    },
    'foggy': {
        'cloudiness': 70.0,
        'precipitation': 0.0,
        'precipitation_deposits': 0.0,
        'wind_intensity': 5.0,
        'sun_altitude_angle': 30.0,
        'fog_distance': 100000.0,
        'fog_falloff': 0.1,
        'wetness': 0.0,
    },
}

# Эмодзи для разных типов погоды
WEATHER_EMOJI = {
    'sunny': '☀️',
    'cloudy': '☁️',
    'rainy': '🌧️',
    'heavy_rain': '🌧️🌧️',
    'light_rain': '💧',
    'night': '🌙',
    'night_rain': '🌙🌧️',
    'night_heavy_rain': '🌙🌧️🌧️',
    'sunset': '🌅',
    'foggy': '🌫️',
}

def setup_environment():
    """Настроить окружение для работы с дисками C и E."""
    logger.info("=" * 80)
    logger.info("ПРОВЕРКА КОНФИГУРАЦИИ ДИСКОВ")
    logger.info("=" * 80)
    logger.info("")
    
    # Проверка диска C (для CARLA)
    if not DRIVE_C.exists():
        logger.error(f"Диск C не найден!")
        return False
    
    logger.info(f"Диск C найден: {DRIVE_C} (для CARLA)")
    
    # Проверка диска E (для видео)
    if not DRIVE_E.exists():
        logger.error(f"Диск E не найден!")
        logger.error(f" Проверьте наличие диска E на компьютере")
        return False
    
    logger.info(f"Диск E найден: {DRIVE_E} (для видео)")
    
    # Проверка свободного места на диске E
    import shutil
    try:
        stat = shutil.disk_usage(str(DRIVE_E))
        free_gb = stat.free / (1024**3)
        total_gb = stat.total / (1024**3)
        logger.info(f" Всего на E: {total_gb:.1f} ГБ")
        logger.info(f" Свободно на E: {free_gb:.1f} ГБ")
        
        if free_gb < 100:
            logger.warning(f"ПРЕДУПРЕЖДЕНИЕ: На диске E менее 100 ГБ свободного места!")
            logger.warning(f" Рекомендуется освободить место для датасета")
            return False
        
        logger.info(f"Достаточно свободного места на диске E")
    except Exception as e:
        logger.warning(f"Не удалось проверить свободное место: {e}")
    
    # Установить TEMP на диск E (для временных файлов CARLA)
    temp_dir = DRIVE_E / 'CARLA_TEMP'
    temp_dir.mkdir(parents=True, exist_ok=True)
    os.environ['TEMP'] = str(temp_dir)
    os.environ['TMP'] = str(temp_dir)
    os.environ['TMPDIR'] = str(temp_dir)
    logger.info(f"Временные файлы будут на: {temp_dir}")
    logger.info("")
    
    return True

def find_carla_on_drive_c() -> Path:
    """Поиск CARLA на диске C."""
    logger.info("🔍 Поиск CARLA на диске C...")
    logger.info("")
    
    possible_paths = [
        DRIVE_C / 'CarlaSim' / 'CarlaUE4.exe',
    ]
    
    for i, path in enumerate(possible_paths, 1):
        logger.info(f" {i}. Проверка: {path}")
        if path.exists():
            logger.info(f"НАЙДЕНА!")
            logger.info("")
            return path
        else:
            logger.info(f"Не найдена")
    
    logger.error("")
    logger.error("CARLA не найдена на диске C!")
    raise FileNotFoundError("CARLA не найдена на диске C")

def launch_carla_server(port: int = 2000, carla_path: str = None) -> subprocess.Popen:
    """Запустить CARLA сервер."""
    
    if carla_path is None:
        carla_executable = find_carla_on_drive_c()
    else:
        carla_executable = Path(carla_path)
    
    if not carla_executable.exists():
        logger.error(f"CARLA не найдена по пути: {carla_executable}")
        raise FileNotFoundError(f"CARLA не найдена: {carla_executable}")
    
    logger.info("=" * 80)
    logger.info("ЗАПУСК CARLA СЕРВЕРА")
    logger.info("=" * 80)
    logger.info(f"Путь к CARLA: {carla_executable}")
    logger.info(f"CARLA диск: C:/")
    logger.info(f"Видео диск: E:/")
    logger.info(f"Порт: {port}")
    logger.info("")
    
    cmd = [str(carla_executable), f'-carla-port={port}']
    
    logger.info(f"Команда: {' '.join(cmd)}")
    logger.info("Карта будет загружена через API после инициализации сервера")
    logger.info("")
    
    process = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    logger.info(f"[OK] CARLA запущена (PID: {process.pid})")
    logger.info("Инициализация сервера (это может занять 20-30 сек)...")
    logger.info("")
    
    return process

def wait_carla_ready(host: str = 'localhost', port: int = 2000,
                     timeout: int = 120) -> bool:
    """Ждать инициализации CARLA API."""
    import socket
    
    logger.info(f"Ожидание полной инициализации CARLA...")
    logger.info(f" Хост: {host}")
    logger.info(f" Порт: {port}")
    logger.info(f" Timeout: {timeout} сек")
    logger.info("")
    
    start_time = time.time()
    tcp_ready = False
    
    while time.time() - start_time < timeout:
        elapsed = int(time.time() - start_time)
        
        if not tcp_ready:
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(2)
                result = sock.connect_ex((host, port))
                sock.close()
                
                if result == 0:
                    tcp_ready = True
                    logger.info(f" TCP соединение готово ({elapsed}s)")
            except:
                pass
        
        if tcp_ready:
            try:
                import carla
                client = carla.Client(host, port)
                client.set_timeout(5)
                version = client.get_server_version()
                
                logger.info(f"[OK] CARLA API готов! Версия: {version}")
                logger.info("")
                logger.info(f"[OK] CARLA полностью готова! ({elapsed}s)")
                logger.info("")
                
                return True
            except:
                if elapsed % 5 == 0:
                    logger.info(f"Инициализация API... {elapsed}/{timeout}s")
        else:
            if elapsed % 5 == 0:
                logger.info(f"Ожидание TCP... {elapsed}/{timeout}s")
        
        time.sleep(2)
    
    logger.error(f"[ERROR] CARLA не инициализировалась за {timeout} сек!")
    return False

def load_carla_map(host: str = 'localhost', port: int = 2000,
                    town: str = 'TOWN01') -> bool:
    """Загрузить карту ПОСЛЕ инициализации CARLA."""
    logger.info("=" * 80)
    logger.info("ШАГ: ЗАГРУЗКА КАРТЫ В CARLA")
    logger.info("=" * 80)
    logger.info(f"Загружаем город: {town}")
    logger.info("")
    
    try:
        import carla
        
        client = carla.Client(host, port)
        client.set_timeout(10)
        
        logger.info(f"Попытка загрузить карту '{town}'...")
        world = client.load_world(town)
        
        logger.info(f"[OK] Карта '{town}' успешно загружена!")
        logger.info(f" Доступные объекты на карте: {len(world.get_actors())}")
        logger.info("")
        
        return True
    
    except Exception as e:
        logger.error(f"[ERROR] Ошибка при загрузке карты '{town}': {e}")
        logger.error("")
        return False

def set_weather_by_preset(host: str = 'localhost', port: int = 2000,
                          preset: str = 'rainy') -> bool:
    """Установить погоду по предустановке"""
    
    if preset not in WEATHER_PRESETS:
        logger.error(f"❌ Неизвестная погода: {preset}")
        return False
    
    weather_params = WEATHER_PRESETS[preset]
    
    try:
        import carla
        
        client = carla.Client(host, port)
        client.set_timeout(5)
        world = client.get_world()
        
        weather = carla.WeatherParameters(
            cloudiness=weather_params['cloudiness'],
            precipitation=weather_params['precipitation'],
            precipitation_deposits=weather_params['precipitation_deposits'],
            wind_intensity=weather_params['wind_intensity'],
            sun_altitude_angle=weather_params['sun_altitude_angle'],
            fog_distance=weather_params['fog_distance'],
            fog_falloff=weather_params['fog_falloff'],
            wetness=weather_params['wetness'],
        )
        
        world.set_weather(weather)
        return True
    
    except Exception as e:
        logger.error(f"[ERROR] Ошибка при установке погоды: {e}")
        return False

def kill_carla_process(process: subprocess.Popen, timeout: int = 10) -> bool:
    """Безопасно остановить CARLA."""
    
    if process is None:
        logger.warning("Процесс CARLA не найден")
        return False
    
    logger.info(f"Остановка CARLA (PID: {process.pid})...")
    
    try:
        logger.info("Отправка SIGTERM (graceful shutdown)...")
        process.terminate()
        
        try:
            process.wait(timeout=5)
            logger.info("Процесс завершился после SIGTERM")
            logger.info("[OK] CARLA успешно остановлена")
            return True
        
        except subprocess.TimeoutExpired:
            logger.warning(" ⏱️ Процесс не завершился за 5 сек")
            logger.info("Отправка SIGKILL (принудительное завершение)...")
            
            if sys.platform == 'win32':
                result = subprocess.run(
                    ['taskkill', '/PID', str(process.pid), '/F'],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                
                if result.returncode == 0:
                    logger.info("Процесс убит через taskkill /PID /F")
                    logger.info("CARLA успешно остановлена (принудительно)")
                    return True
    
    except subprocess.TimeoutExpired:
        logger.error("Timeout при завершении процесса")
        return False
    
    except Exception as e:
        logger.error(f"Ошибка при остановке CARLA: {e}")
        return False

class MultiVideoRecorderWithWeather:
    """Класс для записи видео с АВТОМАТИЧЕСКОЙ СМЕНОЙ ПОГОДЫ каждые 5 видео"""
    
    def __init__(self, host: str = 'localhost', port: int = 2000,
                 image_width: int = 640, image_height: int = 480,
                 town: str = 'TOWN01',
                 base_output_dir: str = None,
                 weather_sequence: List[str] = None,
                 weather_interval: int = 5):
        """
        Инициализация рекордера с переменой погоды.
        
        Args:
            host: хост CARLA
            port: порт CARLA
            image_width: ширина кадра
            image_height: высота кадра
            town: название города
            base_output_dir: корневая папка на диске E
            weather_sequence: последовательность погоды
            weather_interval: через сколько видео менять погоду (default: 5)
        """
        self.host = host
        self.port = port
        self.image_width = image_width
        self.image_height = image_height
        self.town = town
        self.weather_sequence = weather_sequence or WEATHER_SEQUENCE
        self.weather_interval = weather_interval
        
        if base_output_dir is None:
            self.base_output_dir = DRIVE_E / 'CARLA_DATASET'
        else:
            self.base_output_dir = Path(base_output_dir)
        
        self.town_output_dir = self.base_output_dir / town.upper()
        self.dataset_gen = None
        self.current_weather_index = 0
        self.videos_in_current_weather = 0
    
    def initialize(self):
        """Инициализировать генератор датасета."""
        logger.info("Инициализация CARLADatasetVO...")
        
        self.dataset_gen = CARLADatasetVO(
            host=self.host,
            port=self.port,
            image_width=self.image_width,
            image_height=self.image_height,
            sync_mode=True
        )
        
        logger.info("Инициализация завершена")
        logger.info("")
        logger.info("Динамические объекты будут спавниться в каждом видео автоматически")
        logger.info("")
    
    def get_current_weather(self) -> str:
        """Получить текущую погоду (циклически)."""
        weather = self.weather_sequence[self.current_weather_index % len(self.weather_sequence)]
        return weather
    
    def update_weather_if_needed(self, video_number: int) -> bool:
        """
        Проверить, нужно ли изменить погоду (каждые N видео)
        
        Returns:
            True если погода изменена, False если осталась прежней
        """
        
        # Определить индекс группы
        group_index = (video_number - 1) // self.weather_interval
        
        # Если мы перешли в новую группу - меняем погоду
        if group_index != self.current_weather_index:
            self.current_weather_index = group_index
            self.videos_in_current_weather = 0
            
            current_weather = self.get_current_weather()
            emoji = WEATHER_EMOJI.get(current_weather, '🌤️')
            
            logger.info("=" * 80)
            logger.info(f"{emoji} СМЕНА ПОГОДЫ (Видео #{video_number})")
            logger.info("=" * 80)
            logger.info(f"Новая погода: {current_weather.upper()}")
            logger.info("")
            
            success = set_weather_by_preset(
                host=self.host,
                port=self.port,
                preset=current_weather
            )
            
            if success:
                logger.info(f"Погода изменена на: {current_weather.upper()}")
                logger.info("")
            else:
                logger.warning(f"Не удалось изменить погоду на: {current_weather.upper()}")
            
            return success
        
        return False
    
    def record_single_video(self, video_number: int,
                           duration_sec: float = 10.0, fps: int = 20) -> bool:
        """Записать одно видео."""
        
        self.update_weather_if_needed(video_number)
        self.videos_in_current_weather += 1
        
        n_frames = int(duration_sec * fps)
        video_folder = self.town_output_dir / f"video_{video_number:04d}"
        video_folder.mkdir(parents=True, exist_ok=True)

        current_weather = self.get_current_weather()
        emoji = WEATHER_EMOJI.get(current_weather, '🌤️')
        
        logger.info("")
        logger.info("=" * 80)
        logger.info(f"ВИДЕО {video_number:3d}/{self.total_videos} "
                    f"({duration_sec:.1f}сек, {n_frames} кадров) | {emoji} {current_weather.upper()}")
        logger.info("=" * 80)
        logger.info(f"Город: {self.town}")
        logger.info(f"Сохраняется на диск E:/")
        logger.info(f"Папка: {video_folder}")
        logger.info("")
        
        try:
            logger.info(f"🎥 Запись {n_frames} кадров...")
            start_time = time.time()
            
            sequence = self.dataset_gen.collect_sequence(
                n_frames=n_frames,
                output_dir=str(video_folder)
            )
            
            elapsed = time.time() - start_time
            fps_actual = n_frames / elapsed
            
            logger.info(f"[OK] Записано {n_frames} кадров за {elapsed:.1f}сек "
                       f"({fps_actual:.1f} FPS)")
            logger.info("")
            logger.info(f"Сохранено на диск E:/{self.town.upper()}/")
            logger.info(f" • rgb.mp4")
            logger.info(f" • data.npz")
            logger.info(f" • ground_truth.pkl")
            logger.info(f" • metadata.json")
            logger.info("")
            
            return True
        
        except Exception as e:
            logger.error(f"[ERROR] Ошибка при записи видео {video_number}: {e}")
            import traceback
            traceback.print_exc()
            return False
        
        finally:
            gc.collect()
    
    def record_multiple_videos(self, n_videos: int,
                              duration_sec: float = 10.0,
                              fps: int = 20) -> dict:
        """Записать множество видео с переменой погоды каждые N видео."""
        
        logger.info("")
        logger.info("=" * 80)
        logger.info(f"МНОЖЕСТВЕННАЯ ЗАПИСЬ ВИДЕО С ПЕРЕМЕНОЙ ПОГОДЫ")
        logger.info(f"CARLA: диск C | Видео: диск E")
        logger.info(f"{n_videos} видео по {duration_sec}сек в городе {self.town}")
        logger.info("=" * 80)
        logger.info("")
        logger.info(f"ПОСЛЕДОВАТЕЛЬНОСТЬ ПОГОДЫ (меняется КАЖДЫЕ {self.weather_interval} ВИДЕО):")
        for i, weather in enumerate(self.weather_sequence):
            start_num = i * self.weather_interval + 1
            end_num = (i + 1) * self.weather_interval
            emoji = WEATHER_EMOJI.get(weather, '🌤️')
            logger.info(f"  • Видео {start_num:3d}-{end_num:3d}: {emoji} {weather.upper()}")
        logger.info("")
        
        self.total_videos = n_videos
        self.town_output_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Основная папка на E: {self.town_output_dir}")
        logger.info(f"Видео: {n_videos} штук")
        logger.info(f"Длительность каждого: {duration_sec} сек")
        logger.info(f"Динамические объекты: спавнятся в каждом видео")
        logger.info(f"ПОГОДА: МЕНЯЕТСЯ КАЖДЫЕ {self.weather_interval} ВИДЕО")
        logger.info("")
        
        stats = {
            'total': n_videos,
            'successful': 0,
            'failed': 0,
            'failed_numbers': [],
            'start_time': time.time(),
            'output_dir': str(self.town_output_dir),
            'town': self.town
        }
        
        for video_num in range(1, n_videos + 1):
            success = self.record_single_video(
                video_num,
                duration_sec=duration_sec,
                fps=fps
            )
            
            if success:
                stats['successful'] += 1
            else:
                stats['failed'] += 1
                stats['failed_numbers'].append(video_num)
        
        stats['total_time'] = time.time() - stats['start_time']
        
        # Резюме
        logger.info("")
        logger.info("=" * 80)
        logger.info("РЕЗЮМЕ МНОЖЕСТВЕННОЙ ЗАПИСИ")
        logger.info("=" * 80)
        logger.info("")
        
        logger.info(f"Все файлы сохранены на диск E:/")
        logger.info(f"Основная папка: {self.town_output_dir}")
        logger.info("")
        
        logger.info(f"Город: {self.town}")
        logger.info(f"Всего видео: {stats['total']}")
        logger.info(f"Успешно: {stats['successful']} ")
        logger.info(f"Ошибок: {stats['failed']}")
        
        if stats['failed_numbers']:
            logger.warning(f"Проблемные видео: {stats['failed_numbers']}")
        
        logger.info(f"Время выполнения: {stats['total_time']/60:.1f} минут")
        logger.info(f"Среднее время на видео: {stats['total_time']/stats['total']:.1f}сек")
        logger.info("")
        
        return stats

def main():
    """Главная функция."""
    
    parser = argparse.ArgumentParser(
        description='CARLA Dataset VO Generator - ВИДЕО С ПЕРЕМЕНОЙ ПОГОДЫ КАЖДЫЕ 5 ВИДЕО'
    )
    
    parser.add_argument('--n-videos', type=int, default=50,
                       help='Количество видео (default: 50)')
    parser.add_argument('--duration', type=float, default=10.0,
                       help='Длительность видео в секундах (default: 10.0)')
    parser.add_argument('--fps', type=int, default=20,
                       help='Кадры в секунду (default: 20)')
    parser.add_argument('--output', type=str, default=None,
                       help='Папка для сохранения на E (default: E:/CARLA_DATASET)')
    parser.add_argument('--port', type=int, default=2000,
                       help='Порт CARLA (default: 2000)')
    parser.add_argument('--town', type=str, default='TOWN01',
                       help='Город (default: TOWN01)')
    parser.add_argument('--carla-path', type=str, default=None,
                       help='Путь к CARLA на диске C (auto-detect если не указан)')
    parser.add_argument('--skip-launch', action='store_true',
                       help='Не запускать CARLA (уже запущена)')
    parser.add_argument('--weather-interval', type=int, default=5,
                       help='Через сколько видео менять погоду (default: 5)')
    
    args = parser.parse_args()
    
    # Логирование конфигурации
    logger.info("")
    logger.info("=" * 80)
    logger.info("CARLA DATASET VO GENERATOR - С ПЕРЕМЕНОЙ ПОГОДЫ КАЖДЫЕ 5 ВИДЕО")
    logger.info("CARLA на диске C | Видео на диске E | 10 ТИПОВ ПОГОДЫ")
    logger.info("=" * 80)
    logger.info("")
    
    if not setup_environment():
        logger.error("")
        logger.error("Невозможно продолжить без дисков C и E")
        sys.exit(1)
    
    logger.info("Конфигурация:")
    logger.info(f" Город: {args.town}")
    logger.info(f" Количество видео: {args.n_videos}")
    logger.info(f" Длительность видео: {args.duration} сек")
    logger.info(f" FPS: {args.fps}")
    logger.info(f" Всего кадров: {int(args.n_videos * args.duration * args.fps)}")
    logger.info(f" Выходная папка на E: {args.output or 'E:/CARLA_DATASET'}/{args.town.upper()}")
    logger.info(f" Порт CARLA: {args.port}")
    logger.info(f" Смена погоды каждые: {args.weather_interval} видео")
    logger.info("")
    
    carla_process = None
    
    try:
        # ===== ЗАПУСК CARLA =====
        
        if not args.skip_launch:
            try:
                carla_process = launch_carla_server(
                    port=args.port,
                    carla_path=args.carla_path
                )
                
                ready = wait_carla_ready('localhost', args.port, timeout=120)
                
                if not ready:
                    logger.error("[ERROR] CARLA не готова!")
                    sys.exit(1)
                
                map_loaded = load_carla_map(
                    host='localhost',
                    port=args.port,
                    town=args.town
                )
                
                if not map_loaded:
                    logger.error("[ERROR] Карта не загружена!")
                    sys.exit(1)
                
                logger.info("Подождём инициализацию карты (5 сек)...")
                time.sleep(5)
            
            except Exception as e:
                logger.error(f"[ERROR] Ошибка при запуске CARLA: {e}")
                sys.exit(1)
        
        else:
            logger.info("Пропуск запуска CARLA (используется существующий сервер)")
            logger.info("")
            
            map_loaded = load_carla_map(
                host='localhost',
                port=args.port,
                town=args.town
            )
            
            if not map_loaded:
                logger.error("[ERROR] Карта не загружена!")
                sys.exit(1)
            
            time.sleep(5)
        
        logger.info("=" * 80)
        logger.info("ШАГ: МНОЖЕСТВЕННАЯ ЗАПИСЬ ВИДЕО НА ДИСК E")
        logger.info("=" * 80)
        logger.info("")
        
        try:
            output_dir = args.output or str(DRIVE_E / 'CARLA_DATASET')
            
            recorder = MultiVideoRecorderWithWeather(
                host='localhost',
                port=args.port,
                image_width=640,
                image_height=480,
                town=args.town,
                base_output_dir=output_dir,
                weather_sequence=WEATHER_SEQUENCE,
                weather_interval=args.weather_interval
            )
            
            recorder.initialize()
            
            stats = recorder.record_multiple_videos(
                n_videos=args.n_videos,
                duration_sec=args.duration,
                fps=args.fps
            )
            
            if stats['successful'] == stats['total']:
                logger.info("=" * 80)
                logger.info("ВСЕ ВИДЕО УСПЕШНО ЗАПИСАНЫ НА ДИСК E!")
                logger.info("=" * 80)
                logger.info("")
            else:
                logger.warning(f"Записано {stats['successful']}/{stats['total']} видео")
        
        except Exception as e:
            logger.error(f"[ERROR] Ошибка при записи видео: {e}")
            import traceback
            traceback.print_exc()
            sys.exit(1)
    
    except KeyboardInterrupt:
        logger.info("")
        logger.info("Получена команда Ctrl+C")
        logger.info("")
    
    except Exception as e:
        logger.error(f"[ERROR] Критическая ошибка: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        if carla_process is not None:
            logger.info("=" * 80)
            logger.info("ШАГ: ОСТАНОВКА CARLA")
            logger.info("=" * 80)
            logger.info("")
            
            kill_carla_process(carla_process)
            
            logger.info("")
            logger.info("[OK] Завершение работы")
            logger.info("")

if __name__ == '__main__':
    main()
