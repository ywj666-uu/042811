import os
import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# 面部表情识别配置
EMOTION_CONFIG = {
    'emotions': ['angry', 'disgust', 'fear', 'happy', 'sad', 'surprise', 'neutral'],
    'emotion_cn': {
        'angry': '愤怒',
        'disgust': '厌恶',
        'fear': '恐惧',
        'happy': '快乐',
        'sad': '悲伤',
        'surprise': '惊讶',
        'neutral': '平静'
    },
    'input_shape': (48, 48, 1),
    'model_path': BASE_DIR / 'models' / 'emotion_model.h5',
    'fer2013_path': BASE_DIR / 'data' / 'fer2013'
}

# 摄像头配置
CAMERA_CONFIG = {
    'camera_index': 0,
    'frame_width': 640,
    'frame_height': 480,
    'fps': 30,
    'capture_interval': 0.1  # 捕获间隔（秒）
}

# 人脸检测配置
FACE_DETECTION_CONFIG = {
    'scale_factor': 1.1,
    'min_neighbors': 5,
    'min_size': (30, 30),
    'haar_cascade_path': cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',
    'profile_cascade_path': cv2.data.haarcascades + 'haarcascade_profileface.xml'
}

# 图像预处理配置
IMAGE_PROCESSING_CONFIG = {
    'clahe_clip_limit': 2.0,
    'clahe_grid_size': (8, 8),
    'gamma': 1.5,
    'denoising_strength': 10,
    'enhance_low_light': True,
    'handle_profile': True
}

# 数据库配置
DATABASE_CONFIG = {
    'db_path': BASE_DIR / 'data' / 'emotion_database.db',
    'backup_interval': 3600,  # 自动备份间隔（秒）
    'max_records_per_user': 10000
}

# GUI配置
GUI_CONFIG = {
    'window_title': '实时微表情情绪反馈系统',
    'window_width': 1200,
    'window_height': 800,
    'theme': 'Fusion',
    'language': 'zh_CN',
    'update_interval': 100,  # 毫秒
    'chart_colors': {
        'angry': '#FF4444',
        'disgust': '#8B4513',
        'fear': '#9932CC',
        'happy': '#FFD700',
        'sad': '#4169E1',
        'surprise': '#32CD32',
        'neutral': '#808080'
    }
}

# Hugging Face API配置
HUGGINGFACE_CONFIG = {
    'api_key': os.environ.get('HUGGINGFACE_API_KEY', ''),
    'model': 'distilbert-base-uncased-finetuned-sst-2-english',
    'sentiment_api': 'https://api-inference.huggingface.co/models/{}',
    'text_generation_model': 'gpt2',
    'max_new_tokens': 50,
    'temperature': 0.7
}

# 音乐推荐配置
MUSIC_RECOMMENDATION_CONFIG = {
    'emotion_music_map': {
        'angry': ['classical', 'ambient', 'chill'],
        'disgust': ['jazz', 'blues'],
        'fear': ['classical', 'instrumental', 'nature'],
        'happy': ['pop', 'dance', 'upbeat'],
        'sad': ['classical', 'piano', 'melancholic'],
        'surprise': ['electronic', 'experimental'],
        'neutral': ['lo-fi', 'ambient', 'instrumental']
    },
    'music_directory': BASE_DIR / 'data' / 'music',
    'enable_local_music': True
}

# 励志语录配置
QUOTES_CONFIG = {
    'emotion_quotes': {
        'angry': [
            '冷静是智慧的源泉。',
            '深呼吸，让心静下来。',
            '愤怒是拿别人的错误惩罚自己。'
        ],
        'disgust': [
            '换个角度看世界，会有不同的发现。',
            '保持开放的心态，接纳不同。'
        ],
        'fear': [
            '勇气不是没有恐惧，而是战胜恐惧。',
            '每一次勇敢的尝试都是成长。',
            '面对恐惧，你会发现它并不可怕。'
        ],
        'happy': [
            '快乐是一种选择，也是一种能力。',
            '分享快乐，快乐会加倍。',
            '保持这份好心情，每一天都是美好的。'
        ],
        'sad': [
            '每一朵乌云背后都有阳光。',
            '痛苦是暂时的，希望是永恒的。',
            '允许自己悲伤，但不要让它成为习惯。'
        ],
        'surprise': [
            '生活中的惊喜让每一天都充满期待。',
            '保持好奇心，发现生活的美好。',
            '意外往往是最好的礼物。'
        ],
        'neutral': [
            '平静的心态是最好的状态。',
            '保持平衡，享受当下。',
            '简单的生活也能带来幸福。'
        ]
    }
}

# 模型训练配置
TRAINING_CONFIG = {
    'batch_size': 64,
    'epochs': 50,
    'learning_rate': 0.001,
    'validation_split': 0.2,
    'early_stopping_patience': 10,
    'reduce_lr_patience': 5,
    'data_augmentation': True,
    'augmentation_params': {
        'rotation_range': 15,
        'width_shift_range': 0.1,
        'height_shift_range': 0.1,
        'shear_range': 0.1,
        'zoom_range': 0.1,
        'horizontal_flip': True,
        'fill_mode': 'nearest'
    }
}

# 日志配置
LOG_CONFIG = {
    'log_level': 'INFO',
    'log_file': BASE_DIR / 'logs' / 'emotion_system.log',
    'max_bytes': 10485760,  # 10MB
    'backup_count': 5,
    'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
}

# 创建必要的目录
def create_directories():
    directories = [
        BASE_DIR / 'models',
        BASE_DIR / 'data',
        BASE_DIR / 'data' / 'fer2013',
        BASE_DIR / 'data' / 'music',
        BASE_DIR / 'logs',
        BASE_DIR / 'output',
        BASE_DIR / 'output' / 'reports',
        BASE_DIR / 'output' / 'heatmaps'
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

# 自动创建目录
create_directories()
