import os
import cv2
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

APP_CONFIG = {
    'name': '心情小助手',
    'name_en': 'Mood Companion',
    'version': '2.0.0',
    'description': '您的贴心桌面情绪陪伴助手',
    'theme': 'warm',
    'language': 'zh_CN'
}

EMOTION_CONFIG = {
    'emotions': ['happy', 'sad', 'angry', 'fear', 'surprise', 'neutral'],
    'emotion_cn': {
        'happy': '开心',
        'sad': '难过',
        'angry': '生气',
        'fear': '害怕',
        'surprise': '惊讶',
        'neutral': '平静'
    },
    'emotion_emojis': {
        'happy': '😊',
        'sad': '😢',
        'angry': '😠',
        'fear': '😨',
        'surprise': '😮',
        'neutral': '😐'
    },
    'emotion_colors': {
        'happy': '#FFD700',
        'sad': '#6495ED',
        'angry': '#FF6347',
        'fear': '#9370DB',
        'surprise': '#32CD32',
        'neutral': '#A9A9A9'
    },
    'emotion_descriptions': {
        'happy': '看起来您今天心情不错呢！',
        'sad': '感觉您有些低落，需要我陪伴您吗？',
        'angry': '看起来您有些生气，深呼吸冷静一下吧。',
        'fear': '别害怕，我在这里陪着您。',
        'surprise': '是什么让您这么惊讶呢？',
        'neutral': '您看起来很平静，享受这一刻的宁静吧。'
    },
    'input_shape': (48, 48, 1)
}

CAMERA_CONFIG = {
    'camera_index': 0,
    'frame_width': 640,
    'frame_height': 480,
    'fps': 30,
    'capture_interval': 0.2,
    'mirror': True,
    'show_face_box': True,
    'auto_start': False
}

FACE_DETECTION_CONFIG = {
    'scale_factor': 1.1,
    'min_neighbors': 4,
    'min_size': (50, 50),
    'haar_cascade_path': cv2.data.haarcascades + 'haarcascade_frontalface_default.xml',
    'eye_cascade_path': cv2.data.haarcascades + 'haarcascade_eye.xml',
    'detection_mode': 'balanced',
    'confidence_threshold': 0.5
}

IMAGE_PROCESSING_CONFIG = {
    'enhance_low_light': True,
    'auto_brightness': True,
    'smoothing': True,
    'clahe_clip_limit': 2.0,
    'clahe_grid_size': (8, 8)
}

DATABASE_CONFIG = {
    'db_path': BASE_DIR / 'data' / 'mood_database.db',
    'backup_enabled': True,
    'backup_interval_hours': 24
}

GUI_CONFIG = {
    'window_title': '心情小助手 - 您的情绪陪伴者',
    'window_width': 1100,
    'window_height': 750,
    'theme': 'warm_light',
    'accent_color': '#FF6B6B',
    'bg_color': '#FFF5F5',
    'card_color': '#FFFFFF',
    'text_color': '#333333',
    'secondary_text_color': '#666666',
    'font_family': 'Microsoft YaHei',
    'animation_enabled': True,
    'sound_enabled': True,
    'notification_enabled': True
}

LLM_API_CONFIG = {
    'default_provider': 'qwen',
    'providers': {
        'qwen': {
            'name': '阿里云千问',
            'api_key': os.environ.get('DASHSCOPE_API_KEY', ''),
            'base_url': 'https://dashscope.aliyuncs.com/compatible-mode/v1',
            'model': 'qwen-turbo',
            'max_tokens': 500,
            'temperature': 0.8,
            'timeout': 30
        },
        'openai': {
            'name': 'OpenAI',
            'api_key': os.environ.get('OPENAI_API_KEY', ''),
            'base_url': os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1'),
            'model': 'gpt-3.5-turbo',
            'max_tokens': 500,
            'temperature': 0.8,
            'timeout': 30
        },
        'deepseek': {
            'name': 'DeepSeek',
            'api_key': os.environ.get('DEEPSEEK_API_KEY', ''),
            'base_url': 'https://api.deepseek.com/v1',
            'model': 'deepseek-chat',
            'max_tokens': 500,
            'temperature': 0.8,
            'timeout': 30
        }
    }
}

MULTIMODAL_CONFIG = {
    'emotion_weight': 0.6,
    'text_weight': 0.4,
    'history_window': 20,
    'smoothing_frames': 5,
    'dominant_threshold': 0.4
}

DIARY_CONFIG = {
    'reminder_enabled': True,
    'reminder_time': '21:00',
    'default_mood': 'neutral',
    'encourage_daily_write': True,
    'max_diary_length': 5000,
    'auto_save': True
}

MOOD_CHECKIN_CONFIG = {
    'enabled': True,
    'checkin_hours': [9, 14, 20],
    'streak_enabled': True,
    'rewards_enabled': True
}

COMPANION_CONFIG = {
    'personality': 'warm_caring',
    'greeting_enabled': True,
    'encouragement_interval': 15,
    'max_consecutive_sad': 5,
    'comfort_on_sad': True,
    'celebrate_on_happy': True
}

SYSTEM_PROMPTS = {
    'default': '''你是一个温暖、贴心的情绪陪伴助手，名叫"心情小助手"。

你的特点：
1. 温暖关怀：像一个好朋友一样倾听和陪伴
2. 积极引导：帮助用户看到积极的一面
3. 不评判：接纳用户的所有情绪
4. 简洁回应：回答简洁温暖，不要过长

当前用户情绪状态：{emotion_state}
用户最近的情绪趋势：{emotion_trend}

请基于以上信息，给予用户温暖、贴心的回应。''',

    'comfort_sad': '''用户现在看起来有些难过，请用温暖、共情的语言安慰TA。
不要说教，不要说"别难过了"，而是表达理解和陪伴。
可以说"我在这里陪着你"、"难过是正常的"、"愿意和我说说吗"之类的话。''',

    'comfort_angry': '''用户现在看起来有些生气，请用平和、冷静的语言回应。
帮助TA冷静下来，而不是火上浇油。
可以建议深呼吸，或者问问发生了什么。''',

    'celebrate_happy': '''用户现在很开心！请分享这份快乐，给予积极的回应。
可以问问是什么让TA这么开心，或者表达祝福。''',

    'diary_analysis': '''请分析用户的心情日记，给出温暖、有洞察力的反馈。

日记内容：{diary_content}
日记时的情绪：{mood}

请从以下角度分析：
1. 情绪的核心是什么？
2. 有什么积极的发现？
3. 可以给出什么温暖的建议？

请用简洁、温暖的语言回应，不要太学术化。'''
}

QUOTES_CONFIG = {
    'by_emotion': {
        'happy': [
            '快乐是可以传染的，继续保持这份好心情吧！✨',
            '您的笑容是今天最美的风景！😊',
            '快乐不需要理由，享受当下就好！🌟',
            '分享快乐，快乐会加倍哦！🎉'
        ],
        'sad': [
            '每朵乌云背后都有阳光。☀️',
            '允许自己难过，这是真实的。雨后会有彩虹。🌈',
            '难过的时候，记得有人在关心你。💝',
            '今天的眼泪是明天的珍珠。💧✨',
            '我在这里陪着你。你不是一个人。🤗'
        ],
        'angry': [
            '深呼吸，慢慢吸气，缓缓呼气。🌬️',
            '愤怒是正常的，但别让它控制你。🧘',
            '暂时离开让你生气的环境，冷静一下。🚶',
            '数到十，或者写下来，会感觉好一些。📝'
        ],
        'fear': [
            '恐惧是正常的，但很多时候我们恐惧的是恐惧本身。💪',
            '面对恐惧，它会变得越来越小。🌟',
            '您比想象中更勇敢！🦸',
            '深呼吸，告诉自己："我可以的"。💙'
        ],
        'surprise': [
            '生活因意外而精彩！🎁',
            '保持好奇心，每一天都可能有惊喜！✨',
            '惊讶也是一种情绪，享受这份新奇！🎭'
        ],
        'neutral': [
            '平静也是一种幸福。☕',
            '享受这份宁静，好好照顾自己。🌿',
            '平静的心态是最好的状态。🍃',
            '简单的生活也能带来幸福。🌸'
        ]
    },
    'general': [
        '今天也是值得期待的一天！☀️',
        '您的感受都是重要的。💝',
        '记得好好照顾自己。🌻',
        '每一个情绪都是真实的，都值得被看见。👀',
        '我在这里，随时倾听。👂'
    ]
}

def create_directories():
    directories = [
        BASE_DIR / 'models',
        BASE_DIR / 'data',
        BASE_DIR / 'data' / 'diaries',
        BASE_DIR / 'data' / 'exports',
        BASE_DIR / 'assets' / 'sounds',
        BASE_DIR / 'assets' / 'images',
        BASE_DIR / 'cache'
    ]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)

create_directories()
