from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Dict, List, Optional, Any
from enum import Enum
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import EMOTION_CONFIG


class WeatherType(Enum):
    SUNNY = "sunny"
    PARTLY_CLOUDY = "partly_cloudy"
    CLOUDY = "cloudy"
    LIGHT_RAIN = "light_rain"
    HEAVY_RAIN = "heavy_rain"
    SNOW = "snow"
    FOGGY = "foggy"


class LightLevel(Enum):
    BRIGHT = "bright"
    MODERATE = "moderate"
    DIM = "dim"
    DARK = "dark"


@dataclass
class WeatherCondition:
    location: str
    temperature: float
    humidity: float
    weather_type: WeatherType
    light_level: LightLevel
    wind_speed: float
    visibility: float
    feels_like: float
    timestamp: datetime = field(default_factory=datetime.now)
    uv_index: int = 5
    
    def to_dict(self) -> Dict:
        return {
            'location': self.location,
            'temperature': self.temperature,
            'humidity': self.humidity,
            'weather_type': self.weather_type.value,
            'light_level': self.light_level.value,
            'wind_speed': self.wind_speed,
            'visibility': self.visibility,
            'feels_like': self.feels_like,
            'uv_index': self.uv_index,
            'timestamp': self.timestamp.isoformat()
        }
    
    @property
    def is_comfortable(self) -> bool:
        return 18 <= self.temperature <= 25 and self.humidity < 70
    
    @property
    def mood_influence(self) -> str:
        if self.weather_type in [WeatherType.SUNNY, WeatherType.PARTLY_CLOUDY] and self.is_comfortable:
            return 'positive'
        elif self.weather_type in [WeatherType.HEAVY_RAIN, WeatherType.FOGGY] or self.light_level == LightLevel.DARK:
            return 'negative'
        else:
            return 'neutral'


class ChangchunWeatherAPI:
    def __init__(self, use_mock: bool = True):
        self.use_mock = use_mock
        self._location_profiles = self._init_location_profiles()
    
    def _init_location_profiles(self) -> Dict[str, Dict]:
        return {
            'jingyue': {
                'name': '净月区',
                'name_cn': '净月高新技术产业开发区',
                'base_temp_offset': 0,
                'visibility_factor': 0.95,
                'description': '长春东南部，生态环境优良，有净月潭国家森林公园'
            },
            'chaoyang': {
                'name': '朝阳区',
                'name_cn': '朝阳区',
                'base_temp_offset': 1,
                'visibility_factor': 0.85,
                'description': '长春市中心，商业繁华区'
            },
            'nanguan': {
                'name': '南关区',
                'name_cn': '南关区',
                'base_temp_offset': 1,
                'visibility_factor': 0.88,
                'description': '长春南部，交通枢纽'
            },
            'kuancheng': {
                'name': '宽城区',
                'name_cn': '宽城区',
                'base_temp_offset': -1,
                'visibility_factor': 0.9,
                'description': '长春北部，工业区'
            }
        }
    
    def get_current_weather(self, location: str = 'jingyue') -> WeatherCondition:
        if self.use_mock:
            return self._generate_mock_weather(location)
        return self._fetch_real_weather(location)
    
    def get_jingyue_weather(self) -> WeatherCondition:
        return self.get_current_weather('jingyue')
    
    def _generate_mock_weather(self, location: str) -> WeatherCondition:
        now = datetime.now()
        month = now.month
        hour = now.hour
        
        location_profile = self._location_profiles.get(location, self._location_profiles['jingyue'])
        
        base_temp = self._get_seasonal_base_temp(month)
        base_temp += location_profile['base_temp_offset']
        
        diurnal_variation = self._get_diurnal_variation(hour)
        temperature = base_temp + diurnal_variation + random.uniform(-2, 2)
        
        weather_type = self._get_seasonal_weather(month)
        light_level = self._calculate_light_level(hour, weather_type)
        
        humidity = self._calculate_humidity(weather_type, month)
        wind_speed = random.uniform(2, 15)
        visibility = location_profile['visibility_factor'] * (10 if weather_type in [WeatherType.SUNNY, WeatherType.PARTLY_CLOUDY] else 5)
        visibility *= random.uniform(0.8, 1.2)
        
        feels_like = temperature + (humidity - 50) * 0.05 - wind_speed * 0.1
        uv_index = self._calculate_uv_index(month, hour, weather_type)
        
        return WeatherCondition(
            location=location_profile['name'],
            temperature=round(temperature, 1),
            humidity=round(humidity, 1),
            weather_type=weather_type,
            light_level=light_level,
            wind_speed=round(wind_speed, 1),
            visibility=round(visibility, 1),
            feels_like=round(feels_like, 1),
            uv_index=uv_index
        )
    
    def _get_seasonal_base_temp(self, month: int) -> float:
        temp_profiles = {
            1: -12, 2: -8, 3: 0, 4: 10, 5: 18,
            6: 23, 7: 26, 8: 25, 9: 18, 10: 10,
            11: 0, 12: -10
        }
        return temp_profiles.get(month, 15)
    
    def _get_diurnal_variation(self, hour: int) -> float:
        if 6 <= hour < 12:
            return (hour - 6) * 1.5
        elif 12 <= hour < 18:
            return 9 - (hour - 12) * 1.0
        else:
            return -3
    
    def _get_seasonal_weather(self, month: int) -> WeatherType:
        if month in [1, 2, 11, 12]:
            options = [WeatherType.SUNNY, WeatherType.CLOUDY, WeatherType.SNOW]
            weights = [0.5, 0.35, 0.15]
        elif month in [3, 4, 5]:
            options = [WeatherType.SUNNY, WeatherType.PARTLY_CLOUDY, WeatherType.CLOUDY, WeatherType.LIGHT_RAIN]
            weights = [0.4, 0.25, 0.2, 0.15]
        elif month in [6, 7, 8]:
            options = [WeatherType.SUNNY, WeatherType.PARTLY_CLOUDY, WeatherType.LIGHT_RAIN, WeatherType.HEAVY_RAIN]
            weights = [0.35, 0.25, 0.25, 0.15]
        else:
            options = [WeatherType.SUNNY, WeatherType.PARTLY_CLOUDY, WeatherType.CLOUDY]
            weights = [0.45, 0.3, 0.25]
        
        return random.choices(options, weights=weights, k=1)[0]
    
    def _calculate_light_level(self, hour: int, weather_type: WeatherType) -> LightLevel:
        if hour < 5 or hour >= 20:
            return LightLevel.DARK
        
        base_level = LightLevel.MODERATE
        if 10 <= hour <= 16:
            base_level = LightLevel.BRIGHT
        
        if weather_type in [WeatherType.HEAVY_RAIN, WeatherType.FOGGY, WeatherType.SNOW]:
            if base_level == LightLevel.BRIGHT:
                return LightLevel.MODERATE
            elif base_level == LightLevel.MODERATE:
                return LightLevel.DIM
        elif weather_type == WeatherType.CLOUDY:
            if base_level == LightLevel.BRIGHT:
                return LightLevel.MODERATE
        
        return base_level
    
    def _calculate_humidity(self, weather_type: WeatherType, month: int) -> float:
        base_humidity = {
            WeatherType.SUNNY: 40,
            WeatherType.PARTLY_CLOUDY: 50,
            WeatherType.CLOUDY: 60,
            WeatherType.LIGHT_RAIN: 75,
            WeatherType.HEAVY_RAIN: 85,
            WeatherType.SNOW: 70,
            WeatherType.FOGGY: 90
        }.get(weather_type, 50)
        
        if month in [7, 8]:
            base_humidity += 10
        elif month in [1, 2]:
            base_humidity -= 10
        
        return base_humidity + random.uniform(-10, 10)
    
    def _calculate_uv_index(self, month: int, hour: int, weather_type: WeatherType) -> int:
        if not (10 <= hour <= 16):
            return 0
        
        base_uv = {
            1: 1, 2: 2, 3: 3, 4: 5, 5: 7,
            6: 9, 7: 10, 8: 9, 9: 6, 10: 4,
            11: 2, 12: 1
        }.get(month, 5)
        
        if weather_type in [WeatherType.CLOUDY, WeatherType.LIGHT_RAIN]:
            base_uv = int(base_uv * 0.6)
        elif weather_type in [WeatherType.HEAVY_RAIN, WeatherType.FOGGY]:
            base_uv = int(base_uv * 0.3)
        
        return max(0, min(11, base_uv))
    
    def _fetch_real_weather(self, location: str) -> WeatherCondition:
        raise NotImplementedError("真实API调用尚未实现，请使用mock模式")


@dataclass
class ThresholdAdjustment:
    emotion: str
    base_threshold: float
    adjusted_threshold: float
    adjustment_factor: float
    reason: str
    weather_influence: str
    
    def to_dict(self) -> Dict:
        return {
            'emotion': self.emotion,
            'base_threshold': self.base_threshold,
            'adjusted_threshold': self.adjusted_threshold,
            'adjustment_factor': self.adjustment_factor,
            'reason': self.reason,
            'weather_influence': self.weather_influence
        }


class ThresholdAdjuster:
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        
        self.base_thresholds = self.config.get('base_thresholds', {
            'happy': 40.0,
            'sad': 35.0,
            'angry': 35.0,
            'fear': 30.0,
            'surprise': 35.0,
            'neutral': 45.0
        })
        
        self.weather_effects = {
            'positive_mood_boost': {
                'factor': 1.2,
                'emotions': ['happy', 'surprise'],
                'reason': '晴朗舒适的天气容易提升积极情绪'
            },
            'negative_mood_boost': {
                'factor': 1.3,
                'emotions': ['sad', 'fear'],
                'reason': '阴暗雨天可能增加低落或焦虑情绪'
            },
            'comfort_boost': {
                'factor': 1.15,
                'emotions': ['neutral', 'calm'],
                'reason': '舒适温度下中性情绪更稳定'
            },
            'stress_boost': {
                'factor': 1.25,
                'emotions': ['angry', 'frustrated'],
                'reason': '极端温度可能增加烦躁情绪'
            }
        }
    
    def adjust_thresholds(self, weather: WeatherCondition) -> Dict[str, ThresholdAdjustment]:
        adjustments = {}
        
        mood_influence = weather.mood_influence
        is_comfortable = weather.is_comfortable
        light_level = weather.light_level
        temperature = weather.temperature
        
        for emotion, base_threshold in self.base_thresholds.items():
            adjustment = self._calculate_adjustment(
                emotion, base_threshold, mood_influence,
                is_comfortable, light_level, temperature
            )
            adjustments[emotion] = adjustment
        
        return adjustments
    
    def _calculate_adjustment(self, 
                                emotion: str, 
                                base_threshold: float,
                                mood_influence: str,
                                is_comfortable: bool,
                                light_level: LightLevel,
                                temperature: float) -> ThresholdAdjustment:
        
        factor = 1.0
        reasons = []
        
        if mood_influence == 'positive':
            if emotion in ['happy', 'surprise']:
                factor *= 1.15
                reasons.append('晴朗天气增加积极情绪敏感度')
        elif mood_influence == 'negative':
            if emotion in ['sad', 'fear']:
                factor *= 1.2
                reasons.append('阴暗天气增加负面情绪敏感度')
        
        if is_comfortable and emotion == 'neutral':
            factor *= 1.1
            reasons.append('舒适温度下中性情绪更稳定')
        
        if light_level in [LightLevel.DIM, LightLevel.DARK]:
            if emotion in ['sad', 'fear']:
                factor *= 1.1
                reasons.append('低光照环境增加负面情绪检测')
        
        if temperature > 30 or temperature < -10:
            if emotion in ['angry', 'sad']:
                factor *= 1.15
                reasons.append('极端温度影响情绪状态')
        
        adjusted_threshold = base_threshold / factor
        
        if not reasons:
            reasons = ['标准阈值，无天气影响调整']
        
        return ThresholdAdjustment(
            emotion=emotion,
            base_threshold=base_threshold,
            adjusted_threshold=round(adjusted_threshold, 2),
            adjustment_factor=round(factor, 3),
            reason='；'.join(reasons),
            weather_influence=mood_influence
        )
    
    def get_adjusted_confidence(self, 
                                  emotion: str, 
                                  base_confidence: float, 
                                  weather: WeatherCondition) -> float:
        
        adjustment = self._calculate_adjustment(
            emotion, 50.0,
            weather.mood_influence,
            weather.is_comfortable,
            weather.light_level,
            weather.temperature
        )
        
        adjusted_confidence = base_confidence * adjustment.adjustment_factor
        return min(100.0, max(0.0, adjusted_confidence))
    
    def should_trigger_emotion(self, 
                                 emotion: str, 
                                 confidence: float, 
                                 weather: WeatherCondition) -> bool:
        
        adjustments = self.adjust_thresholds(weather)
        adjustment = adjustments.get(emotion)
        
        if adjustment is None:
            return confidence >= self.base_thresholds.get(emotion, 40.0)
        
        return confidence >= adjustment.adjusted_threshold


class EnvironmentEmpathySystem:
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        
        self.weather_api = ChangchunWeatherAPI(
            use_mock=self.config.get('use_mock_weather', True)
        )
        
        self.threshold_adjuster = ThresholdAdjuster(
            config=self.config.get('threshold_config')
        )
        
        self.current_weather: Optional[WeatherCondition] = None
        self.last_weather_update: Optional[datetime] = None
        self.weather_update_interval = self.config.get('weather_update_interval', 300)
        
        self._location = self.config.get('default_location', 'jingyue')
    
    def update_weather(self, force: bool = False) -> WeatherCondition:
        now = datetime.now()
        
        if not force and self.current_weather and self.last_weather_update:
            elapsed = (now - self.last_weather_update).total_seconds()
            if elapsed < self.weather_update_interval:
                return self.current_weather
        
        self.current_weather = self.weather_api.get_current_weather(self._location)
        self.last_weather_update = now
        
        return self.current_weather
    
    def get_weather_info(self) -> Dict:
        weather = self.update_weather()
        
        return {
            'weather': weather.to_dict(),
            'location_cn': self.weather_api._location_profiles.get(
                self._location, {}
            ).get('name_cn', self._location),
            'mood_influence': weather.mood_influence,
            'is_comfortable': weather.is_comfortable,
            'last_update': self.last_weather_update.isoformat() if self.last_weather_update else None
        }
    
    def apply_environmental_adjustment(self, 
                                         emotion_result: Dict,
                                         weather: Optional[WeatherCondition] = None) -> Dict:
        
        if weather is None:
            weather = self.update_weather()
        
        adjustments = self.threshold_adjuster.adjust_thresholds(weather)
        
        adjusted_result = emotion_result.copy()
        
        predictions = adjusted_result.get('predictions', {})
        adjusted_predictions = {}
        
        for emotion, confidence in predictions.items():
            adjusted_confidence = self.threshold_adjuster.get_adjusted_confidence(
                emotion, confidence, weather
            )
            adjusted_predictions[emotion] = adjusted_confidence
        
        total = sum(adjusted_predictions.values())
        if total > 0:
            for emotion in adjusted_predictions:
                adjusted_predictions[emotion] = (adjusted_predictions[emotion] / total) * 100
        
        dominant_emotion = max(adjusted_predictions, key=adjusted_predictions.get)
        
        adjusted_result['predictions'] = adjusted_predictions
        adjusted_result['emotion'] = dominant_emotion
        adjusted_result['emotion_cn'] = EMOTION_CONFIG['emotion_cn'].get(dominant_emotion, dominant_emotion)
        adjusted_result['confidence'] = adjusted_predictions[dominant_emotion]
        
        adjusted_result['environmental_adjustment'] = {
            'applied': True,
            'weather': weather.to_dict(),
            'threshold_adjustments': {
                emo: adj.to_dict() for emo, adj in adjustments.items()
            },
            'mood_influence': weather.mood_influence
        }
        
        return adjusted_result
    
    def get_environmental_context(self) -> Dict:
        weather = self.update_weather()
        
        context = {
            'location': self._location,
            'weather': weather.to_dict(),
            'mood_suggestions': self._generate_mood_suggestions(weather),
            'environmental_factors': self._extract_key_factors(weather)
        }
        
        return context
    
    def _generate_mood_suggestions(self, weather: WeatherCondition) -> List[Dict]:
        suggestions = []
        
        if weather.mood_influence == 'positive':
            suggestions.append({
                'type': 'encouragement',
                'title': '☀️ 好天气好心情',
                'content': '今天天气晴朗舒适，是享受生活的好日子！',
                'action': '建议多出去走走，感受长春的好天气'
            })
        elif weather.mood_influence == 'negative':
            suggestions.append({
                'type': 'comfort',
                'title': '🌧️ 阴雨天的关怀',
                'content': '天气有些阴沉，这可能影响心情是正常的。',
                'action': '建议做一些让自己开心的事情，比如听音乐或看喜欢的节目'
            })
        
        if not weather.is_comfortable:
            if weather.temperature > 30:
                suggestions.append({
                    'type': 'reminder',
                    'title': '🌡️ 高温提醒',
                    'content': '今天温度较高，注意防暑降温。',
                    'action': '多喝水，避免长时间在户外活动'
                })
            elif weather.temperature < 0:
                suggestions.append({
                    'type': 'reminder',
                    'title': '❄️ 低温提醒',
                    'content': '今天天气寒冷，注意保暖。',
                    'action': '适当增添衣物，保持身体温暖'
                })
        
        if weather.uv_index >= 7:
            suggestions.append({
                'type': 'reminder',
                'title': '☀️ 紫外线强烈',
                'content': f'今天紫外线指数为{weather.uv_index}，请注意防晒。',
                'action': '外出时涂抹防晒霜，佩戴太阳镜'
            })
        
        return suggestions
    
    def _extract_key_factors(self, weather: WeatherCondition) -> List[Dict]:
        factors = []
        
        factors.append({
            'factor': '天气类型',
            'value': weather.weather_type.value,
            'influence': weather.mood_influence
        })
        
        factors.append({
            'factor': '温度',
            'value': f'{weather.temperature}°C',
            'influence': '舒适' if weather.is_comfortable else '需注意'
        })
        
        factors.append({
            'factor': '光照水平',
            'value': weather.light_level.value,
            'influence': '积极' if weather.light_level in [LightLevel.BRIGHT, LightLevel.MODERATE] else '可能低落'
        })
        
        factors.append({
            'factor': '体感温度',
            'value': f'{weather.feels_like}°C',
            'influence': '正常'
        })
        
        return factors
