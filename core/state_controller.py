from enum import Enum
from typing import Dict, List, Callable, Optional, Any
from collections import deque
from datetime import datetime, timedelta
from dataclasses import dataclass, field
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from config import EMOTION_CONFIG


class EmotionState(Enum):
    UNKNOWN = "unknown"
    NEUTRAL = "neutral"
    CALM = "calm"
    FOCUSED = "focused"
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    FEARFUL = "fearful"
    SURPRISED = "surprised"
    FRUSTRATED = "frustrated"
    TIRED = "tired"
    EXCITED = "excited"


class SystemMode(Enum):
    NORMAL = "normal"
    FLOW = "flow"
    CALMING = "calming"
    CHEERING = "cheering"
    FOCUS_ASSIST = "focus_assist"
    REST_REMINDER = "rest_reminder"
    CITY_ROAMING = "city_roaming"
    ENVIRONMENT_AWARE = "environment_aware"


@dataclass
class EmotionFrame:
    emotion: str
    confidence: float
    predictions: Dict[str, float] = field(default_factory=dict)
    source: str = "unknown"
    timestamp: datetime = field(default_factory=datetime.now)
    facial_data: Optional[Dict] = None
    voice_data: Optional[Dict] = None
    text_data: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            'emotion': self.emotion,
            'confidence': self.confidence,
            'predictions': self.predictions,
            'source': self.source,
            'timestamp': self.timestamp.isoformat(),
            'facial_data': self.facial_data,
            'voice_data': self.voice_data,
            'text_data': self.text_data
        }


@dataclass
class StateTransition:
    from_state: EmotionState
    to_state: EmotionState
    from_mode: SystemMode
    to_mode: SystemMode
    reason: str
    timestamp: datetime = field(default_factory=datetime.now)
    metadata: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            'from_state': self.from_state.value,
            'to_state': self.to_state.value,
            'from_mode': self.from_mode.value,
            'to_mode': self.to_mode.value,
            'reason': self.reason,
            'timestamp': self.timestamp.isoformat(),
            'metadata': self.metadata
        }


class StateController:
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        
        self.current_emotion_state = EmotionState.NEUTRAL
        self.current_system_mode = SystemMode.NORMAL
        
        self.emotion_history = deque(maxlen=self.config.get('history_size', 60))
        self.mode_history = deque(maxlen=self.config.get('mode_history_size', 20))
        self.transition_history = deque(maxlen=self.config.get('transition_history_size', 50))
        
        self.state_listeners: List[Callable] = []
        self.mode_listeners: List[Callable] = []
        self.transition_listeners: List[Callable] = []
        
        self.consecutive_frames = {
            'neutral_calm': 0,
            'focused': 0,
            'sad': 0,
            'angry': 0,
            'tired': 0,
        }
        
        self.mode_start_time: Optional[datetime] = None
        self.current_session_start: datetime = datetime.now()
        
        self.flow_mode_threshold = self.config.get('flow_mode_threshold', {
            'consecutive_frames': 10,
            'min_confidence': 0.6,
            'duration_seconds': 30
        })
        
        self.calming_threshold = self.config.get('calming_threshold', {
            'consecutive_frames': 5,
            'min_confidence': 0.5
        })
        
        self.cheering_threshold = self.config.get('cheering_threshold', {
            'consecutive_frames': 8,
            'min_confidence': 0.5
        })
        
        self.rest_reminder_threshold = self.config.get('rest_reminder_threshold', {
            'focus_duration_minutes': 50,
            'tired_frames': 10
        })
        
        self.city_roaming_threshold = self.config.get('city_roaming_threshold', {
            'consecutive_sad_frames': 8,
            'min_confidence': 40.0,
            'duration_minutes': 5
        })
        
        self.environment_empathy_config = self.config.get('environment_empathy', {
            'enabled': True,
            'default_location': 'jingyue',
            'weather_update_interval': 300,
            'apply_threshold_adjustment': True
        })
        
        self.focus_duration = 0
        self.last_rest_reminder: Optional[datetime] = None
        self.last_roaming_recommendation: Optional[datetime] = None
        self.last_weather_update: Optional[datetime] = None
        
        self.current_weather: Optional[Dict] = None
        self.environment_empathy_system = None
        self.city_roaming_mode = None
        self.roaming_database = None
        
        self._init_environment_systems()
        
        self.emotions = EMOTION_CONFIG['emotions']
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
    
    def _init_environment_systems(self):
        if self.environment_empathy_config.get('enabled', True):
            try:
                from services.environment_empathy import EnvironmentEmpathySystem
                self.environment_empathy_system = EnvironmentEmpathySystem(
                    config=self.environment_empathy_config
                )
                self.current_weather = self.environment_empathy_system.get_weather_info()
                self.last_weather_update = datetime.now()
                print(f"✓ 环境共情系统初始化成功")
            except ImportError as e:
                print(f"⚠ 环境共情系统导入失败: {e}")
        
        try:
            from services.city_roaming import CityRoamingMode
            self.city_roaming_mode = CityRoamingMode(config=self.config.get('city_roaming'))
            print(f"✓ 城市漫游模式初始化成功")
        except ImportError as e:
            print(f"⚠ 城市漫游模式导入失败: {e}")
        
        try:
            from models.voice_database import CityRoamingDatabase
            self.roaming_database = CityRoamingDatabase()
            print(f"✓ 城市漫游数据库初始化成功")
        except ImportError as e:
            print(f"⚠ 城市漫游数据库导入失败: {e}")
    
    def add_state_listener(self, callback: Callable[[EmotionState, Dict], None]):
        self.state_listeners.append(callback)
    
    def add_mode_listener(self, callback: Callable[[SystemMode, Dict], None]):
        self.mode_listeners.append(callback)
    
    def add_transition_listener(self, callback: Callable[[StateTransition], None]):
        self.transition_listeners.append(callback)
    
    def process_emotion_frame(self, frame: EmotionFrame) -> Dict:
        self.emotion_history.append(frame)
        
        new_state = self._determine_emotion_state(frame)
        
        state_changed = self._update_emotion_state(new_state, frame)
        
        mode_changed = self._evaluate_mode_transition(frame)
        
        self._update_consecutive_counters(frame)
        
        result = {
            'current_state': self.current_emotion_state.value,
            'current_mode': self.current_system_mode.value,
            'state_changed': state_changed,
            'mode_changed': mode_changed,
            'consecutive_counters': self.consecutive_frames.copy(),
            'mode_duration': self._get_mode_duration(),
            'session_duration': self._get_session_duration()
        }
        
        return result
    
    def process_multimodal_data(self, 
                                 facial_emotion: Optional[Dict] = None,
                                 voice_emotion: Optional[Dict] = None,
                                 text_content: Optional[str] = None) -> Dict:
        
        fused_emotion = self._fuse_emotions(facial_emotion, voice_emotion, text_content)
        
        frame = EmotionFrame(
            emotion=fused_emotion['emotion'],
            confidence=fused_emotion['confidence'],
            predictions=fused_emotion.get('predictions', {}),
            source=fused_emotion.get('source', 'multimodal'),
            facial_data=facial_emotion,
            voice_data=voice_emotion,
            text_data=text_content
        )
        
        return self.process_emotion_frame(frame)
    
    def _fuse_emotions(self, 
                       facial_emotion: Optional[Dict],
                       voice_emotion: Optional[Dict],
                       text_content: Optional[str]) -> Dict:
        
        sources = []
        weights = []
        
        if facial_emotion:
            sources.append(('facial', facial_emotion))
            weights.append(0.4)
        
        if voice_emotion:
            sources.append(('voice', voice_emotion))
            weights.append(0.4)
        
        if text_content:
            text_sentiment = self._simple_text_sentiment(text_content)
            sources.append(('text', text_sentiment))
            weights.append(0.2)
        
        if not sources:
            return {
                'emotion': 'neutral',
                'confidence': 0.5,
                'predictions': {e: 1/len(self.emotions) for e in self.emotions},
                'source': 'default'
            }
        
        total_weight = sum(weights)
        normalized_weights = [w / total_weight for w in weights]
        
        combined_predictions = {e: 0.0 for e in self.emotions}
        
        for (_, emotion_data), weight in zip(sources, normalized_weights):
            pred = emotion_data.get('predictions', {})
            for e in self.emotions:
                combined_predictions[e] += pred.get(e, 0) * weight
        
        dominant_emotion = max(combined_predictions, key=combined_predictions.get)
        confidence = combined_predictions[dominant_emotion]
        
        return {
            'emotion': dominant_emotion,
            'confidence': confidence,
            'predictions': combined_predictions,
            'source': 'fused'
        }
    
    def _simple_text_sentiment(self, text: str) -> Dict:
        positive_words = ['开心', '快乐', '高兴', '幸福', '好', '棒', '喜欢', '爱', '兴奋', '期待']
        negative_words = ['难过', '伤心', '痛苦', '悲伤', '坏', '差', '讨厌', '恨', '生气', '愤怒', '害怕', '恐惧']
        tired_words = ['累', '困', '疲惫', '不想动', '好累', '想睡']
        calm_words = ['平静', '冷静', '放松', '专注', '认真', '集中']
        
        positive_count = sum(1 for w in positive_words if w in text)
        negative_count = sum(1 for w in negative_words if w in text)
        tired_count = sum(1 for w in tired_words if w in text)
        calm_count = sum(1 for w in calm_words if w in text)
        
        predictions = {e: 10.0 for e in self.emotions}
        
        if positive_count > negative_count and positive_count > tired_count:
            predictions['happy'] = 60.0
            confidence = 0.7
            emotion = 'happy'
        elif negative_count > positive_count and negative_count > tired_count:
            predictions['sad'] = 40.0
            predictions['angry'] = 20.0
            confidence = 0.6
            emotion = 'sad'
        elif tired_count > positive_count and tired_count > negative_count:
            predictions['neutral'] = 50.0
            confidence = 0.55
            emotion = 'neutral'
        elif calm_count > 0:
            predictions['neutral'] = 55.0
            confidence = 0.6
            emotion = 'neutral'
        else:
            predictions['neutral'] = 50.0
            confidence = 0.5
            emotion = 'neutral'
        
        total = sum(predictions.values())
        for e in predictions:
            predictions[e] = (predictions[e] / total) * 100
        
        return {
            'emotion': emotion,
            'confidence': confidence * 100,
            'predictions': predictions
        }
    
    def _determine_emotion_state(self, frame: EmotionFrame) -> EmotionState:
        emotion = frame.emotion.lower()
        confidence = frame.confidence / 100.0
        
        voice_data = frame.voice_data or {}
        voice_features = voice_data.get('basic_features', {})
        
        if emotion == 'neutral':
            if confidence > 0.7:
                energy_var = voice_features.get('energy_variation_category', '')
                if energy_var == 'low' or confidence > 0.85:
                    return EmotionState.CALM
            return EmotionState.NEUTRAL
        
        elif emotion == 'happy':
            pitch_var = voice_features.get('pitch_category', '')
            if pitch_var == 'high' and confidence > 0.7:
                return EmotionState.EXCITED
            return EmotionState.HAPPY
        
        elif emotion == 'sad':
            return EmotionState.SAD
        
        elif emotion == 'angry':
            return EmotionState.ANGRY
        
        elif emotion == 'fear':
            return EmotionState.FEARFUL
        
        elif emotion == 'surprise':
            return EmotionState.SURPRISED
        
        return EmotionState.UNKNOWN
    
    def _update_emotion_state(self, new_state: EmotionState, frame: EmotionFrame) -> bool:
        if new_state == self.current_emotion_state:
            return False
        
        old_state = self.current_emotion_state
        self.current_emotion_state = new_state
        
        for listener in self.state_listeners:
            try:
                listener(new_state, {'old_state': old_state, 'frame': frame})
            except Exception as e:
                print(f"状态监听器错误: {e}")
        
        return True
    
    def _evaluate_mode_transition(self, frame: EmotionFrame) -> bool:
        current_mode = self.current_system_mode
        new_mode = current_mode
        transition_reason = ""
        transition_metadata = {}
        
        if self.current_system_mode == SystemMode.NORMAL:
            if self._should_enter_flow_mode(frame):
                new_mode = SystemMode.FLOW
                transition_reason = "检测到连续的平静/专注状态，进入心流模式"
                transition_metadata = {
                    'consecutive_frames': self.consecutive_frames['neutral_calm'],
                    'focus_duration': self.focus_duration
                }
            
            elif self._should_enter_calming_mode(frame):
                new_mode = SystemMode.CALMING
                transition_reason = "检测到负面情绪，进入安抚模式"
                transition_metadata = {
                    'consecutive_negative': self.consecutive_frames['sad'] + self.consecutive_frames['angry']
                }
            
            elif self._should_enter_cheering_mode(frame):
                new_mode = SystemMode.CHEERING
                transition_reason = "检测到连续低落情绪，进入鼓励模式"
                transition_metadata = {
                    'consecutive_sad': self.consecutive_frames['sad']
                }
            
            elif self._should_enter_rest_reminder():
                new_mode = SystemMode.REST_REMINDER
                transition_reason = "长时间专注后，提醒休息"
                transition_metadata = {
                    'focus_duration_minutes': self.focus_duration / 60
                }
        
        elif self.current_system_mode == SystemMode.FLOW:
            if not self._should_maintain_flow_mode(frame):
                new_mode = SystemMode.NORMAL
                transition_reason = "心流状态中断，返回正常模式"
                transition_metadata = {
                    'flow_duration': self._get_mode_duration()
                }
        
        elif self.current_system_mode == SystemMode.CALMING:
            if self._should_exit_calming_mode(frame):
                new_mode = SystemMode.NORMAL
                transition_reason = "情绪已稳定，返回正常模式"
                transition_metadata = {
                    'calming_duration': self._get_mode_duration()
                }
        
        elif self.current_system_mode == SystemMode.CHEERING:
            if self._should_exit_cheering_mode(frame):
                new_mode = SystemMode.NORMAL
                transition_reason = "情绪已改善，返回正常模式"
                transition_metadata = {
                    'cheering_duration': self._get_mode_duration()
                }
        
        elif self.current_system_mode == SystemMode.REST_REMINDER:
            new_mode = SystemMode.NORMAL
            transition_reason = "休息提醒已发送，返回正常模式"
            self.last_rest_reminder = datetime.now()
        
        elif self.current_system_mode == SystemMode.CITY_ROAMING:
            if self._should_exit_city_roaming_mode(frame):
                new_mode = SystemMode.NORMAL
                transition_reason = "城市漫游推荐已展示，返回正常模式"
                transition_metadata = {
                    'roaming_duration': self._get_mode_duration()
                }
        
        if new_mode == current_mode and self.current_system_mode == SystemMode.NORMAL:
            if self._should_enter_city_roaming_mode(frame):
                new_mode = SystemMode.CITY_ROAMING
                transition_reason = "检测到持续低落情绪，触发城市漫游模式"
                transition_metadata = {
                    'consecutive_sad': self.consecutive_frames['sad'],
                    'current_emotion': frame.emotion,
                    'current_weather': self.current_weather
                }
        
        if new_mode != current_mode:
            transition = StateTransition(
                from_state=self.current_emotion_state,
                to_state=self.current_emotion_state,
                from_mode=current_mode,
                to_mode=new_mode,
                reason=transition_reason,
                metadata=transition_metadata
            )
            
            self.transition_history.append(transition)
            self.mode_history.append({
                'mode': new_mode,
                'start_time': datetime.now(),
                'reason': transition_reason
            })
            
            self.current_system_mode = new_mode
            self.mode_start_time = datetime.now()
            
            for listener in self.mode_listeners:
                try:
                    listener(new_mode, {
                        'old_mode': current_mode,
                        'transition': transition,
                        'metadata': transition_metadata
                    })
                except Exception as e:
                    print(f"模式监听器错误: {e}")
            
            for listener in self.transition_listeners:
                try:
                    listener(transition)
                except Exception as e:
                    print(f"转换监听器错误: {e}")
            
            return True
        
        return False
    
    def _update_consecutive_counters(self, frame: EmotionFrame):
        emotion = frame.emotion
        state = self.current_emotion_state
        confidence = frame.confidence / 100.0
        
        for key in self.consecutive_frames:
            self.consecutive_frames[key] += 1
        
        for key in list(self.consecutive_frames.keys()):
            reset = False
            
            if key == 'neutral_calm':
                if emotion not in ['neutral'] or state not in [EmotionState.NEUTRAL, EmotionState.CALM]:
                    reset = True
            elif key == 'focused':
                if state not in [EmotionState.CALM, EmotionState.NEUTRAL]:
                    reset = True
            elif key == 'sad':
                if emotion != 'sad':
                    reset = True
            elif key == 'angry':
                if emotion != 'angry':
                    reset = True
            elif key == 'tired':
                if confidence < 0.5 or emotion not in ['neutral', 'sad']:
                    reset = True
            
            if reset:
                self.consecutive_frames[key] = 0
        
        if self.current_system_mode in [SystemMode.FLOW, SystemMode.FOCUS_ASSIST]:
            self.focus_duration += 1
    
    def _should_enter_flow_mode(self, frame: EmotionFrame) -> bool:
        threshold = self.flow_mode_threshold
        
        if self.consecutive_frames['neutral_calm'] >= threshold['consecutive_frames']:
            if frame.confidence / 100.0 >= threshold['min_confidence']:
                return True
        
        return False
    
    def _should_maintain_flow_mode(self, frame: EmotionFrame) -> bool:
        if frame.emotion in ['neutral'] and frame.confidence > 50:
            return True
        return self.consecutive_frames['neutral_calm'] > 3
    
    def _should_enter_calming_mode(self, frame: EmotionFrame) -> bool:
        threshold = self.calming_threshold
        
        if self.consecutive_frames['angry'] >= threshold['consecutive_frames']:
            return True
        
        if self.consecutive_frames['sad'] >= threshold['consecutive_frames'] * 1.5:
            return True
        
        return False
    
    def _should_exit_calming_mode(self, frame: EmotionFrame) -> bool:
        if frame.emotion in ['happy', 'neutral'] and frame.confidence > 60:
            return self.consecutive_frames['neutral_calm'] >= 5
        return False
    
    def _should_enter_cheering_mode(self, frame: EmotionFrame) -> bool:
        threshold = self.cheering_threshold
        return self.consecutive_frames['sad'] >= threshold['consecutive_frames']
    
    def _should_exit_cheering_mode(self, frame: EmotionFrame) -> bool:
        if frame.emotion == 'happy':
            return True
        return frame.emotion == 'neutral' and self.consecutive_frames['neutral_calm'] >= 10
    
    def _should_enter_rest_reminder(self) -> bool:
        threshold = self.rest_reminder_threshold
        
        if self.last_rest_reminder:
            elapsed = (datetime.now() - self.last_rest_reminder).total_seconds() / 60
            if elapsed < 30:
                return False
        
        if self.consecutive_frames['tired'] >= threshold['tired_frames']:
            return True
        
        if self.focus_duration >= threshold['focus_duration_minutes'] * 60:
            return True
        
        return False
    
    def _get_mode_duration(self) -> float:
        if self.mode_start_time is None:
            return 0.0
        return (datetime.now() - self.mode_start_time).total_seconds()
    
    def _get_session_duration(self) -> float:
        return (datetime.now() - self.current_session_start).total_seconds()
    
    def get_current_state(self) -> Dict:
        return {
            'emotion_state': self.current_emotion_state.value,
            'system_mode': self.current_system_mode.value,
            'emotion_state_cn': self._get_state_cn(self.current_emotion_state),
            'system_mode_cn': self._get_mode_cn(self.current_system_mode),
            'mode_duration_seconds': self._get_mode_duration(),
            'session_duration_seconds': self._get_session_duration(),
            'consecutive_counters': self.consecutive_frames.copy(),
            'focus_duration_seconds': self.focus_duration
        }
    
    def _get_state_cn(self, state: EmotionState) -> str:
        state_map = {
            EmotionState.NEUTRAL: '平静',
            EmotionState.CALM: '专注平静',
            EmotionState.FOCUSED: '专注',
            EmotionState.HAPPY: '开心',
            EmotionState.SAD: '难过',
            EmotionState.ANGRY: '生气',
            EmotionState.FEARFUL: '害怕',
            EmotionState.SURPRISED: '惊讶',
            EmotionState.FRUSTRATED: '沮丧',
            EmotionState.TIRED: '疲惫',
            EmotionState.EXCITED: '兴奋',
            EmotionState.UNKNOWN: '未知'
        }
        return state_map.get(state, state.value)
    
    def _get_mode_cn(self, mode: SystemMode) -> str:
        mode_map = {
            SystemMode.NORMAL: '正常模式',
            SystemMode.FLOW: '心流模式',
            SystemMode.CALMING: '安抚模式',
            SystemMode.CHEERING: '鼓励模式',
            SystemMode.FOCUS_ASSIST: '专注辅助模式',
            SystemMode.REST_REMINDER: '休息提醒模式',
            SystemMode.CITY_ROAMING: '城市漫游模式',
            SystemMode.ENVIRONMENT_AWARE: '环境感知模式'
        }
        return mode_map.get(mode, mode.value)
    
    def get_mode_configuration(self, mode: SystemMode) -> Dict:
        configs = {
            SystemMode.NORMAL: {
                'ui_theme': 'default',
                'hide_controls': False,
                'notification_level': 'normal',
                'ambient_light': 'off',
                'description': '标准操作模式，所有功能正常可用'
            },
            SystemMode.FLOW: {
                'ui_theme': 'dark_minimal',
                'hide_controls': True,
                'notification_level': 'minimal',
                'ambient_light': 'subtle',
                'auto_save': True,
                'distraction_block': True,
                'description': '心流模式：隐藏非必要控件，减少干扰，帮助保持专注',
                'features': [
                    '隐藏侧边栏和状态栏',
                    '切换深色极简主题',
                    '最小化通知干扰',
                    '启用自动保存',
                    '柔和的背景光效'
                ]
            },
            SystemMode.CALMING: {
                'ui_theme': 'warm_calming',
                'hide_controls': False,
                'notification_level': 'comfort',
                'ambient_light': 'warm_glow',
                'auto_comfort_messages': True,
                'description': '安抚模式：温暖配色，安抚情绪',
                'features': [
                    '温暖柔和的配色方案',
                    '推送安抚语录',
                    '长春暖阳氛围光效',
                    '建议深呼吸和放松'
                ]
            },
            SystemMode.CHEERING: {
                'ui_theme': 'bright_cheerful',
                'hide_controls': False,
                'notification_level': 'encouraging',
                'ambient_light': 'colorful',
                'auto_encouragement': True,
                'description': '鼓励模式：明亮配色，积极鼓励',
                'features': [
                    '明亮活泼的配色方案',
                    '推送鼓励语录',
                    '城市霓虹氛围光效',
                    '建议积极活动'
                ]
            },
            SystemMode.REST_REMINDER: {
                'ui_theme': 'soft',
                'hide_controls': False,
                'notification_level': 'reminder',
                'ambient_light': 'soft_pulse',
                'description': '休息提醒模式：提醒用户适当休息',
                'features': [
                    '显示20-20-20护眼提醒',
                    '建议站立活动',
                    '柔和的脉冲光效',
                    '记录休息时间'
                ]
            },
            SystemMode.CITY_ROAMING: {
                'ui_theme': 'adventure',
                'hide_controls': False,
                'notification_level': 'high',
                'ambient_light': 'colorful_vibrant',
                'description': '城市漫游模式：推荐长春本地打卡地，进行线下情绪疏导',
                'features': [
                    '根据情绪和天气推荐打卡地',
                    '展示地点详情和导航信息',
                    '记录出行和心情变化',
                    '城市发展背景关联'
                ]
            },
            SystemMode.ENVIRONMENT_AWARE: {
                'ui_theme': 'dynamic',
                'hide_controls': False,
                'notification_level': 'adaptive',
                'ambient_light': 'weather_matching',
                'description': '环境感知模式：根据实时天气动态调整情绪识别阈值',
                'features': [
                    '实时天气监测',
                    '动态情绪阈值调整',
                    '天气影响情绪分析',
                    '季节适配推荐'
                ]
            }
        }
        
        return configs.get(mode, configs[SystemMode.NORMAL])
    
    def get_statistics(self) -> Dict:
        emotion_counts = {}
        for frame in self.emotion_history:
            emo = frame.emotion
            emotion_counts[emo] = emotion_counts.get(emo, 0) + 1
        
        mode_counts = {}
        for entry in self.mode_history:
            mode = entry['mode'].value
            mode_counts[mode] = mode_counts.get(mode, 0) + 1
        
        return {
            'total_frames': len(self.emotion_history),
            'emotion_distribution': emotion_counts,
            'mode_distribution': mode_counts,
            'total_transitions': len(self.transition_history),
            'current_state': self.get_current_state()
        }
    
    def reset(self):
        self.current_emotion_state = EmotionState.NEUTRAL
        self.current_system_mode = SystemMode.NORMAL
        self.emotion_history.clear()
        self.mode_history.clear()
        self.transition_history.clear()
        
        for key in self.consecutive_frames:
            self.consecutive_frames[key] = 0
        
        self.mode_start_time = None
        self.current_session_start = datetime.now()
        self.focus_duration = 0
        self.last_rest_reminder = None
        self.last_roaming_recommendation = None
        self.last_weather_update = None
        self.current_weather = None
    
    def _should_enter_city_roaming_mode(self, frame: EmotionFrame) -> bool:
        if self.city_roaming_mode is None:
            return False
        
        if self.last_roaming_recommendation:
            elapsed = (datetime.now() - self.last_roaming_recommendation).total_seconds()
            if elapsed < 3600:
                return False
        
        threshold = self.city_roaming_threshold
        consecutive_sad = self.consecutive_frames.get('sad', 0)
        consecutive_angry = self.consecutive_frames.get('angry', 0)
        current_emotion = frame.emotion
        confidence = frame.confidence
        
        if current_emotion in ['sad', 'angry', 'fear'] and confidence >= threshold['min_confidence']:
            if consecutive_sad >= threshold['consecutive_sad_frames']:
                return True
            
            if consecutive_angry >= threshold['consecutive_sad_frames']:
                return True
        
        return False
    
    def _should_exit_city_roaming_mode(self, frame: EmotionFrame) -> bool:
        elapsed = self._get_mode_duration()
        if elapsed > 60:
            return True
        
        if frame.emotion in ['happy', 'neutral'] and frame.confidence > 50:
            return True
        
        return False
    
    def trigger_city_roaming(self, 
                               current_emotion: str,
                               confidence: float = 50.0,
                               user_id: int = 0) -> Optional[Dict]:
        
        if self.city_roaming_mode is None:
            return None
        
        weather_condition = None
        if self.current_weather and self.current_weather.get('weather'):
            weather_condition = self.current_weather.get('weather')
        
        recommendations = self.city_roaming_mode.get_recommendations(
            current_emotion=current_emotion,
            weather_condition=weather_condition
        )
        
        self.last_roaming_recommendation = datetime.now()
        
        if self.roaming_database:
            try:
                self.roaming_database.insert_roaming_recommendation(
                    user_id=user_id,
                    trigger_emotion=current_emotion,
                    trigger_confidence=confidence,
                    trigger_reason=recommendations.get('trigger_reason', ''),
                    recommendations=recommendations,
                    weather_context=self.current_weather,
                    emotion_context={'emotion': current_emotion, 'confidence': confidence}
                )
            except Exception as e:
                print(f"保存城市漫游推荐记录失败: {e}")
        
        return recommendations
    
    def update_weather(self, force: bool = False) -> Optional[Dict]:
        if self.environment_empathy_system is None:
            return self.current_weather
        
        interval = self.environment_empathy_config.get('weather_update_interval', 300)
        
        if not force and self.last_weather_update:
            elapsed = (datetime.now() - self.last_weather_update).total_seconds()
            if elapsed < interval:
                return self.current_weather
        
        self.current_weather = self.environment_empathy_system.get_weather_info()
        self.last_weather_update = datetime.now()
        
        if self.roaming_database and self.current_weather and self.current_weather.get('weather'):
            try:
                weather = self.current_weather.get('weather', {})
                location = self.current_weather.get('location_cn', '净月区')
                
                self.roaming_database.insert_weather_record(
                    location='jingyue',
                    location_cn=location,
                    weather_data=weather
                )
            except Exception as e:
                print(f"保存天气记录失败: {e}")
        
        return self.current_weather
    
    def apply_environmental_adjustment(self, emotion_result: Dict) -> Dict:
        if self.environment_empathy_system is None:
            return emotion_result
        
        if not self.environment_empathy_config.get('apply_threshold_adjustment', True):
            return emotion_result
        
        self.update_weather()
        
        return self.environment_empathy_system.apply_environmental_adjustment(emotion_result)
    
    def get_environmental_context(self) -> Dict:
        self.update_weather()
        
        context = {
            'weather': self.current_weather,
            'last_update': self.last_weather_update.isoformat() if self.last_weather_update else None,
            'is_enabled': self.environment_empathy_system is not None
        }
        
        if self.environment_empathy_system:
            env_context = self.environment_empathy_system.get_environmental_context()
            context.update(env_context)
        
        return context
    
    def record_spot_visit(self,
                           spot_id: str,
                           spot_name: str,
                           spot_name_cn: str,
                           mood_before: Optional[str] = None,
                           mood_after: Optional[str] = None,
                           rating: Optional[int] = None,
                           notes: Optional[str] = None,
                           user_id: int = 0) -> Optional[int]:
        
        if self.roaming_database is None:
            return None
        
        try:
            return self.roaming_database.insert_spot_visit(
                user_id=user_id,
                spot_id=spot_id,
                spot_name=spot_name,
                spot_name_cn=spot_name_cn,
                mood_before=mood_before,
                mood_after=mood_after,
                rating=rating,
                notes=notes
            )
        except Exception as e:
            print(f"记录地点访问失败: {e}")
            return None
    
    def get_roaming_statistics(self, user_id: int = 0) -> Dict:
        stats = {
            'total_recommendations': 0,
            'total_visits': 0,
            'popular_spots': [],
            'weather_stats': {}
        }
        
        if self.roaming_database is None:
            return stats
        
        try:
            from datetime import date, timedelta
            
            recommendations = self.roaming_database.get_recent_roaming_recommendations(user_id, limit=20)
            stats['total_recommendations'] = len(recommendations)
            
            visit_stats = self.roaming_database.get_spot_visit_stats(user_id)
            stats['total_visits'] = visit_stats.get('total_visits', 0)
            stats['popular_spots'] = visit_stats.get('spot_stats', [])
            
            today = date.today()
            start_date = today - timedelta(days=30)
            weather_stats = self.roaming_database.get_weather_stats('jingyue', start_date, today)
            stats['weather_stats'] = weather_stats
            
        except Exception as e:
            print(f"获取漫游统计失败: {e}")
        
        return stats
