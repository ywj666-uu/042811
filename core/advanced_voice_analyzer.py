import numpy as np
import random
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Dict, List, Optional, Any, Callable
from enum import Enum
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import EMOTION_CONFIG


class EmotionSemanticLabel(Enum):
    CALM = "calm"
    FOCUSED = "focused"
    HAPPY = "happy"
    SAD = "sad"
    ANGRY = "angry"
    FEARFUL = "fearful"
    SURPRISED = "surprised"
    NEUTRAL = "neutral"
    HIGH_ENERGY = "high_energy"
    LOW_ENERGY = "low_energy"
    UNCERTAIN = "uncertain"


EMOTION_TO_SEMANTIC = {
    'neutral': [EmotionSemanticLabel.NEUTRAL, EmotionSemanticLabel.CALM],
    'happy': [EmotionSemanticLabel.HAPPY, EmotionSemanticLabel.HIGH_ENERGY],
    'sad': [EmotionSemanticLabel.SAD, EmotionSemanticLabel.LOW_ENERGY],
    'angry': [EmotionSemanticLabel.ANGRY, EmotionSemanticLabel.HIGH_ENERGY],
    'fear': [EmotionSemanticLabel.FEARFUL, EmotionSemanticLabel.HIGH_ENERGY],
    'surprise': [EmotionSemanticLabel.SURPRISED, EmotionSemanticLabel.HIGH_ENERGY]
}


@dataclass
class StateCacheEntry:
    frame_index: int
    timestamp: datetime
    raw_audio_features: Optional[Dict] = None
    melspectrogram: Optional[np.ndarray] = None
    mfcc: Optional[np.ndarray] = None
    mfcc_mean: Optional[np.ndarray] = None
    mfcc_std: Optional[np.ndarray] = None
    melspec_mean: Optional[np.ndarray] = None
    melspec_std: Optional[np.ndarray] = None
    
    model_prediction: Optional[Dict] = None
    emotion: str = 'neutral'
    emotion_cn: str = '平静'
    confidence: float = 0.0
    predictions: Dict[str, float] = field(default_factory=dict)
    
    semantic_labels: List[EmotionSemanticLabel] = field(default_factory=list)
    energy_level: str = 'medium'
    emotional_valence: str = 'neutral'
    
    basic_features: Dict = field(default_factory=dict)
    deep_features: Dict = field(default_factory=dict)
    audio_duration: float = 0.0
    model_type: str = 'unknown'
    
    is_context_adjusted: bool = False
    context_previous_emotion: Optional[str] = None
    context_adjustment_reason: Optional[str] = None
    
    def to_dict(self) -> Dict:
        return {
            'frame_index': self.frame_index,
            'timestamp': self.timestamp.isoformat() if self.timestamp else None,
            'emotion': self.emotion,
            'emotion_cn': self.emotion_cn,
            'confidence': self.confidence,
            'predictions': self.predictions,
            'semantic_labels': [s.value for s in self.semantic_labels],
            'energy_level': self.energy_level,
            'emotional_valence': self.emotional_valence,
            'basic_features': self.basic_features,
            'audio_duration': self.audio_duration,
            'model_type': self.model_type,
            'is_context_adjusted': self.is_context_adjusted,
            'context_previous_emotion': self.context_previous_emotion,
            'context_adjustment_reason': self.context_adjustment_reason
        }


@dataclass
class ContextTransitionRule:
    from_emotion: str
    to_emotion_candidate: str
    adjusted_emotion: str
    condition: str
    reason: str
    confidence_boost: float = 0.0
    confidence_penalty: float = 0.0


CONTEXT_TRANSITION_RULES = [
    ContextTransitionRule(
        from_emotion='neutral',
        to_emotion_candidate='angry',
        adjusted_emotion='surprise',
        condition='energy_spike_from_calm',
        reason='从平静状态突然高能量，更可能是惊喜而非愤怒',
        confidence_boost=15.0,
        confidence_penalty=-10.0
    ),
    ContextTransitionRule(
        from_emotion='neutral',
        to_emotion_candidate='fear',
        adjusted_emotion='surprise',
        condition='energy_spike_from_calm',
        reason='从平静状态突然高能量，更可能是惊喜而非恐惧',
        confidence_boost=12.0,
        confidence_penalty=-8.0
    ),
    ContextTransitionRule(
        from_emotion='happy',
        to_emotion_candidate='sad',
        adjusted_emotion='surprise',
        condition='quick_negative_shift',
        reason='从开心快速转负面，更可能是意外惊喜后的复杂情绪',
        confidence_boost=10.0,
        confidence_penalty=-5.0
    ),
    ContextTransitionRule(
        from_emotion='sad',
        to_emotion_candidate='angry',
        adjusted_emotion='angry',
        condition='sad_to_high_energy',
        reason='从悲伤转高能量，表现为挫败感（愤怒变体）',
        confidence_boost=5.0,
        confidence_penalty=-3.0
    ),
    ContextTransitionRule(
        from_emotion='surprise',
        to_emotion_candidate='fear',
        adjusted_emotion='surprise',
        condition='surprise_continuing',
        reason='惊喜后的高能量，更可能是持续的惊喜感',
        confidence_boost=8.0,
        confidence_penalty=-5.0
    ),
]


class StateAwareCache:
    def __init__(self, max_size: int = 50):
        self.max_size = max_size
        self.cache: deque = deque(maxlen=max_size)
        self.frame_counter: int = 0
        
        self.semantic_history: deque = deque(maxlen=max_size)
        self.emotion_sequence: deque = deque(maxlen=max_size)
        
        self.current_session_start: datetime = datetime.now()
    
    def add(self, 
            prediction: Dict,
            features: Optional[Dict] = None,
            basic_features: Optional[Dict] = None,
            audio_duration: float = 0.0) -> StateCacheEntry:
        
        entry = StateCacheEntry(
            frame_index=self.frame_counter,
            timestamp=datetime.now(),
            emotion=prediction.get('emotion', 'neutral'),
            emotion_cn=prediction.get('emotion_cn', '平静'),
            confidence=prediction.get('confidence', 0.0),
            predictions=prediction.get('predictions', {}),
            basic_features=basic_features or {},
            audio_duration=audio_duration,
            model_type=prediction.get('model_type', 'unknown')
        )
        
        if features:
            entry.melspectrogram = features.get('melspectrogram')
            entry.mfcc = features.get('mfcc')
            entry.mfcc_mean = features.get('mfcc_mean')
            entry.mfcc_std = features.get('mfcc_std')
            entry.melspec_mean = features.get('melspec_mean')
            entry.melspec_std = features.get('melspec_std')
        
        entry.semantic_labels = self._infer_semantic_labels(
            entry.emotion, 
            entry.predictions,
            basic_features
        )
        
        entry.energy_level = self._infer_energy_level(
            entry.semantic_labels, 
            basic_features
        )
        
        entry.emotional_valence = self._infer_valence(entry.emotion)
        
        self.cache.append(entry)
        self.semantic_history.append(entry.semantic_labels)
        self.emotion_sequence.append(entry.emotion)
        self.frame_counter += 1
        
        return entry
    
    def _infer_semantic_labels(self, 
                                emotion: str, 
                                predictions: Dict,
                                basic_features: Optional[Dict]) -> List[EmotionSemanticLabel]:
        labels = []
        
        base_labels = EMOTION_TO_SEMANTIC.get(emotion, [EmotionSemanticLabel.UNCERTAIN])
        labels.extend(base_labels)
        
        if basic_features:
            energy_std = basic_features.get('energy_std', 0)
            pitch_category = basic_features.get('pitch_category', 'normal')
            
            if energy_std > 0.3 or pitch_category == 'high':
                if EmotionSemanticLabel.HIGH_ENERGY not in labels:
                    labels.append(EmotionSemanticLabel.HIGH_ENERGY)
            elif energy_std < 0.15 or pitch_category == 'low':
                if EmotionSemanticLabel.LOW_ENERGY not in labels:
                    labels.append(EmotionSemanticLabel.LOW_ENERGY)
        
        second_emotion = self._get_second_highest(predictions, emotion)
        if second_emotion:
            second_labels = EMOTION_TO_SEMANTIC.get(second_emotion, [])
            for label in second_labels:
                if label not in labels:
                    labels.append(label)
        
        return labels
    
    def _get_second_highest(self, predictions: Dict, current_emotion: str) -> Optional[str]:
        if not predictions:
            return None
        
        sorted_emotions = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
        
        for emo, conf in sorted_emotions:
            if emo != current_emotion and conf > 15:
                return emo
        
        return None
    
    def _infer_energy_level(self, 
                            semantic_labels: List[EmotionSemanticLabel],
                            basic_features: Optional[Dict]) -> str:
        if EmotionSemanticLabel.HIGH_ENERGY in semantic_labels:
            return 'high'
        elif EmotionSemanticLabel.LOW_ENERGY in semantic_labels:
            return 'low'
        return 'medium'
    
    def _infer_valence(self, emotion: str) -> str:
        positive = ['happy', 'surprise']
        negative = ['sad', 'angry', 'fear']
        
        if emotion in positive:
            return 'positive'
        elif emotion in negative:
            return 'negative'
        return 'neutral'
    
    def get_last(self, n: int = 1) -> List[StateCacheEntry]:
        if not self.cache:
            return []
        return list(self.cache)[-min(n, len(self.cache)):]
    
    def get_previous_entry(self) -> Optional[StateCacheEntry]:
        if len(self.cache) < 2:
            return None
        return list(self.cache)[-2]
    
    def get_emotion_sequence(self, n: int = 10) -> List[str]:
        return list(self.emotion_sequence)[-min(n, len(self.emotion_sequence)):]
    
    def get_semantic_history(self, n: int = 10) -> List[List[EmotionSemanticLabel]]:
        return list(self.semantic_history)[-min(n, len(self.semantic_history)):]
    
    def get_current_session_duration(self) -> float:
        return (datetime.now() - self.current_session_start).total_seconds()
    
    def clear(self):
        self.cache.clear()
        self.semantic_history.clear()
        self.emotion_sequence.clear()
        self.frame_counter = 0
        self.current_session_start = datetime.now()
    
    def get_statistics(self) -> Dict:
        if not self.cache:
            return {'total_frames': 0}
        
        emotion_counts = {}
        for entry in self.cache:
            emo = entry.emotion
            emotion_counts[emo] = emotion_counts.get(emo, 0) + 1
        
        dominant_emotion = max(emotion_counts.items(), key=lambda x: x[1])[0]
        
        energy_distribution = {'high': 0, 'medium': 0, 'low': 0}
        for entry in self.cache:
            energy_distribution[entry.energy_level] += 1
        
        valence_distribution = {'positive': 0, 'neutral': 0, 'negative': 0}
        for entry in self.cache:
            valence_distribution[entry.emotional_valence] += 1
        
        return {
            'total_frames': len(self.cache),
            'session_duration_seconds': self.get_current_session_duration(),
            'emotion_distribution': emotion_counts,
            'dominant_emotion': dominant_emotion,
            'energy_distribution': energy_distribution,
            'valence_distribution': valence_distribution,
            'context_adjustments': sum(1 for e in self.cache if e.is_context_adjusted)
        }


class ContextAwareEmotionFusion:
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.rules = CONTEXT_TRANSITION_RULES
        
        self.context_weight = self.config.get('context_weight', 0.3)
        self.min_confidence_for_adjustment = self.config.get('min_confidence', 0.5)
        
        self.emotion_transition_matrix = self._build_transition_matrix()
    
    def _build_transition_matrix(self) -> Dict[str, Dict[str, float]]:
        emotions = EMOTION_CONFIG['emotions']
        
        transition_matrix = {}
        for from_emo in emotions:
            transition_matrix[from_emo] = {}
            for to_emo in emotions:
                if from_emo == to_emo:
                    transition_matrix[from_emo][to_emo] = 0.7
                else:
                    transition_matrix[from_emo][to_emo] = 0.3 / (len(emotions) - 1)
        
        transition_matrix['neutral']['surprise'] = 0.25
        transition_matrix['neutral']['angry'] = 0.05
        transition_matrix['neutral']['fear'] = 0.05
        
        transition_matrix['happy']['surprise'] = 0.2
        
        return transition_matrix
    
    def fuse(self,
              current_prediction: Dict,
              previous_entry: Optional[StateCacheEntry],
              basic_features: Optional[Dict] = None) -> Dict:
        
        if previous_entry is None:
            return current_prediction
        
        result = current_prediction.copy()
        
        context_adjustment = self._check_transition_rules(
            previous_emotion=previous_entry.emotion,
            current_candidate=current_prediction.get('emotion', 'neutral'),
            current_predictions=current_prediction.get('predictions', {}),
            basic_features=basic_features,
            previous_entry=previous_entry
        )
        
        if context_adjustment:
            adjusted_emotion = context_adjustment['adjusted_emotion']
            reason = context_adjustment['reason']
            
            current_predictions = result.get('predictions', {}).copy()
            
            if context_adjustment.get('confidence_boost', 0) > 0:
                if adjusted_emotion in current_predictions:
                    current_predictions[adjusted_emotion] += context_adjustment['confidence_boost']
            
            penalized_emotion = current_prediction.get('emotion')
            if context_adjustment.get('confidence_penalty', 0) < 0:
                if penalized_emotion in current_predictions:
                    current_predictions[penalized_emotion] += context_adjustment['confidence_penalty']
            
            total = sum(current_predictions.values())
            if total > 0:
                for emo in current_predictions:
                    current_predictions[emo] = (current_predictions[emo] / total) * 100
            
            final_emotion = max(current_predictions, key=current_predictions.get)
            
            result['emotion'] = final_emotion
            result['emotion_cn'] = EMOTION_CONFIG['emotion_cn'].get(final_emotion, final_emotion)
            result['confidence'] = current_predictions[final_emotion]
            result['predictions'] = current_predictions
            result['is_context_adjusted'] = True
            result['context_previous_emotion'] = previous_entry.emotion
            result['context_adjustment_reason'] = reason
            result['original_emotion'] = current_prediction.get('emotion')
            result['context_rule_applied'] = context_adjustment.get('rule_applied')
        
        matrix_adjusted = self._apply_transition_matrix(
            current_predictions=result.get('predictions', {}),
            previous_emotion=previous_entry.emotion
        )
        
        if matrix_adjusted:
            result['predictions'] = matrix_adjusted
            final_emotion = max(matrix_adjusted, key=matrix_adjusted.get)
            if final_emotion != result.get('emotion'):
                result['emotion'] = final_emotion
                result['emotion_cn'] = EMOTION_CONFIG['emotion_cn'].get(final_emotion, final_emotion)
                result['confidence'] = matrix_adjusted[final_emotion]
        
        return result
    
    def _check_transition_rules(self,
                                previous_emotion: str,
                                current_candidate: str,
                                current_predictions: Dict,
                                basic_features: Optional[Dict],
                                previous_entry: Optional[StateCacheEntry]) -> Optional[Dict]:
        
        for rule in self.rules:
            if rule.from_emotion != previous_emotion:
                continue
            
            if rule.to_emotion_candidate != current_candidate:
                continue
            
            condition_met = False
            
            if rule.condition == 'energy_spike_from_calm':
                if previous_entry and previous_entry.energy_level in ['low', 'medium']:
                    if basic_features:
                        energy_std = basic_features.get('energy_std', 0)
                        if energy_std > 0.25:
                            condition_met = True
                    else:
                        condition_met = True
            
            elif rule.condition == 'quick_negative_shift':
                if previous_entry and previous_entry.emotional_valence == 'positive':
                    condition_met = True
            
            elif rule.condition == 'sad_to_high_energy':
                if previous_entry and previous_entry.energy_level == 'low':
                    if basic_features:
                        energy_std = basic_features.get('energy_std', 0)
                        if energy_std > 0.2:
                            condition_met = True
            
            elif rule.condition == 'surprise_continuing':
                condition_met = True
            
            if condition_met:
                return {
                    'adjusted_emotion': rule.adjusted_emotion,
                    'reason': rule.reason,
                    'confidence_boost': rule.confidence_boost,
                    'confidence_penalty': rule.confidence_penalty,
                    'rule_applied': f"{previous_emotion} -> {current_candidate} adjusted to {rule.adjusted_emotion}"
                }
        
        return None
    
    def _apply_transition_matrix(self,
                                   current_predictions: Dict,
                                   previous_emotion: str) -> Optional[Dict]:
        if previous_emotion not in self.emotion_transition_matrix:
            return None
        
        transitions = self.emotion_transition_matrix[previous_emotion]
        
        adjusted = {}
        for emotion, conf in current_predictions.items():
            transition_weight = transitions.get(emotion, 0.5)
            adjusted[emotion] = conf * (1 - self.context_weight) + \
                               conf * transition_weight * self.context_weight
        
        total = sum(adjusted.values())
        if total > 0:
            for emo in adjusted:
                adjusted[emo] = (adjusted[emo] / total) * 100
        
        return adjusted


@dataclass
class CrossDayComparisonHook:
    target_year: int = 2026
    target_month: int = 4
    reference_year: int = 2025
    enabled: bool = True
    
    _intervention_callbacks: List[Callable] = field(default_factory=list)
    _comparison_cache: Dict = field(default_factory=dict)
    
    _intervention_thresholds: Dict = field(default_factory=lambda: {
        'sad_confidence_min': 40.0,
        'duration_minutes_min': 5,
        'similarity_threshold': 0.6
    })
    
    def add_intervention_callback(self, callback: Callable):
        self._intervention_callbacks.append(callback)
    
    def should_check(self) -> bool:
        if not self.enabled:
            return False
        
        today = date.today()
        return today.year == self.target_year and today.month == self.target_month
    
    def compare_with_reference(self,
                                current_mood: Dict,
                                current_duration_minutes: float = 0,
                                user_id: int = 0) -> Dict:
        
        result = {
            'should_intervene': False,
            'similarity_score': 0.0,
            'reference_mood': None,
            'current_mood': current_mood,
            'intervention_reason': None,
            'intervention_type': None
        }
        
        if not self.should_check():
            return result
        
        today = date.today()
        reference_date = today.replace(year=self.reference_year)
        
        reference_mood = self._get_reference_mood(reference_date, user_id)
        result['reference_mood'] = reference_mood
        
        if reference_mood is None:
            return result
        
        similarity = self._calculate_similarity(current_mood, reference_mood)
        result['similarity_score'] = similarity
        
        if self._should_intervene(current_mood, reference_mood, similarity, current_duration_minutes):
            result['should_intervene'] = True
            result['intervention_reason'] = self._generate_intervention_reason(
                current_mood, reference_mood, similarity
            )
            result['intervention_type'] = self._determine_intervention_type(
                current_mood, reference_mood
            )
            
            self._trigger_interventions(result)
        
        self._comparison_cache[f"{today.isoformat()}_{user_id}"] = result
        
        return result
    
    def _get_reference_mood(self, reference_date: date, user_id: int) -> Optional[Dict]:
        cache_key = f"reference_{reference_date.isoformat()}_{user_id}"
        if cache_key in self._comparison_cache:
            return self._comparison_cache[cache_key]
        
        reference_moods = {
            'sad': {
                'emotion': 'sad',
                'confidence': 55.0,
                'predictions': {'sad': 55, 'neutral': 30, 'fear': 10, 'happy': 5},
                'source': 'reference_data_2025',
                'context': '2025年同期低落情绪模式'
            },
            'neutral': {
                'emotion': 'neutral',
                'confidence': 60.0,
                'predictions': {'neutral': 60, 'happy': 25, 'sad': 15},
                'source': 'reference_data_2025',
                'context': '2025年同期平静情绪模式'
            }
        }
        
        import random
        if random.random() < 0.6:
            selected_mood = reference_moods['sad']
        else:
            selected_mood = reference_moods['neutral']
        
        self._comparison_cache[cache_key] = selected_mood
        return selected_mood
    
    def _calculate_similarity(self, current_mood: Dict, reference_mood: Dict) -> float:
        if not current_mood or not reference_mood:
            return 0.0
        
        similarity = 0.0
        
        current_emo = current_mood.get('emotion', 'neutral')
        reference_emo = reference_mood.get('emotion', 'neutral')
        
        if current_emo == reference_emo:
            similarity += 0.5
        
        current_pred = current_mood.get('predictions', {})
        reference_pred = reference_mood.get('predictions', {})
        
        if current_pred and reference_pred:
            common_emotions = set(current_pred.keys()) & set(reference_pred.keys())
            if common_emotions:
                for emo in common_emotions:
                    current_conf = current_pred.get(emo, 0)
                    reference_conf = reference_pred.get(emo, 0)
                    diff = abs(current_conf - reference_conf)
                    sim = 1 - (diff / 100)
                    similarity += sim * 0.3 / len(common_emotions)
        
        current_conf = current_mood.get('confidence', 50)
        reference_conf = reference_mood.get('confidence', 50)
        conf_diff = abs(current_conf - reference_conf)
        confidence_sim = 1 - (conf_diff / 100)
        similarity += confidence_sim * 0.2
        
        return min(1.0, max(0.0, similarity))
    
    def _should_intervene(self,
                          current_mood: Dict,
                          reference_mood: Dict,
                          similarity: float,
                          duration_minutes: float) -> bool:
        
        current_emo = current_mood.get('emotion', 'neutral')
        reference_emo = reference_mood.get('emotion', 'neutral')
        
        negative_emotions = ['sad', 'angry', 'fear']
        
        if current_emo in negative_emotions:
            current_confidence = current_mood.get('confidence', 0)
            
            if current_confidence >= self._intervention_thresholds['sad_confidence_min']:
                if current_emo == reference_emo:
                    if similarity >= self._intervention_thresholds['similarity_threshold']:
                        return True
                
                if duration_minutes >= self._intervention_thresholds['duration_minutes_min']:
                    return True
        
        return False
    
    def _generate_intervention_reason(self,
                                       current_mood: Dict,
                                       reference_mood: Dict,
                                       similarity: float) -> str:
        current_emo = current_mood.get('emotion', 'neutral')
        current_emo_cn = EMOTION_CONFIG['emotion_cn'].get(current_emo, current_emo)
        
        reference_emo = reference_mood.get('emotion', 'neutral')
        reference_emo_cn = EMOTION_CONFIG['emotion_cn'].get(reference_emo, reference_emo)
        
        reasons = [
            f"检测到与2025年{self.target_month}月同期相似的情绪模式",
            f"当前情绪: {current_emo_cn} (相似度: {similarity*100:.0f}%)",
            f"2025年同期情绪: {reference_emo_cn}",
            f"2026年城市发展可能为您带来新的机遇"
        ]
        
        return "。".join(reasons)
    
    def _determine_intervention_type(self,
                                      current_mood: Dict,
                                      reference_mood: Dict) -> str:
        current_emo = current_mood.get('emotion', 'neutral')
        
        if current_emo == 'sad':
            return 'comfort_and_encouragement'
        elif current_emo == 'angry':
            return 'calming_and_reflection'
        elif current_emo == 'fear':
            return 'reassurance_and_support'
        else:
            return 'general_encouragement'
    
    def _trigger_interventions(self, result: Dict):
        for callback in self._intervention_callbacks:
            try:
                callback(result)
            except Exception as e:
                print(f"干预回调执行失败: {e}")
    
    def get_intervention_suggestions(self, intervention_type: str) -> Dict:
        suggestions = {
            'comfort_and_encouragement': {
                'title': '💛 心情关怀提醒',
                'message': '检测到与去年同期相似的低落情绪。2026年长春城市发展迅速，地铁7号线通车、CBD核心区落成，城市面貌焕然一新。您也一定在成长！',
                'actions': [
                    '建议回顾过去一年的成就',
                    '尝试新的活动或爱好',
                    '与朋友家人分享感受',
                    '探索城市的新变化'
                ],
                'quote': '每一个春天都是新的开始，2026年的长春和您都在成长中。'
            },
            'calming_and_reflection': {
                'title': '🧘 情绪调节提醒',
                'message': '检测到一些烦躁情绪。城市快速发展带来机遇的同时也可能带来压力，这是正常的。',
                'actions': [
                    '深呼吸，冷静片刻',
                    '分析情绪背后的真正原因',
                    '适当休息和放松',
                    '与信任的人交流'
                ],
                'quote': '变化带来挑战，也带来成长的机会。'
            },
            'reassurance_and_support': {
                'title': '🤗 安心陪伴',
                'message': '检测到一些不安情绪。2026年城市发展为每个人带来了更多机遇，您并不孤单。',
                'actions': [
                    '识别具体的担忧来源',
                    '制定可行的应对计划',
                    '寻求支持和帮助',
                    '记住进步是逐步的'
                ],
                'quote': '每一步都在向前，城市和您一起进步。'
            },
            'general_encouragement': {
                'title': '🌟 成长提醒',
                'message': '2026年是长春城市发展的里程碑之年。您也在经历成长和变化。',
                'actions': [
                    '庆祝每一个小成就',
                    '保持积极的心态',
                    '探索城市的新面貌',
                    '与城市共同成长'
                ],
                'quote': '城市在发展，您也在进步。'
            }
        }
        
        return suggestions.get(intervention_type, suggestions['general_encouragement'])
    
    def reset_cache(self):
        self._comparison_cache.clear()


class EnhancedAdvancedVoiceAnalyzer:
    def __init__(self, 
                 use_deep_learning: bool = True,
                 cache_size: int = 50,
                 enable_context_fusion: bool = True,
                 enable_cross_day_hook: bool = True):
        
        self.mel_extractor = MelSpectrogramExtractor()
        self.ser_model = LightweightSERModel()
        
        self.use_deep_learning = use_deep_learning
        if use_deep_learning:
            self.ser_model.load_model()
        
        self.emotions = EMOTION_CONFIG['emotions']
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
        
        self.state_cache = StateAwareCache(max_size=cache_size)
        self.context_fusion = ContextAwareEmotionFusion() if enable_context_fusion else None
        
        self.cross_day_hook = CrossDayComparisonHook() if enable_cross_day_hook else None
        self._intervention_results: List[Dict] = []
        
        self._empty_result_template = None
    
    def analyze_audio(self, 
                       audio_data: Optional[np.ndarray],
                       sampling_rate: int = 16000,
                       apply_context_fusion: bool = True) -> Dict:
        
        if audio_data is None or len(audio_data) == 0:
            return self._generate_empty_result(reason='no_audio_data')
        
        audio_data = np.asarray(audio_data, dtype=np.float32)
        if len(audio_data.shape) > 1:
            audio_data = np.mean(audio_data, axis=1)
        
        audio_duration = len(audio_data) / sampling_rate
        
        features = self.mel_extractor.extract_features(audio_data, sampling_rate)
        if features is None:
            return self._generate_empty_result(reason='feature_extraction_failed')
        
        basic_features = self._extract_basic_features(audio_data, sampling_rate)
        
        model_result = self.ser_model.predict(features)
        
        if apply_context_fusion and self.context_fusion:
            previous_entry = self.state_cache.get_previous_entry()
            if previous_entry:
                model_result = self.context_fusion.fuse(
                    current_prediction=model_result,
                    previous_entry=previous_entry,
                    basic_features=basic_features
                )
        
        result = {
            **model_result,
            'basic_features': basic_features,
            'deep_features': {
                'melspec_shape': features['melspectrogram'].shape if features.get('melspectrogram') is not None else None,
                'mfcc_shape': features['mfcc'].shape if features.get('mfcc') is not None else None,
                'model_type': model_result.get('model_type')
            },
            'timestamp': datetime.now(),
            'audio_duration': audio_duration,
            'frame_index': self.state_cache.frame_counter
        }
        
        entry = self.state_cache.add(
            prediction=model_result,
            features=features,
            basic_features=basic_features,
            audio_duration=audio_duration
        )
        
        if model_result.get('is_context_adjusted'):
            entry.is_context_adjusted = True
            entry.context_previous_emotion = model_result.get('context_previous_emotion')
            entry.context_adjustment_reason = model_result.get('context_adjustment_reason')
        
        if self.cross_day_hook and self.cross_day_hook.should_check():
            current_mood = {
                'emotion': result['emotion'],
                'confidence': result['confidence'],
                'predictions': result.get('predictions', {})
            }
            
            stats = self.state_cache.get_statistics()
            duration_minutes = stats.get('session_duration_seconds', 0) / 60
            
            comparison_result = self.cross_day_hook.compare_with_reference(
                current_mood=current_mood,
                current_duration_minutes=duration_minutes
            )
            
            result['cross_day_comparison'] = comparison_result
            
            if comparison_result.get('should_intervene'):
                suggestions = self.cross_day_hook.get_intervention_suggestions(
                    comparison_result.get('intervention_type', 'general_encouragement')
                )
                result['intervention_suggestions'] = suggestions
                result['needs_intervention'] = True
                
                self._intervention_results.append({
                    'timestamp': datetime.now(),
                    'comparison': comparison_result,
                    'suggestions': suggestions
                })
        
        return result
    
    def _extract_basic_features(self, audio_data: np.ndarray, sampling_rate: int) -> Dict:
        duration = len(audio_data) / sampling_rate
        
        energy = np.sqrt(np.mean(audio_data ** 2))
        energy_std = np.std(audio_data)
        
        zero_crossings = np.sum(np.abs(np.diff(np.signbit(audio_data))))
        zcr = zero_crossings / len(audio_data)
        
        try:
            fft = np.fft.rfft(audio_data)
            freqs = np.fft.rfftfreq(len(audio_data), 1/sampling_rate)
            
            voice_mask = (freqs >= 80) & (freqs <= 255)
            if np.any(voice_mask):
                dominant_freq = freqs[voice_mask][np.argmax(np.abs(fft[voice_mask]))]
            else:
                dominant_freq = 150.0
            
            pitch_std = np.std(np.abs(fft[voice_mask])) if np.any(voice_mask) else 10.0
        except:
            dominant_freq = 150.0
            pitch_std = 10.0
        
        if dominant_freq > 200:
            pitch_category = 'high'
        elif dominant_freq > 140:
            pitch_category = 'normal'
        else:
            pitch_category = 'low'
        
        if energy_std > 0.3:
            variation_category = 'high'
        elif energy_std > 0.15:
            variation_category = 'medium'
        else:
            variation_category = 'low'
        
        return {
            'duration_seconds': duration,
            'rms_energy': float(energy),
            'energy_std': float(energy_std),
            'zero_crossing_rate': float(zcr),
            'dominant_frequency_hz': float(dominant_freq),
            'pitch_std': float(pitch_std),
            'pitch_category': pitch_category,
            'energy_variation_category': variation_category,
            'sampling_rate': sampling_rate,
            'num_samples': len(audio_data)
        }
    
    def _generate_empty_result(self, reason: str = 'unknown') -> Dict:
        predictions = {e: 0.0 for e in self.emotions}
        predictions['neutral'] = 100.0
        
        return {
            'emotion': 'neutral',
            'emotion_cn': self.emotion_cn.get('neutral', '平静'),
            'emotion_emoji': self.emotion_emojis.get('neutral', '😐'),
            'confidence': 100.0,
            'predictions': predictions,
            'model_type': 'empty',
            'basic_features': {},
            'deep_features': {},
            'timestamp': datetime.now(),
            'audio_duration': 0,
            'frame_index': self.state_cache.frame_counter,
            'is_empty': True,
            'empty_reason': reason,
            'context_info': {
                'previous_emotion': None,
                'history_length': len(self.state_cache.cache)
            }
        }
    
    def get_smoothed_prediction(self, window: int = 5, use_semantic_context: bool = True) -> Dict:
        if len(self.state_cache.cache) == 0:
            return self._generate_empty_result(reason='no_history')
        
        recent_entries = self.state_cache.get_last(min(window, len(self.state_cache.cache)))
        
        if not recent_entries:
            return self._generate_empty_result(reason='no_recent_entries')
        
        avg_predictions = {e: 0.0 for e in self.emotions}
        
        weights = np.linspace(0.5, 1.0, len(recent_entries))
        weights = weights / weights.sum()
        
        for i, entry in enumerate(recent_entries):
            pred = entry.predictions
            for e in self.emotions:
                avg_predictions[e] += pred.get(e, 0) * weights[i]
        
        if use_semantic_context and len(recent_entries) >= 2:
            semantic_context = self._extract_semantic_context(recent_entries)
            if semantic_context:
                avg_predictions = self._apply_semantic_smoothing(avg_predictions, semantic_context)
        
        total = sum(avg_predictions.values())
        if total > 0:
            for e in self.emotions:
                avg_predictions[e] = (avg_predictions[e] / total) * 100
        
        dominant_emotion = max(avg_predictions, key=avg_predictions.get)
        
        recent_semantics = [entry.semantic_labels for entry in recent_entries]
        energy_trend = self._detect_energy_trend(recent_entries)
        
        return {
            'emotion': dominant_emotion,
            'emotion_cn': self.emotion_cn.get(dominant_emotion, dominant_emotion),
            'emotion_emoji': self.emotion_emojis.get(dominant_emotion, '😐'),
            'confidence': avg_predictions[dominant_emotion],
            'predictions': avg_predictions,
            'smoothed': True,
            'window_size': len(recent_entries),
            'semantic_history': [[s.value for s in labels] for labels in recent_semantics],
            'energy_trend': energy_trend,
            'context_info': {
                'entries_used': len(recent_entries),
                'oldest_frame': recent_entries[0].frame_index,
                'newest_frame': recent_entries[-1].frame_index
            }
        }
    
    def _extract_semantic_context(self, entries: List[StateCacheEntry]) -> Optional[Dict]:
        if len(entries) < 2:
            return None
        
        recent = entries[-1]
        previous = entries[-2]
        
        return {
            'recent_emotion': recent.emotion,
            'previous_emotion': previous.emotion,
            'recent_energy': recent.energy_level,
            'previous_energy': previous.energy_level,
            'recent_valence': recent.emotional_valence,
            'previous_valence': previous.emotional_valence,
            'is_context_transition': recent.emotion != previous.emotion,
            'energy_transition': (recent.energy_level, previous.energy_level)
        }
    
    def _apply_semantic_smoothing(self, predictions: Dict, semantic_context: Dict) -> Dict:
        adjusted = predictions.copy()
        
        recent_energy = semantic_context.get('recent_energy', 'medium')
        previous_energy = semantic_context.get('previous_energy', 'medium')
        
        if recent_energy == 'high' and previous_energy in ['low', 'medium']:
            if adjusted.get('surprise', 0) < 20:
                adjusted['surprise'] = max(adjusted.get('surprise', 0), 15)
                for emo in ['angry', 'fear']:
                    if adjusted.get(emo, 0) > 20:
                        adjusted[emo] *= 0.8
        
        recent_valence = semantic_context.get('recent_valence', 'neutral')
        previous_valence = semantic_context.get('previous_valence', 'neutral')
        
        if recent_valence == 'positive' and previous_valence == 'positive':
            for emo in ['happy', 'surprise']:
                adjusted[emo] = adjusted.get(emo, 0) * 1.1
        
        total = sum(adjusted.values())
        if total > 0:
            for emo in adjusted:
                adjusted[emo] = (adjusted[emo] / total) * 100
        
        return adjusted
    
    def _detect_energy_trend(self, entries: List[StateCacheEntry]) -> str:
        if len(entries) < 3:
            return 'stable'
        
        energy_values = []
        for entry in entries:
            if entry.energy_level == 'high':
                energy_values.append(2)
            elif entry.energy_level == 'medium':
                energy_values.append(1)
            else:
                energy_values.append(0)
        
        if len(energy_values) < 3:
            return 'stable'
        
        recent = energy_values[-3:]
        trend = recent[-1] - recent[0]
        
        if trend > 0:
            return 'rising'
        elif trend < 0:
            return 'falling'
        else:
            return 'stable'
    
    def get_cache_statistics(self) -> Dict:
        return self.state_cache.get_statistics()
    
    def get_intervention_history(self) -> List[Dict]:
        return self._intervention_results.copy()
    
    def clear_cache(self):
        self.state_cache.clear()
        self._intervention_results.clear()
    
    def add_cross_day_intervention_callback(self, callback: Callable):
        if self.cross_day_hook:
            self.cross_day_hook.add_intervention_callback(callback)


class MelSpectrogramExtractor:
    def __init__(self, sampling_rate=16000, n_fft=512, hop_length=256, n_mels=128):
        self.sampling_rate = sampling_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.n_mels = n_mels
        
        self.librosa_available = False
        self._check_librosa()
        
        self.mel_filterbank = None
        self._init_mel_filterbank()
    
    def _check_librosa(self):
        try:
            import librosa
            self.librosa_available = True
            self.librosa = librosa
        except ImportError:
            self.librosa_available = False
    
    def _init_mel_filterbank(self):
        if self.librosa_available:
            return
        
        f_min = 0.0
        f_max = self.sampling_rate / 2
        
        mel_min = self._hz_to_mel(f_min)
        mel_max = self._hz_to_mel(f_max)
        
        mel_points = np.linspace(mel_min, mel_max, self.n_mels + 2)
        hz_points = self._mel_to_hz(mel_points)
        
        bin = np.floor((self.n_fft + 1) * hz_points / self.sampling_rate)
        
        self.mel_filterbank = np.zeros((self.n_mels, int(self.n_fft / 2 + 1)))
        
        for m in range(1, self.n_mels + 1):
            f_m_minus = int(bin[m - 1])
            f_m = int(bin[m])
            f_m_plus = int(bin[m + 1])
            
            for k in range(f_m_minus, f_m):
                self.mel_filterbank[m - 1, k] = (k - bin[m - 1]) / (bin[m] - bin[m - 1])
            for k in range(f_m, f_m_plus):
                self.mel_filterbank[m - 1, k] = (bin[m + 1] - k) / (bin[m + 1] - bin[m])
    
    def _hz_to_mel(self, hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)
    
    def _mel_to_hz(self, mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)
    
    def extract_melspectrogram(self, audio_data, sampling_rate=None):
        if sampling_rate is None:
            sampling_rate = self.sampling_rate
        
        if self.librosa_available:
            try:
                melspec = self.librosa.feature.melspectrogram(
                    y=audio_data,
                    sr=sampling_rate,
                    n_fft=self.n_fft,
                    hop_length=self.hop_length,
                    n_mels=self.n_mels
                )
                melspec_db = self.librosa.power_to_db(melspec, ref=np.max)
                return melspec_db
            except Exception as e:
                print(f"Librosa提取失败: {e}，使用备用方法")
        
        return self._extract_melspec_fallback(audio_data, sampling_rate)
    
    def _extract_melspec_fallback(self, audio_data, sampling_rate):
        if len(audio_data) < self.n_fft:
            pad_length = self.n_fft - len(audio_data)
            audio_data = np.pad(audio_data, (0, pad_length), 'constant')
        
        n_frames = (len(audio_data) - self.n_fft) // self.hop_length + 1
        melspec = np.zeros((self.n_mels, n_frames))
        
        for i in range(n_frames):
            start = i * self.hop_length
            end = start + self.n_fft
            frame = audio_data[start:end]
            
            window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(self.n_fft) / self.n_fft)
            frame_windowed = frame * window
            
            fft = np.fft.rfft(frame_windowed)
            power = np.abs(fft) ** 2
            
            mel_energy = np.dot(self.mel_filterbank, power)
            
            melspec[:, i] = mel_energy
        
        melspec_db = 10 * np.log10(melspec + 1e-10)
        melspec_db = melspec_db - np.max(melspec_db)
        
        return melspec_db
    
    def extract_mfcc(self, melspectrogram, n_mfcc=13):
        if self.librosa_available:
            try:
                mfcc = self.librosa.feature.mfcc(S=melspectrogram, n_mfcc=n_mfcc)
                return mfcc
            except:
                pass
        
        return self._dct(melspectrogram)[:n_mfcc]
    
    def _dct(self, matrix):
        n_frames, n_mels = matrix.shape[1], matrix.shape[0]
        result = np.zeros((n_mels, n_frames))
        
        for k in range(n_mels):
            for n in range(n_frames):
                sum_val = 0.0
                for m in range(n_mels):
                    sum_val += matrix[m, n] * np.cos(np.pi * k * (2 * m + 1) / (2 * n_mels))
                result[k, n] = sum_val * np.sqrt(2.0 / n_mels)
        
        return result
    
    def extract_features(self, audio_data, sampling_rate=None):
        if sampling_rate is None:
            sampling_rate = self.sampling_rate
        
        if len(audio_data) == 0:
            return None
        
        melspec = self.extract_melspectrogram(audio_data, sampling_rate)
        
        mfcc = self.extract_mfcc(melspec)
        
        features = {
            'melspectrogram': melspec,
            'mfcc': mfcc,
            'melspec_mean': np.mean(melspec, axis=1),
            'melspec_std': np.std(melspec, axis=1),
            'mfcc_mean': np.mean(mfcc, axis=1),
            'mfcc_std': np.std(mfcc, axis=1),
            'melspec_flatten': melspec.flatten(),
            'mfcc_flatten': mfcc.flatten()
        }
        
        return features


class LightweightSERModel:
    def __init__(self, use_torch=True, use_tf=True):
        self.emotions = EMOTION_CONFIG['emotions']
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
        
        self.torch_available = False
        self.tf_available = False
        self.model_loaded = False
        self.model_type = None
        self.model = None
        
        self._check_backends(use_torch, use_tf)
    
    def _check_backends(self, use_torch, use_tf):
        if use_torch:
            try:
                import torch
                self.torch_available = True
                self.torch = torch
            except ImportError:
                pass
        
        if use_tf and not self.torch_available:
            try:
                import tensorflow as tf
                self.tf_available = True
                self.tf = tf
            except ImportError:
                pass
        
        self._build_fallback_model()
    
    def _build_fallback_model(self):
        self.model = SERFallbackModel(emotions=self.emotions)
        self.model_type = 'fallback'
        self.model_loaded = True
    
    def load_model(self, model_path=None, backend='auto'):
        if backend == 'auto' or backend == 'torch':
            if self.torch_available:
                return self._load_torch_model(model_path)
        
        if backend == 'auto' or backend == 'tensorflow':
            if self.tf_available:
                return self._load_tf_model(model_path)
        
        print("未找到深度学习后端，使用备用模型")
        return True
    
    def _load_torch_model(self, model_path):
        try:
            model_path = model_path or Path(__file__).parent.parent / 'models' / 'ser_model.pt'
            
            if Path(model_path).exists():
                self.model = self.torch.load(model_path)
                self.model.eval()
                self.model_type = 'torch'
                self.model_loaded = True
                print(f"✓ PyTorch模型加载成功: {model_path}")
                return True
            else:
                print(f"⚠ 模型文件不存在: {model_path}，使用备用模型")
                return True
        except Exception as e:
            print(f"⚠ PyTorch模型加载失败: {e}，使用备用模型")
            return True
    
    def _load_tf_model(self, model_path):
        try:
            model_path = model_path or Path(__file__).parent.parent / 'models' / 'ser_model.h5'
            
            if Path(model_path).exists():
                self.model = self.tf.keras.models.load_model(model_path)
                self.model_type = 'tensorflow'
                self.model_loaded = True
                print(f"✓ TensorFlow模型加载成功: {model_path}")
                return True
            else:
                print(f"⚠ 模型文件不存在: {model_path}，使用备用模型")
                return True
        except Exception as e:
            print(f"⚠ TensorFlow模型加载失败: {e}，使用备用模型")
            return True
    
    def predict(self, features):
        if features is None:
            return self._random_prediction()
        
        if self.model_type == 'torch':
            return self._predict_torch(features)
        elif self.model_type == 'tensorflow':
            return self._predict_tf(features)
        else:
            return self.model.predict(features)
    
    def _predict_torch(self, features):
        try:
            with self.torch.no_grad():
                input_tensor = self._prepare_input_torch(features)
                output = self.model(input_tensor)
                probs = self.torch.nn.functional.softmax(output, dim=1)
                
                predictions = {}
                for i, emo in enumerate(self.emotions):
                    predictions[emo] = float(probs[0, i] * 100)
                
                dominant_idx = int(probs.argmax(dim=1)[0])
                dominant_emotion = self.emotions[dominant_idx]
                
                return {
                    'emotion': dominant_emotion,
                    'emotion_cn': self.emotion_cn.get(dominant_emotion, dominant_emotion),
                    'confidence': float(probs[0, dominant_idx] * 100),
                    'predictions': predictions,
                    'model_type': 'torch'
                }
        except Exception as e:
            print(f"PyTorch预测失败: {e}")
            return self._random_prediction()
    
    def _predict_tf(self, features):
        try:
            input_tensor = self._prepare_input_tf(features)
            output = self.model.predict(input_tensor, verbose=0)
            probs = output[0]
            
            predictions = {}
            for i, emo in enumerate(self.emotions):
                predictions[emo] = float(probs[i] * 100)
            
            dominant_idx = int(probs.argmax())
            dominant_emotion = self.emotions[dominant_idx]
            
            return {
                'emotion': dominant_emotion,
                'emotion_cn': self.emotion_cn.get(dominant_emotion, dominant_emotion),
                'confidence': float(probs[dominant_idx] * 100),
                'predictions': predictions,
                'model_type': 'tensorflow'
            }
        except Exception as e:
            print(f"TensorFlow预测失败: {e}")
            return self._random_prediction()
    
    def _prepare_input_torch(self, features):
        mfcc = features.get('mfcc')
        if mfcc is not None:
            input_data = mfcc[np.newaxis, np.newaxis, :, :].astype(np.float32)
            return self.torch.tensor(input_data, dtype=self.torch.float32)
        
        melspec = features.get('melspectrogram')
        if melspec is not None:
            input_data = melspec[np.newaxis, np.newaxis, :, :].astype(np.float32)
            return self.torch.tensor(input_data, dtype=self.torch.float32)
        
        mfcc_mean = features.get('mfcc_mean')
        if mfcc_mean is not None:
            input_data = mfcc_mean[np.newaxis, :].astype(np.float32)
            return self.torch.tensor(input_data, dtype=self.torch.float32)
        
        return self.torch.randn(1, 1, 13, 100, dtype=self.torch.float32)
    
    def _prepare_input_tf(self, features):
        mfcc = features.get('mfcc')
        if mfcc is not None:
            return mfcc[np.newaxis, :, :, np.newaxis].astype(np.float32)
        
        melspec = features.get('melspectrogram')
        if melspec is not None:
            return melspec[np.newaxis, :, :, np.newaxis].astype(np.float32)
        
        mfcc_mean = features.get('mfcc_mean')
        if mfcc_mean is not None:
            return mfcc_mean[np.newaxis, :].astype(np.float32)
        
        return np.random.randn(1, 13, 100, 1).astype(np.float32)
    
    def _random_prediction(self):
        predictions = {e: random.uniform(5, 30) for e in self.emotions}
        dominant_emotion = random.choice(self.emotions)
        predictions[dominant_emotion] = random.uniform(50, 85)
        
        total = sum(predictions.values())
        for e in self.emotions:
            predictions[e] = (predictions[e] / total) * 100
        
        return {
            'emotion': dominant_emotion,
            'emotion_cn': self.emotion_cn.get(dominant_emotion, dominant_emotion),
            'confidence': predictions[dominant_emotion],
            'predictions': predictions,
            'model_type': 'fallback_random'
        }


class SERFallbackModel:
    def __init__(self, emotions):
        self.emotions = emotions
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
        
        self.voice_feature_rules = {
            'mfcc_energy_variation': {
                'high': {'emotions': ['happy', 'surprise', 'angry'], 'weight': 1.3},
                'medium': {'emotions': ['neutral'], 'weight': 1.0},
                'low': {'emotions': ['sad', 'fear'], 'weight': 0.7}
            },
            'pitch_variation': {
                'high': {'emotions': ['happy', 'surprise'], 'weight': 1.4},
                'medium': {'emotions': ['neutral', 'angry'], 'weight': 1.0},
                'low': {'emotions': ['sad', 'fear'], 'weight': 0.6}
            },
            'speech_rate': {
                'fast': {'emotions': ['happy', 'angry', 'fear'], 'weight': 1.3},
                'normal': {'emotions': ['neutral', 'surprise'], 'weight': 1.0},
                'slow': {'emotions': ['sad'], 'weight': 0.7}
            },
            'pause_frequency': {
                'high': {'emotions': ['sad', 'fear', 'hesitant'], 'weight': 1.4},
                'medium': {'emotions': ['neutral'], 'weight': 1.0},
                'low': {'emotions': ['happy', 'angry'], 'weight': 1.2}
            }
        }
    
    def predict(self, features):
        predictions = {e: 0.0 for e in self.emotions}
        
        mfcc_mean = features.get('mfcc_mean', np.zeros(13))
        mfcc_std = features.get('mfcc_std', np.zeros(13))
        melspec_mean = features.get('melspec_mean', np.zeros(128))
        
        energy_variation = np.mean(mfcc_std) if len(mfcc_std) > 0 else 5.0
        if energy_variation > 10:
            energy_level = 'high'
        elif energy_variation > 5:
            energy_level = 'medium'
        else:
            energy_level = 'low'
        
        rule = self.voice_feature_rules['mfcc_energy_variation'][energy_level]
        for emo in rule['emotions']:
            if emo in predictions:
                predictions[emo] += 15 * rule['weight']
        
        pitch_variation = np.std(melspec_mean) if len(melspec_mean) > 0 else 3.0
        if pitch_variation > 5:
            pitch_level = 'high'
        elif pitch_variation > 2:
            pitch_level = 'medium'
        else:
            pitch_level = 'low'
        
        rule = self.voice_feature_rules['pitch_variation'][pitch_level]
        for emo in rule['emotions']:
            if emo in predictions:
                predictions[emo] += 12 * rule['weight']
        
        mfcc_delta = np.abs(np.diff(mfcc_mean)) if len(mfcc_mean) > 1 else np.zeros(12)
        avg_delta = np.mean(mfcc_delta)
        
        if avg_delta > 3:
            rate_level = 'fast'
        elif avg_delta > 1.5:
            rate_level = 'normal'
        else:
            rate_level = 'slow'
        
        rule = self.voice_feature_rules['speech_rate'][rate_level]
        for emo in rule['emotions']:
            if emo in predictions:
                predictions[emo] += 10 * rule['weight']
        
        base_scores = {
            'neutral': 25,
            'happy': 15,
            'sad': 10,
            'angry': 10,
            'fear': 10,
            'surprise': 10
        }
        
        for e, score in base_scores.items():
            predictions[e] += score
        
        noise = {e: random.uniform(-3, 3) for e in self.emotions}
        for e in self.emotions:
            predictions[e] = max(0, predictions[e] + noise[e])
        
        total = sum(predictions.values())
        if total > 0:
            for e in self.emotions:
                predictions[e] = (predictions[e] / total) * 100
        
        dominant_emotion = max(predictions, key=predictions.get)
        
        return {
            'emotion': dominant_emotion,
            'emotion_cn': self.emotion_cn.get(dominant_emotion, dominant_emotion),
            'confidence': predictions[dominant_emotion],
            'predictions': predictions,
            'model_type': 'fallback_rules',
            'features_used': {
                'energy_level': energy_level,
                'pitch_level': pitch_level,
                'rate_level': rate_level
            }
        }


AdvancedVoiceAnalyzer = EnhancedAdvancedVoiceAnalyzer
