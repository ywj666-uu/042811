import numpy as np
import random
import re
from collections import deque
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import EMOTION_CONFIG, LLM_API_CONFIG


class VoiceFeatureAnalyzer:
    def __init__(self):
        self.pyaudio_available = False
        self._check_pyaudio()
        
        self.voice_emotion_patterns = {
            'speech_rate': {
                'very_fast': {'min': 160, 'max': 1000, 'emotions': ['happy', 'angry', 'fear'], 'description': '语速过快'},
                'fast': {'min': 140, 'max': 160, 'emotions': ['happy', 'excited'], 'description': '语速较快'},
                'normal': {'min': 100, 'max': 140, 'emotions': ['neutral'], 'description': '语速正常'},
                'slow': {'min': 60, 'max': 100, 'emotions': ['sad', 'tired'], 'description': '语速较慢'},
                'very_slow': {'min': 0, 'max': 60, 'emotions': ['sad', 'depressed'], 'description': '语速过慢'}
            },
            'pitch_variation': {
                'high_variation': {'min': 50, 'max': 200, 'emotions': ['happy', 'surprise', 'excited'], 'description': '音调变化大'},
                'moderate': {'min': 20, 'max': 50, 'emotions': ['neutral', 'calm'], 'description': '音调适中'},
                'low_variation': {'min': 0, 'max': 20, 'emotions': ['sad', 'depressed', 'bored'], 'description': '音调变化小'}
            },
            'pitch_level': {
                'very_high': {'min': 250, 'max': 1000, 'emotions': ['fear', 'surprise', 'excited'], 'description': '音调很高'},
                'high': {'min': 180, 'max': 250, 'emotions': ['happy', 'surprise'], 'description': '音调较高'},
                'normal': {'min': 100, 'max': 180, 'emotions': ['neutral'], 'description': '音调正常'},
                'low': {'min': 60, 'max': 100, 'emotions': ['sad', 'calm'], 'description': '音调较低'},
                'very_low': {'min': 0, 'max': 60, 'emotions': ['sad', 'depressed'], 'description': '音调很低'}
            },
            'pause_pattern': {
                'frequent_long': {'min': 4, 'max': 100, 'emotions': ['sad', 'fear', 'hesitant'], 'description': '频繁停顿'},
                'occasional': {'min': 1, 'max': 4, 'emotions': ['neutral'], 'description': '偶尔停顿'},
                'few': {'min': 0, 'max': 1, 'emotions': ['happy', 'excited', 'confident'], 'description': '几乎不停顿'}
            },
            'voice_quality': {
                'trembling': {'emotions': ['fear', 'sad', 'nervous'], 'description': '声音颤抖'},
                'shaky': {'emotions': ['sad', 'insecure'], 'description': '声音不稳'},
                'monotone': {'emotions': ['sad', 'bored', 'depressed'], 'description': '语调单调'},
                'energetic': {'emotions': ['happy', 'excited'], 'description': '充满活力'},
                'calm': {'emotions': ['neutral', 'calm'], 'description': '平静稳定'}
            }
        }
        
        self.contradiction_patterns = {
            'forced_happiness': {
                'text_indicators': ['我很好', '我没事', '不用担心', '一切都好', '没问题', '我可以', '挺好的'],
                'voice_indicators': ['trembling', 'shaky', 'high_pitch_variation', 'very_slow', 'frequent_long_pauses'],
                'description': '强颜欢笑：嘴上说没事，但声音暴露了真实情绪',
                'emotion_correction': 'sad'
            },
            'suppressed_anger': {
                'text_indicators': ['算了吧', '无所谓', '就这样吧', '随便', '没事'],
                'voice_indicators': ['very_fast', 'high_pitch', 'tense'],
                'description': '压抑的愤怒：嘴上说算了，但语速和音调暴露了怒火',
                'emotion_correction': 'angry'
            },
            'hidden_fear': {
                'text_indicators': ['我不怕', '没关系', '可以的', '我能行'],
                'voice_indicators': ['trembling', 'very_high_pitch', 'frequent_pauses'],
                'description': '隐藏的恐惧：嘴上说不怕，但声音在颤抖',
                'emotion_correction': 'fear'
            }
        }
    
    def _check_pyaudio(self):
        try:
            import pyaudio
            self.pyaudio_available = True
        except ImportError:
            self.pyaudio_available = False
    
    def is_available(self):
        return self.pyaudio_available
    
    def analyze_voice_features(self, audio_data=None, sampling_rate=44100):
        if audio_data is None or not self.pyaudio_available:
            return self._generate_mock_voice_features()
        
        features = {}
        
        if isinstance(audio_data, np.ndarray):
            features['speech_rate_wpm'] = self._estimate_speech_rate(audio_data, sampling_rate)
            features['pitch_mean'] = self._estimate_pitch(audio_data, sampling_rate)
            features['pitch_std'] = np.std(self._estimate_pitch_frame_by_frame(audio_data, sampling_rate))
            features['pause_count'] = self._detect_pauses(audio_data)
            features['energy'] = np.sqrt(np.mean(audio_data**2))
            features['energy_std'] = np.std(np.abs(audio_data))
        
        return self._categorize_features(features)
    
    def _estimate_speech_rate(self, audio_data, sampling_rate):
        duration = len(audio_data) / sampling_rate
        syllables_estimate = len(audio_data) / (sampling_rate * 0.15)
        return syllables_estimate * 60 / duration if duration > 0 else 120
    
    def _estimate_pitch(self, audio_data, sampling_rate):
        if len(audio_data) < sampling_rate // 10:
            return 150
        
        fft_data = np.fft.fft(audio_data)
        freqs = np.fft.fftfreq(len(audio_data), 1/sampling_rate)
        
        positive_freqs = freqs[freqs > 0]
        positive_magnitudes = np.abs(fft_data[freqs > 0])
        
        voice_range_mask = (positive_freqs >= 60) & (positive_freqs <= 500)
        
        if np.any(voice_range_mask):
            dominant_freq = positive_freqs[voice_range_mask][np.argmax(positive_magnitudes[voice_range_mask])]
            return float(dominant_freq)
        
        return 150.0
    
    def _estimate_pitch_frame_by_frame(self, audio_data, sampling_rate):
        frame_size = int(sampling_rate * 0.02)
        pitches = []
        
        for i in range(0, len(audio_data) - frame_size, frame_size // 2):
            frame = audio_data[i:i+frame_size]
            pitch = self._estimate_pitch(frame, sampling_rate)
            if 60 <= pitch <= 500:
                pitches.append(pitch)
        
        return np.array(pitches) if pitches else np.array([150])
    
    def _detect_pauses(self, audio_data, threshold_ratio=0.1):
        if len(audio_data) == 0:
            return 0
        
        max_amplitude = np.max(np.abs(audio_data))
        if max_amplitude == 0:
            return 0
        
        threshold = max_amplitude * threshold_ratio
        
        pause_count = 0
        in_pause = False
        min_pause_samples = int(44100 * 0.2)
        
        current_pause_length = 0
        for sample in np.abs(audio_data):
            if sample < threshold:
                current_pause_length += 1
                if current_pause_length >= min_pause_samples and not in_pause:
                    in_pause = True
                    pause_count += 1
            else:
                current_pause_length = 0
                in_pause = False
        
        return pause_count
    
    def _categorize_features(self, features):
        categorized = {
            'speech_rate_category': 'normal',
            'pitch_level_category': 'normal',
            'pitch_variation_category': 'moderate',
            'pause_category': 'occasional',
            'voice_quality_category': 'calm',
            'raw_features': features
        }
        
        wpm = features.get('speech_rate_wpm', 120)
        for category, params in self.voice_emotion_patterns['speech_rate'].items():
            if params['min'] <= wpm < params['max']:
                categorized['speech_rate_category'] = category
                break
        
        pitch_mean = features.get('pitch_mean', 150)
        for category, params in self.voice_emotion_patterns['pitch_level'].items():
            if params['min'] <= pitch_mean < params['max']:
                categorized['pitch_level_category'] = category
                break
        
        pitch_std = features.get('pitch_std', 25)
        for category, params in self.voice_emotion_patterns['pitch_variation'].items():
            if params['min'] <= pitch_std < params['max']:
                categorized['pitch_variation_category'] = category
                break
        
        pause_count = features.get('pause_count', 2)
        for category, params in self.voice_emotion_patterns['pause_pattern'].items():
            if params['min'] <= pause_count < params['max']:
                categorized['pause_category'] = category
                break
        
        return categorized
    
    def _generate_mock_voice_features(self):
        features = {
            'speech_rate_wpm': random.uniform(90, 150),
            'pitch_mean': random.uniform(100, 200),
            'pitch_std': random.uniform(15, 60),
            'pause_count': random.randint(0, 5),
            'energy': random.uniform(0.3, 0.8),
            'energy_std': random.uniform(0.1, 0.4)
        }
        
        return self._categorize_features(features)
    
    def infer_emotion_from_voice(self, voice_features):
        emotion_scores = {e: 0.0 for e in EMOTION_CONFIG['emotions']}
        
        speech_category = voice_features.get('speech_rate_category', 'normal')
        speech_pattern = self.voice_emotion_patterns['speech_rate'].get(speech_category, {})
        for emo in speech_pattern.get('emotions', []):
            if emo in emotion_scores:
                emotion_scores[emo] += 20
        
        pitch_category = voice_features.get('pitch_level_category', 'normal')
        pitch_pattern = self.voice_emotion_patterns['pitch_level'].get(pitch_category, {})
        for emo in pitch_pattern.get('emotions', []):
            if emo in emotion_scores:
                emotion_scores[emo] += 15
        
        var_category = voice_features.get('pitch_variation_category', 'moderate')
        var_pattern = self.voice_emotion_patterns['pitch_variation'].get(var_category, {})
        for emo in var_pattern.get('emotions', []):
            if emo in emotion_scores:
                emotion_scores[emo] += 15
        
        pause_category = voice_features.get('pause_category', 'occasional')
        pause_pattern = self.voice_emotion_patterns['pause_pattern'].get(pause_category, {})
        for emo in pause_pattern.get('emotions', []):
            if emo in emotion_scores:
                emotion_scores[emo] += 10
        
        emotion_scores['neutral'] = max(emotion_scores.get('neutral', 0), 10)
        
        total = sum(emotion_scores.values())
        if total > 0:
            for e in emotion_scores:
                emotion_scores[e] = (emotion_scores[e] / total) * 100
        
        dominant_emotion = max(emotion_scores, key=emotion_scores.get)
        
        return {
            'emotion': dominant_emotion,
            'confidence': emotion_scores[dominant_emotion],
            'predictions': emotion_scores,
            'voice_indicators': {
                'speech_rate': speech_category,
                'pitch_level': pitch_category,
                'pitch_variation': var_category,
                'pause_pattern': pause_category
            }
        }


class VoiceEmotionDetector:
    def __init__(self, llm_client=None):
        self.feature_analyzer = VoiceFeatureAnalyzer()
        self.llm_client = llm_client
        
        self.recording = False
        self.audio_buffer = []
        
        self.history = deque(maxlen=20)
        
        self.emotions = EMOTION_CONFIG['emotions']
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
    
    def is_microphone_available(self):
        return self.feature_analyzer.is_available()
    
    def analyze_voice(self, audio_data=None):
        voice_features = self.feature_analyzer.analyze_voice_features(audio_data)
        
        voice_emotion = self.feature_analyzer.infer_emotion_from_voice(voice_features)
        
        result = {
            'emotion': voice_emotion['emotion'],
            'emotion_cn': self.emotion_cn.get(voice_emotion['emotion'], voice_emotion['emotion']),
            'emotion_emoji': self.emotion_emojis.get(voice_emotion['emotion'], '😐'),
            'confidence': voice_emotion['confidence'],
            'predictions': voice_emotion['predictions'],
            'source': 'voice',
            'voice_features': voice_features,
            'voice_indicators': voice_emotion['voice_indicators'],
            'timestamp': datetime.now()
        }
        
        self.history.append(result)
        
        return result
    
    def detect_contradiction(self, text_content, voice_emotion=None, facial_emotion=None):
        contradictions = []
        
        for pattern_name, pattern in self.feature_analyzer.contradiction_patterns.items():
            text_matches = any(indicator in text_content for indicator in pattern['text_indicators'])
            
            if text_matches:
                voice_contradict = False
                if voice_emotion:
                    voice_pred = voice_emotion.get('predictions', {})
                    corrected_emotion = pattern['emotion_correction']
                    if voice_pred.get(corrected_emotion, 0) > voice_pred.get('happy', 0):
                        voice_contradict = True
                
                facial_contradict = False
                if facial_emotion:
                    facial_pred = facial_emotion.get('predictions', {})
                    corrected_emotion = pattern['emotion_correction']
                    if facial_pred.get(corrected_emotion, 0) > facial_pred.get('happy', 0):
                        facial_contradict = True
                
                if voice_contradict or facial_contradict:
                    contradictions.append({
                        'pattern': pattern_name,
                        'description': pattern['description'],
                        'text_indicators': [i for i in pattern['text_indicators'] if i in text_content],
                        'corrected_emotion': pattern['emotion_correction'],
                        'corrected_emotion_cn': self.emotion_cn.get(pattern['emotion_correction'], pattern['emotion_correction']),
                        'corrected_emoji': self.emotion_emojis.get(pattern['emotion_correction'], '😐'),
                        'confidence': 0.8 if (voice_contradict and facial_contradict) else 0.6
                    })
        
        return contradictions
    
    def analyze_with_llm(self, text_content, voice_emotion=None, facial_emotion=None):
        if self.llm_client is None:
            return self._fallback_analysis(text_content, voice_emotion, facial_emotion)
        
        contradictions = self.detect_contradiction(text_content, voice_emotion, facial_emotion)
        
        prompt = self._build_llm_prompt(text_content, voice_emotion, facial_emotion, contradictions)
        
        try:
            response = self.llm_client.chat(prompt, system_prompt=self._get_system_prompt())
            return self._parse_llm_response(response, contradictions, text_content)
        except Exception as e:
            print(f"LLM分析失败: {e}")
            return self._fallback_analysis(text_content, voice_emotion, facial_emotion, contradictions)
    
    def _build_llm_prompt(self, text_content, voice_emotion, facial_emotion, contradictions):
        prompt_parts = [
            "请分析用户的真实情绪状态。以下是多模态数据：",
            f"\n【用户说的话】: {text_content}"
        ]
        
        if voice_emotion:
            prompt_parts.append(f"\n【声音情绪分析】:")
            prompt_parts.append(f"  - 识别情绪: {voice_emotion.get('emotion_cn', '未知')}")
            prompt_parts.append(f"  - 置信度: {voice_emotion.get('confidence', 0):.1f}%")
            indicators = voice_emotion.get('voice_indicators', {})
            prompt_parts.append(f"  - 声音特征: 语速={indicators.get('speech_rate', '正常')}, "
                              f"音调={indicators.get('pitch_level', '正常')}, "
                              f"音调变化={indicators.get('pitch_variation', '适中')}, "
                              f"停顿模式={indicators.get('pause_pattern', '偶尔')}")
        
        if facial_emotion:
            prompt_parts.append(f"\n【面部表情分析】:")
            prompt_parts.append(f"  - 识别情绪: {facial_emotion.get('emotion_cn', '未知')}")
            prompt_parts.append(f"  - 置信度: {facial_emotion.get('confidence', 0):.1f}%")
        
        if contradictions:
            prompt_parts.append(f"\n【可能的矛盾检测】:")
            for c in contradictions:
                prompt_parts.append(f"  - {c['description']}")
                prompt_parts.append(f"  - 建议修正为: {c['corrected_emotion_cn']}")
        
        prompt_parts.append("""
请根据以上信息，给出以下分析：
1. 真实情绪判断：用户的真实情绪是什么？
2. 矛盾分析：如果存在矛盾，请解释为什么存在矛盾
3. 深度洞察：用户可能隐藏了什么情绪？
4. 心理建议：给出针对性的心理疏导建议

请以JSON格式返回，包含以下字段：
{
    "true_emotion": "情绪英文标识",
    "true_emotion_cn": "情绪中文",
    "confidence": 0.85,
    "has_contradiction": true/false,
    "contradiction_explanation": "解释文字",
    "depth_insight": "深度洞察",
    "psychological_suggestions": ["建议1", "建议2", "建议3"],
    "emotion_evolution": "情绪变化描述"
}
""")
        
        return "\n".join(prompt_parts)
    
    def _get_system_prompt(self):
        return """你是一位专业的心理咨询师和情绪分析专家。你的任务是通过多模态数据分析用户的真实情绪状态。

关键点：
1. 注意"言不由衷"的情况：用户嘴上说的可能和真实情绪不一致
2. 声音特征往往比文字更能反映真实情绪
3. 面部表情和声音的结合能提供更准确的判断
4. 当存在矛盾时，要深入分析可能的原因

请给出专业、温暖、有洞察力的分析和建议。"""
    
    def _parse_llm_response(self, response, contradictions, text_content):
        try:
            import json
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                result = json.loads(json_match.group())
                result['raw_analysis'] = response
                result['contradictions'] = contradictions
                result['text_content'] = text_content
                return result
        except:
            pass
        
        return self._fallback_analysis(text_content, None, None, contradictions)
    
    def _fallback_analysis(self, text_content, voice_emotion=None, facial_emotion=None, contradictions=None):
        contradictions = contradictions or []
        
        if contradictions:
            main_contradiction = contradictions[0]
            return {
                'true_emotion': main_contradiction['corrected_emotion'],
                'true_emotion_cn': main_contradiction['corrected_emotion_cn'],
                'true_emoji': main_contradiction['corrected_emoji'],
                'confidence': main_contradiction['confidence'],
                'has_contradiction': True,
                'contradiction_explanation': main_contradiction['description'],
                'contradictions': contradictions,
                'depth_insight': "检测到您的言语和情绪信号之间存在不一致。这可能意味着您在尝试掩饰某些真实感受。",
                'psychological_suggestions': [
                    "允许自己感受真实的情绪，不需要总是表现得很坚强",
                    "找一个信任的人聊聊，或者写下来，让情绪得到释放",
                    "如果这种状态持续，可以考虑寻求专业帮助"
                ],
                'text_content': text_content,
                'is_fallback': True
            }
        
        dominant_emotion = 'neutral'
        confidence = 50.0
        
        if voice_emotion:
            dominant_emotion = voice_emotion.get('emotion', 'neutral')
            confidence = voice_emotion.get('confidence', 50)
        elif facial_emotion:
            dominant_emotion = facial_emotion.get('emotion', 'neutral')
            confidence = facial_emotion.get('confidence', 50)
        
        return {
            'true_emotion': dominant_emotion,
            'true_emotion_cn': self.emotion_cn.get(dominant_emotion, dominant_emotion),
            'true_emoji': self.emotion_emojis.get(dominant_emotion, '😐'),
            'confidence': confidence,
            'has_contradiction': False,
            'contradictions': [],
            'depth_insight': "根据当前的情绪信号，您的状态看起来比较稳定。",
            'psychological_suggestions': [
                "继续保持关注自己的情绪变化",
                "适当的休息和放松很重要",
                "保持积极的生活态度"
            ],
            'text_content': text_content,
            'is_fallback': True
        }
    
    def get_history(self):
        return list(self.history)
    
    def reset(self):
        self.history.clear()


class VoiceTextFusion:
    def __init__(self, voice_detector=None, llm_client=None):
        self.voice_detector = voice_detector or VoiceEmotionDetector(llm_client)
        self.llm_client = llm_client
        
        self.emotions = EMOTION_CONFIG['emotions']
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
    
    def fuse_all_modalities(self, text_content, voice_emotion=None, facial_emotion=None, use_llm=True):
        result = {
            'text_content': text_content,
            'modalities': {
                'text': bool(text_content),
                'voice': voice_emotion is not None,
                'face': facial_emotion is not None
            },
            'timestamp': datetime.now()
        }
        
        if use_llm and self.llm_client:
            llm_analysis = self.voice_detector.analyze_with_llm(
                text_content, voice_emotion, facial_emotion
            )
            result['llm_analysis'] = llm_analysis
            result['final_emotion'] = llm_analysis.get('true_emotion', 'neutral')
            result['final_emotion_cn'] = llm_analysis.get('true_emotion_cn', '平静')
            result['final_emoji'] = llm_analysis.get('true_emoji', '😐')
            result['confidence'] = llm_analysis.get('confidence', 50)
            result['has_contradiction'] = llm_analysis.get('has_contradiction', False)
        else:
            result = self._rule_based_fusion(result, text_content, voice_emotion, facial_emotion)
        
        return result
    
    def _rule_based_fusion(self, result, text_content, voice_emotion, facial_emotion):
        contradictions = self.voice_detector.detect_contradiction(text_content, voice_emotion, facial_emotion)
        
        if contradictions:
            main_contradiction = contradictions[0]
            result.update({
                'final_emotion': main_contradiction['corrected_emotion'],
                'final_emotion_cn': main_contradiction['corrected_emotion_cn'],
                'final_emoji': main_contradiction['corrected_emoji'],
                'confidence': main_contradiction['confidence'] * 100,
                'has_contradiction': True,
                'contradictions': contradictions,
                'analysis': main_contradiction['description'],
                'suggestions': [
                    "注意到您可能在掩饰真实情绪",
                    "允许自己表达真实感受",
                    "与信任的人交流可能会有帮助"
                ],
                'is_fallback': True
            })
        else:
            emotions_with_weights = []
            
            if voice_emotion:
                emotions_with_weights.append((
                    voice_emotion['emotion'],
                    voice_emotion['confidence'],
                    0.4
                ))
            
            if facial_emotion:
                emotions_with_weights.append((
                    facial_emotion['emotion'],
                    facial_emotion['confidence'],
                    0.4
                ))
            
            if text_content:
                text_sentiment = self._simple_text_sentiment(text_content)
                emotions_with_weights.append((
                    text_sentiment['emotion'],
                    text_sentiment['confidence'],
                    0.2
                ))
            
            if emotions_with_weights:
                emotion_scores = {e: 0.0 for e in self.emotions}
                
                for emotion, confidence, weight in emotions_with_weights:
                    if emotion in emotion_scores:
                        emotion_scores[emotion] += confidence * weight
                
                total_weight = sum(w for _, _, w in emotions_with_weights)
                if total_weight > 0:
                    for e in emotion_scores:
                        emotion_scores[e] /= total_weight
                
                final_emotion = max(emotion_scores, key=emotion_scores.get)
                confidence = emotion_scores[final_emotion]
            else:
                final_emotion = 'neutral'
                confidence = 50.0
            
            result.update({
                'final_emotion': final_emotion,
                'final_emotion_cn': self.emotion_cn.get(final_emotion, final_emotion),
                'final_emoji': self.emotion_emojis.get(final_emotion, '😐'),
                'confidence': confidence,
                'has_contradiction': False,
                'contradictions': [],
                'analysis': "多模态数据融合分析完成",
                'suggestions': [
                    "继续关注自己的情绪状态",
                    "保持积极的生活态度",
                    "适当休息和放松"
                ],
                'is_fallback': True
            })
        
        return result
    
    def _simple_text_sentiment(self, text):
        positive_words = ['开心', '快乐', '高兴', '幸福', '好', '棒', '喜欢', '爱']
        negative_words = ['难过', '伤心', '痛苦', '悲伤', '坏', '差', '讨厌', '恨', '生气', '愤怒']
        
        positive_count = sum(1 for w in positive_words if w in text)
        negative_count = sum(1 for w in negative_words if w in text)
        
        if positive_count > negative_count:
            return {'emotion': 'happy', 'confidence': 70.0}
        elif negative_count > positive_count:
            return {'emotion': 'sad', 'confidence': 70.0}
        else:
            return {'emotion': 'neutral', 'confidence': 50.0}
