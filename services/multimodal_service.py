import re
import random
from collections import deque
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import EMOTION_CONFIG, MULTIMODAL_CONFIG, QUOTES_CONFIG


class TextSentimentAnalyzer:
    def __init__(self):
        self.emotions = EMOTION_CONFIG['emotions']
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        
        self.emotion_keywords = {
            'happy': [
                '开心', '快乐', '高兴', '幸福', '兴奋', '满足', '喜悦', '愉快', '欢乐',
                '笑', '哈哈', '嘻嘻', '嘿嘿', '太棒了', '好极了', '开心死了', '超开心',
                'happy', 'joy', 'love', 'excited', 'pleased', 'glad', 'delighted', 'wonderful'
            ],
            'sad': [
                '难过', '伤心', '痛苦', '悲伤', '沮丧', '失落', '郁闷', '忧愁', '忧伤', '难受',
                '哭', '呜呜', '😭', '😢', '不开心', '心情不好', '情绪低落', '有点丧',
                'sad', 'unhappy', 'depressed', 'down', 'blue', 'miserable', 'heartbroken'
            ],
            'angry': [
                '生气', '愤怒', '恼火', '气愤', '火大', '不爽', '烦躁', '暴怒', '狂怒',
                '气死我了', '太气人了', '什么玩意儿', '气死',
                'angry', 'mad', 'furious', 'annoyed', 'irritated'
            ],
            'fear': [
                '害怕', '恐惧', '担心', '担忧', '焦虑', '不安', '紧张', '惊恐', '恐慌',
                '吓死我了', '好可怕', '怕怕', '吓人', '恐怖', '惊悚',
                'fear', 'afraid', 'scared', 'worried', 'anxious', 'nervous', 'terrified'
            ],
            'surprise': [
                '惊讶', '吃惊', '震惊', '惊喜', '意外', '哇', '天啊', '我的天',
                '真的假的', '不会吧', '这么巧', '意外惊喜',
                'surprise', 'surprised', 'wow', 'amazing', 'unbelievable', 'incredible'
            ],
            'neutral': [
                '平静', '一般', '普通', '正常', '还好', '还行', '无所谓', '随便',
                '没感觉', '平静如水', '心如止水',
                'neutral', 'calm', 'okay', 'fine', 'alright', 'normal'
            ]
        }
        
        self.intensifiers = [
            '超', '特别', '非常', '很', '太', '真', '好', '死', '极', '无比',
            '超级', '极其', '相当', '格外', '分外', '更加', '越发'
        ]
        
        self.negators = [
            '不', '没', '无', '非', '未', '别', '不要', '不用', '不是', '没有'
        ]
    
    def analyze(self, text):
        if not text or not text.strip():
            return self._default_result()
        
        text_lower = text.lower()
        
        emotion_scores = {e: 0.0 for e in self.emotions}
        keyword_matches = {e: [] for e in self.emotions}
        
        words = self._tokenize(text_lower)
        
        for i, word in enumerate(words):
            for emotion, keywords in self.emotion_keywords.items():
                for kw in keywords:
                    if kw in word or word in kw:
                        intensity = 1.0
                        
                        if i > 0:
                            prev_word = words[i-1]
                            for inten in self.intensifiers:
                                if inten in prev_word:
                                    intensity = 1.5
                                    break
                            
                            for neg in self.negators:
                                if neg in prev_word:
                                    intensity = -0.5
                                    break
                        
                        emotion_scores[emotion] += intensity
                        keyword_matches[emotion].append(kw)
        
        has_positive = any(kw in text_lower for kw in self.emotion_keywords['happy'])
        has_negative = any(kw in text_lower for kw in 
                           self.emotion_keywords['sad'] + self.emotion_keywords['angry'] + self.emotion_keywords['fear'])
        
        if not has_positive and not has_negative and sum(emotion_scores.values()) == 0:
            emotion_scores['neutral'] = 1.0
        
        exclamation_count = text.count('!')
        if exclamation_count >= 3:
            if has_positive:
                emotion_scores['happy'] += 0.5
            elif has_negative:
                if any(kw in text_lower for kw in self.emotion_keywords['angry']):
                    emotion_scores['angry'] += 0.5
                else:
                    emotion_scores['sad'] += 0.3
        
        question_count = text.count('?')
        if question_count >= 2:
            emotion_scores['surprise'] += 0.3
            emotion_scores['fear'] += 0.2
        
        emojis = re.findall(r'[\U0001F600-\U0001F64F]', text)
        for emoji in emojis:
            if emoji in ['😊', '😄', '🥰', '😍', '🤩', '😎', '🎉', '✨']:
                emotion_scores['happy'] += 1.0
            elif emoji in ['😢', '😭', '💔', '😞', '😔', '🥺']:
                emotion_scores['sad'] += 1.0
            elif emoji in ['😠', '😡', '🤬', '💢', '😤']:
                emotion_scores['angry'] += 1.0
            elif emoji in ['😨', '😰', '😱', '🥶', '😬']:
                emotion_scores['fear'] += 1.0
            elif emoji in ['😮', '😲', '🤯', '😳', '🙀']:
                emotion_scores['surprise'] += 1.0
            elif emoji in ['😐', '😑', '🤷', '🙂']:
                emotion_scores['neutral'] += 0.5
        
        total = sum(emotion_scores.values())
        if total > 0:
            for e in self.emotions:
                emotion_scores[e] = (emotion_scores[e] / total) * 100
        else:
            emotion_scores['neutral'] = 100.0
        
        dominant_emotion = max(emotion_scores, key=emotion_scores.get)
        
        return {
            'emotion': dominant_emotion,
            'emotion_cn': self.emotion_cn.get(dominant_emotion, dominant_emotion),
            'confidence': emotion_scores[dominant_emotion],
            'predictions': emotion_scores,
            'keyword_matches': keyword_matches,
            'text_length': len(text)
        }
    
    def _tokenize(self, text):
        words = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z]+', text)
        return words if words else [text]
    
    def _default_result(self):
        return {
            'emotion': 'neutral',
            'emotion_cn': self.emotion_cn.get('neutral', 'neutral'),
            'confidence': 100.0,
            'predictions': {e: 0.0 for e in self.emotions},
            'keyword_matches': {e: [] for e in self.emotions},
            'text_length': 0
        }


class MultimodalService:
    def __init__(self, config=None):
        self.config = config or MULTIMODAL_CONFIG
        self.emotions = EMOTION_CONFIG['emotions']
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
        
        self.emotion_weight = self.config.get('emotion_weight', 0.6)
        self.text_weight = self.config.get('text_weight', 0.4)
        
        self.history_window = self.config.get('history_window', 20)
        self.emotion_history = deque(maxlen=self.history_window)
        self.text_history = deque(maxlen=self.history_window)
        
        self.text_analyzer = TextSentimentAnalyzer()
    
    def get_config(self):
        return {
            'emotion_weight': self.emotion_weight,
            'text_weight': self.text_weight,
            'history_window': self.history_window
        }
    
    def record_face_emotion(self, emotion_data):
        if emotion_data is None:
            return
        
        record = {
            'emotion': emotion_data.get('emotion', 'neutral'),
            'confidence': emotion_data.get('confidence', 0.0),
            'predictions': emotion_data.get('predictions', {}),
            'timestamp': datetime.now()
        }
        self.emotion_history.append(record)
    
    def analyze_text(self, text):
        return self.text_analyzer.analyze(text)
    
    def record_text(self, text):
        if not text or not text.strip():
            return None
        
        sentiment = self.text_analyzer.analyze(text)
        
        record = {
            'text': text,
            'sentiment': sentiment,
            'timestamp': datetime.now()
        }
        self.text_history.append(record)
        
        return sentiment
    
    def fuse(self, face_data=None, text_data=None, text_input=None):
        face_scores = {e: 0.0 for e in self.emotions}
        text_scores = {e: 0.0 for e in self.emotions}
        
        has_face = False
        has_text = False
        
        if face_data:
            face_predictions = face_data.get('predictions', {})
            for e in self.emotions:
                face_scores[e] = face_predictions.get(e, 0.0)
            has_face = True
        
        if text_data:
            text_predictions = text_data.get('predictions', {})
            for e in self.emotions:
                text_scores[e] = text_predictions.get(e, 0.0)
            has_text = True
        elif text_input:
            text_sentiment = self.text_analyzer.analyze(text_input)
            text_predictions = text_sentiment.get('predictions', {})
            for e in self.emotions:
                text_scores[e] = text_predictions.get(e, 0.0)
            has_text = True
        
        if not has_face and len(self.emotion_history) >= 3:
            recent_face = list(self.emotion_history)[-3:]
            for e in self.emotions:
                avg_score = sum(r.get('predictions', {}).get(e, 0) for r in recent_face) / 3
                face_scores[e] = avg_score
            has_face = True
        
        if not has_text and len(self.text_history) >= 1:
            recent_text = list(self.text_history)[-1]
            text_pred = recent_text['sentiment'].get('predictions', {})
            for e in self.emotions:
                text_scores[e] = text_pred.get(e, 0)
            has_text = True
        
        if has_face and has_text:
            fused_scores = {}
            for e in self.emotions:
                fused_scores[e] = face_scores[e] * self.emotion_weight + text_scores[e] * self.text_weight
        elif has_face:
            fused_scores = face_scores
        elif has_text:
            fused_scores = text_scores
        else:
            fused_scores = {e: 0.0 for e in self.emotions}
            fused_scores['neutral'] = 100.0
        
        total = sum(fused_scores.values())
        if total > 0:
            for e in self.emotions:
                fused_scores[e] = (fused_scores[e] / total) * 100
        
        dominant_emotion = max(fused_scores, key=fused_scores.get)
        
        return {
            'emotion': dominant_emotion,
            'emotion_cn': self.emotion_cn.get(dominant_emotion, dominant_emotion),
            'emotion_emoji': self.emotion_emojis.get(dominant_emotion, '😐'),
            'confidence': fused_scores[dominant_emotion],
            'predictions': fused_scores,
            'sources': {
                'face': has_face,
                'text': has_text
            },
            'weights': {
                'face_weight': self.emotion_weight if has_face else 0,
                'text_weight': self.text_weight if has_text else 0
            }
        }
    
    def get_context(self):
        recent_emotions = []
        if len(self.emotion_history) > 0:
            counts = {}
            for record in self.emotion_history:
                emo = record['emotion']
                counts[emo] = counts.get(emo, 0) + 1
            
            if counts:
                dominant = max(counts, key=counts.get)
                percentage = (counts[dominant] / len(self.emotion_history)) * 100
                
                recent_emotions.append({
                    'emotion': dominant,
                    'emotion_cn': self.emotion_cn.get(dominant, dominant),
                    'percentage': percentage,
                    'duration_seconds': len(self.emotion_history) * 2
                })
        
        recent_texts = []
        for record in list(self.text_history)[-5:]:
            text = record['text']
            recent_texts.append({
                'text': text[:50] + '...' if len(text) > 50 else text,
                'emotion': record['sentiment']['emotion'],
                'timestamp': record['timestamp']
            })
        
        return {
            'recent_emotions': recent_emotions,
            'recent_texts': recent_texts,
            'total_face_records': len(self.emotion_history),
            'total_text_records': len(self.text_history)
        }
    
    def generate_comfort_quote(self, fused_result):
        emotion = fused_result.get('emotion', 'neutral')
        confidence = fused_result.get('confidence', 0)
        
        quotes_by_emotion = QUOTES_CONFIG.get('by_emotion', {})
        
        if emotion in quotes_by_emotion and confidence > 30:
            quotes = quotes_by_emotion[emotion]
            selected_quote = random.choice(quotes)
        else:
            quotes = QUOTES_CONFIG.get('general', [])
            selected_quote = random.choice(quotes) if quotes else ''
        
        emotion_description = EMOTION_CONFIG.get('emotion_descriptions', {}).get(emotion, '')
        
        return {
            'quote': selected_quote,
            'emotion_description': emotion_description,
            'emotion': emotion,
            'emotion_cn': fused_result.get('emotion_cn', emotion),
            'emotion_emoji': fused_result.get('emotion_emoji', '😐')
        }
    
    def reset(self):
        self.emotion_history.clear()
        self.text_history.clear()
    
    def get_status(self):
        return {
            'emotion_history_size': len(self.emotion_history),
            'text_history_size': len(self.text_history),
            'max_history': self.history_window,
            'has_face_data': len(self.emotion_history) > 0,
            'has_text_data': len(self.text_history) > 0
        }
