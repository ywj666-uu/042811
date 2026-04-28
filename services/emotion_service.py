import numpy as np
import random
from collections import deque
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import EMOTION_CONFIG, MULTIMODAL_CONFIG


class EmotionStatistics:
    def __init__(self, window_size=20):
        self.window_size = window_size
        self.emotion_history = deque(maxlen=window_size)
        self.start_time = None
        
        self.emotions = EMOTION_CONFIG['emotions']
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
    
    def record(self, emotion_data):
        if emotion_data is None:
            return
        
        emotion = emotion_data.get('emotion', 'neutral')
        confidence = emotion_data.get('confidence', 0.0)
        predictions = emotion_data.get('predictions', {})
        
        record = {
            'emotion': emotion,
            'emotion_cn': self.emotion_cn.get(emotion, emotion),
            'emotion_emoji': self.emotion_emojis.get(emotion, '😐'),
            'confidence': confidence,
            'predictions': predictions,
            'timestamp': datetime.now()
        }
        
        self.emotion_history.append(record)
        
        if self.start_time is None:
            self.start_time = record['timestamp']
    
    def get_history(self):
        return list(self.emotion_history)
    
    def get_dominant_emotion(self, last_n=None):
        if not self.emotion_history:
            return None
        
        if last_n is None:
            history = list(self.emotion_history)
        else:
            history = list(self.emotion_history)[-last_n:]
        
        emotion_counts = {}
        emotion_confidence = {}
        
        for record in history:
            emo = record['emotion']
            emotion_counts[emo] = emotion_counts.get(emo, 0) + 1
            emotion_confidence[emo] = emotion_confidence.get(emo, 0) + record['confidence']
        
        if not emotion_counts:
            return None
        
        dominant = max(emotion_counts, key=emotion_counts.get)
        count = emotion_counts[dominant]
        percentage = (count / len(history)) * 100
        avg_confidence = emotion_confidence[dominant] / count
        
        return {
            'emotion': dominant,
            'emotion_cn': self.emotion_cn.get(dominant, dominant),
            'emotion_emoji': self.emotion_emojis.get(dominant, '😐'),
            'count': count,
            'percentage': percentage,
            'avg_confidence': avg_confidence,
            'total_records': len(history)
        }
    
    def get_distribution(self):
        if not self.emotion_history:
            return {}
        
        distribution = {e: {
            'count': 0, 
            'percentage': 0.0, 
            'avg_confidence': 0.0,
            'emotion_cn': self.emotion_cn.get(e, e),
            'emotion_emoji': self.emotion_emojis.get(e, '😐')
        } for e in self.emotions}
        
        total_confidence = {e: 0.0 for e in self.emotions}
        
        for record in self.emotion_history:
            emo = record['emotion']
            if emo in distribution:
                distribution[emo]['count'] += 1
                total_confidence[emo] += record['confidence']
        
        total = len(self.emotion_history)
        for emo in distribution:
            if distribution[emo]['count'] > 0:
                distribution[emo]['percentage'] = (distribution[emo]['count'] / total) * 100
                distribution[emo]['avg_confidence'] = total_confidence[emo] / distribution[emo]['count']
        
        return distribution
    
    def get_trend(self):
        if len(self.emotion_history) < 5:
            return {e: {'trend': 'insufficient_data'} for e in self.emotions}
        
        history = list(self.emotion_history)
        mid = len(history) // 2
        
        first_half = history[:mid]
        second_half = history[mid:]
        
        def get_stats(records):
            counts = {}
            for r in records:
                emo = r['emotion']
                counts[emo] = counts.get(emo, 0) + 1
            return counts
        
        first_stats = get_stats(first_half)
        second_stats = get_stats(second_half)
        
        trends = {}
        for emo in self.emotions:
            first_count = first_stats.get(emo, 0)
            second_count = second_stats.get(emo, 0)
            
            first_total = max(len(first_half), 1)
            second_total = max(len(second_half), 1)
            
            first_pct = first_count / first_total
            second_pct = second_count / second_total
            
            change = second_pct - first_pct
            
            if abs(change) < 0.1:
                trend = 'stable'
            elif change > 0.1:
                trend = 'increasing'
            else:
                trend = 'decreasing'
            
            trends[emo] = {
                'emotion': emo,
                'emotion_cn': self.emotion_cn.get(emo, emo),
                'emotion_emoji': self.emotion_emojis.get(emo, '😐'),
                'trend': trend,
                'change': change * 100,
                'first_half_pct': first_pct * 100,
                'second_half_pct': second_pct * 100
            }
        
        return trends
    
    def get_session_summary(self):
        if not self.emotion_history:
            return None
        
        distribution = self.get_distribution()
        dominant = self.get_dominant_emotion()
        trends = self.get_trend()
        
        first_record = self.emotion_history[0]
        last_record = self.emotion_history[-1]
        
        duration = (last_record['timestamp'] - first_record['timestamp']).total_seconds()
        
        active_emotions = [k for k, v in distribution.items() if v.get('count', 0) > 0]
        
        return {
            'total_records': len(self.emotion_history),
            'duration_seconds': duration,
            'dominant_emotion': dominant,
            'distribution': distribution,
            'trends': trends,
            'active_emotions': active_emotions,
            'emotion_count': len(active_emotions),
            'start_time': first_record['timestamp'],
            'end_time': last_record['timestamp']
        }
    
    def reset(self):
        self.emotion_history.clear()
        self.start_time = None
    
    def get_stats_info(self):
        return {
            'window_size': self.window_size,
            'current_size': len(self.emotion_history),
            'has_history': len(self.emotion_history) > 0,
            'can_analyze': len(self.emotion_history) >= 5
        }


class EmotionService:
    def __init__(self, emotion_engine=None, emotion_repo=None):
        self.emotion_engine = emotion_engine
        self.emotion_repo = emotion_repo
        
        self.emotion_statistics = EmotionStatistics()
        
        self.emotions = EMOTION_CONFIG['emotions']
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
        self.emotion_colors = EMOTION_CONFIG['emotion_colors']
    
    def process_frame(self, frame):
        if self.emotion_engine is None:
            return None, []
        
        result, all_results = self.emotion_engine.detect_emotion(frame)
        
        if result:
            self.emotion_statistics.record(result)
        
        return result, all_results
    
    def get_current_statistics(self):
        return self.emotion_statistics.get_session_summary()
    
    def get_distribution(self):
        return self.emotion_statistics.get_distribution()
    
    def get_dominant_emotion(self):
        return self.emotion_statistics.get_dominant_emotion()
    
    def get_trend(self):
        return self.emotion_statistics.get_trend()
    
    def reset_session(self):
        self.emotion_statistics.reset()
    
    def save_snapshot(self, user_id, emotion_data, source='camera'):
        if self.emotion_repo and emotion_data:
            return self.emotion_repo.save_snapshot(user_id, emotion_data, source)
        return None
    
    def get_recent_snapshots(self, user_id, limit=50):
        if self.emotion_repo:
            return self.emotion_repo.get_recent_snapshots(user_id, limit)
        return []
    
    def get_emotion_by_name(self, emotion):
        return {
            'emotion': emotion,
            'emotion_cn': self.emotion_cn.get(emotion, emotion),
            'emotion_emoji': self.emotion_emojis.get(emotion, '😐'),
            'emotion_color': self.emotion_colors.get(emotion, '#A9A9A9')
        }
    
    def get_all_emotions(self):
        return [self.get_emotion_by_name(e) for e in self.emotions]
    
    def generate_mock_data(self, count=20, emotions=None):
        if emotions is None:
            emotions = self.emotions
        
        for _ in range(count):
            emotion = random.choice(emotions)
            confidence = random.uniform(60, 95)
            
            predictions = {e: random.uniform(0, 20) for e in self.emotions}
            predictions[emotion] = confidence
            
            mock_data = {
                'emotion': emotion,
                'confidence': confidence,
                'predictions': predictions
            }
            
            self.emotion_statistics.record(mock_data)
        
        return self.emotion_statistics.get_session_summary()
