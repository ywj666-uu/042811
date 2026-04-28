import cv2
import numpy as np
import random
from collections import deque
from config import (
    EMOTION_CONFIG, FACE_DETECTION_CONFIG, IMAGE_PROCESSING_CONFIG,
    MULTIMODAL_CONFIG
)


class SimpleEmotionDetector:
    def __init__(self, use_tf_model=True):
        self.emotions = EMOTION_CONFIG['emotions']
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
        self.emotion_colors = EMOTION_CONFIG['emotion_colors']
        
        self.smoothing_window = MULTIMODAL_CONFIG['smoothing_frames']
        self.emotion_history = deque(maxlen=self.smoothing_window)
        
        self.use_tf_model = use_tf_model
        self.tf_model_loaded = False
        self.tf_model = None
        
        if use_tf_model:
            self._try_load_tf_model()
        
        self.face_cascade = cv2.CascadeClassifier(
            FACE_DETECTION_CONFIG['haar_cascade_path']
        )
        
        try:
            self.eye_cascade = cv2.CascadeClassifier(
                FACE_DETECTION_CONFIG['eye_cascade_path']
            )
        except:
            self.eye_cascade = None
        
        self.clahe = cv2.createCLAHE(
            clipLimit=IMAGE_PROCESSING_CONFIG['clahe_clip_limit'],
            tileGridSize=IMAGE_PROCESSING_CONFIG['clahe_grid_size']
        )

    def _try_load_tf_model(self):
        try:
            from tensorflow.keras.models import load_model
            from pathlib import Path
            
            model_path = Path(__file__).parent / 'models' / 'emotion_model.h5'
            
            if model_path.exists():
                self.tf_model = load_model(model_path)
                self.tf_model_loaded = True
                print("✓ TensorFlow表情识别模型已加载")
            else:
                print("⚠ 未找到预训练模型，将使用简化版表情识别")
        except ImportError:
            print("⚠ TensorFlow未安装，将使用简化版表情识别")
        except Exception as e:
            print(f"⚠ 加载模型失败: {e}，将使用简化版表情识别")

    def detect_faces(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        if IMAGE_PROCESSING_CONFIG['enhance_low_light']:
            gray = self.clahe.apply(gray)
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=FACE_DETECTION_CONFIG['scale_factor'],
            minNeighbors=FACE_DETECTION_CONFIG['min_neighbors'],
            minSize=FACE_DETECTION_CONFIG['min_size']
        )
        
        return faces, gray

    def _extract_face_features(self, face_gray):
        features = {}
        
        h, w = face_gray.shape
        
        face_normalized = face_gray / 255.0
        brightness = np.mean(face_normalized)
        features['brightness'] = brightness
        
        upper_half = face_normalized[:h//2, :]
        lower_half = face_normalized[h//2:, :]
        
        upper_brightness = np.mean(upper_half)
        lower_brightness = np.mean(lower_half)
        features['upper_lower_ratio'] = upper_brightness / (lower_brightness + 0.001)
        
        left_half = face_normalized[:, :w//2]
        right_half = face_normalized[:, w//2:]
        
        left_brightness = np.mean(left_half)
        right_brightness = np.mean(right_half)
        features['symmetry'] = 1 - abs(left_brightness - right_brightness)
        
        if self.eye_cascade is not None:
            eyes = self.eye_cascade.detectMultiScale(face_gray, 1.1, 3)
            features['eye_count'] = len(eyes)
        else:
            features['eye_count'] = 0
        
        return features

    def _predict_emotion_rule_based(self, features):
        emotion_scores = {e: 0.0 for e in self.emotions}
        
        brightness = features.get('brightness', 0.5)
        symmetry = features.get('symmetry', 0.5)
        upper_lower_ratio = features.get('upper_lower_ratio', 1.0)
        eye_count = features.get('eye_count', 0)
        
        if brightness > 0.6:
            emotion_scores['happy'] += 30
            emotion_scores['surprise'] += 10
        elif brightness < 0.3:
            emotion_scores['sad'] += 25
            emotion_scores['fear'] += 15
        
        if symmetry > 0.9:
            emotion_scores['happy'] += 15
            emotion_scores['neutral'] += 10
        elif symmetry < 0.7:
            emotion_scores['angry'] += 20
            emotion_scores['sad'] += 10
        
        if upper_lower_ratio > 1.1:
            emotion_scores['surprise'] += 25
            emotion_scores['fear'] += 15
        elif upper_lower_ratio < 0.9:
            emotion_scores['happy'] += 20
            emotion_scores['angry'] += 10
        
        if eye_count >= 2:
            emotion_scores['neutral'] += 15
        elif eye_count == 0:
            emotion_scores['sad'] += 15
            emotion_scores['fear'] += 10
        
        for e in self.emotions:
            emotion_scores[e] += random.uniform(-10, 10)
        
        total = sum(emotion_scores.values())
        if total > 0:
            for e in self.emotions:
                emotion_scores[e] = emotion_scores[e] / total * 100
        
        return emotion_scores

    def _predict_emotion_tf(self, face_gray):
        if not self.tf_model_loaded or self.tf_model is None:
            return None
        
        try:
            resized = cv2.resize(face_gray, (48, 48))
            normalized = resized / 255.0
            input_data = np.expand_dims(np.expand_dims(normalized, axis=-1), axis=0)
            
            predictions = self.tf_model.predict(input_data, verbose=0)[0]
            
            if len(predictions) == 7:
                emotion_map = {
                    0: 'angry',
                    1: 'disgust',
                    2: 'fear',
                    3: 'happy',
                    4: 'sad',
                    5: 'surprise',
                    6: 'neutral'
                }
                scores = {}
                for i, score in enumerate(predictions):
                    emotion = emotion_map.get(i)
                    if emotion in self.emotions:
                        scores[emotion] = float(score) * 100
                
                for e in self.emotions:
                    if e not in scores:
                        scores[e] = 0.0
                
                return scores
            elif len(predictions) == 6:
                scores = {}
                for i, score in enumerate(predictions):
                    if i < len(self.emotions):
                        scores[self.emotions[i]] = float(score) * 100
                
                return scores
            
            return None
            
        except Exception as e:
            print(f"TensorFlow预测失败: {e}")
            return None

    def _smooth_emotion(self, current_scores):
        if not current_scores:
            return current_scores
        
        self.emotion_history.append(current_scores.copy())
        
        if len(self.emotion_history) < self.smoothing_window:
            return current_scores
        
        smoothed = {e: 0.0 for e in self.emotions}
        weights = np.linspace(0.5, 1.0, len(self.emotion_history))
        weights = weights / weights.sum()
        
        for i, hist in enumerate(self.emotion_history):
            for e in self.emotions:
                smoothed[e] += hist.get(e, 0) * weights[i]
        
        return smoothed

    def detect_emotion(self, image):
        faces, gray = self.detect_faces(image)
        
        if len(faces) == 0:
            return None, []
        
        results = []
        
        for (x, y, w, h) in faces:
            face_gray = gray[y:y+h, x:x+w]
            
            if self.tf_model_loaded:
                scores = self._predict_emotion_tf(face_gray)
                if scores is None:
                    features = self._extract_face_features(face_gray)
                    scores = self._predict_emotion_rule_based(features)
            else:
                features = self._extract_face_features(face_gray)
                scores = self._predict_emotion_rule_based(features)
            
            smoothed_scores = self._smooth_emotion(scores)
            
            dominant_emotion = max(smoothed_scores, key=smoothed_scores.get)
            confidence = smoothed_scores[dominant_emotion]
            
            result = {
                'emotion': dominant_emotion,
                'emotion_cn': self.emotion_cn.get(dominant_emotion, dominant_emotion),
                'emotion_emoji': self.emotion_emojis.get(dominant_emotion, '😐'),
                'confidence': confidence,
                'predictions': smoothed_scores,
                'position': (int(x), int(y), int(w), int(h)),
                'face_size': (int(w), int(h))
            }
            
            results.append(result)
        
        if results:
            main_result = max(results, key=lambda r: r['face_size'][0] * r['face_size'][1])
            return main_result, results
        
        return None, []

    def draw_emotion_overlay(self, image, results):
        img_copy = image.copy()
        
        for result in results:
            x, y, w, h = result['position']
            emotion = result['emotion']
            emotion_cn = result['emotion_cn']
            emoji = result['emotion_emoji']
            confidence = result['confidence']
            
            color_hex = self.emotion_colors.get(emotion, '#00FF00')
            color = tuple(int(color_hex.lstrip('#')[i:i+2], 16) for i in (4, 2, 0))
            
            cv2.rectangle(img_copy, (x, y), (x+w, y+h), color, 2)
            
            label = f"{emoji} {emotion_cn} {confidence:.0f}%"
            
            (text_w, text_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2
            )
            
            cv2.rectangle(
                img_copy, (x, y-text_h-10), (x+text_w+10, y),
                color, -1
            )
            
            cv2.putText(
                img_copy, label, (x+5, y-5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2
            )
        
        return img_copy

    def reset_history(self):
        self.emotion_history.clear()


class EmotionTracker:
    def __init__(self, window_size=20):
        self.window_size = window_size
        self.emotion_history = deque(maxlen=window_size)
        self.start_time = None
        
    def record_emotion(self, emotion_data):
        if emotion_data is None:
            return
        
        record = {
            'emotion': emotion_data['emotion'],
            'confidence': emotion_data['confidence'],
            'timestamp': cv2.getTickCount() / cv2.getTickFrequency(),
            'predictions': emotion_data.get('predictions', {})
        }
        
        self.emotion_history.append(record)
        
        if self.start_time is None:
            self.start_time = record['timestamp']

    def get_dominant_emotion(self, last_n=None):
        if not self.emotion_history:
            return None
        
        if last_n is None:
            history = list(self.emotion_history)
        else:
            history = list(self.emotion_history)[-last_n:]
        
        emotion_counts = {}
        for record in history:
            emo = record['emotion']
            emotion_counts[emo] = emotion_counts.get(emo, 0) + 1
        
        if not emotion_counts:
            return None
        
        dominant = max(emotion_counts, key=emotion_counts.get)
        count = emotion_counts[dominant]
        percentage = (count / len(history)) * 100
        
        return {
            'emotion': dominant,
            'count': count,
            'percentage': percentage,
            'total_records': len(history)
        }

    def get_emotion_distribution(self):
        if not self.emotion_history:
            return {}
        
        distribution = {e: {'count': 0, 'percentage': 0.0, 'avg_confidence': 0.0} 
                       for e in EMOTION_CONFIG['emotions']}
        
        total_confidence = {e: 0.0 for e in EMOTION_CONFIG['emotions']}
        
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

    def get_emotion_trend(self):
        if len(self.emotion_history) < 5:
            return {'trend': 'insufficient_data'}
        
        history = list(self.emotion_history)
        mid = len(history) // 2
        
        first_half = history[:mid]
        second_half = history[mid:]
        
        def get_emo_stats(records):
            stats = {}
            for r in records:
                emo = r['emotion']
                stats[emo] = stats.get(emo, 0) + 1
            return stats
        
        first_stats = get_emo_stats(first_half)
        second_stats = get_emo_stats(second_half)
        
        trends = {}
        for emo in EMOTION_CONFIG['emotions']:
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
                'trend': trend,
                'change': change * 100,
                'first_half_pct': first_pct * 100,
                'second_half_pct': second_pct * 100
            }
        
        return trends

    def get_session_summary(self):
        if not self.emotion_history:
            return None
        
        distribution = self.get_emotion_distribution()
        dominant = self.get_dominant_emotion()
        trends = self.get_emotion_trend()
        
        first_record = self.emotion_history[0]
        last_record = self.emotion_history[-1]
        
        duration = last_record['timestamp'] - first_record['timestamp']
        
        return {
            'total_records': len(self.emotion_history),
            'duration_seconds': duration,
            'dominant_emotion': dominant,
            'distribution': distribution,
            'trends': trends,
            'start_time': first_record['timestamp'],
            'end_time': last_record['timestamp']
        }

    def reset(self):
        self.emotion_history.clear()
        self.start_time = None
