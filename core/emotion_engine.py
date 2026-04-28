import cv2
import numpy as np
import random
from collections import deque
from pathlib import Path
from datetime import datetime

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    EMOTION_CONFIG, FACE_DETECTION_CONFIG, IMAGE_PROCESSING_CONFIG,
    MULTIMODAL_CONFIG
)


class FaceDetector:
    def __init__(self):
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
    
    def detect_eyes(self, face_gray):
        if self.eye_cascade is None:
            return []
        return self.eye_cascade.detectMultiScale(face_gray, 1.1, 3)


class EmotionClassifier:
    def __init__(self, use_tf_model=True):
        self.emotions = EMOTION_CONFIG['emotions']
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
        self.emotion_colors = EMOTION_CONFIG['emotion_colors']
        
        self.use_tf_model = use_tf_model
        self.tf_model_loaded = False
        self.tf_model = None
        
        if use_tf_model:
            self._try_load_tf_model()
    
    def _try_load_tf_model(self):
        try:
            from tensorflow.keras.models import load_model
            
            model_path = Path(__file__).parent.parent / 'models' / 'emotion_model.h5'
            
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
    
    def _extract_features(self, face_gray):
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
        
        return features
    
    def _predict_rule_based(self, features):
        emotion_scores = {e: 0.0 for e in self.emotions}
        
        brightness = features.get('brightness', 0.5)
        symmetry = features.get('symmetry', 0.5)
        upper_lower_ratio = features.get('upper_lower_ratio', 1.0)
        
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
        
        for e in self.emotions:
            emotion_scores[e] += random.uniform(-5, 5)
        
        total = sum(emotion_scores.values())
        if total > 0:
            for e in self.emotions:
                emotion_scores[e] = emotion_scores[e] / total * 100
        
        return emotion_scores
    
    def _predict_tf(self, face_gray):
        if not self.tf_model_loaded or self.tf_model is None:
            return None
        
        try:
            resized = cv2.resize(face_gray, (48, 48))
            normalized = resized / 255.0
            input_data = np.expand_dims(np.expand_dims(normalized, axis=-1), axis=0)
            
            predictions = self.tf_model.predict(input_data, verbose=0)[0]
            
            if len(predictions) == 7:
                emotion_map = {
                    0: 'angry', 1: 'disgust', 2: 'fear',
                    3: 'happy', 4: 'sad', 5: 'surprise', 6: 'neutral'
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
    
    def predict(self, face_gray):
        if self.tf_model_loaded:
            scores = self._predict_tf(face_gray)
            if scores is not None:
                return scores
        
        features = self._extract_features(face_gray)
        return self._predict_rule_based(features)


class EmotionEngine:
    def __init__(self, use_tf_model=True, smoothing_window=5):
        self.face_detector = FaceDetector()
        self.emotion_classifier = EmotionClassifier(use_tf_model=use_tf_model)
        
        self.smoothing_window = smoothing_window or MULTIMODAL_CONFIG['smoothing_frames']
        self.emotion_history = deque(maxlen=self.smoothing_window)
        
        self.emotions = EMOTION_CONFIG['emotions']
        self.emotion_cn = EMOTION_CONFIG['emotion_cn']
        self.emotion_emojis = EMOTION_CONFIG['emotion_emojis']
        self.emotion_colors = EMOTION_CONFIG['emotion_colors']
        
        self._current_mode = 'tf' if self.emotion_classifier.tf_model_loaded else 'simple'
        self._is_ready = True
    
    @property
    def tf_model_loaded(self):
        return self.emotion_classifier.tf_model_loaded
    
    def is_ready(self):
        return self._is_ready
    
    def get_supported_emotions(self):
        return self.emotions
    
    def get_emotion_name(self, emotion):
        return self.emotion_cn.get(emotion, emotion)
    
    def get_emotion_emoji(self, emotion):
        return self.emotion_emojis.get(emotion, '😐')
    
    def get_emotion_color(self, emotion):
        return self.emotion_colors.get(emotion, '#A9A9A9')
    
    def get_available_modes(self):
        modes = ['simple']
        if self.tf_model_loaded:
            modes.append('tf')
        return modes
    
    def get_current_mode(self):
        return self._current_mode
    
    def set_mode(self, mode):
        if mode in self.get_available_modes():
            self._current_mode = mode
            return True
        return False
    
    def detect_faces(self, image):
        return self.face_detector.detect_faces(image)
    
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
        faces, gray = self.face_detector.detect_faces(image)
        
        if len(faces) == 0:
            return None, []
        
        results = []
        
        for (x, y, w, h) in faces:
            face_gray = gray[y:y+h, x:x+w]
            
            scores = self.emotion_classifier.predict(face_gray)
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
    
    def get_engine_info(self):
        return {
            'ready': self._is_ready,
            'mode': self._current_mode,
            'tf_available': self.tf_model_loaded,
            'supported_emotions': self.emotions,
            'smoothing_window': self.smoothing_window,
            'history_size': len(self.emotion_history)
        }
