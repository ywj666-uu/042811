import cv2
import numpy as np
from collections import deque
from datetime import datetime
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import (
    IMAGE_PROCESSING_CONFIG, FACE_DETECTION_CONFIG, EMOTION_CONFIG,
    GUI_CONFIG
)


class EnvironmentLightAnalyzer:
    def __init__(self, history_size=30):
        self.history_size = history_size
        self.brightness_history = deque(maxlen=history_size)
        self.color_temp_history = deque(maxlen=history_size)
        
        self.light_categories = {
            'very_dark': {'min': 0, 'max': 0.15, 'name': '极暗', 'emoji': '🌙'},
            'dark': {'min': 0.15, 'max': 0.35, 'name': '昏暗', 'emoji': '🌥️'},
            'dim': {'min': 0.35, 'max': 0.55, 'name': '偏暗', 'emoji': '☁️'},
            'normal': {'min': 0.55, 'max': 0.75, 'name': '正常', 'emoji': '☀️'},
            'bright': {'min': 0.75, 'max': 0.9, 'name': '明亮', 'emoji': '🌞'},
            'very_bright': {'min': 0.9, 'max': 1.01, 'name': '极亮', 'emoji': '✨'}
        }
        
        self.color_temp_categories = {
            'warm': {'min': 2000, 'max': 4000, 'name': '暖光', 'emoji': '🔥', 'color': '#FF8C00'},
            'neutral_warm': {'min': 4000, 'max': 5500, 'name': '中性偏暖', 'emoji': '🌅', 'color': '#FFD700'},
            'daylight': {'min': 5500, 'max': 6500, 'name': '日光', 'emoji': '☀️', 'color': '#FFFFFF'},
            'cool': {'min': 6500, 'max': 9000, 'name': '冷光', 'emoji': '❄️', 'color': '#87CEEB'},
            'very_cool': {'min': 9000, 'max': 20000, 'name': '极冷', 'emoji': '💎', 'color': '#4169E1'}
        }
    
    def analyze_frame(self, frame):
        if frame is None:
            return None
        
        brightness = self._calculate_brightness(frame)
        color_temp = self._estimate_color_temperature(frame)
        
        self.brightness_history.append(brightness)
        self.color_temp_history.append(color_temp)
        
        category = self._categorize_light(brightness)
        color_category = self._categorize_color_temp(color_temp)
        
        adaptive_params = self._get_adaptive_parameters(brightness, color_temp)
        
        return {
            'brightness': brightness,
            'color_temperature': color_temp,
            'light_category': category,
            'color_category': color_category,
            'adaptive_parameters': adaptive_params,
            'timestamp': datetime.now(),
            'is_low_light': brightness < 0.35,
            'needs_enhancement': brightness < 0.45
        }
    
    def _calculate_brightness(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray) / 255.0
        return float(brightness)
    
    def _estimate_color_temperature(self, frame):
        b, g, r = cv2.split(frame.astype(np.float32))
        
        r_mean = np.mean(r)
        g_mean = np.mean(g)
        b_mean = np.mean(b)
        
        total = r_mean + g_mean + b_mean + 1e-6
        r_ratio = r_mean / total
        b_ratio = b_mean / total
        
        temp = 5000 + (b_ratio - r_ratio) * 10000
        temp = max(2000, min(15000, temp))
        
        return float(temp)
    
    def _categorize_light(self, brightness):
        for category, params in self.light_categories.items():
            if params['min'] <= brightness < params['max']:
                return {
                    'key': category,
                    'name': params['name'],
                    'emoji': params['emoji']
                }
        return {'key': 'normal', 'name': '正常', 'emoji': '☀️'}
    
    def _categorize_color_temp(self, temp):
        for category, params in self.color_temp_categories.items():
            if params['min'] <= temp < params['max']:
                return {
                    'key': category,
                    'name': params['name'],
                    'emoji': params['emoji'],
                    'color': params['color']
                }
        return {'key': 'daylight', 'name': '日光', 'emoji': '☀️', 'color': '#FFFFFF'}
    
    def _get_adaptive_parameters(self, brightness, color_temp):
        base_clahe_clip = IMAGE_PROCESSING_CONFIG.get('clahe_clip_limit', 2.0)
        base_scale = FACE_DETECTION_CONFIG.get('scale_factor', 1.1)
        base_neighbors = FACE_DETECTION_CONFIG.get('min_neighbors', 4)
        
        if brightness < 0.2:
            clahe_clip = base_clahe_clip * 2.5
            scale_factor = 1.05
            min_neighbors = 3
            enhance_mode = 'aggressive'
        elif brightness < 0.35:
            clahe_clip = base_clahe_clip * 1.8
            scale_factor = 1.08
            min_neighbors = 3
            enhance_mode = 'strong'
        elif brightness < 0.5:
            clahe_clip = base_clahe_clip * 1.3
            scale_factor = 1.1
            min_neighbors = 4
            enhance_mode = 'mild'
        else:
            clahe_clip = base_clahe_clip
            scale_factor = base_scale
            min_neighbors = base_neighbors
            enhance_mode = 'none'
        
        color_bias = 0.0
        if color_temp < 3500:
            color_bias = 'warm'
        elif color_temp > 7000:
            color_bias = 'cool'
        else:
            color_bias = 'neutral'
        
        return {
            'clahe_clip_limit': clahe_clip,
            'scale_factor': scale_factor,
            'min_neighbors': min_neighbors,
            'enhance_mode': enhance_mode,
            'color_bias': color_bias,
            'brightness_threshold': brightness
        }
    
    def get_average_stats(self):
        if not self.brightness_history:
            return None
        
        avg_brightness = np.mean(self.brightness_history)
        avg_color_temp = np.mean(self.color_temp_history)
        
        return {
            'average_brightness': float(avg_brightness),
            'average_color_temp': float(avg_color_temp),
            'light_category': self._categorize_light(avg_brightness),
            'color_category': self._categorize_color_temp(avg_color_temp),
            'sample_count': len(self.brightness_history)
        }
    
    def reset(self):
        self.brightness_history.clear()
        self.color_temp_history.clear()


class ChangchunAtmosphereEffect:
    def __init__(self):
        self.effect_profiles = {
            'changchun_warm_sun': {
                'name': '长春暖阳',
                'description': '模拟长春春季午后温暖的阳光',
                'colors': ['#FFE4B5', '#FFDAB9', '#FFA07A', '#FF8C00'],
                'gradient_direction': 'diagonal',
                'intensity': 0.6,
                'animation_speed': 'slow',
                'emotion_boost': {'happy': 1.2, 'sad': 0.8, 'neutral': 1.0}
            },
            'city_neon': {
                'name': '城市霓虹',
                'description': '长春夜晚繁华商圈的霓虹灯光',
                'colors': ['#FF69B4', '#00CED1', '#9370DB', '#32CD32'],
                'gradient_direction': 'horizontal',
                'intensity': 0.4,
                'animation_speed': 'medium',
                'emotion_boost': {'happy': 1.3, 'sad': 0.7, 'neutral': 1.1}
            },
            'soft_cloud': {
                'name': '柔和云端',
                'description': '长春阴天时的柔和光线补偿',
                'colors': ['#E6E6FA', '#D8BFD8', '#B0C4DE', '#ADD8E6'],
                'gradient_direction': 'radial',
                'intensity': 0.5,
                'animation_speed': 'very_slow',
                'emotion_boost': {'happy': 1.1, 'sad': 0.9, 'neutral': 1.05}
            },
            'spring_fresh': {
                'name': '春意盎然',
                'description': '长春春季清新的自然气息',
                'colors': ['#98FB98', '#90EE90', '#00FA9A', '#3CB371'],
                'gradient_direction': 'vertical',
                'intensity': 0.45,
                'animation_speed': 'slow',
                'emotion_boost': {'happy': 1.25, 'sad': 0.85, 'neutral': 1.0}
            }
        }
        
        self.current_effect = None
        self.animation_offset = 0
    
    def recommend_effect(self, light_analysis, current_emotion=None):
        if light_analysis is None:
            return self.effect_profiles['changchun_warm_sun']
        
        is_low_light = light_analysis.get('is_low_light', False)
        light_category = light_analysis.get('light_category', {}).get('key', 'normal')
        color_category = light_analysis.get('color_category', {}).get('key', 'daylight')
        
        if is_low_light:
            if current_emotion == 'sad':
                return self.effect_profiles['city_neon']
            elif color_category == 'cool':
                return self.effect_profiles['changchun_warm_sun']
            else:
                return self.effect_profiles['soft_cloud']
        
        if light_category in ['dark', 'dim']:
            if current_emotion == 'sad':
                return self.effect_profiles['spring_fresh']
            else:
                return self.effect_profiles['changchun_warm_sun']
        
        if color_category == 'cool':
            return self.effect_profiles['changchun_warm_sun']
        
        return self.effect_profiles['spring_fresh']
    
    def apply_effect(self, base_image, effect_name, intensity_factor=1.0):
        effect = self.effect_profiles.get(effect_name)
        if effect is None:
            effect = self.effect_profiles['changchun_warm_sun']
        
        h, w = base_image.shape[:2]
        
        overlay = np.zeros((h, w, 3), dtype=np.float32)
        
        colors = effect['colors']
        intensity = effect['intensity'] * intensity_factor
        
        if effect['gradient_direction'] == 'radial':
            center_x, center_y = w // 2, h // 2
            max_radius = np.sqrt(center_x**2 + center_y**2)
            
            y_grid, x_grid = np.ogrid[:h, :w]
            distances = np.sqrt((x_grid - center_x)**2 + (y_grid - center_y)**2)
            
            for i, color in enumerate(colors):
                color_rgb = self._hex_to_rgb(color)
                start_radius = (i / len(colors)) * max_radius
                end_radius = ((i + 1) / len(colors)) * max_radius
                
                mask = (distances >= start_radius) & (distances < end_radius)
                overlay[mask] = color_rgb
        
        elif effect['gradient_direction'] == 'diagonal':
            for y in range(h):
                for x in range(w):
                    progress = (x + y) / (w + h)
                    color_idx = int(progress * len(colors))
                    color_idx = min(color_idx, len(colors) - 1)
                    color_rgb = self._hex_to_rgb(colors[color_idx])
                    overlay[y, x] = color_rgb
        
        elif effect['gradient_direction'] == 'horizontal':
            for x in range(w):
                progress = x / w
                color_idx = int(progress * len(colors))
                color_idx = min(color_idx, len(colors) - 1)
                color_rgb = self._hex_to_rgb(colors[color_idx])
                overlay[:, x] = color_rgb
        
        else:
            for y in range(h):
                progress = y / h
                color_idx = int(progress * len(colors))
                color_idx = min(color_idx, len(colors) - 1)
                color_rgb = self._hex_to_rgb(colors[color_idx])
                overlay[y, :] = color_rgb
        
        result = cv2.addWeighted(
            base_image.astype(np.float32), 
            1 - intensity, 
            overlay, 
            intensity, 
            0
        )
        
        return result.astype(np.uint8)
    
    def _hex_to_rgb(self, hex_color):
        hex_color = hex_color.lstrip('#')
        return np.array([
            int(hex_color[4:6], 16),
            int(hex_color[2:4], 16),
            int(hex_color[0:2], 16)
        ], dtype=np.float32)
    
    def get_effect_list(self):
        return [
            {
                'key': key,
                'name': profile['name'],
                'description': profile['description'],
                'colors': profile['colors']
            }
            for key, profile in self.effect_profiles.items()
        ]


class ChangchunLightCompensationSystem:
    def __init__(self):
        self.light_analyzer = EnvironmentLightAnalyzer()
        self.atmosphere_effect = ChangchunAtmosphereEffect()
        
        self.enhancement_history = deque(maxlen=50)
        self.current_effect = None
        
        self.changchun_spring_context = {
            'typical_weather': ['倒春寒', '阴雨天', '沙尘暴', '晴朗', '多云'],
            'light_compensation_enabled': True,
            'mood_regulation_enabled': True
        }
    
    def analyze_and_enhance(self, frame, current_emotion=None):
        if frame is None:
            return None, None, None
        
        light_analysis = self.light_analyzer.analyze_frame(frame)
        
        if light_analysis is None:
            return frame, None, None
        
        adaptive_params = light_analysis['adaptive_parameters']
        
        enhanced_frame = self._apply_enhancement(frame, adaptive_params)
        
        recommended_effect = self.atmosphere_effect.recommend_effect(
            light_analysis, current_emotion
        )
        
        if light_analysis.get('needs_enhancement', False):
            final_frame = self.atmosphere_effect.apply_effect(
                enhanced_frame, 
                list(self.atmosphere_effect.effect_profiles.keys())[
                    list(self.atmosphere_effect.effect_profiles.values()).index(recommended_effect)
                ],
                intensity_factor=0.5 if current_emotion == 'sad' else 0.3
            )
            self.current_effect = recommended_effect
        else:
            final_frame = enhanced_frame
            self.current_effect = None
        
        self.enhancement_history.append({
            'timestamp': datetime.now(),
            'light_analysis': light_analysis,
            'effect_applied': self.current_effect is not None,
            'current_emotion': current_emotion
        })
        
        return final_frame, light_analysis, self.current_effect
    
    def _apply_enhancement(self, frame, params):
        enhance_mode = params.get('enhance_mode', 'none')
        
        if enhance_mode == 'none':
            return frame
        
        clahe_clip = params.get('clahe_clip_limit', 2.0)
        
        lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        clahe = cv2.createCLAHE(clipLimit=clahe_clip, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)
        
        if enhance_mode == 'aggressive':
            l_enhanced = cv2.convertScaleAbs(l_enhanced, alpha=1.1, beta=10)
        elif enhance_mode == 'strong':
            l_enhanced = cv2.convertScaleAbs(l_enhanced, alpha=1.05, beta=5)
        
        lab_enhanced = cv2.merge((l_enhanced, a, b))
        result = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
        
        return result
    
    def get_adaptive_face_detection_params(self):
        stats = self.light_analyzer.get_average_stats()
        if stats is None:
            return {
                'scale_factor': 1.1,
                'min_neighbors': 4,
                'clahe_clip_limit': 2.0
            }
        
        brightness = stats['average_brightness']
        
        if brightness < 0.2:
            return {
                'scale_factor': 1.05,
                'min_neighbors': 3,
                'clahe_clip_limit': 5.0
            }
        elif brightness < 0.35:
            return {
                'scale_factor': 1.08,
                'min_neighbors': 3,
                'clahe_clip_limit': 3.5
            }
        elif brightness < 0.5:
            return {
                'scale_factor': 1.1,
                'min_neighbors': 4,
                'clahe_clip_limit': 2.5
            }
        else:
            return {
                'scale_factor': 1.1,
                'min_neighbors': 4,
                'clahe_clip_limit': 2.0
            }
    
    def get_mood_regulation_suggestion(self, light_analysis, current_emotion):
        suggestions = []
        
        if light_analysis is None:
            return suggestions
        
        is_low_light = light_analysis.get('is_low_light', False)
        light_name = light_analysis.get('light_category', {}).get('name', '正常')
        
        if is_low_light and current_emotion in ['sad', 'fear']:
            suggestions.append({
                'type': 'environment',
                'title': '💡 长春天气提示',
                'content': f'检测到当前环境光线{light_name}，这可能影响情绪。建议开启"长春暖阳"氛围光效来提升心情。',
                'action': 'enable_warm_sun'
            })
        
        if current_emotion == 'sad':
            suggestions.append({
                'type': 'mood',
                'title': '🌈 心情调节建议',
                'content': '系统检测到您情绪低落。长春的春天虽然有时阴冷，但室内温暖的光效可以帮助改善心情。',
                'action': 'recommend_positive_activity'
            })
        
        if is_low_light:
            suggestions.append({
                'type': 'technical',
                'title': '⚙️ 技术提示',
                'content': '已自动增强面部识别对比度，确保在低光环境下的识别准确性。',
                'action': 'none'
            })
        
        return suggestions
    
    def get_system_status(self):
        avg_stats = self.light_analyzer.get_average_stats()
        
        return {
            'light_analyzer_ready': True,
            'atmosphere_effects_available': len(self.atmosphere_effect.effect_profiles),
            'current_effect': self.current_effect['name'] if self.current_effect else None,
            'average_light': avg_stats,
            'enhancement_history_count': len(self.enhancement_history),
            'changchun_spring_context': self.changchun_spring_context
        }
    
    def reset(self):
        self.light_analyzer.reset()
        self.enhancement_history.clear()
        self.current_effect = None
