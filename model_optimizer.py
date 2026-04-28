import cv2
import numpy as np
from config import IMAGE_PROCESSING_CONFIG


class LowLightEnhancer:
    def __init__(self, config=None):
        self.config = config or IMAGE_PROCESSING_CONFIG
        self.clahe = cv2.createCLAHE(
            clipLimit=self.config['clahe_clip_limit'],
            tileGridSize=self.config['clahe_grid_size']
        )

    def estimate_brightness(self, image):
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image
        
        mean_brightness = np.mean(gray)
        std_brightness = np.std(gray)
        
        if mean_brightness < 50:
            level = 'very_dark'
        elif mean_brightness < 100:
            level = 'dark'
        elif mean_brightness > 200:
            level = 'overexposed'
        else:
            level = 'normal'
        
        return {
            'mean_brightness': mean_brightness,
            'std_brightness': std_brightness,
            'level': level
        }

    def enhance_dark_image(self, image):
        brightness_info = self.estimate_brightness(image)
        
        if brightness_info['level'] == 'normal':
            return image, brightness_info
        
        enhanced = image.copy()
        
        if brightness_info['level'] in ['dark', 'very_dark']:
            if len(enhanced.shape) == 3:
                lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                
                l = self.clahe.apply(l)
                
                gamma = self.config['gamma']
                if brightness_info['level'] == 'very_dark':
                    gamma = max(gamma * 1.5, 2.0)
                
                inv_gamma = 1.0 / gamma
                table = np.array([((i / 255.0) ** inv_gamma) * 255
                                  for i in np.arange(0, 256)]).astype("uint8")
                l = cv2.LUT(l, table)
                
                limg = cv2.merge((l, a, b))
                enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
            else:
                enhanced = self.clahe.apply(enhanced)
        
        elif brightness_info['level'] == 'overexposed':
            if len(enhanced.shape) == 3:
                lab = cv2.cvtColor(enhanced, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                
                l = cv2.LUT(l, np.array([min(i * 0.7, 255) for i in range(256)]).astype("uint8"))
                
                limg = cv2.merge((l, a, b))
                enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        
        h = self.config['denoising_strength']
        if h > 0:
            if len(enhanced.shape) == 3:
                enhanced = cv2.fastNlMeansDenoisingColored(
                    enhanced, None, h, h, 7, 21
                )
            else:
                enhanced = cv2.fastNlMeansDenoising(
                    enhanced, None, h, 7, 21
                )
        
        return enhanced, brightness_info

    def multi_scale_retinex(self, image, sigma_list=[15, 80, 250]):
        def single_scale_retinex(img, sigma):
            retinex = np.log10(img + 1) - np.log10(cv2.GaussianBlur(img, (0, 0), sigma) + 1)
            return retinex
        
        img_float = image.astype(np.float64) + 1.0
        
        retinex = np.zeros_like(img_float)
        for sigma in sigma_list:
            retinex += single_scale_retinex(img_float, sigma)
        
        retinex = retinex / len(sigma_list)
        
        retinex = (retinex - retinex.min()) / (retinex.max() - retinex.min()) * 255
        retinex = retinex.astype(np.uint8)
        
        return retinex


class ProfileFaceHandler:
    def __init__(self, config=None):
        self.config = config or {}
        
    def detect_profile_faces(self, gray, profile_cascade, scale_factor=1.1, min_neighbors=5):
        profiles = profile_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(30, 30)
        )
        
        flipped_gray = cv2.flip(gray, 1)
        flipped_profiles = profile_cascade.detectMultiScale(
            flipped_gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(30, 30)
        )
        
        img_width = gray.shape[1]
        corrected_profiles = []
        for (x, y, w, h) in flipped_profiles:
            corrected_x = img_width - x - w
            corrected_profiles.append([corrected_x, y, w, h])
        
        all_profiles = list(profiles) if len(profiles) > 0 else []
        all_profiles.extend(corrected_profiles)
        
        return np.array(all_profiles) if all_profiles else []

    def estimate_face_angle(self, face_roi):
        if len(face_roi.shape) == 3:
            gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_roi
        
        height, width = gray.shape
        
        left_half = gray[:, :width//2]
        right_half = gray[:, width//2:]
        
        left_mean = np.mean(left_half)
        right_mean = np.mean(right_half)
        
        diff = abs(left_mean - right_mean)
        
        if diff < 10:
            angle = 'frontal'
            confidence = 80
        elif diff < 25:
            if left_mean > right_mean:
                angle = 'slight_right'
            else:
                angle = 'slight_left'
            confidence = 70
        else:
            if left_mean > right_mean:
                angle = 'right_profile'
            else:
                angle = 'left_profile'
            confidence = 75
        
        return {
            'angle': angle,
            'confidence': confidence,
            'left_brightness': left_mean,
            'right_brightness': right_mean
        }

    def align_face(self, face_roi, angle_info):
        aligned = face_roi.copy()
        
        angle = angle_info['angle']
        if angle in ['slight_left', 'slight_right']:
            rows, cols = aligned.shape[:2]
            rotation_angle = -10 if angle == 'slight_left' else 10
            
            M = cv2.getRotationMatrix2D((cols/2, rows/2), rotation_angle, 1)
            aligned = cv2.warpAffine(aligned, M, (cols, rows))
        
        return aligned


class RobustFaceDetector:
    def __init__(self, face_detector, low_light_enhancer=None, profile_handler=None):
        self.face_detector = face_detector
        self.low_light_enhancer = low_light_enhancer or LowLightEnhancer()
        self.profile_handler = profile_handler or ProfileFaceHandler()
        
        self.detection_stats = {
            'total_attempts': 0,
            'successful_detections': 0,
            'low_light_cases': 0,
            'profile_cases': 0,
            'enhanced_detections': 0
        }

    def detect_faces_robust(self, image):
        self.detection_stats['total_attempts'] += 1
        
        brightness_info = self.low_light_enhancer.estimate_brightness(image)
        
        if brightness_info['level'] != 'normal':
            self.detection_stats['low_light_cases'] += 1
        
        faces = self.face_detector.detect_faces(image, preprocess=True)
        
        if len(faces) > 0:
            self.detection_stats['successful_detections'] += 1
            return self._process_detected_faces(image, faces)
        
        enhanced_image, _ = self.low_light_enhancer.enhance_dark_image(image)
        
        if brightness_info['level'] != 'normal':
            enhanced_faces = self.face_detector.detect_faces(enhanced_image, preprocess=False)
            
            if len(enhanced_faces) > len(faces):
                self.detection_stats['enhanced_detections'] += 1
                self.detection_stats['successful_detections'] += 1
                return self._process_detected_faces(image, enhanced_faces, is_enhanced=True)
        
        retinex_image = self.low_light_enhancer.multi_scale_retinex(image)
        retinex_faces = self.face_detector.detect_faces(retinex_image, preprocess=False)
        
        if len(retinex_faces) > 0:
            self.detection_stats['enhanced_detections'] += 1
            self.detection_stats['successful_detections'] += 1
            return self._process_detected_faces(image, retinex_faces, is_enhanced=True)
        
        return []

    def _process_detected_faces(self, image, faces, is_enhanced=False):
        processed_faces = []
        
        for (x, y, w, h) in faces:
            face_roi = image[y:y+h, x:x+w]
            
            angle_info = self.profile_handler.estimate_face_angle(face_roi)
            
            if angle_info['angle'] in ['left_profile', 'right_profile', 'slight_left', 'slight_right']:
                self.detection_stats['profile_cases'] += 1
            
            aligned_face = self.profile_handler.align_face(face_roi, angle_info)
            
            processed_faces.append({
                'position': (x, y, w, h),
                'face_roi': face_roi,
                'aligned_face': aligned_face,
                'angle_info': angle_info,
                'is_enhanced': is_enhanced
            })
        
        return processed_faces

    def get_detection_statistics(self):
        stats = self.detection_stats.copy()
        
        if stats['total_attempts'] > 0:
            stats['detection_rate'] = (stats['successful_detections'] / stats['total_attempts']) * 100
            stats['low_light_rate'] = (stats['low_light_cases'] / stats['total_attempts']) * 100
            stats['profile_rate'] = (stats['profile_cases'] / stats['total_attempts']) * 100
        else:
            stats['detection_rate'] = 0
            stats['low_light_rate'] = 0
            stats['profile_rate'] = 0
        
        return stats

    def reset_statistics(self):
        self.detection_stats = {
            'total_attempts': 0,
            'successful_detections': 0,
            'low_light_cases': 0,
            'profile_cases': 0,
            'enhanced_detections': 0
        }


class ModelEvaluator:
    def __init__(self, emotion_model, face_detector):
        self.emotion_model = emotion_model
        self.face_detector = face_detector
        self.evaluation_results = {}

    def evaluate_on_dataset(self, test_images, test_labels, show_progress=True):
        correct_predictions = 0
        total_predictions = 0
        
        per_emotion_correct = {}
        per_emotion_total = {}
        
        for i, (image, true_label) in enumerate(zip(test_images, test_labels)):
            faces = self.face_detector.detect_faces(image)
            
            if len(faces) > 0:
                face_roi = image[faces[0][1]:faces[0][1]+faces[0][3], 
                                 faces[0][0]:faces[0][0]+faces[0][2]]
                
                if len(face_roi.shape) == 3:
                    gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                else:
                    gray = face_roi
                
                normalized = gray / 255.0
                prediction = self.emotion_model.predict(normalized)
                
                if prediction:
                    predicted_emotion = prediction['emotion']
                    
                    if predicted_emotion == true_label:
                        correct_predictions += 1
                        if true_label not in per_emotion_correct:
                            per_emotion_correct[true_label] = 0
                        per_emotion_correct[true_label] += 1
                    
                    if true_label not in per_emotion_total:
                        per_emotion_total[true_label] = 0
                    per_emotion_total[true_label] += 1
                    
                    total_predictions += 1
            
            if show_progress and i % 100 == 0 and i > 0:
                print(f"Evaluated {i}/{len(test_images)} images...")
        
        overall_accuracy = (correct_predictions / total_predictions * 100) if total_predictions > 0 else 0
        
        per_emotion_accuracy = {}
        for emotion, total in per_emotion_total.items():
            correct = per_emotion_correct.get(emotion, 0)
            per_emotion_accuracy[emotion] = {
                'correct': correct,
                'total': total,
                'accuracy': (correct / total * 100) if total > 0 else 0
            }
        
        self.evaluation_results = {
            'overall_accuracy': overall_accuracy,
            'per_emotion_accuracy': per_emotion_accuracy,
            'total_predictions': total_predictions,
            'correct_predictions': correct_predictions
        }
        
        return self.evaluation_results

    def evaluate_challenging_conditions(self, test_images, test_labels, conditions=None):
        if conditions is None:
            conditions = ['low_light', 'profile', 'occlusion']
        
        results = {}
        
        for condition in conditions:
            print(f"Evaluating on {condition} conditions...")
            
            modified_images = []
            for img in test_images:
                if condition == 'low_light':
                    modified = cv2.convertScaleAbs(img, alpha=0.3, beta=-50)
                elif condition == 'profile':
                    rows, cols = img.shape[:2]
                    M = cv2.getRotationMatrix2D((cols/2, rows/2), 30, 1)
                    modified = cv2.warpAffine(img, M, (cols, rows))
                elif condition == 'occlusion':
                    modified = img.copy()
                    cv2.rectangle(modified, (int(cols*0.2), int(rows*0.3)), 
                                  (int(cols*0.8), int(rows*0.5)), (0, 0, 0), -1)
                else:
                    modified = img
                
                modified_images.append(modified)
            
            result = self.evaluate_on_dataset(modified_images, test_labels, show_progress=False)
            results[condition] = result
        
        return results

    def print_evaluation_summary(self):
        if not self.evaluation_results:
            print("No evaluation results available.")
            return
        
        print("\n" + "="*50)
        print("模型评估结果")
        print("="*50)
        print(f"整体准确率: {self.evaluation_results['overall_accuracy']:.2f}%")
        print(f"总预测数: {self.evaluation_results['total_predictions']}")
        print(f"正确预测数: {self.evaluation_results['correct_predictions']}")
        print("\n各情绪准确率:")
        
        for emotion, data in self.evaluation_results['per_emotion_accuracy'].items():
            print(f"  {emotion}: {data['accuracy']:.2f}% ({data['correct']}/{data['total']})")
        
        print("="*50)
        
        if self.evaluation_results['overall_accuracy'] >= 70:
            print("\n✓ 模型准确率达到要求 (≥70%)")
        else:
            print("\n✗ 模型准确率未达到要求 (<70%)")
