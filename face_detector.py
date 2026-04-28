import cv2
import numpy as np
from config import IMAGE_PROCESSING_CONFIG, FACE_DETECTION_CONFIG


class ImagePreprocessor:
    def __init__(self, config=None):
        self.config = config or IMAGE_PROCESSING_CONFIG
        self.clahe = cv2.createCLAHE(
            clipLimit=self.config['clahe_clip_limit'],
            tileGridSize=self.config['clahe_grid_size']
        )

    def enhance_low_light(self, image):
        if not self.config['enhance_low_light']:
            return image

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        l = self.clahe.apply(l)
        limg = cv2.merge((l, a, b))
        enhanced = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        
        gamma = self.config['gamma']
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255
                          for i in np.arange(0, 256)]).astype("uint8")
        enhanced = cv2.LUT(enhanced, table)
        
        return enhanced

    def denoise_image(self, image):
        h = self.config['denoising_strength']
        denoised = cv2.fastNlMeansDenoisingColored(
            image, None, h, h, 7, 21
        )
        return denoised

    def equalize_histogram(self, image):
        if len(image.shape) == 3:
            ycrcb = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
            ycrcb[:, :, 0] = cv2.equalizeHist(ycrcb[:, :, 0])
            equalized = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)
        else:
            equalized = cv2.equalizeHist(image)
        return equalized

    def adjust_brightness_contrast(self, image, alpha=1.5, beta=30):
        adjusted = cv2.convertScaleAbs(image, alpha=alpha, beta=beta)
        return adjusted

    def preprocess(self, image, denoise=False):
        processed = self.enhance_low_light(image)
        
        if denoise:
            processed = self.denoise_image(processed)
        
        return processed

    def preprocess_face_for_emotion(self, face_image):
        if len(face_image.shape) == 3:
            gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
        else:
            gray = face_image
        
        gray = self.clahe.apply(gray)
        normalized = gray / 255.0
        
        return normalized


class FaceDetector:
    def __init__(self, config=None):
        self.config = config or FACE_DETECTION_CONFIG
        self.face_cascade = cv2.CascadeClassifier(self.config['haar_cascade_path'])
        self.profile_cascade = cv2.CascadeClassifier(self.config['profile_cascade_path'])
        self.preprocessor = ImagePreprocessor()

    def detect_faces(self, image, preprocess=True):
        if preprocess:
            processed = self.preprocessor.preprocess(image)
        else:
            processed = image.copy()
        
        gray = cv2.cvtColor(processed, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=self.config['scale_factor'],
            minNeighbors=self.config['min_neighbors'],
            minSize=self.config['min_size']
        )
        
        profile_faces = []
        if self.config.get('handle_profile', True):
            profile_faces = self.profile_cascade.detectMultiScale(
                gray,
                scaleFactor=self.config['scale_factor'],
                minNeighbors=self.config['min_neighbors'],
                minSize=self.config['min_size']
            )
            
            flipped = cv2.flip(gray, 1)
            flipped_profiles = self.profile_cascade.detectMultiScale(
                flipped,
                scaleFactor=self.config['scale_factor'],
                minNeighbors=self.config['min_neighbors'],
                minSize=self.config['min_size']
            )
            
            for (x, y, w, h) in flipped_profiles:
                new_x = gray.shape[1] - x - w
                profile_faces = list(profile_faces)
                profile_faces.append([new_x, y, w, h])
            profile_faces = np.array(profile_faces)
        
        all_faces = self._merge_overlapping_faces(faces, profile_faces)
        
        return all_faces

    def _merge_overlapping_faces(self, frontal_faces, profile_faces):
        if len(frontal_faces) == 0 and len(profile_faces) == 0:
            return []
        
        all_faces = []
        if len(frontal_faces) > 0:
            all_faces.extend(frontal_faces.tolist())
        if len(profile_faces) > 0:
            all_faces.extend(profile_faces.tolist())
        
        if len(all_faces) == 0:
            return []
        
        all_faces = np.array(all_faces)
        
        merged = []
        for face in all_faces:
            x1, y1, w1, h1 = face
            is_overlapping = False
            
            for i, merged_face in enumerate(merged):
                x2, y2, w2, h2 = merged_face
                
                overlap_x = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
                overlap_y = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
                overlap_area = overlap_x * overlap_y
                
                area1 = w1 * h1
                area2 = w2 * h2
                min_area = min(area1, area2)
                
                if overlap_area > min_area * 0.5:
                    is_overlapping = True
                    if area1 > area2:
                        merged[i] = face
                    break
            
            if not is_overlapping:
                merged.append(face.tolist())
        
        return np.array(merged) if merged else []

    def extract_face_regions(self, image, faces):
        face_regions = []
        
        for (x, y, w, h) in faces:
            face_roi = image[y:y+h, x:x+w]
            face_regions.append({
                'image': face_roi,
                'position': (x, y, w, h),
                'size': (w, h)
            })
        
        return face_regions

    def draw_faces(self, image, faces, emotions=None, colors=None):
        img_copy = image.copy()
        colors = colors or {}
        
        for i, (x, y, w, h) in enumerate(faces):
            emotion_info = emotions[i] if emotions and i < len(emotions) else None
            
            color = (0, 255, 0)
            if emotion_info:
                emotion = emotion_info.get('emotion', 'neutral')
                color = colors.get(emotion, (0, 255, 0))
            
            cv2.rectangle(img_copy, (x, y), (x+w, y+h), color, 2)
            
            if emotion_info:
                emotion_text = emotion_info.get('emotion_text', emotion)
                confidence = emotion_info.get('confidence', 0)
                
                text = f"{emotion_text}: {confidence:.1f}%"
                cv2.putText(
                    img_copy, text, (x, y-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
                )
        
        return img_copy
