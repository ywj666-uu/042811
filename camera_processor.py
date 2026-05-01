import cv2
import threading
import time
from queue import Queue
from config import CAMERA_CONFIG


class CameraCapture:
    def __init__(self, config=None):
        self.config = config or CAMERA_CONFIG
        self.camera_index = self.config['camera_index']
        self.frame_width = self.config['frame_width']
        self.frame_height = self.config['frame_height']
        self.fps = self.config['fps']
        self.capture_interval = self.config['capture_interval']
        
        self.cap = None
        self.is_running = False
        self.frame_queue = Queue(maxsize=1)
        self.thread = None
        self.last_capture_time = 0

    def start(self):
        if self.is_running:
            return True
        
        self.cap = cv2.VideoCapture(self.camera_index)
        
        if not self.cap.isOpened():
            print(f"Failed to open camera {self.camera_index}")
            return False
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        self.is_running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        
        print(f"Camera {self.camera_index} started")
        return True

    def stop(self):
        self.is_running = False
        
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        print("Camera stopped")

    def _capture_loop(self):
        while self.is_running:
            current_time = time.time()
            
            if current_time - self.last_capture_time >= self.capture_interval:
                ret, frame = self.cap.read()
                
                if ret:
                    frame = cv2.flip(frame, 1)
                    
                    if not self.frame_queue.empty():
                        try:
                            self.frame_queue.get_nowait()
                        except:
                            pass
                    
                    self.frame_queue.put(frame)
                    self.last_capture_time = current_time
                else:
                    print("Failed to read frame from camera")
                    time.sleep(0.1)
            
            time.sleep(0.001)

    def get_frame(self):
        if not self.is_running or self.frame_queue.empty():
            return None
        
        try:
            return self.frame_queue.get_nowait()
        except:
            return None

    def is_camera_available(self):
        cap = cv2.VideoCapture(self.camera_index)
        available = cap.isOpened()
        cap.release()
        return available

    def get_camera_info(self):
        if not self.cap:
            return {}
        
        return {
            'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': self.cap.get(cv2.CAP_PROP_FPS),
            'is_running': self.is_running
        }


class EmotionProcessor:
    def __init__(self, face_detector, emotion_model, image_preprocessor=None):
        self.face_detector = face_detector
        self.emotion_model = emotion_model
        self.image_preprocessor = image_preprocessor
        self.is_processing = False

    def process_frame(self, frame):
        if frame is None:
            return None, []
        
        faces = self.face_detector.detect_faces(frame)
        
        emotion_results = []
        
        if len(faces) > 0:
            face_regions = self.face_detector.extract_face_regions(frame, faces)
            
            for region in face_regions:
                face_image = region['image']
                
                if self.image_preprocessor:
                    processed_face = self.image_preprocessor.preprocess_face_for_emotion(face_image)
                else:
                    gray = cv2.cvtColor(face_image, cv2.COLOR_BGR2GRAY)
                    processed_face = gray / 255.0
                
                emotion_result = self.emotion_model.predict(processed_face)
                if emotion_result:
                    emotion_result['position'] = region['position']
                    emotion_results.append(emotion_result)
        
        return frame, emotion_results

    def draw_results(self, frame, emotion_results, colors=None):
        if frame is None:
            return None
        
        img_copy = frame.copy()
        
        for emotion_info in emotion_results:
            x, y, w, h = emotion_info.get('position', (0, 0, 0, 0))
            emotion = emotion_info.get('emotion', 'neutral')
            emotion_cn = emotion_info.get('emotion_cn', emotion)
            confidence = emotion_info.get('confidence', 0)
            
            color = colors.get(emotion, (0, 255, 0)) if colors else (0, 255, 0)
            
            cv2.rectangle(img_copy, (x, y), (x+w, y+h), color, 2)
            
            text = f"{emotion_cn}: {confidence:.1f}%"
            cv2.putText(
                img_copy, text, (x, y-10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2
            )
        
        return img_copy
