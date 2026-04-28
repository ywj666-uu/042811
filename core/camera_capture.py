import cv2
import threading
import time
from queue import Queue
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import CAMERA_CONFIG


class CameraCapture:
    def __init__(self, config=None):
        self.config = config or CAMERA_CONFIG
        self.camera_index = self.config.get('camera_index', 0)
        self.frame_width = self.config.get('frame_width', 640)
        self.frame_height = self.config.get('frame_height', 480)
        self.fps = self.config.get('fps', 30)
        self.capture_interval = self.config.get('capture_interval', 0.2)
        self.mirror = self.config.get('mirror', True)
        
        self.cap = None
        self.is_running = False
        self.frame_queue = Queue(maxsize=2)
        self.thread = None
        self.last_capture_time = 0
        self._camera_available = None
    
    def is_available(self):
        if self._camera_available is None:
            self._check_camera()
        return self._camera_available
    
    def _check_camera(self):
        try:
            cap = cv2.VideoCapture(self.camera_index)
            self._camera_available = cap.isOpened()
            cap.release()
        except:
            self._camera_available = False
        return self._camera_available
    
    def start(self):
        if self.is_running:
            return True
        
        if not self.is_available():
            print(f"摄像头 {self.camera_index} 不可用")
            return False
        
        self.cap = cv2.VideoCapture(self.camera_index)
        
        if not self.cap.isOpened():
            print(f"无法打开摄像头 {self.camera_index}")
            return False
        
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
        self.cap.set(cv2.CAP_PROP_FPS, self.fps)
        
        self.is_running = True
        self.thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.thread.start()
        
        print(f"摄像头 {self.camera_index} 已启动")
        return True
    
    def stop(self):
        self.is_running = False
        
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=2.0)
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        print("摄像头已停止")
    
    def _capture_loop(self):
        consecutive_errors = 0
        max_consecutive_errors = 10
        
        while self.is_running:
            try:
                current_time = time.time()
                
                if current_time - self.last_capture_time >= self.capture_interval:
                    ret, frame = self.cap.read()
                    
                    if ret:
                        consecutive_errors = 0
                        
                        if self.mirror:
                            frame = cv2.flip(frame, 1)
                        
                        if not self.frame_queue.empty():
                            try:
                                self.frame_queue.get_nowait()
                            except:
                                pass
                        
                        self.frame_queue.put(frame)
                        self.last_capture_time = current_time
                    else:
                        consecutive_errors += 1
                        print(f"读取帧失败 ({consecutive_errors}/{max_consecutive_errors})")
                        
                        if consecutive_errors >= max_consecutive_errors:
                            print("连续读取失败，停止捕获")
                            self.is_running = False
                            break
                        
                        time.sleep(0.1)
                
                time.sleep(0.005)
                
            except Exception as e:
                print(f"捕获循环错误: {e}")
                time.sleep(0.1)
    
    def get_frame(self):
        if not self.is_running or self.frame_queue.empty():
            return None
        
        try:
            return self.frame_queue.get_nowait()
        except:
            return None
    
    def get_status(self):
        return {
            'is_running': self.is_running,
            'is_available': self.is_available(),
            'camera_index': self.camera_index,
            'frame_width': self.frame_width,
            'frame_height': self.frame_height,
            'fps': self.fps,
            'queue_size': self.frame_queue.qsize()
        }
