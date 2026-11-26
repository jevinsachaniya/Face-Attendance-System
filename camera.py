import cv2
import threading
import time
import os

class CameraStream:
    def __init__(self, src=0):
        self.src = src
        self.cap = None
        self.frame = None
        self.is_running = False
        self.lock = threading.Lock()
        self.thread = None

    def start(self):
        with self.lock:
            if self.is_running and self.cap is not None and self.cap.isOpened():
                return True
            
            # Use CAP_DSHOW on Windows for fast startup
            if os.name == 'nt':
                self.cap = cv2.VideoCapture(self.src, cv2.CAP_DSHOW)
            else:
                self.cap = cv2.VideoCapture(self.src)
                
            if not self.cap.isOpened():
                # Fallback to default backend
                self.cap = cv2.VideoCapture(self.src)

            if not self.cap.isOpened():
                print(f"[Camera] Failed to open camera {self.src}")
                return False

            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)

            self.is_running = True
            self.thread = threading.Thread(target=self._update, daemon=True)
            self.thread.start()
            print("[Camera] Camera stream started successfully.")
            return True

    def _update(self):
        while self.is_running and self.cap and self.cap.isOpened():
            success, frame = self.cap.read()
            if success:
                # Mirror image horizontally for natural webcam feel
                frame = cv2.flip(frame, 1)
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.01)

    def get_raw_frame(self):
        with self.lock:
            if self.frame is not None:
                return self.frame.copy()
            return None

    def stop(self):
        with self.lock:
            self.is_running = False
            if self.cap:
                self.cap.release()
                self.cap = None
            self.frame = None
        print("[Camera] Camera stopped.")

camera = CameraStream(0)
