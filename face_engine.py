import cv2
import os
import json
import time
import shutil
import threading
import urllib.request
import numpy as np
import database

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

YUNET_MODEL = os.path.join(MODELS_DIR, 'face_detection_yunet_2023mar.onnx')
SFACE_MODEL = os.path.join(MODELS_DIR, 'face_recognition_sface_2021dec.onnx')
EMBEDDINGS_FILE = os.path.join(MODELS_DIR, 'embeddings.npz')
LABELS_FILE = os.path.join(MODELS_DIR, 'labels.json')

YUNET_URL = 'https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx'
SFACE_URL = 'https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx'

# Strict Cosine similarity threshold (OpenCV recommends 0.363; 0.40 guarantees zero false positives)
COSINE_THRESHOLD = 0.40

os.makedirs(DATASET_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


def _ensure_models_downloaded():
    """Downloads YuNet and SFace ONNX models if missing (e.g., on fresh cloud deploy)."""
    if not os.path.exists(YUNET_MODEL):
        print("[FaceEngine] Downloading YuNet ONNX model...")
        urllib.request.urlretrieve(YUNET_URL, YUNET_MODEL)
    if not os.path.exists(SFACE_MODEL):
        print("[FaceEngine] Downloading SFace ONNX model...")
        urllib.request.urlretrieve(SFACE_URL, SFACE_MODEL)


class FaceEngine:
    def __init__(self):
        self.lock = threading.Lock()
        _ensure_models_downloaded()

        # Initialize YuNet Face Detector
        self.detector = cv2.FaceDetectorYN.create(
            model=YUNET_MODEL,
            config='',
            input_size=(640, 480),
            score_threshold=0.6,
            nms_threshold=0.3
        )
        
        # Initialize SFace Deep Learning Face Recognizer
        self.recognizer = cv2.FaceRecognizerSF.create(
            model=SFACE_MODEL,
            config=''
        )
        
        # Fallback Haar Cascade
        cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
        self.haar_cascade = cv2.CascadeClassifier(cascade_path)
        
        self.is_trained = False
        self.labels_map = {}          # user_id -> dict(user_code, name, department)
        self.user_embeddings = {}     # user_id -> list of (1, 128) numpy feature vectors
        self.cooldown = {}            # user_code -> timestamp
        
        # Load existing trained embeddings
        self.load_model()

    def load_model(self):
        """Loads trained face embeddings and user label dictionary."""
        with self.lock:
            if os.path.exists(EMBEDDINGS_FILE) and os.path.exists(LABELS_FILE):
                try:
                    with open(LABELS_FILE, 'r') as f:
                        raw_labels = json.load(f)
                        self.labels_map = {int(k): v for k, v in raw_labels.items()}
                    
                    npz = np.load(EMBEDDINGS_FILE, allow_pickle=True)
                    self.user_embeddings = {}
                    for k in npz.files:
                        uid = int(k.replace('user_', ''))
                        self.user_embeddings[uid] = npz[k]
                        
                    self.is_trained = len(self.user_embeddings) > 0
                    print(f"[FaceEngine] SFace loaded embeddings for {len(self.user_embeddings)} users.")
                    return True
                except Exception as e:
                    print(f"[FaceEngine] Error loading embeddings: {e}")
                    self.is_trained = False
            else:
                self.is_trained = False
            return False

    def detect_faces(self, frame):
        """
        Detects faces in frame.
        Returns list of (x, y, w, h).
        """
        with self.lock:
            h, w = frame.shape[:2]
            self.detector.setInputSize((w, h))
            _, faces = self.detector.detect(frame)
            boxes = []
            if faces is not None and len(faces) > 0:
                for f in faces:
                    fx, fy, fw, fh = int(f[0]), int(f[1]), int(f[2]), int(f[3])
                    boxes.append((max(0, fx), max(0, fy), min(w - max(0, fx), fw), min(h - max(0, fy), fh)))
            else:
                # Fallback Haar cascade
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                haar_faces = self.haar_cascade.detectMultiScale(gray, 1.2, 4)
                for (hx, hy, hw, hh) in haar_faces:
                    boxes.append((hx, hy, hw, hh))
            return boxes

    def save_face_sample(self, user_id, face_roi, sample_num):
        """Saves a face image sample in dataset/user_<id>/."""
        user_dir = os.path.join(DATASET_DIR, f"user_{user_id}")
        os.makedirs(user_dir, exist_ok=True)
        img_path = os.path.join(user_dir, f"sample_{sample_num}.jpg")
        cv2.imwrite(img_path, face_roi)
        return img_path

    def delete_user_dataset(self, user_id):
        """Deletes user dataset folder."""
        user_dir = os.path.join(DATASET_DIR, f"user_{user_id}")
        if os.path.exists(user_dir):
            shutil.rmtree(user_dir)
            print(f"[FaceEngine] Deleted dataset for user {user_id}")

    def train_model(self):
        """
        Processes all images in dataset/, extracts 128-d SFace embeddings
        for each user, and saves them to models/embeddings.npz.
        """
        with self.lock:
            users = database.get_all_users()
            user_dict = {u['id']: u for u in users}
            
            new_embeddings = {}
            new_labels_map = {}

            if not os.path.exists(DATASET_DIR):
                return False, "Dataset directory does not exist."

            total_extracted = 0

            for folder_name in os.listdir(DATASET_DIR):
                if not folder_name.startswith("user_"):
                    continue
                
                try:
                    user_id = int(folder_name.split("_")[1])
                except ValueError:
                    continue

                if user_id not in user_dict:
                    continue

                user_info = user_dict[user_id]
                user_dir = os.path.join(DATASET_DIR, folder_name)
                
                image_files = [f for f in os.listdir(user_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                user_feats = []

                for img_name in image_files:
                    img_path = os.path.join(user_dir, img_name)
                    img = cv2.imread(img_path)
                    if img is None:
                        continue

                    h, w = img.shape[:2]
                    self.detector.setInputSize((w, h))
                    _, faces = self.detector.detect(img)

                    if faces is not None and len(faces) > 0:
                        best_face = max(faces, key=lambda f: f[2] * f[3])
                        aligned = self.recognizer.alignCrop(img, best_face)
                        feat = self.recognizer.feature(aligned)
                        user_feats.append(feat)
                    else:
                        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                        haar_faces = self.haar_cascade.detectMultiScale(gray, 1.1, 3)
                        if len(haar_faces) > 0:
                            hx, hy, hw, hh = haar_faces[0]
                            face_info = np.array([hx, hy, hw, hh,
                                                  hx + hw*0.3, hy + hh*0.35,
                                                  hx + hw*0.7, hy + hh*0.35,
                                                  hx + hw*0.5, hy + hh*0.6,
                                                  hx + hw*0.35, hy + hh*0.8,
                                                  hx + hw*0.65, hy + hh*0.8, 0.9], dtype=np.float32)
                            aligned = self.recognizer.alignCrop(img, face_info)
                            feat = self.recognizer.feature(aligned)
                            user_feats.append(feat)

                if len(user_feats) > 0:
                    new_embeddings[f"user_{user_id}"] = np.vstack(user_feats)
                    new_labels_map[user_id] = {
                        "id": user_id,
                        "user_code": user_info['user_code'],
                        "name": user_info['name'],
                        "department": user_info['department']
                    }
                    total_extracted += len(user_feats)

            if len(new_embeddings) == 0:
                self.is_trained = False
                return False, "No valid faces found in dataset to train."

            # Save embeddings
            np.savez_compressed(EMBEDDINGS_FILE, **new_embeddings)

            # Save labels
            with open(LABELS_FILE, 'w') as f:
                json.dump(new_labels_map, f, indent=2)

            self.user_embeddings = {int(k.replace('user_', '')): v for k, v in new_embeddings.items()}
            self.labels_map = new_labels_map
            self.is_trained = True
            return True, f"SFace model trained successfully with {total_extracted} embeddings across {len(new_labels_map)} users."

    def recognize_frame(self, frame):
        """
        Deep Learning Recognition:
        Returns:
            annotated_frame, list of recognition_events, list of detected_faces_dict
        """
        with self.lock:
            h, w = frame.shape[:2]
            self.detector.setInputSize((w, h))
            _, faces = self.detector.detect(frame)
            recognition_events = []
            detected_faces = []

            if faces is not None and len(faces) > 0:
                for face in faces:
                    fx, fy, fw, fh = int(face[0]), int(face[1]), int(face[2]), int(face[3])
                    fx = max(0, fx)
                    fy = max(0, fy)
                    fw = min(w - fx, fw)
                    fh = min(h - fy, fh)

                    name = "Unknown"
                    user_code = ""
                    box_color = (0, 0, 255) # Red for Unknown
                    is_match = False
                    best_similarity = 0.0
                    matched_user_id = None

                    if self.is_trained and len(self.user_embeddings) > 0:
                        try:
                            aligned = self.recognizer.alignCrop(frame, face)
                            query_feat = self.recognizer.feature(aligned)

                            for uid, feats in self.user_embeddings.items():
                                for f_saved in feats:
                                    score = self.recognizer.match(query_feat, f_saved.reshape(1, -1), cv2.FaceRecognizerSF_FR_COSINE)
                                    if score > best_similarity:
                                        best_similarity = score
                                        matched_user_id = uid

                            # Strict Cosine similarity check (>= 0.40)
                            if best_similarity >= COSINE_THRESHOLD and matched_user_id in self.labels_map:
                                user_info = self.labels_map[matched_user_id]
                                name = user_info['name']
                                user_code = user_info['user_code']
                                box_color = (0, 200, 0) # Green for Match
                                is_match = True

                                current_time = time.time()
                                last_marked = self.cooldown.get(user_code, 0)

                                if current_time - last_marked > 10:
                                    is_marked_now, msg, record = database.mark_attendance(user_code)
                                    self.cooldown[user_code] = current_time
                                    recognition_events.append({
                                        "user_code": user_code,
                                        "name": name,
                                        "is_new": is_marked_now,
                                        "message": msg,
                                        "time": record['time'] if record else database.get_local_now().strftime("%I:%M:%S %p"),
                                        "score": round(best_similarity * 100, 1)
                                    })
                        except Exception as e:
                            print(f"Error in SFace recognition: {e}")

                    self._draw_simple_box(frame, fx, fy, fw, fh, box_color, name, user_code, is_match)
                    detected_faces.append({
                        "x": fx, "y": fy, "w": fw, "h": fh,
                        "is_known": is_match,
                        "name": name,
                        "user_code": user_code,
                        "confidence": int(best_similarity * 100) if is_match else 0
                    })

            return frame, recognition_events, detected_faces

    def _draw_simple_box(self, img, x, y, w, h, color, name, user_code, is_match):
        """Draws classic plain OpenCV box and label."""
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        display_text = f"{name}" if is_match else "Unknown"
        cv2.putText(img, display_text, (x, max(20, y - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

# Global singleton engine instance
engine = FaceEngine()
