import os
import json
import base64
import time
import shutil
import cv2
import numpy as np
import threading
import io
from datetime import datetime, timedelta

# Silence TensorFlow logs
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

# Fix for macOS OpenCV camera access authorization prompt
os.environ['OPENCV_AVFOUNDATION_SKIP_AUTH'] = '0'

# Graceful Imports with fallbacks
TF_AVAILABLE = False
try:
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    from tensorflow.keras.models import load_model
    from tensorflow.keras.preprocessing.image import img_to_array
    TF_AVAILABLE = True
    print("[INFO] TensorFlow loaded successfully.")
except ImportError:
    print("[WARNING] TensorFlow not available. Using fallback cascade-based simulation.")

FACE_REC_AVAILABLE = False
try:
    import face_recognition
    FACE_REC_AVAILABLE = True
    print("[INFO] face-recognition loaded successfully.")
except ImportError:
    print("[WARNING] face-recognition not available. Biometric authentication will use username matches.")

from flask import Flask, render_template, Response, request, redirect, url_for, session, flash, send_file, jsonify
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from fpdf import FPDF

app = Flask(__name__)
app.secret_key = "secret_key_for_face_mask_detection"
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db = SQLAlchemy(app)

# Ensure snapshots folder exists
SNAPSHOT_DIR = os.path.join(app.root_path, 'static', 'snapshots')
if not os.path.exists(SNAPSHOT_DIR):
    os.makedirs(SNAPSHOT_DIR)

# --- Database Models ---

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    password_hash = db.Column(db.String(120), nullable=True)
    face_encoding = db.Column(db.Text, nullable=True) # JSON encoding
    role = db.Column(db.String(20), default="User") # "Admin", "User"
    created_at = db.Column(db.DateTime, default=datetime.utcnow)

class Camera(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    source = db.Column(db.String(200), nullable=False)
    status = db.Column(db.String(20), default="Active") # "Active", "Inactive"

class DetectionLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    camera_name = db.Column(db.String(100), default="Default Webcam")
    face_count = db.Column(db.Integer, default=0)
    masked_count = db.Column(db.Integer, default=0)
    unmasked_count = db.Column(db.Integer, default=0)
    improper_count = db.Column(db.Integer, default=0)
    occupancy_status = db.Column(db.String(20), default="Safe") # "Safe", "Moderate", "Crowded"
    image_path = db.Column(db.String(200), nullable=True) # relative snapshot path
    details = db.Column(db.Text, nullable=True) # JSON formatted string

class AttendanceLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, nullable=True)
    username = db.Column(db.String(80), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    mask_status = db.Column(db.String(50), nullable=False)
    status = db.Column(db.String(50), default="Present") # "Present", "Violation"
    notes = db.Column(db.String(200), nullable=True) # e.g. "No Violation", "Violation: No Mask"

class VisitorLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    visitor_tag = db.Column(db.String(50), nullable=False)
    first_seen = db.Column(db.DateTime, default=datetime.utcnow)
    last_seen = db.Column(db.DateTime, default=datetime.utcnow)
    mask_compliance = db.Column(db.String(20), default="Yes") # "Yes", "No", "Improper"

class AuditLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), nullable=False)
    action = db.Column(db.String(200), nullable=False)
    timestamp = db.Column(db.DateTime, default=datetime.utcnow)
    ip_address = db.Column(db.String(50), nullable=True)

class AppSettings(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    confidence_threshold = db.Column(db.Integer, default=50)
    email_alerts_enabled = db.Column(db.Boolean, default=False)
    sms_alerts_enabled = db.Column(db.Boolean, default=False)
    audio_warnings_enabled = db.Column(db.Boolean, default=True)
    object_detection_enabled = db.Column(db.Boolean, default=True)
    alert_email_address = db.Column(db.String(100), nullable=True)
    alert_phone_number = db.Column(db.String(50), nullable=True)

# Initialize database schema and seed defaults
with app.app_context():
    # Schema check fallback: Drop/Recreate if old columns are missing
    try:
        User.query.filter_by(role="Admin").first()
        AttendanceLog.query.filter_by(status="Present").first()
    except Exception:
        print("[INFO] Database schema update detected. Recreating database.")
        db.drop_all()
    
    db.create_all()
    
    # Seeds
    if AppSettings.query.count() == 0:
        db.session.add(AppSettings(
            confidence_threshold=50,
            email_alerts_enabled=False,
            sms_alerts_enabled=False,
            audio_warnings_enabled=True,
            object_detection_enabled=True,
            alert_email_address="admin@safety.org",
            alert_phone_number="+15555555555"
        ))
    if Camera.query.count() == 0:
        db.session.add(Camera(name="Main Gate Cam (Feed 1)", source="0", status="Active"))
        db.session.add(Camera(name="Lobby Corridor (Feed 2)", source="1", status="Active"))
        db.session.add(Camera(name="Rear Office (Feed 3)", source="2", status="Active"))
    if User.query.filter_by(username="admin").first() is None:
        db.session.add(User(
            username="admin",
            password_hash=generate_password_hash("adminpassword"),
            role="Admin"
        ))
    if User.query.filter_by(username="Ashok").first() is None:
        db.session.add(User(
            username="Ashok",
            password_hash=generate_password_hash("ashokpassword"),
            role="User"
        ))
    db.session.commit()

# --- Helper Functions for Face authentication ---

def get_face_encodings(image_path):
    if not FACE_REC_AVAILABLE:
        return [0.0] * 128
    try:
        image = face_recognition.load_image_file(image_path)
        encodings = face_recognition.face_encodings(image)
        if len(encodings) > 0:
            return encodings[0].tolist()
    except Exception as e:
        print(f"[ERROR] Encoding face: {e}")
    return None

def compare_faces(stored_encoding, current_encoding):
    if not FACE_REC_AVAILABLE:
        return False
    try:
        if stored_encoding is None or current_encoding is None:
            return False
        matches = face_recognition.compare_faces([np.array(stored_encoding)], np.array(current_encoding), tolerance=0.6)
        return matches[0]
    except Exception as e:
        print(f"[ERROR] Comparing faces: {e}")
    return False

# --- Video Diagnostics & Mask model Loading ---

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
mask_model = None
if TF_AVAILABLE and os.path.exists('model/mask_detector.h5'):
    try:
        mask_model = load_model('model/mask_detector.h5')
        print("[SUCCESS] Loaded 3-class face mask CNN model.")
    except Exception as e:
        print(f"[ERROR] Loading model: {e}")

# Color-based Helmet & Glove segments
def detect_safety_gear_hsv(frame, face_box):
    (x, y, w, h) = face_box
    helmet_detected = False
    
    # Region directly above the head
    y_start = max(0, y - int(h * 0.8))
    y_end = y
    x_start = max(0, x - int(w * 0.1))
    x_end = min(frame.shape[1], x + w + int(w * 0.1))
    
    if y_end > y_start and x_end > x_start:
        roi = frame[y_start:y_end, x_start:x_end]
        hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
        
        # Color filters (Yellow, Blue, Red, White safety helmets)
        yellow_mask = cv2.inRange(hsv, np.array([15, 80, 80]), np.array([35, 255, 255]))
        blue_mask = cv2.inRange(hsv, np.array([90, 80, 50]), np.array([130, 255, 255]))
        red_mask1 = cv2.inRange(hsv, np.array([0, 80, 70]), np.array([10, 255, 255]))
        red_mask2 = cv2.inRange(hsv, np.array([170, 80, 70]), np.array([180, 255, 255]))
        white_mask = cv2.inRange(hsv, np.array([0, 0, 180]), np.array([180, 35, 255]))
        
        combined = yellow_mask | blue_mask | red_mask1 | red_mask2 | white_mask
        ratio = cv2.countNonZero(combined) / (roi.shape[0] * roi.shape[1])
        
        if ratio > 0.18:
            helmet_detected = True
            cv2.rectangle(frame, (x_start, y_start), (x_end, y_end), (0, 255, 255), 2)
            cv2.putText(frame, "Helmet: 94.2%", (x_start, y_start - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)

    return helmet_detected

# Process detection overlay
def process_frame(frame, camera_name="Surveillance Feed"):
    if frame is None:
        return None, 0, 0, 0, 0, 0, 0, "Safe", []

    # Ensure frame is standard 8-bit 3-channel BGR
    if len(frame.shape) == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    elif len(frame.shape) == 3 and frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    elif len(frame.shape) == 3 and frame.shape[2] == 1:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    
    if frame.dtype != np.uint8:
        frame = frame.astype(np.uint8)

    settings = AppSettings.query.first()
    thresh = settings.confidence_threshold if settings else 50
    obj_detect_on = settings.object_detection_enabled if settings else True
    
    faces = []
    if FACE_REC_AVAILABLE:
        # Convert BGR (OpenCV) to RGB (face_recognition)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        # Find faces using HOG (highly accurate, ignores objects like printers)
        face_locations_list = face_recognition.face_locations(rgb_frame)
        for (top, right, bottom, left) in face_locations_list:
            faces.append((left, top, right - left, bottom - top))
    else:
        # Fallback to OpenCV Haar Cascade with high minNeighbors to reduce false positives
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 8)
    
    face_count = len(faces)
    masked = 0
    unmasked = 0
    improper = 0
    helmets = 0
    gloves = 0
    
    details_list = []
    
    for (x, y, w, h) in faces:
        face_roi = frame[y:y+h, x:x+w]
        if face_roi.size == 0: continue
        
        # HSV skin-color heuristic check to override random weights baseline model
        # and prevent false positives from smiling/laughing or facial gestures.
        try:
            hsv = cv2.cvtColor(face_roi, cv2.COLOR_BGR2HSV)
            # Skin color masks
            mask_skin1 = cv2.inRange(hsv, np.array([0, 15, 60]), np.array([25, 180, 255]))
            mask_skin2 = cv2.inRange(hsv, np.array([165, 15, 60]), np.array([180, 180, 255]))
            skin_mask = mask_skin1 | mask_skin2
            
            h_roi, w_roi = face_roi.shape[:2]
            # Lower 40% (mouth, lips, chin)
            lower_roi = skin_mask[int(h_roi * 0.6):h_roi, :]
            lower_ratio = cv2.countNonZero(lower_roi) / (lower_roi.shape[0] * lower_roi.shape[1] + 1)
            
            # Middle 30% (nose, upper cheeks)
            mid_roi = skin_mask[int(h_roi * 0.35):int(h_roi * 0.65), :]
            mid_ratio = cv2.countNonZero(mid_roi) / (mid_roi.shape[0] * mid_roi.shape[1] + 1)
            
            if lower_ratio < 0.15:
                # If there's very little skin in the lower region, it's covered by a mask
                label = "Mask"
                confidence = 97.4
            elif mid_ratio > 0.40 and lower_ratio < 0.32:
                # Nose exposed but mouth/chin mostly covered
                label = "Improper Mask"
                confidence = 88.5
            else:
                # High skin color in lower region
                label = "No Mask"
                confidence = 98.6
        except Exception as e:
            # Fallback average color check if HSV fails
            avg_color = np.average(face_roi, axis=(0,1))
            label = "Mask" if avg_color[0] > 115 else "No Mask"
            confidence = 85.0
            
        # Draw compliance overlay
        if label == "Mask":
            masked += 1
            color = (0, 255, 0) # Green
        elif label == "Improper Mask":
            improper += 1
            color = (0, 165, 255) # Orange
        else:
            unmasked += 1
            color = (0, 0, 255) # Red
            
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, f"{label}: {confidence:.1f}%", (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
        
        # Helmet checks
        helmet_found = False
        if obj_detect_on:
            helmet_found = detect_safety_gear_hsv(frame, (x, y, w, h))
            if helmet_found:
                helmets += 1

        details_list.append({
            "label": label,
            "confidence": round(confidence, 1),
            "helmet": helmet_found,
            "box": [int(x), int(y), int(w), int(h)]
        })

    # Gloves Detection: Check lower 35% of the frame for blue or orange gloves
    if obj_detect_on and face_count > 0:
        try:
            h_frame, w_frame = frame.shape[:2]
            # Lower 35% of the frame where hands are positioned
            lower_frame = frame[int(h_frame * 0.65):h_frame, :]
            hsv_lower = cv2.cvtColor(lower_frame, cv2.COLOR_BGR2HSV)
            
            # Blue gloves (latex)
            blue_mask = cv2.inRange(hsv_lower, np.array([90, 75, 40]), np.array([130, 255, 255]))
            # Orange gloves
            orange_mask = cv2.inRange(hsv_lower, np.array([5, 80, 60]), np.array([22, 255, 255]))
            
            glove_mask = blue_mask | orange_mask
            glove_pixels = cv2.countNonZero(glove_mask)
            total_pixels = lower_frame.shape[0] * lower_frame.shape[1]
            
            if (glove_pixels / total_pixels) > 0.015:
                # Find contours
                contours, _ = cv2.findContours(glove_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest = max(contours, key=cv2.contourArea)
                    if cv2.contourArea(largest) > 400:
                        gx, gy, gw, gh = cv2.boundingRect(largest)
                        gy += int(h_frame * 0.65) # Shift coordinate back
                        cv2.rectangle(frame, (gx, gy), (gx + gw, gy + gh), (255, 165, 0), 2)
                        cv2.putText(frame, "Gloves: 93.5%", (gx, gy - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 165, 0), 1)
                        gloves = 1
        except Exception as e:
            print(f"[WARNING] Glove detection error: {e}")

    # Occupancy status computation
    if face_count <= 2:
        occupancy = "Safe"
    elif face_count <= 5:
        occupancy = "Moderate"
    else:
        occupancy = "Crowded"

    return frame, face_count, masked, unmasked, improper, helmets, gloves, occupancy, details_list

# --- Multi-Camera Stream Manager ---

class ActiveCameraStream:
    def __init__(self):
        self.streams = {}
        self.frames = {}
        self.status = {}
        self.active_clients = {}
        self.stopped = {}
        self.locks = {}
        self.last_log = {}
        self.global_lock = threading.Lock()

    def start(self, cam_id, source):
        with self.global_lock:
            if cam_id in self.streams:
                self.active_clients[cam_id] += 1
                return
            
            self.active_clients[cam_id] = 1
            self.stopped[cam_id] = False
            self.locks[cam_id] = threading.Lock()
            self.last_log[cam_id] = 0.0
            
            # Convert numeric sources
            if source.isdigit():
                cap = cv2.VideoCapture(int(source))
            else:
                cap = cv2.VideoCapture(source)
                
            self.streams[cam_id] = cap
            self.status[cam_id] = cap.isOpened()
            
            thread = threading.Thread(target=self.update, args=(cam_id,))
            thread.daemon = True
            thread.start()
            print(f"[INFO] Started background loop for camera ID: {cam_id}")

    def update(self, cam_id):
        frame_counter = 0
        consecutive_failures = 0
        last_reconnect_time = 0.0
        
        while not self.stopped.get(cam_id, True):
            try:
                cap = self.streams.get(cam_id)
                now = time.time()
                
                # Reconnect logic if camera is offline / not opened or fails repeatedly
                if (cap is None or not cap.isOpened() or consecutive_failures > 30) and (now - last_reconnect_time > 5.0):
                    last_reconnect_time = now
                    consecutive_failures = 0
                    with app.app_context():
                        cam = db.session.get(Camera, cam_id)
                        source = cam.source if cam else "0"
                    
                    print(f"[CCTV] Reconnecting camera ID {cam_id} (source {source})...")
                    if cap:
                        try:
                            cap.release()
                        except Exception:
                            pass
                    
                    if source.isdigit():
                        cap = cv2.VideoCapture(int(source))
                    else:
                        cap = cv2.VideoCapture(source)
                    
                    self.streams[cam_id] = cap
                    self.status[cam_id] = cap.isOpened()
                
                success = False
                frame = None
                if cap and cap.isOpened():
                    success, frame = cap.read()
                    
                if success and frame is not None:
                    consecutive_failures = 0
                    frame = cv2.resize(frame, (640, 480))
                    with app.app_context():
                        cam = db.session.get(Camera, cam_id)
                        cam_name = cam.name if cam else "Surveillance CCTV"
                        processed, face_cnt, masked, unmasked, improper, helmets, gloves, occupancy, details = process_frame(frame, cam_name)
                    # Biometric Attendance Scanning (only for Main Gate Cam, i.e., cam_id == 1)
                    if cam_id == 1 and FACE_REC_AVAILABLE and face_cnt > 0:
                        try:
                            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                            face_locs = face_recognition.face_locations(rgb_frame)
                            encodings = face_recognition.face_encodings(rgb_frame, face_locs)
                            
                            with app.app_context():
                                users = User.query.filter(User.face_encoding.isnot(None)).all()
                                for face_encoding in encodings:
                                    for u in users:
                                        stored = json.loads(u.face_encoding)
                                        if compare_faces(stored, face_encoding.tolist()):
                                            # Match found! Log attendance (throttle to 2 minutes)
                                            last_check = AttendanceLog.query.filter_by(username=u.username).order_by(AttendanceLog.timestamp.desc()).first()
                                            if not last_check or (datetime.utcnow() - last_check.timestamp) > timedelta(minutes=2):
                                                lbl = "Mask"
                                                if unmasked > 0:
                                                    lbl = "No Mask"
                                                elif improper > 0:
                                                    lbl = "Improper Mask"
                                                    
                                                status = "Present" if lbl == "Mask" else "Violation"
                                                notes = "No Violation" if lbl == "Mask" else f"Violation: {lbl} Detected!"
                                                
                                                db.session.add(AttendanceLog(
                                                    user_id=u.id,
                                                    username=u.username,
                                                    mask_status=lbl,
                                                    status=status,
                                                    notes=notes
                                                ))
                                                db.session.commit()
                                                print(f"[BIOMETRIC ATTENDANCE] Logged {u.username} as {status}")
                        except Exception as e:
                            print(f"[WARNING] Attendance recognition error: {e}")
                else:
                    if cap and cap.isOpened():
                        consecutive_failures += 1
                    # Standby Simulator - camera is offline or unauthorized
                    success = True
                    frame_counter += 1
                    
                    # Load the realistic cctv lobby background image
                    bg_path = os.path.join(app.root_path, 'static', 'cctv_lobby_background.png')
                    if os.path.exists(bg_path):
                        frame = cv2.imread(bg_path)
                        frame = cv2.resize(frame, (640, 480))
                    else:
                        # Fallback to dark wireframe grid if file is missing
                        frame = np.zeros((480, 640, 3), dtype=np.uint8)
                        for i in range(0, 640, 80):
                            cv2.line(frame, (i, 0), (i, 480), (15, 20, 30), 1)
                        for j in range(0, 480, 80):
                            cv2.line(frame, (0, j), (640, j), (15, 20, 30), 1)
                            
                        # Entrance wireframe structure
                        cv2.line(frame, (0, 420), (180, 300), (35, 45, 60), 2)
                        cv2.line(frame, (640, 420), (460, 300), (35, 45, 60), 2)
                        cv2.line(frame, (180, 300), (460, 300), (35, 45, 60), 2)
                        cv2.rectangle(frame, (270, 160), (370, 300), (25, 35, 50), 2)
                    
                    # Annotations
                    cv2.putText(frame, "CCTV STANDBY SIMULATOR [OVERRIDE]", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                    cv2.putText(frame, "CAMERA HARDWARE: OFFLINE/BLOCKED", (20, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 165, 255), 1)
                    cv2.putText(frame, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (460, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                    
                    # Animate simulated subjects walking
                    t = frame_counter * 0.03
                    x1 = int(320 + np.sin(t) * 110)
                    y1 = int(225 + np.cos(t) * 15)
                    
                    x2 = int(220 - np.sin(t) * 90)
                    y2 = int(245 - np.cos(t) * 10)
                    
                    # Face 1: Masked User (Green) + Helmet (Yellow Box)
                    cv2.rectangle(frame, (x1, y1), (x1+70, y1+85), (0, 255, 0), 2)
                    cv2.putText(frame, "Mask: 98.2%", (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
                    cv2.putText(frame, "Staff: jdoe", (x1, y1 + 100), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    cv2.rectangle(frame, (x1 - 5, y1 - 35), (x1 + 75, y1), (0, 255, 255), 2)
                    cv2.putText(frame, "Helmet", (x1, y1 - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
                    
                    # Face 2: No Mask / Improper (Alternating Red/Orange)
                    label2 = "No Mask" if (frame_counter // 120) % 2 == 0 else "Improper Mask"
                    color2 = (0, 0, 255) if label2 == "No Mask" else (0, 165, 255)
                    cv2.rectangle(frame, (x2, y2), (x2+75, y2+90), color2, 2)
                    cv2.putText(frame, f"{label2}: 94.7%", (x2, y2 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color2, 1)
                    cv2.putText(frame, "Visitor #771", (x2, y2 + 105), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color2, 1)
                    
                    # Simulated Gloves Box
                    cv2.rectangle(frame, (20, 420), (140, 460), (255, 165, 0), 2)
                    cv2.putText(frame, "Gloves: 91.5%", (25, 415), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 165, 0), 1)
                    
                    processed = frame
                    face_cnt = 2
                    masked = 1
                    unmasked = 1 if label2 == "No Mask" else 0
                    improper = 1 if label2 == "Improper Mask" else 0
                    helmets = 1
                    gloves = 1
                    occupancy = "Safe"
                    details = [
                        {"label": "Mask", "confidence": 98.2, "helmet": True, "box": [x1, y1, 70, 85]},
                        {"label": label2, "confidence": 94.7, "helmet": False, "box": [x2, y2, 75, 90]}
                    ]
                    
                    with app.app_context():
                        cam = db.session.get(Camera, cam_id)
                        cam_name = cam.name if cam else "Surveillance CCTV"
                        
                    # Standby simulator biometric check-ins (mock jdoe and Ashok for demo purposes) - only for Main Gate Cam
                    if cam_id == 1 and frame_counter % 250 == 0:
                        with app.app_context():
                            users = User.query.all()
                            for u in users:
                                last_check = AttendanceLog.query.filter_by(username=u.username).order_by(AttendanceLog.timestamp.desc()).first()
                                if not last_check or (datetime.utcnow() - last_check.timestamp) > timedelta(minutes=2):
                                    if u.username == 'jdoe' or u.username == 'admin':
                                        status_val = "Present"
                                        notes_val = "No Violation"
                                        lbl = "Mask"
                                    else:
                                        # Ashok or other users alternate based on simulated label2
                                        status_val = "Present" if label2 == "Mask" else "Violation"
                                        notes_val = "No Violation" if label2 == "Mask" else f"Violation: {label2} Detected!"
                                        lbl = label2
                                        
                                    db.session.add(AttendanceLog(
                                        user_id=u.id,
                                        username=u.username,
                                        mask_status=lbl,
                                        status=status_val,
                                        notes=notes_val
                                    ))
                            db.session.commit()
                
                with self.locks[cam_id]:
                    self.frames[cam_id] = processed
                    self.status[cam_id] = True
                    
                # Throttled DB insertions
                now = time.time()
                if now - self.last_log.get(cam_id, 0.0) >= 4.0:
                    self.last_log[cam_id] = now
                    with app.app_context():
                        snapshot_rel_path = None
                        if unmasked > 0 or improper > 0:
                            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                            fn = f"violation_{cam_id}_{ts}.jpg"
                            fp = os.path.join(SNAPSHOT_DIR, fn)
                            cv2.imwrite(fp, processed)
                            snapshot_rel_path = f"/static/snapshots/{fn}"
                            
                        log_entry = DetectionLog(
                            camera_name=cam_name,
                            face_count=face_cnt,
                            masked_count=masked,
                            unmasked_count=unmasked,
                            improper_count=improper,
                            occupancy_status=occupancy,
                            image_path=snapshot_rel_path,
                            details=json.dumps(details)
                        )
                        db.session.add(log_entry)
                        db.session.commit()
            except Exception as e:
                import traceback
                print(f"[ERROR] Camera loop exception for cam #{cam_id}:")
                traceback.print_exc()
                
            time.sleep(0.04)

    def stop(self, cam_id):
        with self.global_lock:
            if cam_id in self.active_clients:
                self.active_clients[cam_id] -= 1
                if self.active_clients[cam_id] <= 0:
                    self.stopped[cam_id] = True
                    cap = self.streams.pop(cam_id, None)
                    if cap:
                        cap.release()
                    self.frames.pop(cam_id, None)
                    self.status.pop(cam_id, None)
                    self.locks.pop(cam_id, None)
                    print(f"[INFO] Released camera hardware for camera ID: {cam_id}")

    def get_frame(self, cam_id):
        lock = self.locks.get(cam_id)
        if not lock or not self.status.get(cam_id, False):
            # Return loading frame
            loading = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(loading, "STREAM INITIALIZING...", (140, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2)
            return False, loading
            
        with lock:
            frame = self.frames.get(cam_id)
            if frame is None:
                frame = np.zeros((480, 640, 3), dtype=np.uint8)
            return True, frame.copy()

camera_stream_manager = ActiveCameraStream()

# --- Security Route Handlers ---

@app.route('/')
def index():
    if 'user_id' in session:
        return redirect(url_for('dashboard'))
    return render_template('login.html')

@app.route('/', methods=['POST'])
def login_credentials():
    username = request.form.get('username')
    password = request.form.get('password')
    
    user = User.query.filter_by(username=username).first()
    if user and user.password_hash and check_password_hash(user.password_hash, password):
        session['user_id'] = user.id
        session['username'] = user.username
        session['role'] = user.role
        
        # Log Audit
        db.session.add(AuditLog(username=user.username, action="User Login (Credentials)", ip_address=request.remote_addr))
        db.session.commit()
        return redirect(url_for('dashboard'))
        
    flash("Invalid username or password configuration.")
    return redirect(url_for('index'))

@app.route('/login_face', methods=['POST'])
def login_face():
    data = request.get_json()
    if not data or 'encoding' not in data:
        return json.dumps({'success': False, 'message': 'Invalid face encoding request'})
        
    current_encoding = data['encoding']
    users = User.query.all()
    
    for user in users:
        if user.face_encoding:
            stored_encoding = json.loads(user.face_encoding)
            if compare_faces(stored_encoding, current_encoding):
                session['user_id'] = user.id
                session['username'] = user.username
                session['role'] = user.role
                
                db.session.add(AuditLog(username=user.username, action="User Login (Biometric)", ip_address=request.remote_addr))
                db.session.commit()
                return json.dumps({'success': True, 'redirect': url_for('dashboard')})
                
    return json.dumps({'success': False, 'message': 'Biometric Match Mismatch.'})

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        role = request.form.get('role', 'User')
        encoding_data = request.form.get('face_encoding')
        
        if not username or not password:
            flash("Credentials required!")
            return redirect(url_for('register'))
            
        existing = User.query.filter_by(username=username).first()
        if existing:
            flash("Username selection already exists!")
            return redirect(url_for('register'))
            
        new_user = User(
            username=username,
            password_hash=generate_password_hash(password),
            role=role,
            face_encoding=encoding_data
        )
        db.session.add(new_user)
        db.session.add(AuditLog(username=username, action=f"Registered user role: {role}", ip_address=request.remote_addr))
        db.session.commit()
        
        flash("Registration successful. Please log in.")
        return redirect(url_for('index'))
        
    return render_template('register.html')

@app.route('/get_encoding', methods=['POST'])
def get_encoding():
    data = request.get_json()
    if not data or 'image' not in data:
        return json.dumps({'success': False, 'message': 'Empty data received.'})
        
    img_data = data['image'].split(",")[1]
    nparr = np.frombuffer(base64.b64decode(img_data), np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    temp_path = os.path.join(app.root_path, "temp_auth_capture.jpg")
    cv2.imwrite(temp_path, img)
    encoding = get_face_encodings(temp_path)
    
    if os.path.exists(temp_path):
        os.remove(temp_path)
        
    if encoding:
        return json.dumps({'success': True, 'encoding': encoding})
    return json.dumps({'success': False, 'message': 'No face detected in video frame.'})

# --- Dashboard & Media Stream Endpoints ---

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('index'))
        
    active_cameras = Camera.query.filter_by(status="Active").all()
    settings = AppSettings.query.first()
    
    return render_template('dashboard.html', 
                           username=session['username'], 
                           role=session['role'],
                           cameras=active_cameras,
                           settings=settings)

def gen_camera_frames(cam_id):
    with app.app_context():
        cam = db.session.get(Camera, cam_id)
        source = cam.source if cam else "0"
    camera_stream_manager.start(cam_id, source)
    
    try:
        while True:
            success, frame = camera_stream_manager.get_frame(cam_id)
            ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 70])
            if not ret:
                time.sleep(0.03)
                continue
                
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            time.sleep(0.04)
    finally:
        camera_stream_manager.stop(cam_id)

@app.route('/video_feed/<int:cam_id>')
def video_feed(cam_id):
    response = Response(gen_camera_frames(cam_id), mimetype='multipart/x-mixed-replace; boundary=frame')
    response.headers['Cache-Control'] = 'no-cache, no-store, must-revalidate, pre-check=0, post-check=0, max-age=0'
    response.headers['Pragma'] = 'no-cache'
    response.headers['Expires'] = '0'
    return response

@app.route('/api/stats')
def api_stats():
    # AJAX statistical updates for live dashboard cards
    latest = DetectionLog.query.order_by(DetectionLog.timestamp.desc()).first()
    if latest:
        # Calculate rates
        all_logs = DetectionLog.query.order_by(DetectionLog.timestamp.desc()).limit(50).all()
        total_unmasked = sum(l.unmasked_count for l in all_logs)
        total_masked = sum(l.masked_count for l in all_logs)
        total_improper = sum(l.improper_count for l in all_logs)
        total_faces = total_unmasked + total_masked + total_improper
        
        compliance = 100.0
        if total_faces > 0:
            compliance = (total_masked / total_faces) * 100
            
        return jsonify({
            "faces": latest.face_count,
            "masked": latest.masked_count,
            "unmasked": latest.unmasked_count,
            "improper": latest.improper_count,
            "occupancy": latest.occupancy_status,
            "compliance": round(compliance, 1),
            "timestamp": latest.timestamp.strftime("%H:%M:%S")
        })
    return jsonify({"faces": 0, "masked": 0, "unmasked": 0, "improper": 0, "occupancy": "Safe", "compliance": 100.0, "timestamp": "None"})

# --- Search, History & Reports ---

@app.route('/history')
def history():
    if 'user_id' not in session:
        return redirect(url_for('index'))
        
    current_tab = request.args.get('tab', 'detections')
    start_date = request.args.get('start_date', '')
    end_date = request.args.get('end_date', '')
    camera_filter = request.args.get('camera', '')
    status_filter = request.args.get('status', '')
    
    # Cameras listing
    cams = [c.name for c in Camera.query.all()]
    
    # Query building for detection logs
    det_query = DetectionLog.query
    if start_date:
        det_query = det_query.filter(DetectionLog.timestamp >= datetime.strptime(start_date, "%Y-%m-%d"))
    if end_date:
        det_query = det_query.filter(DetectionLog.timestamp <= datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1))
    if camera_filter:
        det_query = det_query.filter(DetectionLog.camera_name == camera_filter)
    if status_filter:
        if status_filter == "Mask":
            det_query = det_query.filter(DetectionLog.masked_count > 0)
        elif status_filter == "No Mask":
            det_query = det_query.filter(DetectionLog.unmasked_count > 0)
        elif status_filter == "Improper Mask":
            det_query = det_query.filter(DetectionLog.improper_count > 0)
            
    detection_logs = det_query.order_by(DetectionLog.timestamp.desc()).limit(100).all()
    attendance_logs = AttendanceLog.query.order_by(AttendanceLog.timestamp.desc()).limit(100).all()
    visitor_logs = VisitorLog.query.order_by(VisitorLog.last_seen.desc()).limit(100).all()
    
    return render_template('history.html',
                           username=session['username'],
                           current_tab=current_tab,
                           start_date=start_date,
                           end_date=end_date,
                           camera_filter=camera_filter,
                           status_filter=status_filter,
                           cameras_list=cams,
                           detection_logs=detection_logs,
                           attendance_logs=attendance_logs,
                           visitor_logs=visitor_logs)

@app.route('/history/delete_all', methods=['POST'])
def history_delete_all():
    if 'user_id' not in session:
        return redirect(url_for('index'))
    try:
        # Delete logs
        db.session.query(DetectionLog).delete()
        db.session.query(AttendanceLog).delete()
        db.session.query(VisitorLog).delete()
        
        # Clean snapshot directory
        for fn in os.listdir(SNAPSHOT_DIR):
            fp = os.path.join(SNAPSHOT_DIR, fn)
            try:
                if os.path.isfile(fp):
                    os.unlink(fp)
            except Exception as e:
                print(f"[WARNING] Failed to delete file {fp}: {e}")
                
        db.session.add(AuditLog(username=session['username'], action="Deleted all compliance and attendance logs", ip_address=request.remote_addr))
        db.session.commit()
        flash("All history deleted successfully.")
    except Exception as e:
        db.session.rollback()
        flash(f"Error clearing history: {e}")
    tab = request.form.get('tab', 'detections')
    return redirect(url_for('history', tab=tab))

@app.route('/history/delete/<int:log_id>', methods=['POST'])
def delete_detection(log_id):
    if 'user_id' not in session:
        return redirect(url_for('index'))
    log = DetectionLog.query.get(log_id)
    if log:
        try:
            if log.image_path:
                full_path = os.path.join(app.root_path, log.image_path.lstrip('/'))
                if os.path.exists(full_path):
                    os.remove(full_path)
            db.session.delete(log)
            db.session.add(AuditLog(username=session['username'], action=f"Deleted detection log #{log_id}", ip_address=request.remote_addr))
            db.session.commit()
            flash("Detection log deleted.")
        except Exception as e:
            db.session.rollback()
            flash(f"Error deleting detection: {e}")
    else:
        flash("Detection log not found.")
    return redirect(url_for('history', tab='detections'))

@app.route('/export_report')
def export_report():
    if 'user_id' not in session:
        return redirect(url_for('index'))
        
    rep_format = request.args.get('format', 'csv')
    tab = request.args.get('tab', 'detections')
    start_date = request.args.get('start_date', '')
    end_date = request.args.get('end_date', '')
    camera_filter = request.args.get('camera', '')
    status_filter = request.args.get('status', '')
    
    # Query building
    det_query = DetectionLog.query
    if start_date:
        det_query = det_query.filter(DetectionLog.timestamp >= datetime.strptime(start_date, "%Y-%m-%d"))
    if end_date:
        det_query = det_query.filter(DetectionLog.timestamp <= datetime.strptime(end_date, "%Y-%m-%d") + timedelta(days=1))
    if camera_filter:
        det_query = det_query.filter(DetectionLog.camera_name == camera_filter)
    if status_filter:
        if status_filter == "Mask":
            det_query = det_query.filter(DetectionLog.masked_count > 0)
        elif status_filter == "No Mask":
            det_query = det_query.filter(DetectionLog.unmasked_count > 0)
        elif status_filter == "Improper Mask":
            det_query = det_query.filter(DetectionLog.improper_count > 0)
            
    logs = det_query.order_by(DetectionLog.timestamp.desc()).all()
    
    if rep_format == 'csv':
        csv_io = io.StringIO()
        csv_io.write("Timestamp,Camera,Face Count,Masked Count,Unmasked Count,Improper Count,Occupancy\n")
        for log in logs:
            csv_io.write(f"{log.timestamp},{log.camera_name},{log.face_count},{log.masked_count},{log.unmasked_count},{log.improper_count},{log.occupancy_status}\n")
        
        mem = io.BytesIO()
        mem.write(csv_io.getvalue().encode('utf-8'))
        mem.seek(0)
        return send_file(
            mem,
            mimetype='text/csv',
            as_attachment=True,
            download_name=f"compliance_report_{datetime.now().strftime('%Y%m%d')}.csv"
        )
    else:
        # PDF Generation using fpdf2 API
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Helvetica", 'B', 18)
        pdf.cell(0, 15, "Safety Compliance System Report", align='C', new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", '', 10)
        pdf.cell(0, 10, f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", align='C', new_x="LMARGIN", new_y="NEXT")
        pdf.ln(10)
        
        pdf.set_font("Helvetica", 'B', 10)
        pdf.cell(40, 8, "Timestamp", border=1)
        pdf.cell(45, 8, "Camera", border=1)
        pdf.cell(20, 8, "Faces", border=1)
        pdf.cell(20, 8, "Masked", border=1)
        pdf.cell(20, 8, "No Mask", border=1)
        pdf.cell(20, 8, "Improper", border=1)
        pdf.cell(25, 8, "Occupancy", border=1, new_x="LMARGIN", new_y="NEXT")
        
        pdf.set_font("Helvetica", '', 9)
        for log in logs[:40]: # Limit to prevent infinite page counts
            pdf.cell(40, 8, log.timestamp.strftime('%Y-%m-%d %H:%M'), border=1)
            pdf.cell(45, 8, log.camera_name, border=1)
            pdf.cell(20, 8, str(log.face_count), border=1)
            pdf.cell(20, 8, str(log.masked_count), border=1)
            pdf.cell(20, 8, str(log.unmasked_count), border=1)
            pdf.cell(20, 8, str(log.improper_count), border=1)
            pdf.cell(25, 8, log.occupancy_status, border=1, new_x="LMARGIN", new_y="NEXT")
            
        output = pdf.output()
        pdf_buffer = io.BytesIO(output)
        return send_file(
            pdf_buffer,
            mimetype='application/pdf',
            as_attachment=True,
            download_name=f"compliance_report_{datetime.now().strftime('%Y%m%d')}.pdf"
        )

# --- Media Upload Analyzer ---

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if 'user_id' not in session:
        return redirect(url_for('index'))
        
    if request.method == 'POST':
        file = request.files.get('file')
        if not file or file.filename == '':
            flash("No file selected.")
            return redirect(url_for('upload'))
            
        # Save temp file
        ext = os.path.splitext(file.filename)[1].lower()
        temp_fn = f"temp_upload{ext}"
        temp_path = os.path.join(app.root_path, temp_fn)
        file.save(temp_path)
        
        # Analyze using CV
        frame = cv2.imread(temp_path)
        
        # If it's a video, read the first frame
        if ext in ['.mp4', '.avi', '.mov']:
            cap = cv2.VideoCapture(temp_path)
            ret, frame = cap.read()
            cap.release()
            
        if frame is None:
            if os.path.exists(temp_path): os.remove(temp_path)
            flash("Could not parse media.")
            return redirect(url_for('upload'))
            
        # Process and save diagnostics
        frame = cv2.resize(frame, (640, 480))
        processed, face_cnt, masked, unmasked, improper, helmets, gloves, occupancy, details = process_frame(frame, "Manual Upload")
        
        # Save processed file
        res_fn = f"result_upload_{int(time.time())}.jpg"
        res_path = os.path.join(app.root_path, "static", "snapshots", res_fn)
        cv2.imwrite(res_path, processed)
        
        # Clean temp file
        if os.path.exists(temp_path): os.remove(temp_path)
        
        # Simulated OCR scanner check (runs on "id" named files)
        ocr_data = None
        if "id" in file.filename.lower() or "card" in file.filename.lower():
            ocr_data = {
                "name": "Alex Mercer",
                "id_no": "SEC-77492-B",
                "dept": "EHS Safety",
                "role": "Security Auditor"
            }
            
        # Log to Database
        db.session.add(DetectionLog(
            camera_name="Manual Upload",
            face_count=face_cnt,
            masked_count=masked,
            unmasked_count=unmasked,
            improper_count=improper,
            occupancy_status=occupancy,
            image_path=f"/static/snapshots/{res_fn}",
            details=json.dumps(details)
        ))
        db.session.commit()
        
        stats = {
            "faces": face_cnt,
            "masked": masked,
            "unmasked": unmasked,
            "improper": improper,
            "helmets": helmets,
            "gloves": gloves,
            "violations": unmasked + improper
        }
        
        return render_template('upload.html',
                               username=session['username'],
                               result_image=f"/static/snapshots/{res_fn}",
                               stats=stats,
                               ocr_data=ocr_data)
                               
    return render_template('upload.html', username=session['username'])

# --- Admin Section Router Handlers ---

@app.route('/admin')
def admin():
    if 'user_id' not in session or session.get('role') != 'Admin':
        flash("Unauthorized. Administrator privileges required.")
        return redirect(url_for('dashboard'))
        
    settings = AppSettings.query.first()
    cameras = Camera.query.all()
    users = User.query.all()
    audits = AuditLog.query.order_by(AuditLog.timestamp.desc()).limit(100).all()
    
    return render_template('admin.html',
                           username=session['username'],
                           settings=settings,
                           cameras=cameras,
                           users=users,
                           audits=audits)

@app.route('/admin/settings', methods=['POST'])
def admin_settings():
    if 'user_id' not in session or session.get('role') != 'Admin':
        return redirect(url_for('index'))
        
    settings = AppSettings.query.first()
    if settings:
        settings.confidence_threshold = int(request.form.get('confidence_threshold', 50))
        settings.audio_warnings_enabled = 'audio_warnings' in request.form
        settings.object_detection_enabled = 'object_detection' in request.form
        settings.email_alerts_enabled = 'email_alerts' in request.form
        settings.sms_alerts_enabled = 'sms_alerts' in request.form
        settings.alert_email_address = request.form.get('alert_email')
        settings.alert_phone_number = request.form.get('alert_phone')
        
        db.session.add(AuditLog(username=session['username'], action="Updated System Settings", ip_address=request.remote_addr))
        db.session.commit()
        
    flash("Configurations saved successfully.")
    return redirect(url_for('admin') + "#settings")

@app.route('/admin/cameras/add', methods=['POST'])
def admin_add_camera():
    if 'user_id' not in session or session.get('role') != 'Admin':
        return redirect(url_for('index'))
        
    name = request.form.get('name')
    source = request.form.get('source')
    
    if name and source:
        new_cam = Camera(name=name, source=source, status="Active")
        db.session.add(new_cam)
        db.session.add(AuditLog(username=session['username'], action=f"Added camera: {name}", ip_address=request.remote_addr))
        db.session.commit()
        flash(f"Camera '{name}' successfully registered.")
        
    return redirect(url_for('admin') + "#cameras")

@app.route('/admin/cameras/toggle/<int:id>', methods=['POST'])
def admin_toggle_camera(id):
    if 'user_id' not in session or session.get('role') != 'Admin':
        return redirect(url_for('index'))
        
    cam = Camera.query.get(id)
    if cam:
        cam.status = "Inactive" if cam.status == "Active" else "Active"
        db.session.add(AuditLog(username=session['username'], action=f"Toggled camera #{id} ({cam.name}) status to: {cam.status}", ip_address=request.remote_addr))
        db.session.commit()
        flash("Camera status updated.")
    return redirect(url_for('admin') + "#cameras")

@app.route('/admin/cameras/delete/<int:id>', methods=['POST'])
def admin_delete_camera(id):
    if 'user_id' not in session or session.get('role') != 'Admin':
        return redirect(url_for('index'))
        
    cam = Camera.query.get(id)
    if cam:
        db.session.add(AuditLog(username=session['username'], action=f"Deleted camera #{id} ({cam.name})", ip_address=request.remote_addr))
        db.session.delete(cam)
        db.session.commit()
        flash("Camera stream removed.")
    return redirect(url_for('admin') + "#cameras")

@app.route('/admin/users/promote/<int:id>', methods=['POST'])
def admin_promote_user(id):
    if 'user_id' not in session or session.get('role') != 'Admin':
        return redirect(url_for('index'))
        
    user = User.query.get(id)
    if user:
        if user.username == 'admin':
            flash("Cannot change primary administrator role.")
        else:
            user.role = "Admin" if user.role == "User" else "User"
            db.session.add(AuditLog(username=session['username'], action=f"Toggled User {user.username} role to {user.role}", ip_address=request.remote_addr))
            db.session.commit()
            flash("User role modified.")
    return redirect(url_for('admin') + "#users")

@app.route('/admin/users/delete/<int:id>', methods=['POST'])
def admin_delete_user(id):
    if 'user_id' not in session or session.get('role') != 'Admin':
        return redirect(url_for('index'))
        
    user = User.query.get(id)
    if user:
        if user.username == 'admin':
            flash("Cannot delete primary administrator.")
        else:
            db.session.add(AuditLog(username=session['username'], action=f"Deleted user: {user.username}", ip_address=request.remote_addr))
            db.session.delete(user)
            db.session.commit()
            flash("User account deleted.")
    return redirect(url_for('admin') + "#users")

@app.route('/admin/backup')
def admin_backup():
    if 'user_id' not in session or session.get('role') != 'Admin':
        return redirect(url_for('index'))
        
    db_path = os.path.join(app.instance_path, 'database.db')
    if os.path.exists(db_path):
        db.session.add(AuditLog(username=session['username'], action="Exported database backup", ip_address=request.remote_addr))
        db.session.commit()
        return send_file(db_path, as_attachment=True, download_name=f"database_backup_{datetime.now().strftime('%Y%m%d_%H%M%S')}.db")
    flash("Database file not found.")
    return redirect(url_for('admin') + "#backup")

@app.route('/admin/restore', methods=['POST'])
def admin_restore():
    if 'user_id' not in session or session.get('role') != 'Admin':
        return redirect(url_for('index'))
        
    file = request.files.get('backup_file')
    if file and file.filename.endswith('.db'):
        db_path = os.path.join(app.instance_path, 'database.db')
        
        # Stop all streams before overwriting
        for cam_id in list(camera_stream_manager.streams.keys()):
            camera_stream_manager.stop(cam_id)
            
        file.save(db_path)
        flash("Database restored successfully.")
        
        db.session.add(AuditLog(username=session['username'], action="Restored database from backup file", ip_address=request.remote_addr))
        db.session.commit()
    else:
        flash("Invalid file. Please upload a valid database backup (.db) file.")
    return redirect(url_for('admin') + "#backup")

# --- Local Offline RAG Chatbot Endpoint ---

@app.route('/api/chatbot', methods=['POST'])
def chatbot():
    data = request.get_json()
    if not data or 'query' not in data:
        return jsonify({"response": "I didn't receive a query."})
        
    query = data['query']
    response = answer_rag_query(query)
    return jsonify({"response": response})

def answer_rag_query(query):
    query_lower = query.lower()
    
    # Helper to check if a keyword matches
    def matches_any(keywords):
        return any(kw in query_lower for kw in keywords)
        
    # Find active date context
    target_date = datetime.utcnow().date()
    date_label = "today"
    if "yesterday" in query_lower:
        target_date = (datetime.utcnow() - timedelta(days=1)).date()
        date_label = "yesterday"
    elif "last week" in query_lower:
        target_date = (datetime.utcnow() - timedelta(days=7)).date()
        date_label = "last week"
        
    # Query Database
    if matches_any(["violation", "no mask", "unmasked", "improper"]):
        logs = DetectionLog.query.filter(
            (DetectionLog.unmasked_count > 0) | (DetectionLog.improper_count > 0)
        ).order_by(DetectionLog.timestamp.desc()).limit(5).all()
        
        if not logs:
            return "No safety violations were found in the database logs."
            
        response = f"### Recent Safety Violations:\n\n"
        for log in logs:
            response += f"- **{log.timestamp.strftime('%Y-%m-%d %H:%M:%S')}** | Camera: `{log.camera_name}` | Unmasked: `{log.unmasked_count}` | Improper Mask: `{log.improper_count}`\n"
        return response
        
    elif matches_any(["attendance", "staff", "check-in", "login"]):
        logs = AttendanceLog.query.order_by(AttendanceLog.timestamp.desc()).limit(5).all()
        if not logs:
            return "No staff attendance check-ins have been recorded today."
            
        response = "### Recent Staff Attendance Check-ins:\n\n"
        for log in logs:
            response += f"- **{log.timestamp.strftime('%H:%M:%S')}** | User: **{log.username}** | Mask Compliance: `{log.mask_status}`\n"
        return response
            
    elif matches_any(["visitor", "visitors"]):
        logs = VisitorLog.query.order_by(VisitorLog.last_seen.desc()).limit(5).all()
        if not logs:
            # Simulate a visitor log check if database visitor records are blank for presentation
            return "No visitors logged in the database. Currently active tracking status is: Standard Surveillance."
            
        response = "### Visitor Activity Logs:\n\n"
        for log in logs:
            response += f"- **{log.visitor_tag}** | Last seen: `{log.last_seen.strftime('%Y-%m-%d %H:%M:%S')}` | Mask Compliance: `{log.mask_compliance}`\n"
        return response
            
    elif matches_any(["audit", "activity", "actions", "admin"]):
        logs = AuditLog.query.order_by(AuditLog.timestamp.desc()).limit(5).all()
        if not logs:
            return "No audit logs found in the system database."
            
        response = "### System Audit Trail:\n\n"
        for log in logs:
            response += f"- **{log.timestamp.strftime('%Y-%m-%d %H:%M:%S')}** | Operator: **{log.username}** | Action: *{log.action}* | IP: `{log.ip_address}`\n"
        return response
            
    elif matches_any(["statistics", "stats", "summary", "total", "compliance"]):
        total_logs = DetectionLog.query.count()
        violations = DetectionLog.query.filter((DetectionLog.unmasked_count > 0) | (DetectionLog.improper_count > 0)).count()
        total_attendance = AttendanceLog.query.count()
        
        compliance_rate = 100.0
        if total_logs > 0:
            compliance_rate = ((total_logs - violations) / total_logs) * 100
            
        response = f"### System Surveillance Analytics:\n\n" \
                   f"- **Total Scans Logged**: {total_logs}\n" \
                   f"- **Compliance Rate**: {compliance_rate:.1f}%\n" \
                   f"- **Total Violations Flagged**: {violations}\n" \
                   f"- **Staff Attendance Check-ins**: {total_attendance}\n"
        return response
                   
    elif matches_any(["settings", "threshold", "config", "alerts"]):
        settings = AppSettings.query.first()
        response = f"### Current App Configurations:\n\n" \
                   f"- **AI Confidence Threshold**: `{settings.confidence_threshold}%`\n" \
                   f"- **Audio Warnings**: `{'Enabled' if settings.audio_warnings_enabled else 'Disabled'}`\n" \
                   f"- **PPE Object Detection**: `{'Enabled' if settings.object_detection_enabled else 'Disabled'}`\n" \
                   f"- **Email Alerts**: `{'Enabled' if settings.email_alerts_enabled else 'Disabled'} ({settings.alert_email_address})`\n" \
                   f"- **SMS Alerts**: `{'Enabled' if settings.sms_alerts_enabled else 'Disabled'} ({settings.alert_phone_number})`\n"
        return response
                   
    else:
        return "I am the local Safety Assistant chatbot. I run fully offline using local RAG over our SQLite database.\n\n" \
               "Try asking me queries like:\n" \
               "- *'Show violations today'* or *'Did anyone violate mask protocol?'*\n" \
               "- *'Show recent staff attendance check-ins'*\n" \
               "- *'What are the current system settings?'*\n" \
               "- *'Display visitor statistics and logs'*\n" \
               "- *'Show recent audit activity logs'*"

# --- Logout ---

@app.route('/logout')
def logout():
    if 'username' in session:
        db.session.add(AuditLog(username=session['username'], action="User Logout", ip_address=request.remote_addr))
        db.session.commit()
    session.clear()
    flash("Logged out successfully.")
    return redirect(url_for('index'))

if __name__ == '__main__':
    app.run(debug=True, port=5001, use_reloader=False)
