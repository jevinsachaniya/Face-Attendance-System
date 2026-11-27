import os
import io
import cv2
import csv
import time
import base64
import numpy as np
from datetime import datetime
from flask import Flask, render_template, Response, request, jsonify, send_file, redirect, url_for

import database
from face_engine import engine
from camera import camera

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "face_attendance_secret_key_2026")

database.init_db()

latest_events = []

@app.route('/health')
def health():
    return jsonify({"status": "ok", "model_trained": engine.is_trained}), 200

@app.route('/')
def index():
    stats = database.get_dashboard_stats()
    today_records = database.get_today_attendance()
    return render_template('index.html', stats=stats, records=today_records[:10], is_trained=engine.is_trained)

@app.route('/attendance')
def attendance():
    today_records = database.get_today_attendance()
    return render_template('attendance.html', records=today_records, is_trained=engine.is_trained)

@app.route('/register')
def register():
    return render_template('register.html')

@app.route('/records')
def records():
    date_filter = request.args.get('date', '')
    search = request.args.get('search', '')
    records_list = database.get_attendance_records(date_filter=date_filter or None, search_query=search or None)
    return render_template('records.html', records=records_list, date_filter=date_filter, search=search)

@app.route('/users')
def users():
    user_list = database.get_all_users()
    for u in user_list:
        sample_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', f"user_{u['id']}", 'sample_1.jpg')
        u['has_samples'] = os.path.exists(sample_path)
    return render_template('users.html', users=user_list, is_trained=engine.is_trained)

@app.route('/user_photo/<int:user_id>')
def user_photo(user_id):
    sample_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'dataset', f"user_{user_id}", 'sample_1.jpg')
    if os.path.exists(sample_path):
        return send_file(sample_path, mimetype='image/jpeg')
    return redirect("https://via.placeholder.com/150?text=No+Photo")

@app.route('/export_csv')
def export_csv():
    date_filter = request.args.get('date', None)
    records_list = database.get_attendance_records(date_filter=date_filter)
    
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(['Record ID', 'User ID', 'Roll / ID', 'Name', 'Department', 'Date', 'Time', 'Status'])
    
    for r in records_list:
        writer.writerow([r['id'], r['user_id'], r['user_code'], r['name'], r['department'], r['date'], r['time'], r['status']])
        
    output.seek(0)
    filename = f"attendance_report_{date_filter if date_filter else 'all'}.csv"
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment;filename={filename}"}
    )

# ----------------- Video Streaming -----------------

def _no_camera_frame():
    """Creates a placeholder JPEG when server has no physical webcam (e.g., on Render)."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.putText(img, "No Server Camera Detected", (130, 220),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(img, "Please use 'Browser Webcam' mode", (115, 265),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 215, 255), 2)
    _, buf = cv2.imencode('.jpg', img)
    return buf.tobytes()

def generate_attendance_stream():
    if not camera.start():
        frame_bytes = _no_camera_frame()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        return

    global latest_events
    
    while True:
        frame = camera.get_raw_frame()
        if frame is None:
            time.sleep(0.03)
            continue
            
        annotated_frame, events, _ = engine.recognize_frame(frame)
        if events:
            latest_events = events
            
        ret, buffer = cv2.imencode('.jpg', annotated_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ret:
            continue
            
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_attendance_stream(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

def generate_registration_stream():
    if not camera.start():
        frame_bytes = _no_camera_frame()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        return

    while True:
        frame = camera.get_raw_frame()
        if frame is None:
            time.sleep(0.03)
            continue
            
        faces = engine.detect_faces(frame)
        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 215, 255), 2)
            cv2.putText(frame, "Face Detected", (x, max(20, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 215, 255), 2)
                        
        ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        if not ret:
            continue
            
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/video_feed_register')
def video_feed_register():
    return Response(generate_registration_stream(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

# ----------------- API Endpoints -----------------

@app.route('/api/latest_events')
def api_latest_events():
    global latest_events
    events = list(latest_events)
    latest_events = []
    return jsonify(events)

@app.route('/api/today_attendance')
def api_today_attendance():
    records = database.get_today_attendance()
    return jsonify(records)

@app.route('/api/capture_from_camera', methods=['POST'])
def api_capture_from_camera():
    data = request.json or {}
    user_code = data.get('user_code', '').strip()
    name = data.get('name', '').strip()
    department = data.get('department', '').strip()

    if not user_code or not name:
        return jsonify({"success": False, "message": "ID and Name are required."})

    success, msg, user_id = database.add_user(user_code, name, department)
    if not success:
        return jsonify({"success": False, "message": msg})

    if not camera.start():
        database.delete_user(user_id)
        return jsonify({
            "success": False,
            "message": "No server camera detected. Please switch to 'Browser Webcam' mode."
        })
    time.sleep(0.5)

    captured = 0
    max_samples = 30
    attempts = 0
    max_attempts = 150

    while captured < max_samples and attempts < max_attempts:
        attempts += 1
        frame = camera.get_raw_frame()
        if frame is None:
            time.sleep(0.05)
            continue

        faces = engine.detect_faces(frame)
        if len(faces) > 0:
            faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
            x, y, w, h = faces[0]
            # Save whole frame or generous crop with margin
            pad_x = int(w * 0.2)
            pad_y = int(h * 0.2)
            H, W = frame.shape[:2]
            x1 = max(0, x - pad_x)
            y1 = max(0, y - pad_y)
            x2 = min(W, x + w + pad_x)
            y2 = min(H, y + h + pad_y)
            face_roi = frame[y1:y2, x1:x2]
            captured += 1
            engine.save_face_sample(user_id, face_roi, captured)
            time.sleep(0.08)
        else:
            time.sleep(0.05)

    if captured < 5:
        database.delete_user(user_id)
        engine.delete_user_dataset(user_id)
        return jsonify({
            "success": False,
            "message": f"Could not detect clear face. Please look directly into the camera."
        })

    train_ok, train_msg = engine.train_model()
    return jsonify({
        "success": True,
        "message": f"Successfully registered {name}! Saved {captured} face samples. {train_msg}",
        "user_id": user_id
    })

@app.route('/api/register_browser_samples', methods=['POST'])
def api_register_browser_samples():
    data = request.json or {}
    user_code = data.get('user_code', '').strip()
    name = data.get('name', '').strip()
    department = data.get('department', '').strip()
    frames = data.get('frames', [])

    if not user_code or not name:
        return jsonify({"success": False, "message": "ID and Name are required."})

    if not frames or len(frames) == 0:
        return jsonify({"success": False, "message": "No face frames received."})

    success, msg, user_id = database.add_user(user_code, name, department)
    if not success:
        return jsonify({"success": False, "message": msg})

    saved_count = 0
    for idx, base64_str in enumerate(frames):
        try:
            if ',' in base64_str:
                base64_str = base64_str.split(',')[1]
            img_bytes = base64.b64decode(base64_str)
            nparr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img is None:
                continue

            saved_count += 1
            engine.save_face_sample(user_id, img, saved_count)
        except Exception as e:
            print(f"Error processing sample {idx}: {e}")

    if saved_count == 0:
        database.delete_user(user_id)
        engine.delete_user_dataset(user_id)
        return jsonify({"success": False, "message": "Could not extract faces from images."})

    train_ok, train_msg = engine.train_model()
    return jsonify({
        "success": True,
        "message": f"Successfully registered {name}! Saved {saved_count} samples. {train_msg}",
        "user_id": user_id
    })

@app.route('/api/recognize_frame_browser', methods=['POST'])
def api_recognize_frame_browser():
    data = request.json or {}
    base64_str = data.get('image', '')
    if not base64_str:
        return jsonify({"success": False, "message": "No image data provided"})

    try:
        if ',' in base64_str:
            base64_str = base64_str.split(',')[1]
        img_bytes = base64.b64decode(base64_str)
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return jsonify({"success": False, "message": "Invalid frame"})

        annotated_frame, events, detected_faces = engine.recognize_frame(img)

        return jsonify({
            "success": True,
            "events": events,
            "faces": detected_faces
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)})

@app.route('/api/train_model', methods=['POST'])
def api_train_model():
    ok, msg = engine.train_model()
    return jsonify({"success": ok, "message": msg})

@app.route('/api/delete_user/<int:user_id>', methods=['POST'])
def api_delete_user(user_id):
    success, msg = database.delete_user(user_id)
    if success:
        engine.delete_user_dataset(user_id)
        engine.train_model()
    return jsonify({"success": success, "message": msg})

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "false").lower() == "true"
    print("\n" + "="*60)
    print("   FACE RECOGNITION ATTENDANCE SYSTEM (SFACE AI)")
    print(f"   Server running on http://0.0.0.0:{port}")
    print("="*60 + "\n")
    app.run(host='0.0.0.0', port=port, debug=debug)
