import os
import cv2
from flask import Flask, render_template, Response, jsonify, request
from database import init_db, get_all_logs, search_logs
from detector import ANPRDetector, VIDEO_PATH

app = Flask(__name__)

# Initialize database on startup
init_db()

detector = ANPRDetector()

def generate_frames():
    """Video streaming generator function."""
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        print("Error: Could not open video source:", VIDEO_PATH)
        return

    while True:
        success, frame = cap.read()
        if not success:
            # Loop video stream when finished
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            continue
        
        # Process frame with ML model, bounding boxes, OCR, and DB logging
        processed_frame, _ = detector.process_frame(frame)
        
        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', processed_frame)
        if not ret:
            continue
            
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

@app.route('/')
def index():
    """Render main security dashboard with Jinja templates."""
    logs = get_all_logs(limit=10)
    total_vehicles = len(logs)
    flagged_vehicles = len([l for l in logs if l['status'] == 'Flagged'])
    return render_template(
        'index.html', 
        logs=logs, 
        total_vehicles=total_vehicles, 
        flagged_vehicles=flagged_vehicles
    )

@app.route('/video_feed')
def video_feed():
    """Video streaming route."""
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/logs')
def view_logs():
    """Full security logs page."""
    query = request.args.get('q', '')
    if query:
        logs = search_logs(query)
    else:
        logs = get_all_logs(limit=100)
    return render_template('logs.html', logs=logs, query=query)

@app.route('/api/logs')
def api_logs():
    """JSON API endpoint for security logs."""
    logs = get_all_logs(limit=50)
    return jsonify(logs)

if __name__ == '__main__':
    print("Starting ANPR Security System Flask Server...")
    app.run(host='0.0.0.0', port=5000, debug=True)
