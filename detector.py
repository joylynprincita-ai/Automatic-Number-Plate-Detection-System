import os
import cv2
import numpy as np
import tensorflow as tf
from database import add_log, init_db
from ocr_engine import extract_plate_text

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "modelhere_model-7897635891663863808_tflite_2023-04-10T14_43_05.621543Z_model.tflite")
VIDEO_PATH = os.path.join(BASE_DIR, "videotest", "Testcasevideo2.mp4")

CLASS_LABELS = [
    "car", "bus", "Truck", "pickup", 
    "YellowNumberplate", "ElectricNumberplate", "numberplate", 
    "2Wheeler", "RedNumberplate", "Rickshaw"
]

VEHICLE_CLASSES = {"car", "bus", "Truck", "pickup", "2Wheeler", "Rickshaw"}
PLATE_CLASSES = {"YellowNumberplate", "ElectricNumberplate", "numberplate", "RedNumberplate"}

class ANPRDetector:
    def __init__(self, model_path=MODEL_PATH):
        init_db()
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_details = self.interpreter.get_input_details()
        self.output_details = self.interpreter.get_output_details()
        self.logged_plates = set()

    def process_frame(self, frame, conf_threshold=0.3):
        """Run object detection on a single frame and log detected vehicles/plates."""
        h, w, _ = frame.shape
        input_h = self.input_details[0]['shape'][1]
        input_w = self.input_details[0]['shape'][2]

        resized_frame = cv2.resize(frame, (input_w, input_h))
        input_data = np.expand_dims(np.float32(resized_frame), axis=0)
        
        # Normalize if needed
        if self.input_details[0]['dtype'] == np.uint8:
            input_data = np.round(input_data).astype(np.uint8)

        self.interpreter.set_tensor(self.input_details[0]['index'], input_data)
        self.interpreter.invoke()

        # Handle various TFLite output configurations
        detections = []
        if len(self.output_details) >= 4:
            boxes = np.squeeze(self.interpreter.get_tensor(self.output_details[0]['index']))
            classes = np.squeeze(self.interpreter.get_tensor(self.output_details[1]['index']))
            scores = np.squeeze(self.interpreter.get_tensor(self.output_details[2]['index']))
            
            for i in range(len(scores)):
                score = float(scores[i])
                if score >= conf_threshold:
                    class_idx = int(classes[i])
                    if class_idx < len(CLASS_LABELS):
                        ymin, xmin, ymax, xmax = boxes[i]
                        detections.append({
                            "label": CLASS_LABELS[class_idx],
                            "score": score,
                            "box": [int(ymin * h), int(xmin * w), int(ymax * h), int(xmax * w)]
                        })
        else:
            output_data = np.squeeze(self.interpreter.get_tensor(self.output_details[0]['index']))
            if output_data.ndim == 2:
                for i in range(output_data.shape[0]):
                    row = output_data[i]
                    class_idx = np.argmax(row[4:] if len(row) > 4 else row)
                    score = float(row[class_idx + 4] if len(row) > 4 else row[class_idx])
                    
                    # Normalize score if unnormalized
                    norm_score = score if score <= 1.0 else min(score / 10.0, 1.0)
                    
                    if norm_score >= conf_threshold and class_idx < len(CLASS_LABELS):
                        if len(row) >= 4:
                            ymin, xmin, ymax, xmax = row[:4]
                            ymin, xmin = int(ymin * h), int(xmin * w)
                            ymax, xmax = int(ymax * h), int(xmax * w)
                        else:
                            ymin, xmin, ymax, xmax = 50, 50, h - 50, w - 50
                        
                        detections.append({
                            "label": CLASS_LABELS[class_idx],
                            "score": norm_score,
                            "box": [ymin, xmin, ymax, xmax]
                        })

        detected_vehicle = "Car"
        detected_plate_type = "Standard"
        detected_plate_text = ""

        # Draw detections on frame and crop number plates for OCR & Database
        for det in detections:
            label = det["label"]
            score = det["score"]
            ymin, xmin, ymax, xmax = det["box"]

            # Ensure bounding box coordinates are within frame bounds
            ymin, xmin = max(0, ymin), max(0, xmin)
            ymax, xmax = min(h, ymax), min(w, xmax)

            # Color coding: Green for plates, Blue for vehicles
            color = (0, 255, 0) if label in PLATE_CLASSES else (255, 165, 0)
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)
            cv2.putText(frame, f"{label}: {score:.2f}", (xmin, max(20, ymin - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            if label in VEHICLE_CLASSES:
                detected_vehicle = label

            if label in PLATE_CLASSES and (xmax - xmin > 10) and (ymax - ymin > 10):
                detected_plate_type = label
                plate_crop = frame[ymin:ymax, xmin:xmax]
                plate_text = extract_plate_text(plate_crop)
                detected_plate_text = plate_text
                
                # Draw plate text on frame
                cv2.putText(frame, f"TEXT: {plate_text}", (xmin, min(h - 10, ymax + 20)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                # Log to SQL database (avoid spamming duplicate logs)
                if plate_text not in self.logged_plates:
                    self.logged_plates.add(plate_text)
                    save_path = os.path.join(BASE_DIR, "videotest", f"plate_{plate_text}.jpg")
                    cv2.imwrite(save_path, plate_crop)
                    add_log(
                        vehicle_type=detected_vehicle,
                        plate_type=detected_plate_type,
                        plate_text=plate_text,
                        status="Clearance Granted",
                        image_path=save_path
                    )

        return frame, detections
