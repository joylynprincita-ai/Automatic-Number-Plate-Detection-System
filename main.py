import os
import cv2
import numpy as np
import tensorflow as tf

i = 0
class_labels = ["car", "bus", "Truck", "pickup", "YellowNumberplate", "ElectricNumberplate", "numberplate", "2Wheeler", "RedNumberplate", "Rickshaw"]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "modelhere_model-7897635891663863808_tflite_2023-04-10T14_43_05.621543Z_model.tflite")
VIDEO_PATH = os.path.join(BASE_DIR, "videotest", "Testcasevideo2.mp4")

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

cap = cv2.VideoCapture(VIDEO_PATH)

save_flag = False
while cap.isOpened():
    ret, frame = cap.read()
    i = i + 1
    print(f"Processing frame: {i}")
    if not ret:
        break
    resized_frame = cv2.resize(frame, (input_details[0]['shape'][2], input_details[0]['shape'][1]))
    input_data = np.expand_dims(np.float32(resized_frame), axis=0)
    input_data = np.round(input_data * 255).astype(np.uint8)

    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])
    predictions = np.squeeze(output_data)

    for I in range(predictions.shape[0]):
        class_index = np.argmax(predictions[I, :])
        class_label = class_labels[class_index]
        score = predictions[I, class_index]
        if score >= 2:
            print(f"Detected: {class_label} (Score: {score:.2f})")
            ymin, xmin, ymax, xmax = predictions[I, :4]
            xmin = int(xmin * frame.shape[1])
            xmax = int(xmax * frame.shape[1])
            ymin = int(ymin * frame.shape[0])
            ymax = int(ymax * frame.shape[0])

            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), (0, 255, 0), 2)
            label = f"{class_label}: {score:.2f}"
            cv2.putText(frame, label, (xmin, max(ymin - 10, 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            if class_label == "pickup":
                save_flag = True
                cv2.imshow('Frame', frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
                if save_flag:
                    output_img_path = os.path.join(BASE_DIR, "videotest", f"image_{i}.jpg")
                    cv2.imwrite(output_img_path, frame)
                    save_flag = False

cap.release()
cv2.destroyAllWindows()