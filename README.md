# Automatic Number Plate Detection & Vehicle Identification System (ANPR)

An end-to-end AI/ML and Web Application system developed to classify vehicle types, detect number plates, extract plate text via OCR, and log entry events into an SQL security database.

![ANPR Architecture](https://img.shields.io/badge/System-ANPR%20Security-blue)
![Python](https://img.shields.io/badge/Python-3.11-green)
![Framework](https://img.shields.io/badge/Web-Flask%20%7C%20Jinja2%20%7C%20HTML5%20%7C%20CSS3-orange)
![Database](https://img.shields.io/badge/Database-SQLite-lightgrey)

---

## 📌 Features & Capabilities
- **Vehicle Type Identification**: Detects `car`, `bus`, `Truck`, `pickup`, `2Wheeler`, `Rickshaw`.
- **Number Plate Category Detection**: Identifies `numberplate`, `YellowNumberplate` (Commercial), `ElectricNumberplate` (EV), `RedNumberplate` (Government).
- **OCR Text Extraction**: Extracts alphanumeric plate numbers from detected plate regions.
- **SQL Security Logging**: Stores entry timestamps, vehicle classification, plate category, plate text, and security clearance status into SQLite database (`anpr_security.db`).
- **Web Dashboard**: Interactive web portal powered by Flask, HTML5, CSS3, and Jinja2 templates for live video monitoring and log search.
- **Security Applications**: Suitable for entry gates, government facilities, private residential estates, and toll booths.

---

## 🛠️ Languages & Tech Stack
- **Frontend**: HTML5, CSS3, Jinja2 Templating
- **Backend / Web Server**: Python, Flask
- **Database**: SQL (SQLite3)
- **Computer Vision & ML**: OpenCV (`cv2`), TensorFlow Lite (`.tflite`), NumPy, PyTesseract / OCR

---

## 📁 Repository Structure
```text
MLmodel/
├── app.py              # Flask Web Server & API routes
├── detector.py         # ANPR Engine (TFLite Inference + Bounding Boxes + DB Logger)
├── database.py         # SQL Database Manager (SQLite3)
├── ocr_engine.py       # Image preprocessing & OCR Text Extraction
├── main.py             # CLI Standalone OpenCV detection script
├── model/              # Model weights (.tflite)
├── videotest/          # Test video sample
├── templates/          # Jinja2 HTML Templates
│   ├── index.html      # Main Dashboard
│   └── logs.html       # Security Log Search
├── static/             # Static Assets
│   └── style.css       # Custom Responsive CSS
├── .gitignore          # Git ignore rules
└── README.md           # Documentation
```

---

## 🚀 Quick Start Guide

### 1. Install Dependencies
```bash
pip install flask opencv-python tensorflow numpy pytesseract
```

### 2. Run Web Dashboard
```bash
python app.py
```
Open your browser and navigate to `http://localhost:5000` to view the live dashboard and real-time security logs!

### 3. Run Standalone CLI Script
```bash
python main.py
```

---

## 📜 License
This project is open-source under the [MIT License](LICENSE).
