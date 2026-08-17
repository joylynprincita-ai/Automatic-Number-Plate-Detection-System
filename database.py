import sqlite3
import os
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "anpr_security.db")

def init_db():
    """Initialize the SQL database table for vehicle security logs."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS vehicle_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            vehicle_type TEXT NOT NULL,
            plate_type TEXT NOT NULL,
            plate_text TEXT,
            status TEXT NOT NULL,
            image_path TEXT
        )
    ''')
    conn.commit()
    conn.close()

def add_log(vehicle_type, plate_type, plate_text="N/A", status="Approved", image_path=""):
    """Insert a new vehicle detection entry into the database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute('''
        INSERT INTO vehicle_logs (timestamp, vehicle_type, plate_type, plate_text, status, image_path)
        VALUES (?, ?, ?, ?, ?, ?)
    ''', (timestamp, vehicle_type, plate_type, plate_text, status, image_path))
    conn.commit()
    log_id = cursor.lastrowid
    conn.close()
    return log_id

def get_all_logs(limit=50):
    """Retrieve recent vehicle detection logs."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM vehicle_logs ORDER BY id DESC LIMIT ?', (limit,))
    rows = cursor.fetchall()
    logs = [dict(row) for row in rows]
    conn.close()
    return logs

def search_logs(query):
    """Search logs by plate text or vehicle type."""
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    search_pattern = f"%{query}%"
    cursor.execute('''
        SELECT * FROM vehicle_logs 
        WHERE plate_text LIKE ? OR vehicle_type LIKE ? OR plate_type LIKE ?
        ORDER BY id DESC
    ''', (search_pattern, search_pattern, search_pattern))
    rows = cursor.fetchall()
    logs = [dict(row) for row in rows]
    conn.close()
    return logs

if __name__ == "__main__":
    init_db()
    print("Database initialized successfully at:", DB_PATH)
