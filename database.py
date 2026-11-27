import sqlite3
import os
from datetime import datetime, timezone, timedelta

try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None

TIMEZONE_NAME = os.environ.get("TIMEZONE", "Asia/Kolkata")

def get_local_now():
    """Returns current datetime in configured country timezone (default: Asia/Kolkata IST)."""
    if ZoneInfo is not None:
        try:
            return datetime.now(ZoneInfo(TIMEZONE_NAME))
        except Exception:
            pass
    # Fallback to IST (+05:30)
    return datetime.now(timezone(timedelta(hours=5, minutes=30)))

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'attendance.db')

def get_connection():
    conn = sqlite3.connect(DB_PATH, timeout=15.0)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL;")
    
    # Users table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_code TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
    ''')
    
    # Attendance table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS attendance (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            user_code TEXT NOT NULL,
            name TEXT NOT NULL,
            department TEXT,
            date TEXT NOT NULL,
            time TEXT NOT NULL,
            status TEXT DEFAULT 'Present',
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
            UNIQUE(user_code, date)
        )
    ''')
    
    conn.commit()
    conn.close()

def add_user(user_code, name, department):
    conn = get_connection()
    cursor = conn.cursor()
    try:
        now = get_local_now().strftime("%Y-%m-%d %H:%M:%S")
        cursor.execute(
            "INSERT INTO users (user_code, name, department, created_at) VALUES (?, ?, ?, ?)",
            (user_code.strip(), name.strip(), department.strip(), now)
        )
        conn.commit()
        user_id = cursor.lastrowid
        return True, "User registered successfully", user_id
    except sqlite3.IntegrityError:
        return False, f"User with ID/Roll '{user_code}' already exists!", None
    except Exception as e:
        return False, str(e), None
    finally:
        conn.close()

def get_all_users():
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users ORDER BY id DESC")
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_user_by_id(user_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE id = ?", (user_id,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def get_user_by_code(user_code):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM users WHERE user_code = ?", (user_code,))
    row = cursor.fetchone()
    conn.close()
    return dict(row) if row else None

def delete_user(user_id):
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT user_code FROM users WHERE id = ?", (user_id,))
    user = cursor.fetchone()
    if not user:
        conn.close()
        return False, "User not found"
    
    user_code = user['user_code']
    cursor.execute("DELETE FROM attendance WHERE user_code = ?", (user_code,))
    cursor.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()
    return True, f"User {user_code} deleted successfully"

def mark_attendance(user_code):
    """
    Marks attendance for a given user_code for today.
    Returns: (is_marked_now, message, record_dict)
    """
    conn = get_connection()
    cursor = conn.cursor()
    
    # Find user
    cursor.execute("SELECT * FROM users WHERE user_code = ?", (user_code,))
    user = cursor.fetchone()
    if not user:
        conn.close()
        return False, "User not found in system", None
    
    today_str = get_local_now().strftime("%Y-%m-%d")
    now_time_str = get_local_now().strftime("%I:%M:%S %p")
    
    # Check if already marked today
    cursor.execute("SELECT * FROM attendance WHERE user_code = ? AND date = ?", (user_code, today_str))
    existing = cursor.fetchone()
    
    if existing:
        conn.close()
        return False, f"Attendance already marked today at {existing['time']}", dict(existing)
    
    # Insert new record
    try:
        cursor.execute('''
            INSERT INTO attendance (user_id, user_code, name, department, date, time, status)
            VALUES (?, ?, ?, ?, ?, ?, 'Present')
        ''', (user['id'], user['user_code'], user['name'], user['department'], today_str, now_time_str))
        conn.commit()
        
        record_id = cursor.lastrowid
        cursor.execute("SELECT * FROM attendance WHERE id = ?", (record_id,))
        new_record = cursor.fetchone()
        conn.close()
        return True, f"Attendance marked for {user['name']} ({user_code})", dict(new_record)
    except Exception as e:
        conn.close()
        return False, str(e), None

def get_today_attendance():
    conn = get_connection()
    cursor = conn.cursor()
    today_str = get_local_now().strftime("%Y-%m-%d")
    cursor.execute("SELECT * FROM attendance WHERE date = ? ORDER BY id DESC", (today_str,))
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_attendance_records(date_filter=None, search_query=None):
    conn = get_connection()
    cursor = conn.cursor()
    
    query = "SELECT * FROM attendance WHERE 1=1"
    params = []
    
    if date_filter:
        query += " AND date = ?"
        params.append(date_filter)
        
    if search_query:
        query += " AND (name LIKE ? OR user_code LIKE ? OR department LIKE ?)"
        wildcard = f"%{search_query}%"
        params.extend([wildcard, wildcard, wildcard])
        
    query += " ORDER BY date DESC, time DESC"
    cursor.execute(query, params)
    rows = cursor.fetchall()
    conn.close()
    return [dict(r) for r in rows]

def get_dashboard_stats():
    conn = get_connection()
    cursor = conn.cursor()
    
    today_str = get_local_now().strftime("%Y-%m-%d")
    
    # Total registered users
    cursor.execute("SELECT COUNT(*) as total_users FROM users")
    total_users = cursor.fetchone()['total_users']
    
    # Today present count
    cursor.execute("SELECT COUNT(*) as present_today FROM attendance WHERE date = ?", (today_str,))
    present_today = cursor.fetchone()['present_today']
    
    # Total attendance records all time
    cursor.execute("SELECT COUNT(*) as total_records FROM attendance")
    total_records = cursor.fetchone()['total_records']
    
    conn.close()
    
    absent_today = max(0, total_users - present_today)
    attendance_rate = round((present_today / total_users * 100), 1) if total_users > 0 else 0
    
    return {
        "total_users": total_users,
        "present_today": present_today,
        "absent_today": absent_today,
        "attendance_rate": attendance_rate,
        "total_records": total_records,
        "today_date": get_local_now().strftime("%d %B %Y")
    }
