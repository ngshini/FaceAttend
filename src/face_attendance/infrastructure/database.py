# =========================================================
# database.py
# Module xu ly tat ca thao tac voi co so du lieu MySQL
# =========================================================

import mysql.connector
from mysql.connector import Error
from datetime import datetime, date
from face_attendance.config import DB_CONFIG


def get_connection():
    """
    Tao va tra ve 1 ket noi toi MySQL.
    Moi ham thao tac DB se goi ham nay rieng (ket noi ngan han)
    de tranh loi 'mat ket noi' khi chuong trinh chay lau (vi du dang
    quet camera realtime).
    """
    try:
        conn = mysql.connector.connect(**DB_CONFIG)
        return conn
    except Error as e:
        print(f"[LOI] Khong the ket noi MySQL: {e}")
        return None


def check_database_connection():
    """Kiểm tra database có thể kết nối mà không thay đổi dữ liệu."""
    conn = get_connection()
    if not conn:
        return False
    conn.close()
    return True


def init_database():
    """
    Tao database va 2 bang (students, attendance) neu chua ton tai.
    Ham nay cho phep chuong trinh tu khoi tao DB ma khong can chay
    file schema.sql bang tay (tien loi khi demo / vap dap).
    """
    try:
        # Buoc 1: ket noi MySQL server (chua chi dinh database) de tao database
        config_no_db = {k: v for k, v in DB_CONFIG.items() if k != "database"}
        conn = mysql.connector.connect(**config_no_db)
        cursor = conn.cursor()
        cursor.execute(
            f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['database']} "
            f"CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci"
        )
        cursor.close()
        conn.close()

        # Buoc 2: ket noi lai vao dung database vua tao, tao bang
        conn = get_connection()
        cursor = conn.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS students (
                id INT AUTO_INCREMENT PRIMARY KEY,
                student_code VARCHAR(20) NOT NULL UNIQUE,
                full_name VARCHAR(100) NOT NULL,
                class_name VARCHAR(50),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            ) ENGINE=InnoDB
        """)

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS attendance (
                id INT AUTO_INCREMENT PRIMARY KEY,
                student_id INT NOT NULL,
                attendance_date DATE NOT NULL,
                attendance_time TIME NOT NULL,
                confidence FLOAT,
                status VARCHAR(20) DEFAULT 'Có mặt',
                FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
                UNIQUE KEY unique_attendance_per_day (student_id, attendance_date)
            ) ENGINE=InnoDB
        """)

        conn.commit()
        cursor.close()
        conn.close()
        print("[OK] Da khoi tao database va cac bang thanh cong.")
        return True
    except Error as e:
        print(f"[LOI] Khoi tao database that bai: {e}")
        return False


# ---------------------------------------------------------
# CRUD cho bang students
# ---------------------------------------------------------

def add_student(student_code, full_name, class_name):
    """Them 1 sinh vien moi, tra ve id (khoa chinh) vua tao hoac None neu loi."""
    conn = get_connection()
    if not conn:
        return None
    try:
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO students (student_code, full_name, class_name) VALUES (%s, %s, %s)",
            (student_code, full_name, class_name)
        )
        conn.commit()
        new_id = cursor.lastrowid
        return new_id
    except Error as e:
        print(f"[LOI] Khong the them sinh vien: {e}")
        return None
    finally:
        cursor.close()
        conn.close()


def get_all_students():
    """Lay danh sach toan bo sinh vien, tra ve list cac dict."""
    conn = get_connection()
    if not conn:
        return []
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM students ORDER BY id")
        rows = cursor.fetchall()
        return rows
    except Error as e:
        print(f"[LOI] Khong the lay danh sach sinh vien: {e}")
        return []
    finally:
        cursor.close()
        conn.close()


def get_student_by_id(student_id):
    """Lay thong tin 1 sinh vien theo id."""
    conn = get_connection()
    if not conn:
        return None
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute("SELECT * FROM students WHERE id = %s", (student_id,))
        return cursor.fetchone()
    except Error as e:
        print(f"[LOI] Khong the lay sinh vien: {e}")
        return None
    finally:
        cursor.close()
        conn.close()


def delete_student(student_id):
    """Xoa sinh vien; FK se tu xoa cac ban ghi diem danh lien quan."""
    conn = get_connection()
    if not conn:
        return False
    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute("DELETE FROM students WHERE id = %s", (student_id,))
        conn.commit()
        return cursor.rowcount > 0
    except Error as e:
        print(f"[LOI] Khong the xoa sinh vien: {e}")
        return False
    finally:
        if cursor:
            cursor.close()
        conn.close()


# ---------------------------------------------------------
# CRUD cho bang attendance
# ---------------------------------------------------------

def mark_attendance(student_id, confidence):
    """
    Ghi nhan diem danh cho 1 sinh vien tai thoi diem hien tai.
    Nho UNIQUE KEY (student_id, attendance_date) trong bang attendance,
    neu sinh vien da diem danh trong ngay thi lan goi sau se cap nhat
    attendance_time/confidence thanh lan diem danh moi nhat.
    """
    conn = get_connection()
    if not conn:
        return False
    try:
        cursor = conn.cursor()
        now = datetime.now()
        cursor.execute(
            """INSERT INTO attendance
               (student_id, attendance_date, attendance_time, confidence, status)
               VALUES (%s, %s, %s, %s, %s)
               ON DUPLICATE KEY UPDATE
                   attendance_time = VALUES(attendance_time),
                   confidence = VALUES(confidence),
                   status = VALUES(status)""",
            (student_id, now.date(), now.time().strftime("%H:%M:%S"), confidence, "Có mặt")
        )
        conn.commit()
        return True
    except Error as e:
        print(f"[LOI] Khong the ghi diem danh: {e}")
        return False
    finally:
        cursor.close()
        conn.close()


def get_attendance_by_date(target_date=None):
    """
    Lay danh sach diem danh trong 1 ngay (mac dinh la hom nay),
    JOIN voi bang students de co day du thong tin ten, lop, MSSV.
    """
    if target_date is None:
        target_date = date.today()
    conn = get_connection()
    if not conn:
        return []
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            """SELECT s.student_code, s.full_name, s.class_name,
                      a.attendance_date, a.attendance_time, a.confidence, a.status
               FROM attendance a
               JOIN students s ON a.student_id = s.id
               WHERE a.attendance_date = %s
               ORDER BY a.attendance_time""",
            (target_date,)
        )
        return cursor.fetchall()
    except Error as e:
        print(f"[LOI] Khong the lay du lieu diem danh: {e}")
        return []
    finally:
        cursor.close()
        conn.close()


def get_attendance_range(start_date, end_date):
    """Lay diem danh trong 1 khoang ngay (phuc vu xuat bao cao Excel theo tuan/thang)."""
    conn = get_connection()
    if not conn:
        return []
    try:
        cursor = conn.cursor(dictionary=True)
        cursor.execute(
            """SELECT s.student_code, s.full_name, s.class_name,
                      a.attendance_date, a.attendance_time, a.confidence, a.status
               FROM attendance a
               JOIN students s ON a.student_id = s.id
               WHERE a.attendance_date BETWEEN %s AND %s
               ORDER BY a.attendance_date, a.attendance_time""",
            (start_date, end_date)
        )
        return cursor.fetchall()
    except Error as e:
        print(f"[LOI] Khong the lay du lieu diem danh: {e}")
        return []
    finally:
        cursor.close()
        conn.close()
