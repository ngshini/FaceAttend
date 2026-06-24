-- =========================================================
-- HE THONG DIEM DANH BANG NHAN DANG KHUON MAT
-- File: schema.sql
-- Chuc nang: Tao database va cac bang du lieu can thiet
-- =========================================================

CREATE DATABASE IF NOT EXISTS face_attendance_db
    CHARACTER SET utf8mb4
    COLLATE utf8mb4_unicode_ci;

USE face_attendance_db;

-- Bang luu thong tin sinh vien
CREATE TABLE IF NOT EXISTS students (
    id INT AUTO_INCREMENT PRIMARY KEY,
    student_code VARCHAR(20) NOT NULL UNIQUE,   -- Ma so sinh vien (vd: SV001)
    full_name VARCHAR(100) NOT NULL,            -- Ho ten
    class_name VARCHAR(50),                     -- Lop
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
) ENGINE=InnoDB;

-- Bang luu lich su diem danh
CREATE TABLE IF NOT EXISTS attendance (
    id INT AUTO_INCREMENT PRIMARY KEY,
    student_id INT NOT NULL,
    attendance_date DATE NOT NULL,              -- Ngay diem danh
    attendance_time TIME NOT NULL,              -- Gio diem danh
    confidence FLOAT,                           -- Do tin cay nhan dang (%)
    status VARCHAR(20) DEFAULT 'Co mat',
    FOREIGN KEY (student_id) REFERENCES students(id) ON DELETE CASCADE,
    UNIQUE KEY unique_attendance_per_day (student_id, attendance_date) -- Moi sinh vien chi diem danh 1 lan/ngay
) ENGINE=InnoDB;

-- Du lieu mau de test (co the xoa neu khong can)
-- INSERT INTO students (student_code, full_name, class_name) VALUES
-- ('SV001', 'Nguyen Van A', 'DH22CNTT'),
-- ('SV002', 'Tran Thi B', 'DH22CNTT');
