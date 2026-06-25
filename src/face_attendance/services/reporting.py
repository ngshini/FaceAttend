# =========================================================
# export_excel.py
# Chuc nang: Truy van du lieu diem danh tu MySQL va xuat ra
# file Excel (.xlsx) co dinh dang dep, dung thu vien openpyxl.
# =========================================================

import os
from datetime import date, datetime
from openpyxl import Workbook
from openpyxl.styles import Font, Alignment, PatternFill, Border, Side
from openpyxl.utils import get_column_letter

from face_attendance.config import EXPORT_DIR
from face_attendance.infrastructure.database import (
    get_attendance_by_date,
    get_attendance_range,
)


HEADER_FILL = PatternFill(start_color="4472C4", end_color="4472C4", fill_type="solid")
HEADER_FONT = Font(bold=True, color="FFFFFF", size=11)
TITLE_FONT = Font(bold=True, size=14)
THIN_BORDER = Border(*[Side(style="thin", color="B7B7B7")] * 4)
CENTER = Alignment(horizontal="center", vertical="center")

DAILY_HEADERS = [
    "STT",
    "MSSV",
    "H\u1ecd v\u00e0 t\u00ean",
    "L\u1edbp",
    "Gi\u1edd \u0111i\u1ec3m danh",
    "\u0110\u1ed9 tin c\u1eady (%)",
    "Tr\u1ea1ng th\u00e1i",
]
RANGE_HEADERS = [
    "STT",
    "MSSV",
    "H\u1ecd v\u00e0 t\u00ean",
    "L\u1edbp",
    "Ng\u00e0y",
    "Gi\u1edd \u0111i\u1ec3m danh",
    "\u0110\u1ed9 tin c\u1eady (%)",
    "Tr\u1ea1ng th\u00e1i",
]


def _style_sheet(ws, headers, data_rows, title):
    """Ham dung chung de to dinh dang cho 1 sheet Excel: tieu de, header, vien, do rong cot."""
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(headers))
    ws.cell(row=1, column=1, value=title).font = TITLE_FONT
    ws.cell(row=1, column=1).alignment = CENTER

    header_row = 3
    for col_idx, header in enumerate(headers, start=1):
        cell = ws.cell(row=header_row, column=col_idx, value=header)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = CENTER
        cell.border = THIN_BORDER

    for r_idx, row_data in enumerate(data_rows, start=header_row + 1):
        for c_idx, value in enumerate(row_data, start=1):
            cell = ws.cell(row=r_idx, column=c_idx, value=value)
            cell.border = THIN_BORDER
            cell.alignment = CENTER if c_idx != 2 else Alignment(horizontal="left", vertical="center")

    # Tu dong dieu chinh do rong cot dua tren noi dung dai nhat
    for col_idx, header in enumerate(headers, start=1):
        max_len = len(str(header))
        for row_data in data_rows:
            val_len = len(str(row_data[col_idx - 1])) if row_data[col_idx - 1] is not None else 0
            max_len = max(max_len, val_len)
        ws.column_dimensions[get_column_letter(col_idx)].width = max_len + 4


def _save_workbook(wb, file_path):
    try:
        wb.save(file_path)
        return file_path
    except PermissionError:
        base, ext = os.path.splitext(file_path)
        fallback_path = f"{base}_{datetime.now():%H%M%S}{ext}"
        wb.save(fallback_path)
        return fallback_path


def export_daily_attendance(target_date=None):
    """Xuat danh sach diem danh cua 1 ngay ra file Excel."""
    if target_date is None:
        target_date = date.today()

    records = get_attendance_by_date(target_date)
    os.makedirs(EXPORT_DIR, exist_ok=True)

    wb = Workbook()
    ws = wb.active
    ws.title = "DiemDanh"

    headers = DAILY_HEADERS
    data_rows = []
    for i, r in enumerate(records, start=1):
        data_rows.append([
            i, r["student_code"], r["full_name"], r["class_name"],
            str(r["attendance_time"]), r["confidence"], r["status"]
        ])

    title = f"B\u1ea2NG \u0110I\u1ec2M DANH NG\u00c0Y {target_date.strftime('%d/%m/%Y')}"
    _style_sheet(ws, headers, data_rows, title)

    file_name = f"DiemDanh_{target_date.strftime('%Y%m%d')}.xlsx"
    file_path = os.path.join(EXPORT_DIR, file_name)
    file_path = _save_workbook(wb, file_path)
    print(f"[OK] Da xuat file Excel: {file_path} ({len(records)} sinh vien diem danh)")
    return file_path


def export_range_attendance(start_date, end_date):
    """Xuat bao cao diem danh trong 1 khoang thoi gian (vi du theo tuan/thang)."""
    records = get_attendance_range(start_date, end_date)
    os.makedirs(EXPORT_DIR, exist_ok=True)

    wb = Workbook()
    ws = wb.active
    ws.title = "DiemDanh"

    headers = RANGE_HEADERS
    data_rows = []
    for i, r in enumerate(records, start=1):
        data_rows.append([
            i, r["student_code"], r["full_name"], r["class_name"],
            str(r["attendance_date"]), str(r["attendance_time"]), r["confidence"], r["status"]
        ])

    title = (
        f"B\u00c1O C\u00c1O \u0110I\u1ec2M DANH T\u1eec {start_date.strftime('%d/%m/%Y')} "
        f"\u0110\u1ebeN {end_date.strftime('%d/%m/%Y')}"
    )
    _style_sheet(ws, headers, data_rows, title)

    file_name = f"BaoCao_{start_date.strftime('%Y%m%d')}_{end_date.strftime('%Y%m%d')}.xlsx"
    file_path = os.path.join(EXPORT_DIR, file_name)
    file_path = _save_workbook(wb, file_path)
    print(f"[OK] Da xuat file Excel: {file_path} ({len(records)} luot diem danh)")
    return file_path


if __name__ == "__main__":
    export_daily_attendance()
