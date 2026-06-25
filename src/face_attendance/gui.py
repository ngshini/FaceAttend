"""Giao diện desktop cho hệ thống điểm danh."""

import contextlib
import io
import os
import subprocess
import sys
import threading
import tkinter as tk
from datetime import date, timedelta
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

from face_attendance.config import (
    CAMERA_SOURCE,
    CLAHE_CLIP_LIMIT,
    DATASET_DIR,
    DB_CONFIG,
    EXPERIMENT_DIR,
    EXPORT_DIR,
    FACE_IMAGE_SIZE,
    FACE_SAMPLES_PER_PERSON,
    GAUSSIAN_KERNEL,
    HAAR_CASCADE_PATH,
    MAX_FACE_BRIGHTNESS,
    MIN_FACE_BRIGHTNESS,
    MIN_FACE_SHARPNESS,
    TRAINER_FILE,
)
from face_attendance.infrastructure.database import (
    check_database_connection,
    delete_student,
    get_all_students,
    get_attendance_by_date,
    init_database,
)
from face_attendance.services.dataset_capture import (
    begin_student_registration,
    rollback_student_registration,
    validate_student_data,
)
from face_attendance.services.experiments import run_parameter_sweep
from face_attendance.services.reporting import (
    export_daily_attendance,
    export_range_attendance,
)
from face_attendance.vision.evaluation import evaluate_thresholds
from face_attendance.vision.training import train
from face_attendance.vision.preprocessing import FacePreprocessor, PreprocessingConfig


COLORS = {
    "navy": "#14213D",
    "blue": "#2563EB",
    "blue_hover": "#1D4ED8",
    "cyan": "#0EA5E9",
    "green": "#16A34A",
    "orange": "#EA580C",
    "red": "#DC2626",
    "surface": "#FFFFFF",
    "background": "#F3F6FB",
    "border": "#DCE3EE",
    "text": "#172033",
    "muted": "#64748B",
}


class RegistrationCameraDialog(tk.Toplevel):
    """Cửa sổ xem trước và tự động thu ảnh khuôn mặt."""

    def __init__(self, parent, student_data, on_complete):
        super().__init__(parent)
        self.parent = parent
        self.student_data = student_data
        self.on_complete = on_complete
        self.registration = None
        self.camera = None
        self.after_id = None
        self.preview_image = None
        self.sample_count = 0
        self.frame_counter = 0
        self.finished = False

        self.title("Đăng ký khuôn mặt")
        self.geometry("900x690")
        self.minsize(760, 600)
        self.configure(bg=COLORS["background"])
        self.transient(parent)
        self.grab_set()
        self.protocol("WM_DELETE_WINDOW", self.cancel)

        self.detector = cv2.CascadeClassifier(HAAR_CASCADE_PATH)
        self.preprocessor = FacePreprocessor(
            PreprocessingConfig(
                size=FACE_IMAGE_SIZE,
                clahe_clip_limit=CLAHE_CLIP_LIMIT,
                gaussian_kernel=GAUSSIAN_KERNEL,
                minimum_brightness=MIN_FACE_BRIGHTNESS,
                maximum_brightness=MAX_FACE_BRIGHTNESS,
                minimum_sharpness=MIN_FACE_SHARPNESS,
            )
        )

        self._build()
        self.after(100, self.start)

    def _build(self):
        header = tk.Frame(self, bg=COLORS["navy"], height=76)
        header.pack(fill="x")
        header.pack_propagate(False)
        tk.Label(
            header,
            text=f"Đăng ký: {self.student_data[1]} ({self.student_data[0]})",
            bg=COLORS["navy"],
            fg="white",
            font=("Arial", 16, "bold"),
        ).pack(anchor="w", padx=24, pady=(16, 3))
        tk.Label(
            header,
            text="Nhìn thẳng rồi nghiêng nhẹ trái/phải. Ảnh đạt chất lượng sẽ tự lưu.",
            bg=COLORS["navy"],
            fg="#C7D2E4",
            font=("Arial", 10),
        ).pack(anchor="w", padx=24)

        body = tk.Frame(self, bg=COLORS["background"])
        body.pack(fill="both", expand=True, padx=22, pady=20)

        self.preview = tk.Label(
            body,
            bg="#0F172A",
            fg="white",
            text="Đang mở camera...",
            font=("Arial", 14),
        )
        self.preview.pack(fill="both", expand=True)

        footer = tk.Frame(body, bg=COLORS["surface"])
        footer.pack(fill="x", pady=(14, 0))
        self.status_var = tk.StringVar(value="Đang chuẩn bị camera...")
        self.progress_var = tk.StringVar(
            value=f"0 / {FACE_SAMPLES_PER_PERSON} ảnh"
        )
        tk.Label(
            footer,
            textvariable=self.status_var,
            bg=COLORS["surface"],
            fg=COLORS["text"],
            font=("Arial", 11, "bold"),
        ).pack(side="left", padx=18, pady=14)
        tk.Label(
            footer,
            textvariable=self.progress_var,
            bg=COLORS["surface"],
            fg=COLORS["blue"],
            font=("Arial", 12, "bold"),
        ).pack(side="right", padx=18)
        tk.Button(
            footer,
            text="Hủy đăng ký",
            command=self.cancel,
            bg=COLORS["red"],
            fg="white",
            bd=0,
            padx=16,
            pady=8,
            font=("Arial", 10, "bold"),
        ).pack(side="right", padx=8)

    def start(self):
        try:
            self.registration = begin_student_registration(*self.student_data)
        except Exception as exc:
            messagebox.showerror("Không thể đăng ký", str(exc), parent=self)
            self.destroy()
            return

        self.camera = cv2.VideoCapture(CAMERA_SOURCE)
        if not self.camera.isOpened():
            rollback_student_registration(self.registration["student_id"])
            self.registration = None
            messagebox.showerror(
                "Không mở được camera",
                f"Không thể mở camera nguồn {CAMERA_SOURCE}.\n"
                "Hãy kiểm tra quyền Camera trong System Settings → Privacy & Security.",
                parent=self,
            )
            self.destroy()
            return
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        self.update_frame()

    def update_frame(self):
        if self.finished or not self.camera:
            return
        ok, frame = self.camera.read()
        if not ok:
            self.status_var.set("Không đọc được hình từ camera")
            self.after_id = self.after(100, self.update_frame)
            return

        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(150, 150)
        )
        self.frame_counter += 1
        status = "Đưa khuôn mặt vào giữa khung hình"

        if len(faces) > 1:
            status = "Chỉ để một khuôn mặt trong khung hình"
        elif len(faces) == 1:
            x, y, width, height = faces[0]
            face = gray[y:y + height, x:x + width]
            quality = self.preprocessor.measure_quality(face)
            color = (40, 200, 70) if quality.accepted else (0, 165, 255)
            status = (
                f"{quality.reason} | Sáng {quality.brightness:.0f} | "
                f"Độ nét {quality.sharpness:.0f}"
            )
            cv2.rectangle(
                frame, (x, y), (x + width, y + height), color, 3
            )

            # Lấy mẫu cách nhau vài frame để giảm ảnh trùng gần như tuyệt đối.
            if quality.accepted and self.frame_counter % 3 == 0:
                self.sample_count += 1
                processed = self.preprocessor.process(face)
                image_path = (
                    DATASET_DIR
                    / f"User.{self.registration['student_id']}.{self.sample_count}.jpg"
                )
                cv2.imwrite(str(image_path), processed)
                self.progress_var.set(
                    f"{self.sample_count} / {FACE_SAMPLES_PER_PERSON} ảnh"
                )

        self.status_var.set(status)
        cv2.putText(
            frame,
            f"{self.sample_count}/{FACE_SAMPLES_PER_PERSON}",
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (255, 255, 255),
            2,
        )
        self._show_preview(frame)

        if self.sample_count >= FACE_SAMPLES_PER_PERSON:
            self.complete()
            return
        self.after_id = self.after(30, self.update_frame)

    def _show_preview(self, frame):
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = Image.fromarray(rgb)
        max_width = max(640, self.preview.winfo_width())
        max_height = max(420, self.preview.winfo_height())
        image.thumbnail((max_width, max_height), Image.Resampling.LANCZOS)
        self.preview_image = ImageTk.PhotoImage(image=image)
        self.preview.configure(image=self.preview_image, text="")

    def complete(self):
        self.finished = True
        self.release_camera()
        result = {
            **self.registration,
            "sample_count": self.sample_count,
        }
        messagebox.showinfo(
            "Hoàn tất",
            f"Đã thu đủ {self.sample_count} ảnh khuôn mặt.\n"
            "Hãy huấn luyện lại model.",
            parent=self,
        )
        self.destroy()
        self.on_complete(result)

    def cancel(self):
        if self.finished:
            return
        minimum_samples = max(10, FACE_SAMPLES_PER_PERSON // 3)
        if self.sample_count >= minimum_samples:
            keep = messagebox.askyesno(
                "Dừng sớm",
                f"Đã có {self.sample_count} ảnh đạt chất lượng.\n"
                "Bạn có muốn lưu đăng ký với số ảnh hiện tại không?",
                parent=self,
            )
            if keep:
                self.complete()
                return
        self.finished = True
        self.release_camera()
        if self.registration:
            rollback_student_registration(self.registration["student_id"])
        self.destroy()

    def release_camera(self):
        if self.after_id:
            with contextlib.suppress(tk.TclError):
                self.after_cancel(self.after_id)
            self.after_id = None
        if self.camera:
            self.camera.release()
            self.camera = None


class FaceAttendanceApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("FaceAttend - Điểm danh khuôn mặt")
        self.geometry("1220x780")
        self.minsize(1050, 680)
        self.configure(bg=COLORS["background"])
        self._busy = False
        self._nav_buttons = {}
        self._pages = {}
        self._configure_styles()
        self._build_layout()
        self.show_page("dashboard")
        self.after(250, self.refresh_all)

    def _configure_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure(
            "Treeview",
            background=COLORS["surface"],
            fieldbackground=COLORS["surface"],
            foreground=COLORS["text"],
            rowheight=34,
            borderwidth=0,
            font=("Arial", 11),
        )
        style.configure(
            "Treeview.Heading",
            background="#E8EEF8",
            foreground=COLORS["navy"],
            relief="flat",
            font=("Arial", 11, "bold"),
            padding=(8, 10),
        )
        style.map("Treeview", background=[("selected", "#DCEAFE")])
        style.configure(
            "TEntry",
            padding=9,
            fieldbackground="#F8FAFC",
            bordercolor=COLORS["border"],
        )
        style.configure("TCombobox", padding=8)

    def _build_layout(self):
        self.sidebar = tk.Frame(self, bg=COLORS["navy"], width=235)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)

        brand = tk.Frame(self.sidebar, bg=COLORS["navy"])
        brand.pack(fill="x", padx=22, pady=(25, 28))
        tk.Label(
            brand,
            text="FACE",
            bg=COLORS["navy"],
            fg="white",
            font=("Arial", 22, "bold"),
        ).pack(side="left")
        tk.Label(
            brand,
            text="ATTEND",
            bg=COLORS["navy"],
            fg=COLORS["cyan"],
            font=("Arial", 22, "bold"),
        ).pack(side="left")

        nav_items = [
            ("dashboard", "Tổng quan"),
            ("students", "Sinh viên"),
            ("attendance", "Điểm danh"),
            ("model", "Mô hình & đánh giá"),
            ("reports", "Báo cáo"),
            ("settings", "Cấu hình"),
        ]
        for key, label in nav_items:
            button = tk.Button(
                self.sidebar,
                text=label,
                command=lambda page=key: self.show_page(page),
                anchor="w",
                padx=24,
                pady=13,
                bd=0,
                relief="flat",
                bg=COLORS["navy"],
                fg="#C7D2E4",
                activebackground="#223354",
                activeforeground="white",
                font=("Arial", 12, "bold"),
                cursor="hand2",
            )
            button.pack(fill="x", padx=10, pady=2)
            self._nav_buttons[key] = button

        tk.Label(
            self.sidebar,
            text="Xử lý ảnh & Thị giác máy tính",
            bg=COLORS["navy"],
            fg="#8292AD",
            font=("Arial", 9),
            wraplength=190,
        ).pack(side="bottom", pady=20)

        right = tk.Frame(self, bg=COLORS["background"])
        right.pack(side="left", fill="both", expand=True)

        header = tk.Frame(right, bg=COLORS["surface"], height=66)
        header.pack(fill="x")
        header.pack_propagate(False)
        self.page_title = tk.Label(
            header,
            text="",
            bg=COLORS["surface"],
            fg=COLORS["text"],
            font=("Arial", 18, "bold"),
        )
        self.page_title.pack(side="left", padx=28)
        self.busy_label = tk.Label(
            header,
            text="Sẵn sàng",
            bg=COLORS["surface"],
            fg=COLORS["green"],
            font=("Arial", 10, "bold"),
        )
        self.busy_label.pack(side="right", padx=28)

        self.content = tk.Frame(right, bg=COLORS["background"])
        self.content.pack(fill="both", expand=True, padx=26, pady=22)

        self._pages["dashboard"] = self._build_dashboard()
        self._pages["students"] = self._build_students()
        self._pages["attendance"] = self._build_attendance()
        self._pages["model"] = self._build_model()
        self._pages["reports"] = self._build_reports()
        self._pages["settings"] = self._build_settings()

    def _new_page(self):
        return tk.Frame(self.content, bg=COLORS["background"])

    def _card(self, parent, title=None):
        card = tk.Frame(
            parent,
            bg=COLORS["surface"],
            highlightbackground=COLORS["border"],
            highlightthickness=1,
        )
        if title:
            tk.Label(
                card,
                text=title,
                bg=COLORS["surface"],
                fg=COLORS["text"],
                font=("Arial", 13, "bold"),
            ).pack(anchor="w", padx=20, pady=(17, 8))
        return card

    def _action_button(self, parent, text, command, color=None, width=18):
        color = color or COLORS["blue"]
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=color,
            fg="white",
            activebackground=color,
            activeforeground="white",
            bd=0,
            padx=16,
            pady=10,
            width=width,
            font=("Arial", 10, "bold"),
            cursor="hand2",
        )

    def _build_dashboard(self):
        page = self._new_page()
        cards = tk.Frame(page, bg=COLORS["background"])
        cards.pack(fill="x")

        self.student_count = tk.StringVar(value="—")
        self.today_count = tk.StringVar(value="—")
        self.model_status = tk.StringVar(value="—")
        self.database_status = tk.StringVar(value="—")
        metrics = [
            ("Sinh viên", self.student_count, COLORS["blue"]),
            ("Có mặt hôm nay", self.today_count, COLORS["green"]),
            ("Mô hình", self.model_status, COLORS["orange"]),
            ("MySQL", self.database_status, COLORS["cyan"]),
        ]
        for index, (label, variable, color) in enumerate(metrics):
            card = self._card(cards)
            card.grid(row=0, column=index, sticky="nsew", padx=(0, 12 if index < 3 else 0))
            cards.grid_columnconfigure(index, weight=1)
            tk.Frame(card, bg=color, height=5).pack(fill="x")
            tk.Label(
                card,
                textvariable=variable,
                bg=COLORS["surface"],
                fg=COLORS["text"],
                font=("Arial", 25, "bold"),
            ).pack(anchor="w", padx=18, pady=(17, 2))
            tk.Label(
                card,
                text=label,
                bg=COLORS["surface"],
                fg=COLORS["muted"],
                font=("Arial", 10),
            ).pack(anchor="w", padx=18, pady=(0, 18))

        quick = self._card(page, "Thao tác nhanh")
        quick.pack(fill="x", pady=(20, 0))
        actions = tk.Frame(quick, bg=COLORS["surface"])
        actions.pack(fill="x", padx=20, pady=(4, 20))
        self._action_button(
            actions, "Đăng ký sinh viên", lambda: self.show_page("students")
        ).pack(side="left", padx=(0, 10))
        self._action_button(
            actions, "Bắt đầu điểm danh", self.start_recognition, COLORS["green"]
        ).pack(side="left", padx=10)
        self._action_button(
            actions, "Huấn luyện model", self.train_model, COLORS["orange"]
        ).pack(side="left", padx=10)
        self._action_button(
            actions, "Khởi tạo database", self.initialize_database, COLORS["cyan"]
        ).pack(side="left", padx=10)

        guide = self._card(page, "Quy trình sử dụng")
        guide.pack(fill="both", expand=True, pady=(20, 0))
        steps = [
            "1. Khởi tạo MySQL một lần.",
            "2. Đăng ký sinh viên và thu đủ ảnh khuôn mặt.",
            "3. Huấn luyện lại model sau khi dữ liệu thay đổi.",
            "4. Chạy điểm danh và kiểm tra danh sách trong ngày.",
            "5. Xuất Excel hoặc chạy đánh giá cho báo cáo.",
        ]
        for step in steps:
            tk.Label(
                guide,
                text=step,
                bg=COLORS["surface"],
                fg=COLORS["text"],
                font=("Arial", 11),
                anchor="w",
            ).pack(fill="x", padx=22, pady=5)
        return page

    def _build_students(self):
        page = self._new_page()
        form = self._card(page, "Đăng ký sinh viên mới")
        form.pack(fill="x")
        fields = tk.Frame(form, bg=COLORS["surface"])
        fields.pack(fill="x", padx=20, pady=(5, 20))

        self.student_code_var = tk.StringVar()
        self.full_name_var = tk.StringVar()
        self.class_name_var = tk.StringVar()
        inputs = [
            ("Mã số sinh viên", self.student_code_var),
            ("Họ và tên", self.full_name_var),
            ("Lớp", self.class_name_var),
        ]
        for index, (label, variable) in enumerate(inputs):
            box = tk.Frame(fields, bg=COLORS["surface"])
            box.grid(row=0, column=index, sticky="ew", padx=(0, 14))
            fields.grid_columnconfigure(index, weight=1)
            tk.Label(
                box,
                text=label,
                bg=COLORS["surface"],
                fg=COLORS["muted"],
                font=("Arial", 10, "bold"),
            ).pack(anchor="w", pady=(0, 5))
            ttk.Entry(box, textvariable=variable).pack(fill="x")
        self._action_button(
            fields, "Mở camera đăng ký", self.register_from_form, COLORS["blue"], 20
        ).grid(row=0, column=3, sticky="s", pady=1)

        listing = self._card(page, "Danh sách sinh viên")
        listing.pack(fill="both", expand=True, pady=(18, 0))
        toolbar = tk.Frame(listing, bg=COLORS["surface"])
        toolbar.pack(fill="x", padx=20, pady=(0, 10))
        self._action_button(
            toolbar, "Làm mới", self.refresh_students, COLORS["cyan"], 10
        ).pack(side="left")
        self._action_button(
            toolbar, "Xóa sinh viên", self.delete_selected_student, COLORS["red"], 12
        ).pack(side="right")

        columns = ("id", "code", "name", "class", "created")
        self.student_tree = ttk.Treeview(
            listing, columns=columns, show="headings", selectmode="browse"
        )
        headings = {
            "id": "ID",
            "code": "MSSV",
            "name": "Họ và tên",
            "class": "Lớp",
            "created": "Ngày đăng ký",
        }
        widths = {"id": 60, "code": 130, "name": 260, "class": 130, "created": 170}
        for column in columns:
            self.student_tree.heading(column, text=headings[column])
            self.student_tree.column(column, width=widths[column], anchor="center")
        self.student_tree.column("name", anchor="w")
        self.student_tree.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        return page

    def _build_attendance(self):
        page = self._new_page()
        controls = self._card(page, "Điểm danh thời gian thực")
        controls.pack(fill="x")
        row = tk.Frame(controls, bg=COLORS["surface"])
        row.pack(fill="x", padx=20, pady=(5, 20))
        tk.Label(
            row,
            text=f"Nguồn camera: {CAMERA_SOURCE}",
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=("Arial", 10),
        ).pack(side="left")
        self._action_button(
            row, "Mở camera điểm danh", self.start_recognition, COLORS["green"], 22
        ).pack(side="right")

        listing = self._card(page, "Danh sách có mặt hôm nay")
        listing.pack(fill="both", expand=True, pady=(18, 0))
        toolbar = tk.Frame(listing, bg=COLORS["surface"])
        toolbar.pack(fill="x", padx=20, pady=(0, 10))
        self.attendance_summary = tk.Label(
            toolbar,
            text="",
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=("Arial", 10, "bold"),
        )
        self.attendance_summary.pack(side="left")
        self._action_button(
            toolbar, "Làm mới", self.refresh_attendance, COLORS["cyan"], 10
        ).pack(side="right")

        columns = ("code", "name", "class", "time", "confidence", "status")
        self.attendance_tree = ttk.Treeview(
            listing, columns=columns, show="headings"
        )
        headings = {
            "code": "MSSV",
            "name": "Họ và tên",
            "class": "Lớp",
            "time": "Giờ điểm danh",
            "confidence": "Tương đồng LBPH",
            "status": "Trạng thái",
        }
        widths = {
            "code": 120,
            "name": 250,
            "class": 120,
            "time": 140,
            "confidence": 155,
            "status": 120,
        }
        for column in columns:
            self.attendance_tree.heading(column, text=headings[column], anchor="center")
            self.attendance_tree.column(
                column,
                width=widths[column],
                minwidth=widths[column],
                anchor="center",
                stretch=False,
            )
        self.attendance_tree.column(
            "name", width=widths["name"], minwidth=widths["name"], anchor="center", stretch=False
        )
        self.attendance_tree.bind("<Button-1>", self._prevent_tree_column_resize)
        self.attendance_tree.bind("<B1-Motion>", self._prevent_tree_column_resize)
        self.attendance_tree.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        return page

    def _build_model(self):
        page = self._new_page()
        actions = self._card(page, "Huấn luyện và đánh giá")
        actions.pack(fill="x")
        row = tk.Frame(actions, bg=COLORS["surface"])
        row.pack(fill="x", padx=20, pady=(5, 20))
        self._action_button(
            row, "Huấn luyện LBPH", self.train_model, COLORS["orange"]
        ).pack(side="left", padx=(0, 10))
        self._action_button(
            row, "Đánh giá ngưỡng", self.evaluate_model, COLORS["blue"]
        ).pack(side="left", padx=10)
        self._action_button(
            row, "Khảo sát tham số", self.run_experiments, COLORS["cyan"]
        ).pack(side="left", padx=10)

        result = self._card(page, "Kết quả")
        result.pack(fill="both", expand=True, pady=(18, 0))
        self.model_result = tk.Text(
            result,
            bg="#0F172A",
            fg="#DCE7F7",
            insertbackground="white",
            font=("Menlo", 11),
            relief="flat",
            padx=16,
            pady=14,
            wrap="word",
        )
        self.model_result.pack(fill="both", expand=True, padx=20, pady=(0, 20))
        return page

    def _build_reports(self):
        page = self._new_page()
        exports = self._card(page, "Xuất báo cáo Excel")
        exports.pack(fill="x")
        row = tk.Frame(exports, bg=COLORS["surface"])
        row.pack(fill="x", padx=20, pady=(5, 20))
        self._action_button(
            row, "Xuất hôm nay", self.export_today, COLORS["green"]
        ).pack(side="left", padx=(0, 10))
        self._action_button(
            row, "Xuất 7 ngày", self.export_week, COLORS["blue"]
        ).pack(side="left", padx=10)
        self._action_button(
            row, "Mở thư mục Excel", lambda: self.open_folder(EXPORT_DIR), COLORS["cyan"]
        ).pack(side="left", padx=10)

        info = self._card(page, "Vị trí lưu file")
        info.pack(fill="x", pady=(18, 0))
        tk.Label(
            info,
            text=str(EXPORT_DIR),
            bg=COLORS["surface"],
            fg=COLORS["muted"],
            font=("Menlo", 10),
        ).pack(anchor="w", padx=20, pady=(5, 20))
        return page

    def _build_settings(self):
        page = self._new_page()
        settings = self._card(page, "Cấu hình hiện tại")
        settings.pack(fill="x")
        self.settings_text = tk.Text(
            settings,
            height=13,
            bg=COLORS["surface"],
            fg=COLORS["text"],
            font=("Menlo", 11),
            relief="flat",
            padx=20,
            pady=10,
        )
        self.settings_text.pack(fill="x")
        self.settings_text.insert(
            "1.0",
            f"MySQL host       : {DB_CONFIG['host']}:{DB_CONFIG['port']}\n"
            f"Database         : {DB_CONFIG['database']}\n"
            f"MySQL user       : {DB_CONFIG['user']}\n"
            f"Mật khẩu env     : {'Đã thiết lập' if DB_CONFIG['password'] else 'Chưa thiết lập'}\n"
            f"Camera           : {CAMERA_SOURCE}\n"
            f"Thư mục ảnh      : {DATASET_DIR}\n"
            f"Model            : {TRAINER_FILE}\n"
            f"Kết quả thí nghiệm: {EXPERIMENT_DIR}\n\n"
            "Thay đổi cấu hình bằng biến môi trường rồi mở lại ứng dụng:\n"
            'export FACE_ATTENDANCE_DB_PASSWORD="..."\n'
            'export FACE_ATTENDANCE_CAMERA="0"\n',
        )
        self.settings_text.configure(state="disabled")
        row = tk.Frame(page, bg=COLORS["background"])
        row.pack(fill="x", pady=(18, 0))
        self._action_button(
            row, "Kiểm tra / tạo database", self.initialize_database, COLORS["cyan"], 22
        ).pack(side="left")
        self._action_button(
            row, "Mở thư mục dự án", lambda: self.open_folder(DATASET_DIR.parent.parent)
        ).pack(side="left", padx=12)
        return page

    def _prevent_tree_column_resize(self, event):
        if event.widget.identify_region(event.x, event.y) == "separator":
            return "break"
        return None

    def show_page(self, key):
        titles = {
            "dashboard": "Tổng quan",
            "students": "Quản lý sinh viên",
            "attendance": "Điểm danh",
            "model": "Mô hình và thực nghiệm",
            "reports": "Báo cáo",
            "settings": "Cấu hình hệ thống",
        }
        for page in self._pages.values():
            page.pack_forget()
        self._pages[key].pack(fill="both", expand=True)
        self.page_title.configure(text=titles[key])
        for name, button in self._nav_buttons.items():
            button.configure(
                bg="#223354" if name == key else COLORS["navy"],
                fg="white" if name == key else "#C7D2E4",
            )
        if key == "students":
            self.refresh_students()
        elif key == "attendance":
            self.refresh_attendance()
        elif key == "dashboard":
            self.refresh_dashboard()

    def set_busy(self, busy, text="Đang xử lý..."):
        self._busy = busy
        self.busy_label.configure(
            text=text if busy else "Sẵn sàng",
            fg=COLORS["orange"] if busy else COLORS["green"],
        )

    def run_task(self, label, function, on_success=None):
        if self._busy:
            messagebox.showinfo("Đang xử lý", "Hãy đợi tác vụ hiện tại hoàn tất.")
            return
        self.set_busy(True, label)

        def worker():
            stream = io.StringIO()
            try:
                with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                    result = function()
                output = stream.getvalue()
                self.after(
                    0,
                    lambda value=result, text=output: self._task_success(
                        label, value, text, on_success
                    ),
                )
            except Exception as exc:
                output = stream.getvalue()
                self.after(
                    0,
                    lambda error=exc, text=output: self._task_error(label, error, text),
                )

        threading.Thread(target=worker, daemon=True).start()

    def _task_success(self, label, result, output, callback):
        self.set_busy(False)
        if output:
            self.append_log(output)
        if callback:
            callback(result)
        self.refresh_all()

    def _task_error(self, label, error, output):
        self.set_busy(False)
        if output:
            self.append_log(output)
        self.append_log(f"\n[LỖI] {error}\n")
        messagebox.showerror(label, str(error))

    def append_log(self, text):
        if not hasattr(self, "model_result"):
            return
        self.model_result.insert("end", text)
        self.model_result.see("end")

    def refresh_all(self):
        self.refresh_dashboard()
        self.refresh_students()
        self.refresh_attendance()

    def refresh_dashboard(self):
        students = get_all_students()
        attendance = get_attendance_by_date()
        self.student_count.set(str(len(students)))
        self.today_count.set(str(len(attendance)))
        self.model_status.set("Sẵn sàng" if Path(TRAINER_FILE).exists() else "Chưa train")
        self.database_status.set(
            "Đã kết nối" if check_database_connection() else "Chưa kết nối"
        )

    def refresh_students(self):
        if not hasattr(self, "student_tree"):
            return
        for item in self.student_tree.get_children():
            self.student_tree.delete(item)
        for student in get_all_students():
            created = student.get("created_at")
            self.student_tree.insert(
                "",
                "end",
                values=(
                    student["id"],
                    student["student_code"],
                    student["full_name"],
                    student.get("class_name") or "",
                    str(created) if created else "",
                ),
            )

    def refresh_attendance(self):
        if not hasattr(self, "attendance_tree"):
            return
        records = get_attendance_by_date()
        for item in self.attendance_tree.get_children():
            self.attendance_tree.delete(item)
        for record in records:
            confidence = record.get("confidence")
            self.attendance_tree.insert(
                "",
                "end",
                values=(
                    record["student_code"],
                    record["full_name"],
                    record.get("class_name") or "",
                    str(record["attendance_time"]),
                    f"{confidence:.1f}%" if confidence is not None else "",
                    record["status"],
                ),
            )
        self.attendance_summary.configure(
            text=f"{len(records)} sinh viên đã điểm danh ngày {date.today():%d/%m/%Y}"
        )

    def initialize_database(self):
        self.run_task(
            "Đang khởi tạo database...",
            init_database,
            lambda result: messagebox.showinfo(
                "Database",
                "Khởi tạo database thành công."
                if result
                else "Không thể kết nối database.",
            ),
        )

    def register_from_form(self):
        try:
            values = validate_student_data(
                self.student_code_var.get(),
                self.full_name_var.get(),
                self.class_name_var.get(),
            )
        except ValueError as exc:
            messagebox.showwarning("Dữ liệu chưa hợp lệ", str(exc))
            return
        if not messagebox.askokcancel(
            "Chuẩn bị camera",
            "Camera sẽ mở và tự chụp ảnh đạt chất lượng.\n"
            "Hãy nhìn thẳng, sau đó nghiêng nhẹ trái/phải.\n"
            "Nhấn q trong cửa sổ camera nếu muốn dừng.",
        ):
            return
        RegistrationCameraDialog(self, values, self._registration_complete)

    def _registration_complete(self, result):
        self.student_code_var.set("")
        self.full_name_var.set("")
        self.class_name_var.set("")
        messagebox.showinfo(
            "Đăng ký thành công",
            f"Đã đăng ký {result['full_name']} với {result['sample_count']} ảnh.\n"
            "Hãy huấn luyện lại model trước khi điểm danh.",
        )

    def delete_selected_student(self):
        selection = self.student_tree.selection()
        if not selection:
            messagebox.showwarning("Chưa chọn", "Hãy chọn một sinh viên cần xóa.")
            return
        values = self.student_tree.item(selection[0], "values")
        student_id, student_code, full_name = int(values[0]), values[1], values[2]
        if not messagebox.askyesno(
            "Xác nhận xóa",
            f"Xóa {full_name} ({student_code})?\n"
            "Lịch sử điểm danh và ảnh khuôn mặt liên quan cũng sẽ bị xóa.",
        ):
            return

        def remove():
            if not delete_student(student_id):
                raise RuntimeError("Không thể xóa sinh viên trong MySQL.")
            removed = 0
            for image in Path(DATASET_DIR).glob(f"User.{student_id}.*"):
                image.unlink()
                removed += 1
            return removed

        self.run_task(
            "Đang xóa sinh viên...",
            remove,
            lambda removed: messagebox.showinfo(
                "Đã xóa",
                f"Đã xóa sinh viên và {removed} ảnh. Hãy huấn luyện lại model.",
            ),
        )

    def train_model(self):
        def train_registered_students():
            student_ids = {student["id"] for student in get_all_students()}
            if not student_ids:
                raise RuntimeError("Chưa có sinh viên trong MySQL để huấn luyện.")
            return train(student_ids)

        self.run_task(
            "Đang huấn luyện LBPH...",
            train_registered_students,
            lambda _: messagebox.showinfo("Huấn luyện", "Đã huấn luyện model xong."),
        )

    def start_recognition(self):
        if not Path(TRAINER_FILE).exists():
            messagebox.showwarning(
                "Chưa có model", "Hãy đăng ký sinh viên và huấn luyện model trước."
            )
            return
        if self._busy:
            messagebox.showinfo("Đang xử lý", "Hãy đợi tác vụ hiện tại hoàn tất.")
            return

        self.set_busy(True, "Camera điểm danh đang chạy...")
        try:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "face_attendance.services.attendance",
                ],
                env=os.environ.copy(),
            )
        except Exception as exc:
            self.set_busy(False)
            messagebox.showerror("Không mở được camera", str(exc))
            return

        def wait_for_camera():
            return_code = process.wait()
            self.after(0, lambda: self._recognition_process_finished(return_code))

        threading.Thread(target=wait_for_camera, daemon=True).start()

    def _recognition_process_finished(self, return_code):
        self.set_busy(False)
        self.refresh_attendance()
        self.refresh_dashboard()
        if return_code == 0:
            messagebox.showinfo(
                "Điểm danh",
                "Đã đóng camera điểm danh. Danh sách hôm nay đã được cập nhật.",
            )
        else:
            messagebox.showerror(
                "Camera điểm danh",
                "Tiến trình camera kết thúc với lỗi. "
                "Hãy kiểm tra quyền Camera và nguồn camera trong Cấu hình.",
            )

    def evaluate_model(self):
        self.model_result.delete("1.0", "end")

        def completed(report):
            best = report["best"]
            self.append_log(
                "\nKẾT QUẢ TỐT NHẤT\n"
                f"Ngưỡng: {best['threshold']}\n"
                f"Accuracy: {best['accuracy']:.2%}\n"
                f"Macro-F1: {best['macro_f1']:.2%}\n"
                f"Rejection rate: {best['rejection_rate']:.2%}\n"
            )
            messagebox.showinfo("Đánh giá", "Đã đánh giá và lưu kết quả thí nghiệm.")

        self.run_task("Đang đánh giá model...", evaluate_thresholds, completed)

    def run_experiments(self):
        self.model_result.delete("1.0", "end")
        self.run_task(
            "Đang khảo sát tham số...",
            run_parameter_sweep,
            lambda report: messagebox.showinfo(
                "Khảo sát hoàn tất",
                f"Đã chạy {report['preprocessing_combinations']} cấu hình tiền xử lý "
                f"và {report['orb_experiments']} cấu hình ORB.",
            ),
        )

    def export_today(self):
        self.run_task(
            "Đang xuất Excel...",
            export_daily_attendance,
            lambda path: messagebox.showinfo("Xuất Excel", f"Đã lưu:\n{path}"),
        )

    def export_week(self):
        end = date.today()
        start = end - timedelta(days=6)
        self.run_task(
            "Đang xuất báo cáo 7 ngày...",
            lambda: export_range_attendance(start, end),
            lambda path: messagebox.showinfo("Xuất Excel", f"Đã lưu:\n{path}"),
        )

    @staticmethod
    def open_folder(path):
        path = str(Path(path))
        if sys.platform == "darwin":
            subprocess.Popen(["open", path])
        elif os.name == "nt":
            os.startfile(path)
        else:
            subprocess.Popen(["xdg-open", path])


def main():
    app = FaceAttendanceApp()
    app.mainloop()


if __name__ == "__main__":
    main()
