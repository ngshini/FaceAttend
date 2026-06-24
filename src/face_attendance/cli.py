# =========================================================
# Menu chinh dieu khien toan bo he thong diem danh
# =========================================================

from datetime import date, timedelta
from face_attendance.infrastructure.database import get_all_students, init_database
from face_attendance.services.attendance import run_recognition
from face_attendance.services.dataset_capture import register_new_student
from face_attendance.services.experiments import run_parameter_sweep
from face_attendance.services.reporting import (
    export_daily_attendance,
    export_range_attendance,
)
from face_attendance.vision.evaluation import evaluate_thresholds
from face_attendance.vision.training import train


def print_menu():
    print("\n" + "=" * 55)
    print("   HE THONG DIEM DANH BANG NHAN DANG KHUON MAT")
    print("=" * 55)
    print("1. Khoi tao / kiem tra database")
    print("2. Dang ky sinh vien moi (chup anh khuon mat)")
    print("3. Huan luyen mo hinh nhan dien")
    print("4. Bat dau diem danh (mo camera)")
    print("5. Xem danh sach sinh vien")
    print("6. Xuat file Excel diem danh hom nay")
    print("7. Xuat file Excel diem danh 7 ngay gan day")
    print("8. Danh gia mo hinh va tim nguong LBPH")
    print("9. Chay khao sat tham so, tao minh chung bao cao")
    print("0. Thoat")
    print("=" * 55)


def main():
    while True:
        print_menu()
        choice = input("Chon chuc nang: ").strip()

        if choice == "1":
            init_database()
        elif choice == "2":
            register_new_student()
        elif choice == "3":
            student_ids = {student["id"] for student in get_all_students()}
            train(student_ids)
        elif choice == "4":
            run_recognition()
        elif choice == "5":
            students = get_all_students()
            print(f"\n--- Danh sach sinh vien ({len(students)} nguoi) ---")
            for s in students:
                print(f"  ID={s['id']} | {s['student_code']} | {s['full_name']} | {s['class_name']}")
        elif choice == "6":
            export_daily_attendance()
        elif choice == "7":
            end = date.today()
            start = end - timedelta(days=6)
            export_range_attendance(start, end)
        elif choice == "8":
            report = evaluate_thresholds()
            best = report["best"]
            print(
                "[KET QUA] Nguong tot nhat: "
                f"{best['threshold']} | Accuracy={best['accuracy']:.2%} | "
                f"Macro-F1={best['macro_f1']:.2%}"
            )
            print("[OK] Chi tiet da luu trong artifacts/experiments/.")
        elif choice == "9":
            report = run_parameter_sweep()
            print(
                f"[OK] Da chay {report['preprocessing_combinations']} cau hinh tien xu ly "
                f"va {report['orb_experiments']} cau hinh ORB."
            )
            print("[OK] Anh, CSV va JSON da luu trong artifacts/experiments/.")
        elif choice == "0":
            print("Tam biet!")
            break
        else:
            print("[CANH BAO] Lua chon khong hop le, vui long thu lai.")


if __name__ == "__main__":
    main()
