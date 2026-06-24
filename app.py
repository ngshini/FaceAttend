"""Entry point chạy giao diện; dùng --cli nếu cần menu terminal."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


if __name__ == "__main__":
    if "--cli" in sys.argv:
        from face_attendance.cli import main
    else:
        from face_attendance.gui import main

    main()
