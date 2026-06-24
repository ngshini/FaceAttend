import pytest

from face_attendance.services.dataset_capture import validate_student_data


def test_validate_student_data_normalizes_values():
    result = validate_student_data("  SV010  ", "  Nguyễn Văn A ", "  CN23 ")

    assert result == ("SV010", "Nguyễn Văn A", "CN23")


@pytest.mark.parametrize(
    ("student_code", "full_name", "class_name", "message"),
    [
        ("", "Nguyễn Văn A", "CN23", "Mã số sinh viên"),
        ("SV010", "", "CN23", "Họ tên"),
        ("SV010", "Nguyễn Văn A", "", "Lớp"),
        ("X" * 21, "Nguyễn Văn A", "CN23", "20 ký tự"),
        ("SV010", "X" * 101, "CN23", "100 ký tự"),
    ],
)
def test_validate_student_data_rejects_invalid_values(
    student_code, full_name, class_name, message
):
    with pytest.raises(ValueError, match=message):
        validate_student_data(student_code, full_name, class_name)
