import importlib


def test_database_password_can_be_read_from_environment(monkeypatch):
    monkeypatch.setenv("FACE_ATTENDANCE_DB_PASSWORD", "secret-from-env")
    import face_attendance.config as config

    importlib.reload(config)

    assert config.DB_CONFIG["password"] == "secret-from-env"
