from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import pytest

from rockbot_core.capture import CalibrationCapture


def test_capture_saves_original_bgr_pixels_in_its_own_session(tmp_path):
    capture = CalibrationCapture(tmp_path)
    frame = np.zeros((20, 30, 3), np.uint8)
    frame[5:10, 10:20] = (25, 100, 240)
    expected = frame.copy()
    capture.observe(frame, stamp=10.0, received_at=100.0)
    frame[:] = 0  # The saved frame must be a copy, not share memory with the incoming image.
    path = capture.save(now=10.1, monotonic_now=100.1)
    assert path.parent == capture.directory
    assert capture.directory.parent == tmp_path
    assert np.array_equal(cv2.imread(str(path)), expected)


def test_capture_sessions_do_not_overwrite_each_other(tmp_path):
    first, second = CalibrationCapture(tmp_path), CalibrationCapture(tmp_path)
    assert first.directory != second.directory


def test_cannot_save_before_image_arrives(tmp_path):
    with pytest.raises(ValueError, match="no camera image"):
        CalibrationCapture(tmp_path).save(now=10.0, monotonic_now=100.0)


@pytest.mark.parametrize("now,wall", [(11.0, 100.1), (9.0, 100.1), (10.0, 101.0), (10.0, 99.0)])
def test_stale_or_future_images_are_not_saved(tmp_path, now, wall):
    capture = CalibrationCapture(tmp_path)
    capture.observe(np.zeros((20, 30, 3), np.uint8), stamp=10.0, received_at=100.0)
    with pytest.raises(ValueError):
        capture.save(now, wall)
    assert not list(capture.directory.glob("*.png"))


def test_same_camera_frame_cannot_be_saved_twice(tmp_path):
    capture = CalibrationCapture(tmp_path)
    frame = np.zeros((20, 30, 3), np.uint8)
    capture.observe(frame, stamp=10.0, received_at=100.0)
    capture.save(10.1, 100.1)
    with pytest.raises(ValueError, match="already saved"):
        capture.save(10.2, 100.2)
    capture.observe(frame, stamp=10.3, received_at=100.3)
    capture.save(10.4, 100.4)
    assert len(list(capture.directory.glob("*.png"))) == 2


def test_invalid_conversion_cannot_leave_an_old_image_available(tmp_path):
    capture = CalibrationCapture(tmp_path)
    capture.observe(np.zeros((20, 30, 3), np.uint8), stamp=10.0, received_at=100.0)
    capture.invalidate("image conversion failed")
    with pytest.raises(ValueError, match="image conversion failed"):
        capture.save(10.1, 100.1)


def test_regressed_stamp_requires_a_newer_frame(tmp_path):
    capture = CalibrationCapture(tmp_path)
    frame = np.zeros((20, 30, 3), np.uint8)
    capture.observe(frame, stamp=10.0, received_at=100.0)
    with pytest.raises(ValueError, match="timestamp"):
        capture.observe(frame, stamp=9.9, received_at=100.1)
    with pytest.raises(ValueError):
        capture.save(10.1, 100.1)


def test_failed_write_does_not_report_a_saved_image(tmp_path):
    capture = CalibrationCapture(tmp_path)
    capture.observe(np.zeros((20, 30, 3), np.uint8), stamp=10.0, received_at=100.0)
    # Make the filesystem really fail, rather than mocking the capture code.
    capture.directory.rmdir()
    with pytest.raises(OSError):
        capture.save(10.1, 100.1)
    capture.directory.mkdir()
    assert capture.save(10.2, 100.2).is_file()


def test_partial_write_is_cleaned_up_so_capture_can_retry(tmp_path, monkeypatch):
    capture = CalibrationCapture(tmp_path)
    capture.observe(np.zeros((20, 30, 3), np.uint8), stamp=10.0, received_at=100.0)
    original_open = Path.open

    @contextmanager
    def fail_after_creation(path, mode="r", *args, **kwargs):
        with original_open(path, mode, *args, **kwargs) as file:

            class PartialWriter:
                def write(self, data):
                    file.write(data[:12])
                    file.flush()
                    raise OSError("disk full")

            yield PartialWriter()

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", fail_after_creation)
        with pytest.raises(OSError, match="disk full"):
            capture.save(10.1, 100.1)
    assert not list(capture.directory.glob("*.png"))
    assert capture.save(10.2, 100.2).is_file()


def test_failed_exclusive_open_never_removes_existing_image(tmp_path):
    capture = CalibrationCapture(tmp_path)
    capture.observe(np.zeros((20, 30, 3), np.uint8), stamp=10.0, received_at=100.0)
    existing = capture.directory / "frame_0000.png"
    existing.write_bytes(b"existing image")
    with pytest.raises(FileExistsError):
        capture.save(10.1, 100.1)
    assert existing.read_bytes() == b"existing image"
