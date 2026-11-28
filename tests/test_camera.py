"""Unit tests for src/camera.py."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from src.camera import CameraError, initialize_camera, read_frame, release_camera


class TestCamera(unittest.TestCase):
    """Tests for webcam initialization, frame capture, and cleanup."""

    @patch("src.camera.cv2.VideoCapture")
    def test_initialize_camera_success(self, mock_video_capture: MagicMock) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_video_capture.return_value = mock_cap

        cap = initialize_camera(camera_index=0, width=640, height=480)

        self.assertIs(cap, mock_cap)
        mock_video_capture.assert_called_once_with(0)
        mock_cap.set.assert_any_call(unittest.mock.ANY, 640)
        mock_cap.set.assert_any_call(unittest.mock.ANY, 480)

    @patch("src.camera.cv2.VideoCapture")
    def test_initialize_camera_failure_raises(self, mock_video_capture: MagicMock) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        mock_video_capture.return_value = mock_cap

        with self.assertRaises(CameraError):
            initialize_camera(camera_index=1)

        mock_cap.release.assert_called_once()

    def test_read_frame_success(self) -> None:
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True
        mock_cap.read.return_value = (True, dummy_frame)

        success, frame = read_frame(mock_cap)

        self.assertTrue(success)
        self.assertIs(frame, dummy_frame)

    def test_read_frame_closed_or_none(self) -> None:
        self.assertEqual(read_frame(None), (False, None))

        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = False
        self.assertEqual(read_frame(mock_cap), (False, None))

    @patch("src.camera.cv2.destroyAllWindows")
    def test_release_camera_releases_and_destroys(self, mock_destroy: MagicMock) -> None:
        mock_cap = MagicMock()
        mock_cap.isOpened.return_value = True

        release_camera(mock_cap)

        mock_cap.release.assert_called_once()
        mock_destroy.assert_called_once()

    @patch("src.camera.cv2.destroyAllWindows")
    def test_release_camera_with_none(self, mock_destroy: MagicMock) -> None:
        release_camera(None)
        mock_destroy.assert_called_once()


if __name__ == "__main__":
    unittest.main()
