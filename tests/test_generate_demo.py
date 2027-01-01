"""Tests for examples/generate_demo.py --frames argument."""
from __future__ import annotations

import argparse
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest

from examples.generate_demo import _positive_int, create_demo_video

PROJECT_ROOT = Path(__file__).resolve().parents[1]


class TestPositiveIntValidator:
    """Tests for the _positive_int argparse type validator."""

    def test_valid_positive_integer_string(self):
        """Test that valid positive integer strings are accepted."""
        assert _positive_int("1") == 1
        assert _positive_int("10") == 10
        assert _positive_int("100") == 100
        assert _positive_int("1000") == 1000

    def test_valid_positive_integer_int(self):
        """Test that valid positive integers are accepted."""
        assert _positive_int(1) == 1
        assert _positive_int(100) == 100

    def test_rejects_zero(self):
        """Test that zero is rejected with ArgumentTypeError."""
        with pytest.raises(argparse.ArgumentTypeError) as exc_info:
            _positive_int("0")
        assert "positive integer" in str(exc_info.value)
        assert "0" in str(exc_info.value)

    def test_rejects_negative_integer(self):
        """Test that negative integers are rejected with ArgumentTypeError."""
        with pytest.raises(argparse.ArgumentTypeError) as exc_info:
            _positive_int("-1")
        assert "positive integer" in str(exc_info.value)
        assert "-1" in str(exc_info.value)

    def test_rejects_negative_value(self):
        """Test that negative values are rejected with ArgumentTypeError."""
        with pytest.raises(argparse.ArgumentTypeError) as exc_info:
            _positive_int(-5)
        assert "positive integer" in str(exc_info.value)

    def test_rejects_non_integer_string(self):
        """Test that non-integer strings are rejected with ArgumentTypeError."""
        with pytest.raises(argparse.ArgumentTypeError) as exc_info:
            _positive_int("abc")
        assert "is not a valid integer" in str(exc_info.value)
        assert "abc" in str(exc_info.value)

    def test_rejects_float_string(self):
        """Test that float strings are rejected with ArgumentTypeError."""
        with pytest.raises(argparse.ArgumentTypeError) as exc_info:
            _positive_int("3.5")
        assert "is not a valid integer" in str(exc_info.value)


class TestCreateDemoVideo:
    """Tests for the create_demo_video function."""

    def test_default_behavior(self, tmp_path):
        """Test default behavior: 3 seconds = 90 frames at 30fps."""
        output = tmp_path / "default.mp4"
        create_demo_video(str(output))

        assert output.exists()
        cap = cv2.VideoCapture(str(output))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        assert frame_count == 90  # 3 seconds * 30 fps

    def test_duration_only(self, tmp_path):
        """Test --duration only behavior: duration * fps frames."""
        output = tmp_path / "duration.mp4"
        create_demo_video(str(output), duration=5, fps=30)

        cap = cv2.VideoCapture(str(output))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        assert frame_count == 150  # 5 seconds * 30 fps

    def test_duration_with_custom_fps(self, tmp_path):
        """Test custom fps with duration."""
        output = tmp_path / "duration_fps.mp4"
        create_demo_video(str(output), duration=2, fps=60)

        cap = cv2.VideoCapture(str(output))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        assert frame_count == 120  # 2 seconds * 60 fps

    def test_frames_only(self, tmp_path):
        """Test --frames only generates exact number of frames."""
        output = tmp_path / "frames.mp4"
        create_demo_video(str(output), frames=60)

        cap = cv2.VideoCapture(str(output))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        assert frame_count == 60

    def test_frames_one(self, tmp_path):
        """Test that exactly 1 frame is generated."""
        output = tmp_path / "one_frame.mp4"
        create_demo_video(str(output), frames=1)

        cap = cv2.VideoCapture(str(output))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        assert frame_count == 1

    def test_frames_100(self, tmp_path):
        """Test that exactly 100 frames are generated."""
        output = tmp_path / "frames_100.mp4"
        create_demo_video(str(output), frames=100)

        cap = cv2.VideoCapture(str(output))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        assert frame_count == 100

    def test_mutual_exclusivity_raises_value_error(self, tmp_path):
        """Test that providing both duration and frames raises ValueError."""
        output = tmp_path / "both.mp4"
        with pytest.raises(ValueError) as exc_info:
            create_demo_video(str(output), duration=3, frames=60)
        assert "mutually exclusive" in str(exc_info.value)

    def test_exactly_zero_frames_raises_value_error(self, tmp_path):
        """Test that zero frames raises ValueError."""
        output = tmp_path / "zero.mp4"
        with pytest.raises(ValueError) as exc_info:
            create_demo_video(str(output), frames=0)
        assert "positive integer" in str(exc_info.value).lower()

    def test_negative_frames_raises_value_error(self, tmp_path):
        """Test that negative frames raises ValueError."""
        output = tmp_path / "negative.mp4"
        with pytest.raises(ValueError) as exc_info:
            create_demo_video(str(output), frames=-5)
        assert "positive integer" in str(exc_info.value).lower()

    def test_video_content_is_valid(self, tmp_path):
        """Test that generated video has valid content."""
        output = tmp_path / "content.mp4"
        create_demo_video(str(output), frames=10)

        cap = cv2.VideoCapture(str(output))
        assert cap.isOpened()

        ret, frame = cap.read()
        assert ret
        assert frame.shape == (720, 1280, 3)  # height, width, channels

        # Check that the circle is present (non-zero pixels in blue channel)
        assert frame[:, :, 0].sum() > 0

        cap.release()

    def test_writer_cleanup_on_failure(self, tmp_path):
        """Test that writer is released even when frame generation fails."""
        output = tmp_path / "cleanup.mp4"

        with patch.object(cv2, 'VideoWriter') as MockWriter:
            mock_writer = MagicMock()
            mock_writer.isOpened.return_value = True
            mock_writer.write.side_effect = IOError("Write failure")
            MockWriter.return_value = mock_writer

            with pytest.raises(IOError, match="Write failure"):
                create_demo_video(str(output), frames=5)

            # Verify release was still called in the finally block
            mock_writer.release.assert_called_once()

    def test_invalid_fps_raises_value_error_before_writer(self, tmp_path):
        """Test that zero fps raises ValueError before cv2.VideoWriter is constructed."""
        output = tmp_path / "invalid_fps.mp4"
        with pytest.raises(ValueError) as exc_info:
            create_demo_video(str(output), fps=0)
        assert "fps" in str(exc_info.value).lower()
        # File should not have been created
        assert not output.exists()

    def test_negative_fps_raises_value_error_before_writer(self, tmp_path):
        """Test that negative fps raises ValueError before cv2.VideoWriter is constructed."""
        output = tmp_path / "negative_fps.mp4"
        with pytest.raises(ValueError) as exc_info:
            create_demo_video(str(output), fps=-10)
        assert "fps" in str(exc_info.value).lower()
        # File should not have been created
        assert not output.exists()

    def test_zero_duration_raises_value_error_before_writer(self, tmp_path):
        """Test that zero duration raises ValueError before cv2.VideoWriter is constructed."""
        output = tmp_path / "zero_duration.mp4"
        with pytest.raises(ValueError) as exc_info:
            create_demo_video(str(output), duration=0)
        assert "duration" in str(exc_info.value).lower()
        # File should not have been created
        assert not output.exists()

    def test_negative_duration_raises_value_error_before_writer(self, tmp_path):
        """Test that negative duration raises ValueError before cv2.VideoWriter is constructed."""
        output = tmp_path / "negative_duration.mp4"
        with pytest.raises(ValueError) as exc_info:
            create_demo_video(str(output), duration=-5)
        assert "duration" in str(exc_info.value).lower()
        # File should not have been created
        assert not output.exists()


class TestCLI:
    """Tests for the CLI interface."""

    def test_cli_default(self, tmp_path):
        """Test CLI with no arguments uses defaults."""
        import subprocess
        import sys

        output = tmp_path / "cli_test.mp4"
        result = subprocess.run(
            [sys.executable, "examples/generate_demo.py", str(output)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0
        assert output.exists()

        cap = cv2.VideoCapture(str(output))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert frame_count == 90

    def test_cli_frames_argument(self, tmp_path):
        """Test CLI with --frames argument."""
        import subprocess
        import sys

        output = tmp_path / "cli_frames.mp4"
        result = subprocess.run(
            [sys.executable, "examples/generate_demo.py", str(output), "--frames", "45"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0
        assert output.exists()

        cap = cv2.VideoCapture(str(output))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert frame_count == 45

    def test_cli_duration_argument(self, tmp_path):
        """Test CLI with --duration argument."""
        import subprocess
        import sys

        output = tmp_path / "cli_duration.mp4"
        result = subprocess.run(
            [sys.executable, "examples/generate_demo.py", str(output), "--duration", "2"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0
        assert output.exists()

        cap = cv2.VideoCapture(str(output))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert frame_count == 60  # 2 seconds * 30 fps

    def test_cli_fps_argument(self, tmp_path):
        """Test CLI with --fps argument."""
        import subprocess
        import sys

        output = tmp_path / "cli_fps.mp4"
        result = subprocess.run(
            [sys.executable, "examples/generate_demo.py", str(output), "--duration", "1", "--fps", "60"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0
        assert output.exists()

        cap = cv2.VideoCapture(str(output))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        assert frame_count == 60  # 1 second * 60 fps

    def test_cli_help_contains_frames(self, tmp_path):
        """Test CLI --help mentions --frames argument."""
        import subprocess
        import sys

        result = subprocess.run(
            [sys.executable, "examples/generate_demo.py", "--help"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )

        assert result.returncode == 0
        assert "--frames" in result.stdout
        assert "positive integer" in result.stdout.lower() or "positive" in result.stdout.lower()

        # Check for duration help as well
        assert "--duration" in result.stdout

    def test_cli_frames_positive_validation(self, tmp_path):
        """Test CLI rejects --frames 0."""
        import subprocess
        import sys

        output = tmp_path / "cli_zero.mp4"
        result = subprocess.run(
            [sys.executable, "examples/generate_demo.py", str(output), "--frames", "0"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "positive" in result.stderr.lower() or "error" in result.stderr.lower()

    def test_cli_frames_negative_validation(self, tmp_path):
        """Test CLI rejects --frames -5."""
        import subprocess
        import sys

        output = tmp_path / "cli_negative.mp4"
        result = subprocess.run(
            [sys.executable, "examples/generate_demo.py", str(output), "--frames", "-5"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "positive" in result.stderr.lower() or "error" in result.stderr.lower()

    def test_cli_frames_non_integer_validation(self, tmp_path):
        """Test CLI rejects non-integer --frames."""
        import subprocess
        import sys

        output = tmp_path / "cli_nonint.mp4"
        result = subprocess.run(
            [sys.executable, "examples/generate_demo.py", str(output), "--frames", "abc"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "not a valid integer" in result.stderr.lower() or "error" in result.stderr.lower()

    def test_cli_duration_positive_validation(self, tmp_path):
        """Test CLI rejects --duration 0."""
        import subprocess
        import sys

        output = tmp_path / "cli_duration_zero.mp4"
        result = subprocess.run(
            [sys.executable, "examples/generate_demo.py", str(output), "--duration", "0"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "positive" in result.stderr.lower() or "error" in result.stderr.lower()

    def test_cli_duration_negative_validation(self, tmp_path):
        """Test CLI rejects --duration -5."""
        import subprocess
        import sys

        output = tmp_path / "cli_duration_negative.mp4"
        result = subprocess.run(
            [sys.executable, "examples/generate_demo.py", str(output), "--duration", "-5"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "positive" in result.stderr.lower() or "error" in result.stderr.lower()

    def test_cli_fps_zero_validation(self, tmp_path):
        """Test CLI rejects --fps 0."""
        import subprocess
        import sys

        output = tmp_path / "cli_fps_zero.mp4"
        result = subprocess.run(
            [sys.executable, "examples/generate_demo.py", str(output), "--fps", "0"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "positive" in result.stderr.lower() or "error" in result.stderr.lower()

    def test_cli_fps_negative_validation(self, tmp_path):
        """Test CLI rejects --fps -5."""
        import subprocess
        import sys

        output = tmp_path / "cli_fps_negative.mp4"
        result = subprocess.run(
            [sys.executable, "examples/generate_demo.py", str(output), "--fps", "-5"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        assert "positive" in result.stderr.lower() or "error" in result.stderr.lower()

    def test_cli_mutual_exclusivity(self, tmp_path):
        """Test CLI raises error when both --duration and --frames are supplied."""
        import subprocess
        import sys

        output = tmp_path / "cli_both.mp4"
        result = subprocess.run(
            [sys.executable, "examples/generate_demo.py", str(output), "--duration", "3", "--frames", "60"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
        )

        assert result.returncode != 0
        # argparse mutual exclusion should be in stderr without Python traceback
        assert "not allowed with argument" in result.stderr.lower()

        # Should not have a Python traceback
        assert "traceback" not in result.stderr.lower()
