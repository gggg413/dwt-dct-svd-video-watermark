from __future__ import annotations

import json
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from video_watermark.cli import _get_version, build_parser, main


def test_cli_version_matches_pyproject_version(capsys):
    # In source-checkout environments, package metadata may be absent.
    # Validate that --version uses the TOML fallback and prints the expected output.
    import tomllib

    repo_root = Path(__file__).resolve().parent.parent
    pyproject_path = repo_root / "pyproject.toml"
    with open(pyproject_path, "rb") as f:
        expected_version = tomllib.load(f)["project"]["version"]

    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])

    assert exc_info.value.code == 0
    assert capsys.readouterr().out.strip() == (f"video-watermark {expected_version}")


def _write_demo_video(path: str) -> None:
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    frame[:, :, 0] = np.linspace(20, 220, 1280, dtype=np.uint8)
    frame[:, :, 1] = 110
    frame[:, :, 2] = 170
    for _ in range(4):
        writer.write(frame)
    writer.release()


def test_cli_can_embed_then_extract_in_separate_calls(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    _write_demo_video("input.mp4")

    assert (
        main(
            [
                "embed",
                "input.mp4",
                "marked.mp4",
                "--qr-text",
                "CLI Integration Demo",
                "--embed-ratio",
                "1.0",
                "--session",
                "demo.wmsession",
                "--key",
                "demo.wmkey",
                "--watermark-out",
                "watermark.png",
            ]
        )
        == 0
    )
    capsys.readouterr()
    assert (
        main(
            [
                "extract",
                "marked.mp4",
                "--session",
                "demo.wmsession",
                "--key",
                "demo.wmkey",
                "--output",
                "extracted.png",
            ]
        )
        == 0
    )
    result = json.loads(capsys.readouterr().out)
    assert result["nc"] >= 0.8
    assert result["qr_decoded"] == "CLI Integration Demo"


def test_get_version_uses_installed_metadata(monkeypatch):
    """Installed package metadata is used when available."""
    expected = "9.8.7"

    def mock_version(package_name: str) -> str:
        return expected

    monkeypatch.setattr("video_watermark.cli.version", mock_version)

    assert _get_version() == expected


def test_get_version_falls_back_to_pyproject(monkeypatch):
    """TOML fallback works when package metadata is missing."""
    import tomllib

    # Read expected version directly from pyproject.toml
    repo_root = Path(__file__).resolve().parent.parent
    pyproject_path = repo_root / "pyproject.toml"
    with open(pyproject_path, "rb") as f:
        expected_version = tomllib.load(f)["project"]["version"]

    # Simulate PackageNotFoundError by monkeypatching version()
    def mock_version(package_name: str) -> str:
        raise PackageNotFoundError(package_name)

    monkeypatch.setattr("video_watermark.cli.version", mock_version)

    assert _get_version() == expected_version


def test_get_version_does_not_swallow_unrelated_exceptions(monkeypatch):
    """Unrelated exceptions are not swallowed."""

    def mock_version(package_name: str) -> str:
        raise RuntimeError("unexpected error")

    monkeypatch.setattr("video_watermark.cli.version", mock_version)

    with pytest.raises(RuntimeError, match="unexpected error"):
        _get_version()


def test_build_parser_works_without_metadata(monkeypatch):
    """Normal parser creation succeeds without installed package metadata."""
    mock_version = Mock(side_effect=PackageNotFoundError("test-package"))

    monkeypatch.setattr("video_watermark.cli.version", mock_version)

    # Parser construction should not crash
    parser = build_parser()
    assert parser is not None

    # Verify that version metadata lookup was NOT called during parser construction
    mock_version.assert_not_called()


def test_embed_parser_works_without_metadata(monkeypatch):
    """Embed subcommand parsing succeeds without installed metadata."""
    mock_version = Mock(side_effect=PackageNotFoundError("test-package"))

    monkeypatch.setattr("video_watermark.cli.version", mock_version)

    parser = build_parser()
    args = parser.parse_args(
        [
            "embed",
            "input.mp4",
            "output.mp4",
            "--session",
            "session.bin",
            "--key",
            "key.bin",
        ]
    )
    assert args.command == "embed"

    # Verify that version metadata lookup was NOT called during parsing
    mock_version.assert_not_called()


def test_extract_parser_works_without_metadata(monkeypatch):
    """Extract subcommand parsing succeeds without installed metadata."""
    mock_version = Mock(side_effect=PackageNotFoundError("test-package"))

    monkeypatch.setattr("video_watermark.cli.version", mock_version)

    parser = build_parser()
    args = parser.parse_args(
        [
            "extract",
            "input.mp4",
            "--session",
            "session.bin",
            "--key",
            "key.bin",
        ]
    )
    assert args.command == "extract"

    # Verify that version metadata lookup was NOT called during parsing
    mock_version.assert_not_called()


def test_version_with_fallback_prints_correct_version(capsys, monkeypatch):
    """--version prints correct version when using TOML fallback."""
    import tomllib

    repo_root = Path(__file__).resolve().parent.parent
    pyproject_path = repo_root / "pyproject.toml"
    with open(pyproject_path, "rb") as f:
        expected_version = tomllib.load(f)["project"]["version"]

    def mock_version(package_name: str) -> str:
        raise PackageNotFoundError(package_name)

    monkeypatch.setattr("video_watermark.cli.version", mock_version)

    with pytest.raises(SystemExit) as exc_info:
        main(["--version"])

    assert exc_info.value.code == 0
    output = capsys.readouterr().out.strip()
    assert output == f"video-watermark {expected_version}"
