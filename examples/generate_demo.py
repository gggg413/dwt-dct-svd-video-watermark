"""Generate a small 720p synthetic video for local trials."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def _positive_int(value: str) -> int:
    """Validate that the argument is a positive integer."""
    try:
        ivalue = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"'{value}' is not a valid integer"
        )
    if ivalue <= 0:
        raise argparse.ArgumentTypeError(
            f"Value must be a positive integer, got {ivalue}"
        )
    return ivalue


def create_demo_video(
    path: str | Path, duration: int | None = None, fps: int = 30, frames: int | None = None
) -> None:
    # Validate arguments before constructing cv2.VideoWriter
    if duration is not None and frames is not None:
        raise ValueError("--duration and --frames are mutually exclusive; supply only one.")
    if fps <= 0:
        raise ValueError("--fps must be a positive integer.")
    if duration is not None and duration <= 0:
        raise ValueError("--duration must be a positive integer.")
    if frames is not None and frames <= 0:
        raise ValueError("--frames must be a positive integer.")

    # Apply default duration
    if duration is None and frames is None:
        duration = 3

    # Calculate total frames
    total_frames = frames if frames is not None else duration * fps

    width, height = 1280, 720
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError(f"Could not open video writer for: {path}")
    try:
        for frame_id in range(total_frames):
            frame = np.zeros((height, width, 3), dtype=np.uint8)
            frame[:, :, 0] = np.linspace(30, 210, width, dtype=np.uint8)
            frame[:, :, 1] = np.linspace(40, 180, height, dtype=np.uint8)[:, None]
            frame[:, :, 2] = 90
            x = 120 + frame_id * 8
            cv2.circle(frame, (x % width, 360), 90, (40, 210, 230), -1)
            cv2.putText(
                frame,
                f"DEMO {frame_id:03d}",
                (40, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.4,
                (255, 255, 255),
                3,
            )
            writer.write(frame)
    finally:
        writer.release()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", nargs="?", default="demo_input.mp4")
    parser.add_argument(
        "--fps",
        type=_positive_int,
        default=30,
        help="Frames per second (positive integer, default: 30)",
    )

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--duration",
        type=_positive_int,
        default=None,
        help="Video duration in seconds (default: 3)",
    )
    group.add_argument(
        "--frames",
        type=_positive_int,
        default=None,
        help="Number of frames to generate (positive integer)",
    )

    args = parser.parse_args()

    # Apply default duration if neither --duration nor --frames specified
    duration = args.duration
    if duration is None and args.frames is None:
        duration = 3

    create_demo_video(
        args.output, duration=duration, fps=args.fps, frames=args.frames
    )
    print(f"Created {Path(args.output).resolve()}")
