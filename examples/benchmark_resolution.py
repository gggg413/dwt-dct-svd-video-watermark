"""Compare synthetic 720p and 1080p clips in separate Linux processes."""

import argparse
import json
import resource
import tempfile
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from main_720p import generate_qr
from video_watermark.final_watermark import FinalVideoWatermark, calc_nc, calc_psnr

FRAMES = 16
PAYLOAD = "Open Source Watermark Demo"


def write_clip(path: Path, width: int, height: int) -> None:
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("Cannot create mp4v input")
    try:
        background = np.empty((height, width, 3), dtype=np.uint8)
        background[:, :, 0] = np.linspace(30, 210, width, dtype=np.uint8)
        background[:, :, 1] = np.linspace(40, 180, height, dtype=np.uint8)[:, None]
        background[:, :, 2] = 90
        for index in range(FRAMES):
            frame = background.copy()
            center = (width * (index + 2) // 20, height // 2)
            cv2.circle(frame, center, height // 8, (40, 210, 230), -1)
            writer.write(frame)
    finally:
        writer.release()


def mean_psnr(source: Path, marked: Path) -> float:
    original = cv2.VideoCapture(str(source))
    result = cv2.VideoCapture(str(marked))
    values = []
    try:
        for _ in range(FRAMES):
            ok, frame = original.read()
            marked_ok, watermarked = result.read()
            if not ok or not marked_ok:
                raise RuntimeError("Incomplete input or watermarked clip")
            value = calc_psnr(frame, watermarked)
            if np.isfinite(value):
                values.append(value)
    finally:
        original.release()
        result.release()
    if not values:
        raise RuntimeError("No finite PSNR samples")
    return float(np.mean(values))


def benchmark(height: int, directory: Path) -> dict:
    width = height * 16 // 9
    source = directory / "input.mp4"
    marked = directory / "marked.mp4"
    write_clip(source, width, height)
    watermark = generate_qr(PAYLOAD, size=128)
    system = FinalVideoWatermark(alpha=0.1, block_size=4, k=4)
    start = perf_counter()
    count = system.embed_video(source, marked, watermark, embed_ratio=0.25)
    embedded = perf_counter()
    extracted = system.extract_video(marked)
    finished = perf_counter()
    decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(extracted)
    # The first column of LL blocks is reserved for synchronization.
    info = system.frame_data[0]
    return {
        "resolution": f"{width}x{height}",
        "embedded_frames": count,
        "capacity_side": min(info["num_h"], info["num_w"] - 1),
        "embedded_side": info["embed_dim"],
        "mean_psnr_db": round(mean_psnr(source, marked), 2),
        "nc": round(float(calc_nc(watermark, extracted)), 4),
        "qr_matches": decoded == PAYLOAD,
        "embed_seconds": round(embedded - start, 2),
        "extract_seconds": round(finished - embedded, 2),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("height", type=int, choices=(720, 1080))
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        print(json.dumps(benchmark(args.height, Path(tmp)), indent=2))
