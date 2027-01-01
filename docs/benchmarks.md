# Benchmark Notes

## Current reproducible run

- Date: 2026-12-24
- Operating system: Windows
- Python: 3.14.0
- Media: synthetic 1280x720, 30 fps, 150 frames
- Codec: OpenCV `mp4v`
- Parameters: `alpha=0.1`, `block_size=4`, `embed_ratio=0.25`
- Embedded frames: 40
- Extraction model: non-blind, using the original session metadata for the same run

## Transparency and no-attack extraction

| Metric | Result |
|---|---:|
| Average PSNR | 38.94 dB |
| No-attack NC | 1.0000 |
| Synchronization markers detected | 0 |
| Fallback-extracted frames | 40 |
| QR decoded | `Open Source Watermark Demo` |

## Attack results

| Attack | NC | Pass (`NC >= 0.8`) |
|---|---:|---|
| Gaussian noise sigma=0.01 | 1.0000 | Yes |
| Gaussian noise sigma=0.03 | 1.0000 | Yes |
| Gaussian noise sigma=0.05 | 0.9999 | Yes |
| Salt and pepper 1% | 0.9988 | Yes |
| Salt and pepper 3% | 0.9896 | Yes |
| Salt and pepper 5% | 0.9698 | Yes |
| Median filter 3x3 | 1.0000 | Yes |
| Median filter 5x5 | 0.9999 | Yes |
| JPEG Q=90 | 1.0000 | Yes |
| JPEG Q=50 | 0.9998 | Yes |
| JPEG Q=30 | 1.0000 | Yes |
| Scale 75% | 1.0000 | Yes |
| Scale 50% | 0.9998 | Yes |

## Interpretation

- NC in this project is binary pixel agreement, not a balanced correlation
  coefficient. Its value depends on the watermark's black/white balance.
- Passing NC alone does not prove usability. The extracted QR code must also be
  detected and decoded.
- The embedded result depends on non-blind side information. It must not be
  presented as extraction from video alone.
- This run is a regression demo, not a representative benchmark over real
  videos, encoders or attack combinations.

## Matched 720p and 1080p runs

From the repository root on Linux, use separate processes so each resolution
has its own peak resident memory measurement:

```bash
python -m pip install -e ".[dev]"
for run in 1 2 3; do
    python -m examples.benchmark_resolution 720
    python -m examples.benchmark_resolution 1080
done
```

Both clips show the same gradient and moving circle scaled to the frame.
Each has 16 frames at 30 fps (one embedding cycle), encoded with OpenCV
`mp4v`. The 128×128 QR contains `Open Source Watermark Demo`. Both runs use
`alpha=0.1`, `block_size=4`, `k=4` and `embed_ratio=0.25`. Compare the two
rows below directly. The longer Windows demo above uses different footage.

| Resolution | Square capacity per marked frame | Used | Marked frames | Mean PSNR | NC | QR matches | Embed | Extract | Peak RSS |
|---|---|---|---|---|---|---|---|---|---|
| 1280×720 | 90×90 | 64×64 | 4/16 | 38.77 dB | 0.9973 | 3/3 | 1.15 s | 0.28 s | 213.0 MiB |
| 1920×1080 | 135×135 | 64×64 | 4/16 | 38.71 dB | 0.9965 | 3/3 | 2.49 s | 0.36 s | 295.0 MiB |

The first column of low-frequency blocks is reserved for synchronization.
The largest square fits `min(num_h, num_w - 1)` samples per side, using
the block grid recorded during embedding. Each frame carries one of four
64×64 subimages. Repeated samples outside the primary square add no new
payload. Extraction used the same instance's side information and fell
back to known frame positions in all runs. No attacks were applied.

Times are median wall times of the individual video calls, including codec
I/O but excluding input generation, QR decoding and scoring. Peak RSS is
the median process high-water mark through scoring (Linux reports KiB).
PSNR averages finite per-frame values across the clip. PSNR and NC were
stable at the precision shown over three runs per resolution.

Measured on Debian 13 x86-64, AMD EPYC 9V45 (2 CPU quota, 8 GiB memory
limit), Python 3.12.14, NumPy 2.5.5, opencv-python 5.1.0.95, PyWavelets
1.10.0, SciPy 1.18.1, Pillow 13.0.0 and qrcode 8.3.1. See
[requirements.txt](../requirements.txt) for the full dependency pins.
