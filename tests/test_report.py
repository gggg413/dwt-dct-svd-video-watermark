from unittest.mock import Mock

import numpy as np

import main_720p as demo


def test_report_records_metrics_and_all_attack_results(tmp_path, monkeypatch):
    # Keep the real benchmark loop and report writer, but skip video processing.
    frame = np.zeros((4, 4, 3), dtype=np.uint8)

    def capture(_path):
        camera = Mock()
        camera.read.side_effect = [(True, frame), (False, None)]
        return camera

    system = Mock(alpha=0.1, block_size=4, k=4)
    system.embed_video.return_value = 38
    system.extract_video.return_value = frame[:, :, 0]
    monkeypatch.setattr(demo, "FinalVideoWatermark", Mock(return_value=system))
    monkeypatch.setattr(demo.cv2, "VideoCapture", capture)
    monkeypatch.setattr(demo, "create_720p_video", Mock())
    monkeypatch.setattr(demo, "attack_video", Mock())
    monkeypatch.setattr(demo, "calc_psnr", Mock(return_value=41.236))
    scores = [i / 100 for i in range(75, 88)]
    monkeypatch.setattr(demo, "calc_nc", Mock(side_effect=[0.9876, *scores]))

    assert demo.main(tmp_path) == 0
    report = (tmp_path / "report_720p.txt").read_text(encoding="utf-8")
    assert system.embed_video.call_args.kwargs["embed_ratio"] == 0.25
    assert "嵌入比例 = 0.25" in report
    assert "平均 PSNR = 41.24 dB" in report
    assert "无攻击提取:\n  NC = 0.9876" in report

    names = [
        "高斯噪声 σ=0.01", "高斯噪声 σ=0.03", "高斯噪声 σ=0.05",
        "椒盐噪声 1%", "椒盐噪声 3%", "椒盐噪声 5%",
        "中值滤波 3×3", "中值滤波 5×5",
        "JPEG Q=90", "JPEG Q=50", "JPEG Q=30", "缩放 75%", "缩放 50%",
    ]
    rows = [" ".join(line.split()) for line in report.splitlines()]
    for name, score in zip(names, scores, strict=True):
        status = "✓ 通过" if score >= 0.8 else "✗ 未通过"
        assert f"{name} {score:.4f} {status}" in rows
    assert "总计: 13 项测试, 8 项通过" in report
