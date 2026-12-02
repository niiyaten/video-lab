"""Integration tests for symmetric/asymmetric dot-grid camera calibration."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from videolab.lens_calibration import (
    DotGrid, calibrate_dot_grid, calibration_from_dict, detect_dot_grid,
    iter_video_samples, read_image, undistort_image, undistort_video, write_png,
)
from videolab.video_io import read_info


def make_dot_views(board: DotGrid, n=12, *, light=False):
    camera = np.array([[830., 0., 320.], [0., 850., 240.], [0., 0., 1.]])
    distortion = np.array([-0.12, 0.07, 0.001, -0.001, 0.])
    result = []
    for i in range(n):
        rvec = np.array([0.04 * np.sin(i * 0.6), 0.08 * np.cos(i * 0.57),
                         0.12 * np.sin(i * 0.9)], dtype=np.float64)
        tvec = np.array([30 * np.sin(i * 0.5) - 32, 25 * np.cos(i * .7) - 17,
                         290 + 14 * np.sin(i * .47)], dtype=np.float64)
        pts, _ = cv2.projectPoints(board.object_points(), rvec, tvec, camera, distortion)
        background, foreground = ((0, 255) if light else (255, 0))
        img = np.full((480, 640, 3), background, np.uint8)
        for x, y in pts.reshape(-1, 2):
            cv2.circle(img, (round(float(x)), round(float(y))), 6,
                       (foreground,) * 3, -1, cv2.LINE_AA)
        result.append((f"view-{i}", img))
    return result


@pytest.mark.parametrize("layout", ["symmetric", "asymmetric"])
def test_detect_dot_grids(layout):
    board = DotGrid(7, 5, 10, layout)
    _, image = make_dot_views(board, n=1)[0]
    found = detect_dot_grid(image, board)
    assert found is not None and found.shape == (35, 1, 2)
    if layout == "asymmetric":
        pts = board.object_points().reshape(5, 7, 3)
        assert pts[1, 0, 0] - pts[0, 0, 0] == pytest.approx(10)
        assert pts[0, 1, 0] - pts[0, 0, 0] == pytest.approx(20)


def test_detect_light_on_dark():
    board = DotGrid(7, 5, 10, "symmetric", "light")
    _, image = make_dot_views(board, n=1, light=True)[0]
    assert detect_dot_grid(image, board) is not None


def test_calibration_and_json_roundtrip(tmp_path):
    board = DotGrid(7, 5, 10)
    views = make_dot_views(board)
    model = calibrate_dot_grid(views, board)
    assert len(model.accepted_labels) >= 8
    assert model.camera_matrix.shape == (3, 3)
    assert model.distortion.size == 5
    assert np.isfinite(model.rms_px)
    assert model.sample_overlay_png is not None
    restored = calibration_from_dict(model.as_dict())
    assert restored.image_size == (640, 480)
    assert np.allclose(restored.camera_matrix, model.camera_matrix)
    assert np.allclose(restored.distortion, model.distortion)
    undistorted = undistort_image(views[0][1], restored)
    assert undistorted.shape == views[0][1].shape
    assert not np.array_equal(undistorted, views[0][1])
    image_path = tmp_path / "補正後.png"
    write_png(image_path, undistorted)
    assert np.array_equal(read_image(image_path), undistorted)


def test_insufficient_distinct_views_rejected():
    board = DotGrid()
    same = make_dot_views(board, n=1)[0][1]
    with pytest.raises(ValueError, match="最低3"):
        calibrate_dot_grid([(str(k), same.copy()) for k in range(10)], board)


def test_undistort_rejects_different_image_size():
    board = DotGrid()
    model = calibrate_dot_grid(make_dot_views(board), board)
    with pytest.raises(ValueError, match="解像度"):
        undistort_image(np.zeros((240, 320, 3), np.uint8), model)


def test_video_samples_and_corrected_mp4(tmp_path):
    board = DotGrid()
    views = make_dot_views(board)
    model = calibrate_dot_grid(views, board)
    source = tmp_path / "source.avi"
    writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"),
                             60, (640, 480))
    assert writer.isOpened()
    for _, img in views:
        writer.write(img)
    writer.release()
    samples = list(iter_video_samples(source, first_frame=2, last_frame=9, max_samples=4))
    assert len(samples) == 4
    destination = tmp_path / "corrected.mp4"
    calls = []
    count = undistort_video(source, destination, model, crf=18,
                            on_progress=lambda done, total: calls.append((done, total)))
    assert count == len(views)
    output = read_info(destination)
    assert output.frame_count == count
    assert output.fps == pytest.approx(60)
    assert calls[-1] == (count, count)
    with pytest.raises(ValueError, match="既に存在"):
        undistort_video(source, destination, model)
    assert read_info(destination).frame_count == count
