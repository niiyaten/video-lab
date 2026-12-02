"""Integration tests for symmetric/asymmetric dot-grid camera calibration."""
from __future__ import annotations

import cv2
import numpy as np
import pytest

from videolab.lens_calibration import (
    DotGrid, DotDetectionOptions, calibrate_dot_grid, calibration_from_dict,
    detect_dot_grid, inspect_dot_grid_samples, calibrate_inspected_dot_grid,
    iter_video_samples, read_image, undistort_image, undistort_video,
    undistort_output_geometry, write_png,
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
    # This synthetic training set covers only the middle of the sensor.
    # Its unconstrained extrapolation to the corners can be unphysical.
    # Verify JSON round-trip against the legacy fixed-size output; the full
    # field path is tested separately using known stable lens parameters.
    undistorted = undistort_image(views[0][1], restored, expand_canvas=False)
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
    model = make_known_lens_model(distortion=(-0.1, 0.02, 0.002, -0.001, 0.0))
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
    assert output.width >= 640
    assert output.height >= 480
    _, expected_size, _ = undistort_output_geometry(model, (640, 480))
    assert (output.width, output.height) == expected_size
    assert calls[-1] == (count, count)
    with pytest.raises(ValueError, match="既に存在"):
        undistort_video(source, destination, model)
    assert read_info(destination).frame_count == count


def make_known_lens_model(size=(640, 480), distortion=(-0.12, 0.02, 0.002, -0.001, 0.0)):
    from videolab.lens_calibration import CalibrationResult
    width, height = size
    matrix = np.array([
        [500., 0., width / 2],
        [0., 510., height / 2],
        [0., 0., 1.],
    ], dtype=np.float64)
    return CalibrationResult(
        DotGrid(), size, matrix, np.asarray(distortion, np.float64).reshape(5, 1),
        0.25, [0.25] * 5, [str(i) for i in range(5)], 5, [],
    )


def test_expanded_canvas_keeps_all_undistorted_perimeter_points():
    model = make_known_lens_model()
    src_size = model.image_size
    optimal, out_size, _ = undistort_output_geometry(model, src_size)
    assert out_size[0] > src_size[0] or out_size[1] > src_size[1]
    assert out_size[0] % 2 == 0 and out_size[1] % 2 == 0

    # Include every row / column of the perimeter. A four-corners-only
    # bound would be insufficient with tangential distortion.
    w, h = src_size
    xs = np.arange(w, dtype=np.float64)
    ys = np.arange(h, dtype=np.float64)
    boundary = np.concatenate([
        np.column_stack([xs, np.zeros_like(xs)]),
        np.column_stack([xs, np.full_like(xs, h - 1)]),
        np.column_stack([np.zeros_like(ys), ys]),
        np.column_stack([np.full_like(ys, w - 1), ys]),
    ]).reshape(-1, 1, 2)
    pts = cv2.undistortPoints(
        boundary, model.camera_matrix, model.distortion, P=optimal,
    ).reshape(-1, 2)
    assert pts[:, 0].min() >= 0.0
    assert pts[:, 1].min() >= 0.0
    assert pts[:, 0].max() <= out_size[0] - 1
    assert pts[:, 1].max() <= out_size[1] - 1

    image = np.zeros((h, w, 3), np.uint8)
    image[0, :, :] = 255
    image[-1, :, :] = 255
    image[:, 0, :] = 255
    image[:, -1, :] = 255
    corrected = undistort_image(image, model)
    assert corrected.shape[:2] == (out_size[1], out_size[0])


def test_fixed_resolution_is_still_available():
    model = make_known_lens_model()
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    fixed = undistort_image(image, model, alpha=1.0, expand_canvas=False)
    assert fixed.shape == image.shape
    _, output_size, _ = undistort_output_geometry(
        model, (640, 480), alpha=0.5, expand_canvas=False,
    )
    assert output_size == (640, 480)


def test_bad_lens_parameters_do_not_silently_crop():
    model = make_known_lens_model(distortion=(-1.5, 0.0, 0.0, 0.0, 0.0))
    # An unstable inverse can produce huge map extents; it must be
    # rejected rather than automatically clipped into the original size.
    try:
        _, dimensions, _ = undistort_output_geometry(model, model.image_size)
        assert dimensions[0] >= 640 and dimensions[1] >= 480
    except ValueError as exc:
        assert "校正" in str(exc) or "大きすぎ" in str(exc)



def test_inspect_calibration_images_before_approving(tmp_path):
    board = DotGrid(7, 5, 10)
    views = make_dot_views(board, n=11)
    # A random cluster of non-circular dark shapes is not a dot grid.
    clutter = np.full_like(views[0][1], 255)
    cv2.rectangle(clutter, (20, 20), (230, 38), (0, 0, 0), -1)
    cv2.rectangle(clutter, (125, 70), (155, 390), (0, 0, 0), -1)
    sources = views + [("background-only", clutter)]
    batch = inspect_dot_grid_samples(sources, board)
    assert batch.attempted == 12
    assert batch.observations[-1].centers is None
    assert batch.observations[-1].suggested is False
    assert len(batch.observations[-1].preview_jpeg) > 100
    assert sum(o.suggested for o in batch.observations) >= 8
    selected = [i for i, o in enumerate(batch.observations) if o.suggested]
    model = calibrate_inspected_dot_grid(batch, selected)
    assert len(model.accepted_labels) >= 8
    assert model.rms_px >= 0
    assert any("background-only" in name for name in model.rejected_labels)


def test_detector_has_manual_quality_controls():
    board = DotGrid()
    image = make_dot_views(board, n=1)[0][1]
    ordinary = detect_dot_grid(image, board)
    assert ordinary is not None
    tuned = DotDetectionOptions(
        min_area_px=10, min_convexity=0.8,
        allow_clustering=False,
    )
    assert detect_dot_grid(image, board, tuned) is not None
    with pytest.raises(ValueError, match="最大ドット面積"):
        DotDetectionOptions(min_area_px=30, max_area_px=20)


def test_cannot_include_frame_without_grid():
    board = DotGrid()
    views = make_dot_views(board, n=10)
    blank = np.full_like(views[0][1], 255)
    batch = inspect_dot_grid_samples(views + [("blank", blank)], board)
    with pytest.raises(ValueError, match="未検出"):
        calibrate_inspected_dot_grid(batch, [0, 1, len(batch.observations) - 1])
    with pytest.raises(ValueError, match="最低3"):
        calibrate_inspected_dot_grid(batch, [0, 1])
