"""Dot-grid camera calibration and lens undistortion (OpenCV pinhole model).

Designed for BGR still images and CFR video. The calibration pattern must
be fully visible in multiple diverse views, at one fixed focus/zoom/resolution.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
import json
import math
from pathlib import Path
import subprocess
import tempfile
from typing import Callable, Iterable, Iterator

import cv2
import imageio_ffmpeg
import numpy as np

from .video_io import open_capture, read_info

ImageSource = Iterable[tuple[str, np.ndarray]]
Progress = Callable[[int, int], None]


@dataclass(frozen=True)
class DotGrid:
    columns: int = 7
    rows: int = 5
    pitch_mm: float = 10.0
    layout: str = "symmetric"  # symmetric | asymmetric
    dots: str = "dark"  # dark dots on light background | light

    def __post_init__(self) -> None:
        if self.columns < 3 or self.rows < 3 or self.columns * self.rows < 12:
            raise ValueError("ドット数は縦横3以上かつ合計12点以上にしてください。")
        if not math.isfinite(self.pitch_mm) or self.pitch_mm <= 0:
            raise ValueError("ドットの中心間隔（mm）は正の値にしてください。")
        if self.layout not in {"symmetric", "asymmetric"}:
            raise ValueError("配列方式はsymmetricまたはasymmetricです。")
        if self.dots not in {"dark", "light"}:
            raise ValueError("ドットの色はdarkまたはlightです。")

    def object_points(self) -> np.ndarray:
        """Rows are top-to-bottom, columns left-to-right.

        Asymmetric: OpenCV convention x=(2*column + row%2)*pitch,
        y=row*pitch. Same-row horizontal pitch is therefore 2*pitch.
        """
        points = np.zeros((self.rows * self.columns, 3), dtype=np.float32)
        for row in range(self.rows):
            for col in range(self.columns):
                i = row * self.columns + col
                points[i, 0] = (col if self.layout == "symmetric" else 2 * col + row % 2) * self.pitch_mm
                points[i, 1] = row * self.pitch_mm
        return points



@dataclass(frozen=True)
class DotDetectionOptions:
    """Conservative defaults; noisy backgrounds should not be auto-calibrated."""
    min_area_px: float = 12.0
    max_area_px: float = 0.0  # 0: relative to source image area
    min_convexity: float = 0.7
    allow_clustering: bool = False

    def __post_init__(self) -> None:
        if not (math.isfinite(self.min_area_px) and self.min_area_px >= 3):
            raise ValueError("最小ドット面積は3px²以上です。")
        if not (math.isfinite(self.max_area_px) and self.max_area_px >= 0):
            raise ValueError("最大ドット面積は0（自動）または正の値です。")
        if self.max_area_px and self.max_area_px <= self.min_area_px:
            raise ValueError("最大ドット面積は最小面積より大きくしてください。")
        if not (math.isfinite(self.min_convexity) and 0 <= self.min_convexity < 1):
            raise ValueError("凸形状度は0以上1未満にしてください。")


def _find_dot_grid(
    image: np.ndarray, board: DotGrid, options: DotDetectionOptions,
) -> tuple[np.ndarray | None, list[cv2.KeyPoint]]:
    if image is None or image.ndim not in (2, 3):
        raise ValueError("画像を読み込めません。")
    if image.dtype != np.uint8:
        raise ValueError("8bit画像（uint8）のみ対応しています。")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    params = cv2.SimpleBlobDetector_Params()
    params.minThreshold = 8
    params.maxThreshold = 250
    params.thresholdStep = 8
    params.filterByArea = True
    params.minArea = options.min_area_px
    params.maxArea = (options.max_area_px if options.max_area_px else float(gray.shape[0] * gray.shape[1]) / 8)
    if params.maxArea <= params.minArea:
        params.maxArea = params.minArea + 1
    params.filterByColor = True
    params.blobColor = 0 if board.dots == "dark" else 255
    # Convexity excludes many irregular background reflections and edges.
    # Circularity/inertia are intentionally disabled: tilted dots are ellipses.
    params.filterByCircularity = False
    params.filterByConvexity = options.min_convexity > 0
    if params.filterByConvexity:
        params.minConvexity = options.min_convexity
    params.filterByInertia = False
    params.minDistBetweenBlobs = 3
    detector = cv2.SimpleBlobDetector_create(params)
    keypoints = detector.detect(gray)
    pattern_flag = (
        cv2.CALIB_CB_SYMMETRIC_GRID if board.layout == "symmetric"
        else cv2.CALIB_CB_ASYMMETRIC_GRID
    )
    flags_to_try = [pattern_flag]
    # OpenCV documents clustering as sensitive to background clutter.
    if options.allow_clustering:
        flags_to_try.append(pattern_flag | cv2.CALIB_CB_CLUSTERING)
    for flags in flags_to_try:
        try:
            found, centers = cv2.findCirclesGrid(
                gray, (board.columns, board.rows),
                flags=flags, blobDetector=detector,
            )
        except cv2.error:
            continue
        if found and centers is not None and len(centers) == board.columns * board.rows:
            return np.asarray(centers, dtype=np.float32).reshape(-1, 1, 2), keypoints
    return None, keypoints


def detect_dot_grid(
    image: np.ndarray, board: DotGrid,
    options: DotDetectionOptions | None = None,
) -> np.ndarray | None:
    """Return ordered grid centers or None, avoiding clustering by default."""
    centers, _ = _find_dot_grid(image, board, options or DotDetectionOptions())
    return centers


@dataclass
class DotObservation:
    label: str
    centers: np.ndarray | None
    preview_jpeg: bytes
    candidate_blobs: int
    issue: str = ""
    suggested: bool = False


@dataclass
class DotDetectionBatch:
    board: DotGrid
    image_size: tuple[int, int]
    observations: list[DotObservation]

    @property
    def attempted(self) -> int:
        return len(self.observations)


def _grid_diagnostic(
    corners: np.ndarray, board: DotGrid,
) -> tuple[str, float]:
    """Flag folded / highly inconsistent grids for manual inspection.

    A projective fit is a diagnostic, not a final camera model. Strong
    radial distortion may inflate the residual: the user can opt in
    manually after examining detected points.
    """
    pts = corners.reshape(board.rows, board.columns, 2).astype(np.float64)
    along_col = pts[:, 1:, :] - pts[:, :-1, :]
    along_row = pts[1:, :, :] - pts[:-1, :, :]
    spacing = np.linalg.norm(along_col, axis=2)
    spacing = np.concatenate((spacing.ravel(), np.linalg.norm(along_row, axis=2).ravel()))
    if np.min(spacing) < 3.0:
        return "ドット間隔が小さすぎる／重複がある", float("inf")
    cross = along_col[:-1] * 0  # allocate consistent shape
    cross = (
        along_col[:-1, :, 0] * along_row[:, :-1, 1]
        - along_col[:-1, :, 1] * along_row[:, :-1, 0]
    )
    if (np.any(cross > 0) and np.any(cross < 0)) or np.any(np.abs(cross) < 1e-4):
        return "グリッドの行列が交差・反転している", float("inf")
    src = board.object_points()[:, :2].astype(np.float64)
    dst = corners.reshape(-1, 2).astype(np.float64)
    h, _ = cv2.findHomography(src, dst, method=0)
    if h is None or not np.isfinite(h).all():
        return "グリッド形状を検証できない", float("inf")
    predicted = cv2.perspectiveTransform(src.reshape(-1, 1, 2), h).reshape(-1, 2)
    error = np.linalg.norm(predicted - dst, axis=1)
    norm_error = float(np.quantile(error, 0.9) / np.median(spacing))
    if not math.isfinite(norm_error):
        return "グリッド形状が不正", float("inf")
    if norm_error > 0.28:
        return "並びが不規則（ドット誤検出または大きなひずみの可能性）", norm_error
    return "", norm_error


def _make_detection_preview(
    image: np.ndarray, corners: np.ndarray | None,
    keypoints: list[cv2.KeyPoint], board: DotGrid,
) -> bytes:
    """Compact annotated JPEG; avoid retaining full-res video frames."""
    overlay = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image.copy()
    # Amber: all candidate blobs; grid points are then drawn in green.
    for kp in keypoints:
        x, y = tuple(int(round(v)) for v in kp.pt)
        cv2.circle(overlay, (x, y), max(2, int(round(kp.size / 2))),
                   (0, 170, 255), 1, cv2.LINE_AA)
    if corners is not None:
        cv2.drawChessboardCorners(overlay, (board.columns, board.rows), corners, True)
        p = corners.reshape(-1, 2)
        for index, color in ((0, (0, 0, 255)), (len(p) - 1, (255, 0, 0))):
            center = tuple(int(round(v)) for v in p[index])
            cv2.circle(overlay, center, 9, color, 2, cv2.LINE_AA)
        cv2.putText(overlay, "GRID FOUND: red=first, blue=last",
                    (12, min(40, image.shape[0] - 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2, cv2.LINE_AA)
    else:
        cv2.putText(overlay, "NO COMPLETE GRID",
                    (12, min(40, image.shape[0] - 1)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 0, 255), 2, cv2.LINE_AA)
    h, w = overlay.shape[:2]
    scale = min(1.0, 1000.0 / max(w, h))
    if scale < 1:
        overlay = cv2.resize(overlay, (max(1, round(w * scale)), max(1, round(h * scale))),
                             interpolation=cv2.INTER_AREA)
    ok, encoded = cv2.imencode(".jpg", overlay, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return bytes(encoded) if ok else b""


def inspect_dot_grid_samples(
    sources: ImageSource, board: DotGrid,
    on_progress: Progress | None = None,
    *, options: DotDetectionOptions | None = None,
) -> DotDetectionBatch:
    """Detect first and retain reviewable overlays, without calibrating yet."""
    opts = options or DotDetectionOptions()
    observations: list[DotObservation] = []
    size: tuple[int, int] | None = None
    previous: list[np.ndarray] = []
    for label, frame in sources:
        if frame is None or frame.ndim not in (2, 3) or frame.dtype != np.uint8:
            raise ValueError(f"8bit画像を読み込めません: {label}")
        current_size = (frame.shape[1], frame.shape[0])
        if size is None:
            size = current_size
        if size != current_size:
            # Per-view explicit warning, no silent use of mixed resolutions.
            observations.append(DotObservation(
                label, None, b"", 0,
                f"解像度が不一致 {current_size}（必要 {size}）",
            ))
        else:
            centers, keypoints = _find_dot_grid(frame, board, opts)
            issue = "グリッド未検出"
            suggested = False
            if centers is not None:
                issue, _ = _grid_diagnostic(centers, board)
                if not issue and any(
                    np.sqrt(np.mean(np.sum(
                        (centers.reshape(-1, 2) - prev.reshape(-1, 2)) ** 2,
                        axis=1,
                    ))) < max(3.0, min(size) * 0.004)
                    for prev in previous
                ):
                    issue = "ほぼ同じ位置の画像（重複）"
                if not issue:
                    previous.append(centers)
                    suggested = True
            preview = _make_detection_preview(frame, centers, keypoints, board)
            observations.append(DotObservation(
                label, centers, preview, len(keypoints), issue, suggested,
            ))
        if on_progress:
            on_progress(len(observations), 0)
    if size is None:
        raise ValueError("校正画像がありません。")
    return DotDetectionBatch(board, size, observations)


def calibrate_inspected_dot_grid(
    batch: DotDetectionBatch, selected_indices: Iterable[int],
    *, min_views: int = 3,
) -> CalibrationResult:
    """Calibrate only manually approved frames; reject high outliers by residual."""
    selected = list(dict.fromkeys(int(x) for x in selected_indices))
    if min_views < 3 or len(selected) < min_views:
        raise ValueError(f"校正には最低{min_views}枚の選択画像が必要です。")
    if any(i < 0 or i >= len(batch.observations) for i in selected):
        raise ValueError("検出画像の選択番号が不正です。")
    if any(batch.observations[i].centers is None for i in selected):
        raise ValueError("グリッド未検出画像を校正に使えません。")
    obj_world = batch.board.object_points()
    obj = [obj_world.copy() for _ in selected]
    points = [batch.observations[i].centers.copy() for i in selected]
    labels = [batch.observations[i].label for i in selected]
    try:
        rms, camera, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj, points, batch.image_size, None, None,
        )
    except cv2.error as exc:
        raise ValueError("校正失敗。誤検出画像を除外し、異なる方向から撮影してください。") from exc
    if not (math.isfinite(float(rms)) and np.isfinite(camera).all()
            and np.isfinite(dist).all() and camera[0, 0] > 0 and camera[1, 1] > 0):
        raise ValueError("校正係数が不正です。点の検出位置を確認してください。")
    errors = []
    for o, p, rvec, tvec in zip(obj, points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(o, rvec, tvec, camera, dist)
        diff = projected.reshape(-1, 2) - p.reshape(-1, 2)
        errors.append(float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))))
    # Reject a view only if its RMS is both anomalous compared with
    # other views AND large in absolute pixels. Never silently discard
    # strongly distorted but plausible views based on a tight 1px rule.
    median_error = float(np.median(errors))
    threshold = max(3.0, median_error * 3.5)
    keep = [i for i, error in enumerate(errors) if error <= threshold]
    rejected_as_outliers = []
    if min_views <= len(keep) < len(selected):
        rejected_as_outliers = [
            f"{labels[i]}: 再投影RMSが高いため除外 ({errors[i]:.2f}px)"
            for i in range(len(errors)) if i not in keep
        ]
        obj = [obj[i] for i in keep]
        points = [points[i] for i in keep]
        labels = [labels[i] for i in keep]
        try:
            rms, camera, dist, rvecs, tvecs = cv2.calibrateCamera(
                obj, points, batch.image_size, None, None,
            )
        except cv2.error as exc:
            raise ValueError("外れ値除外後の校正に失敗しました。") from exc
        errors = []
        for o, p, rvec, tvec in zip(obj, points, rvecs, tvecs):
            projected, _ = cv2.projectPoints(o, rvec, tvec, camera, dist)
            diff = projected.reshape(-1, 2) - p.reshape(-1, 2)
            errors.append(float(np.sqrt(np.mean(np.sum(diff ** 2, axis=1)))))
    overlay = next(
        (batch.observations[i].preview_jpeg for i in selected if batch.observations[i].preview_jpeg),
        None,
    )
    rejected = [
        f"{o.label}: {o.issue or '校正から手動除外'}"
        for i, o in enumerate(batch.observations)
        if i not in selected
    ] + rejected_as_outliers
    return CalibrationResult(
        batch.board, batch.image_size, camera,
        np.asarray(dist, np.float64).reshape(5, 1),
        float(rms), errors, labels, batch.attempted, rejected, overlay,
    )


def calibrate_dot_grid(
    sources: ImageSource, board: DotGrid,
    on_progress: Progress | None = None,
    *, min_views: int = 3,
) -> CalibrationResult:
    """Programmatic API: conservative default observations, auto-selected only."""
    batch = inspect_dot_grid_samples(sources, board, on_progress)
    return calibrate_inspected_dot_grid(
        batch, [
            i for i, observation in enumerate(batch.observations)
            if observation.centers is not None and observation.suggested
        ],
        min_views=min_views,
    )

def iter_video_samples(
    path: str | Path, *, first_frame: int = 0,
    last_frame: int | None = None, max_samples: int = 30,
) -> Iterator[tuple[str, np.ndarray]]:
    """Sample frames without holding the entire video in memory.

    OpenCV seek positions are approximate for some AVI codecs. The samples
    are only calibration candidates, not frame-exact measurement results.
    """
    info = read_info(path)
    if info.frame_count <= 0:
        raise ValueError("校正動画の総フレーム数を取得できません。")
    end = (info.frame_count - 1) if last_frame is None else last_frame
    if not (0 <= first_frame <= end < info.frame_count):
        raise ValueError("校正動画の開始・終了フレームを確認してください。")
    if not (1 <= max_samples <= 300):
        raise ValueError("抽出サンプル数は1～300で指定してください。")
    n = min(max_samples, end - first_frame + 1)
    indices = sorted(set(np.rint(np.linspace(first_frame, end, n)).astype(int).tolist()))
    cap = open_capture(path)
    try:
        for index in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = cap.read()
            if ok and frame is not None:
                yield f"{Path(path).name} / 付近フレーム {index}", frame
    finally:
        cap.release()


@dataclass
class CalibrationResult:
    board: DotGrid
    image_size: tuple[int, int]  # width, height
    camera_matrix: np.ndarray
    distortion: np.ndarray
    rms_px: float
    per_view_rmse_px: list[float]
    accepted_labels: list[str]
    attempted: int
    rejected_labels: list[str]
    sample_overlay_png: bytes | None = None

    def as_dict(self) -> dict:
        return {
            "schema": "videolab-dot-calibration-1",
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "opencv_version": cv2.__version__,
            "model": "opencv-pinhole-5-distortion-coefficients",
            "image_size": list(self.image_size),
            "board": {
                "columns": self.board.columns, "rows": self.board.rows,
                "pitch_mm": self.board.pitch_mm,
                "layout": self.board.layout, "dots": self.board.dots,
            },
            "camera_matrix": self.camera_matrix.tolist(),
            "distortion_coefficients": self.distortion.reshape(-1).tolist(),
            "rms_reprojection_error_px": float(self.rms_px),
            "per_view_rmse_px": [float(e) for e in self.per_view_rmse_px],
            "accepted_frames": list(self.accepted_labels),
            "attempted_frames": self.attempted,
            "rejected_frames": list(self.rejected_labels),
        }


def calibration_from_dict(data: dict) -> CalibrationResult:
    """Load a previously exported JSON calibration; reject corrupt params."""
    if data.get("schema") != "videolab-dot-calibration-1":
        raise ValueError("VideoLabのドット校正JSONではありません。")
    board = DotGrid(**data["board"])
    size = tuple(int(v) for v in data["image_size"])
    matrix = np.asarray(data["camera_matrix"], dtype=np.float64)
    distortion = np.asarray(data["distortion_coefficients"], dtype=np.float64).reshape(-1, 1)
    if (len(size) != 2 or min(size) <= 0 or matrix.shape != (3, 3)
            or distortion.shape != (5, 1) or not np.isfinite(matrix).all()
            or not np.isfinite(distortion).all() or matrix[0, 0] <= 0 or matrix[1, 1] <= 0):
        raise ValueError("カメラ行列・ひずみ係数・解像度の情報が不正です。")
    return CalibrationResult(
        board, size, matrix, distortion,
        float(data["rms_reprojection_error_px"]),
        [float(v) for v in data["per_view_rmse_px"]],
        list(data["accepted_frames"]), int(data["attempted_frames"]),
        list(data.get("rejected_frames", [])),
    )


def undistort_output_geometry(
    result: CalibrationResult,
    size: tuple[int, int],
    *,
    alpha: float = 0.0,
    expand_canvas: bool = True,
) -> tuple[np.ndarray, tuple[int, int], tuple[int, int, int, int]]:
    """Choose the undistorted intrinsics/canvas before allocating remap arrays.

    Full-field mode samples the original image's ENTIRE perimeter (not only
    its four corners), undistorts those points, and builds a bounding canvas
    at the original focal-length pixel scale. This retains the rectified
    position of every border point; empty corners can be black.

    Fixed mode preserves the legacy cv2.getOptimalNewCameraMatrix behavior.
    """
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("補正の余白率alphaは0～1で指定してください。")
    if size != result.image_size:
        raise ValueError(
            f"補正対象の解像度{size}が校正時の解像度{result.image_size}と異なります。"
            " 同じ解像度・焦点距離・フォーカスで撮影した画像を使用してください。"
        )
    width, height = size
    if width < 2 or height < 2:
        raise ValueError("画像の幅・高さは2px以上必要です。")
    if not expand_canvas:
        optimal, roi = cv2.getOptimalNewCameraMatrix(
            result.camera_matrix, result.distortion, size, alpha, size,
        )
        return optimal, size, roi

    # A corner-only bounding rectangle is insufficient for tangential
    # distortion: extrema can lie along an image edge.
    samples = max(65, min(1025, max(width, height) // 8))
    xx = np.linspace(0.0, width - 1.0, samples, dtype=np.float64)
    yy = np.linspace(0.0, height - 1.0, samples, dtype=np.float64)
    boundary = np.concatenate([
        np.column_stack((xx, np.zeros_like(xx))),
        np.column_stack((xx, np.full_like(xx, height - 1.0))),
        np.column_stack((np.zeros_like(yy), yy)),
        np.column_stack((np.full_like(yy, width - 1.0), yy)),
    ]).reshape(-1, 1, 2)
    normalized = cv2.undistortPoints(
        boundary, result.camera_matrix, result.distortion,
    ).reshape(-1, 2)
    if not np.isfinite(normalized).all():
        raise ValueError("補正後の座標が不正です。カメラ校正を見直してください。")
    fx = float(result.camera_matrix[0, 0])
    fy = float(result.camera_matrix[1, 1])
    if not (math.isfinite(fx) and math.isfinite(fy) and fx > 0 and fy > 0):
        raise ValueError("カメラ内部パラメータが不正です。")

    positions = normalized * np.array([fx, fy], dtype=np.float64)
    minimum = positions.min(axis=0)
    maximum = positions.max(axis=0)
    span_x, span_y = maximum - minimum
    if not (np.isfinite([span_x, span_y]).all() and span_x >= 0 and span_y >= 0):
        raise ValueError("補正後の画角を推定できません。")

    # Keep the source angular sampling (fx/fy) and add a 2px safety margin.
    # Even dimensions work directly with yuv420p MP4 without extra padding.
    padding = 2
    out_width = max(width, math.ceil(float(span_x) + 1 + 2 * padding))
    out_height = max(height, math.ceil(float(span_y) + 1 + 2 * padding))
    out_width += out_width % 2
    out_height += out_height % 2
    if (out_width > width * 4 or out_height > height * 4
            or out_width * out_height > 80_000_000):
        raise ValueError(
            f"補正後の必要解像度が{out_width}×{out_height}と大きすぎます。"
            "ドット検出や校正係数を見直してください。自動的には画像を切り詰めません。"
        )
    optimal = result.camera_matrix.copy().astype(np.float64)
    optimal[0, 0], optimal[1, 1] = fx, fy
    optimal[0, 1] = 0.0
    optimal[0, 2] = (out_width - 1 - span_x) / 2 - minimum[0]
    optimal[1, 2] = (out_height - 1 - span_y) / 2 - minimum[1]
    optimal[2, :] = (0.0, 0.0, 1.0)
    return optimal, (out_width, out_height), (0, 0, out_width, out_height)


def undistort_maps(
    result: CalibrationResult, size: tuple[int, int], *,
    alpha: float = 0.0, expand_canvas: bool = True,
):
    optimal, output_size, roi = undistort_output_geometry(
        result, size, alpha=alpha, expand_canvas=expand_canvas,
    )
    map_x, map_y = cv2.initUndistortRectifyMap(
        result.camera_matrix, result.distortion, None, optimal,
        output_size, cv2.CV_32FC1,
    )
    return map_x, map_y, roi


def undistort_image(
    image: np.ndarray, result: CalibrationResult, *,
    alpha: float = 0.0, expand_canvas: bool = True,
) -> np.ndarray:
    size = (image.shape[1], image.shape[0])
    map_x, map_y, _ = undistort_maps(
        result, size, alpha=alpha, expand_canvas=expand_canvas,
    )
    return cv2.remap(
        image, map_x, map_y, cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
    )


def read_image(path: str | Path) -> np.ndarray:
    # imdecode + fromfile handles Japanese filenames on Windows.
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"画像を読み込めません: {path}")
    return image


def write_png(path: str | Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise RuntimeError("PNG画像のエンコードに失敗しました。")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.asarray(encoded).tofile(str(path))


def undistort_video(
    source: str | Path, destination: str | Path, result: CalibrationResult,
    *, alpha: float = 0.0, expand_canvas: bool = True,
    crf: int = 18, preset: str = "veryfast",
    on_progress: Progress | None = None,
) -> int:
    """Stream OpenCV undistortion to FFmpeg H.264 MP4, one frame at a time."""
    if isinstance(crf, bool) or not isinstance(crf, int) or not (0 <= crf <= 51):
        raise ValueError("CRFは0～51の整数にしてください。")
    if preset not in {"ultrafast", "veryfast", "medium"}:
        raise ValueError("エンコード速度の指定が不正です。")
    src, dst = Path(source), Path(destination)
    if src.resolve() == dst.resolve():
        raise ValueError("補正元動画と出力動画は別のパスにしてください。")
    info = read_info(src)
    size = (info.width, info.height)
    mx, my, _ = undistort_maps(
        result, size, alpha=alpha, expand_canvas=expand_canvas,
    )
    output_height, output_width = mx.shape
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        raise ValueError("出力ファイルが既に存在します。上書きせず別名を指定してください。")
    rate = Fraction(str(info.fps)).limit_denominator(1_000_000)
    fps = f"{rate.numerator}/{rate.denominator}"
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error",
        "-nostats", "-n",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s:v", f"{output_width}x{output_height}",
        "-r", fps, "-i", "pipe:0", "-an",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-preset", preset, "-crf", str(crf),
        "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst),
    ]
    cap = open_capture(src)
    count = 0
    try:
        with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as errors:
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                  stderr=errors) as proc:
                assert proc.stdin is not None
                try:
                    while True:
                        ok, frame = cap.read()
                        if not ok:
                            break
                        corrected = cv2.remap(frame, mx, my, cv2.INTER_LINEAR,
                                              borderMode=cv2.BORDER_CONSTANT)
                        proc.stdin.write(np.ascontiguousarray(corrected).tobytes())
                        count += 1
                        if on_progress and (count % 5 == 0 or count == info.frame_count):
                            on_progress(count, info.frame_count)
                finally:
                    proc.stdin.close()
                rc = proc.wait()
            if rc:
                errors.seek(0)
                raise RuntimeError("ひずみ補正動画のエンコードに失敗: " + errors.read()[-1000:])
        actual = read_info(dst)
        if (actual.frame_count != count or abs(actual.fps / info.fps - 1) > 0.0001
                or actual.width != output_width or actual.height != output_height):
            raise RuntimeError(
                f"出力動画のフレーム数・FPS・解像度が不一致です"
                f"（枚数 {count}→{actual.frame_count}, "
                f"サイズ {output_width}x{output_height}→{actual.width}x{actual.height}）。"
            )
        if on_progress:
            on_progress(count, count)
        return count
    except Exception:
        dst.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
