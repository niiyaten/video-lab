"""Streamlit dot-grid lens calibration and image/video undistortion tab."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import streamlit as st

from .lens_calibration import (
    CalibrationResult, DotGrid, calibrate_dot_grid, calibration_from_dict,
    iter_video_samples, read_image, undistort_image, undistort_output_geometry,
    undistort_video,
)
from .progress_ui import JobProgress
from .video_io import read_info

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
MAX_BROWSER_DOWNLOAD = 128 * 1024 * 1024


def _uploaded_images(files) -> Iterator[tuple[str, np.ndarray]]:
    for item in files:
        frame = cv2.imdecode(np.frombuffer(item.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"画像のデコードに失敗: {item.name}")
        yield item.name, frame


def _folder_images(path: Path) -> Iterator[tuple[str, np.ndarray]]:
    paths = sorted(p for p in path.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    if not paths:
        raise ValueError("指定フォルダに読み込める画像がありません。")
    if len(paths) > 300:
        raise ValueError("画像枚数が300枚を超えています。適切な撮影姿勢を300枚以内に絞ってください。")
    for image_path in paths:
        yield image_path.name, read_image(image_path)


def _absolute_path(text: str, *, require_existing: bool = True) -> Path:
    path = Path(text.strip().strip('"')).expanduser()
    if not path.is_absolute():
        raise ValueError("Windowsの絶対パスで指定してください。")
    if require_existing and not path.is_file():
        raise ValueError(f"ファイルが見つかりません: {path}")
    return path


def _load_target_image(uploaded, filename: str) -> tuple[str, np.ndarray]:
    if uploaded is not None:
        frame = cv2.imdecode(np.frombuffer(uploaded.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError("アップロードされた画像を読み込めません。")
        return uploaded.name, frame
    path = _absolute_path(filename)
    return path.name, read_image(path)


def render_lens_calibration_tab(source_path: Path | None, video_info, workdir: Path) -> None:
    """Work without a globally loaded video (calibration stills are sufficient)."""
    st.subheader("ドットボードによるレンズひずみ校正・補正")
    st.write(
        "円形ドットのキャリブレーションボードを複数の角度・位置から撮影して、"
        "カメラ行列とひずみ係数を推定します。補正後の画像（PNG）・動画（MP4）を出力します。"
    )
    st.warning(
        "**1枚の写真や、固定したボードの同じ見え方だけでは正確な校正は困難です。** "
        "異なる姿勢を最低3枚、推奨10〜20枚撮影してください。"
        "レンズの焦点距離・フォーカス・解像度は校正時と補正時で変えないでください。"
    )
    st.markdown("#### 1. ドットボードの設定")
    a, b, c = st.columns(3)
    cols = int(a.number_input("横方向のドット数", 3, 50, 7, 1, key="lens_cols"))
    rows = int(b.number_input("縦方向のドット数", 3, 50, 5, 1, key="lens_rows"))
    pitch = float(c.number_input("ドットの基準ピッチ（mm）", min_value=0.001, value=10.0,
                                 step=1.0, format="%.3f", key="lens_pitch"))
    d, e = st.columns(2)
    layout_ui = d.selectbox("配置", ["対称（格子状）", "非対称（交互に横ずれ）"], key="lens_layout")
    polarity_ui = e.selectbox("ドットの色", ["黒いドット・明るい背景", "白いドット・暗い背景"], key="lens_polarity")
    layout = "symmetric" if layout_ui.startswith("対称") else "asymmetric"
    dots = "dark" if polarity_ui.startswith("黒") else "light"
    st.caption(
        "ドット数は**内側の点だけではなく、ボード上のドット中心の総数**です。"
        "対称格子では横・縦とも基準ピッチです。"
        "非対称格子はOpenCV方式で、同一行の横間隔が基準ピッチの2倍、交互の行が横に1ピッチずれます。"
    )
    try:
        board = DotGrid(cols, rows, pitch, layout, dots)
    except ValueError as exc:
        st.error(str(exc))
        return

    st.markdown("#### 2. 校正用の撮影データ")
    input_mode = st.radio("校正元", ["ドットボードの動画", "ドットボードの複数画像"],
                          horizontal=True, key="lens_calibration_source")
    inputs = None
    expected_samples = 0
    if input_mode == "ドットボードの動画":
        video_mode = st.radio("校正用動画の指定", ["上部で読み込んだ動画", "別動画の絶対パス"],
                              horizontal=True, key="lens_calibration_video_mode")
        if video_mode == "上部で読み込んだ動画":
            cal_video = source_path
        else:
            text = st.text_input("校正ボードを撮影した動画の絶対パス", key="lens_cal_video_path",
                                 placeholder=r"D:\Videos\dot_board.avi")
            cal_video = Path(text.strip().strip('"')).expanduser() if text.strip() else None
        if cal_video is None:
            st.info("画面上部から校正動画を読み込むか、別動画のパスを指定してください。")
        elif not cal_video.is_file():
            st.warning("校正用動画が見つかりません。")
        else:
            try:
                meta = read_info(cal_video)
                st.caption(f"校正用動画：{meta.width}×{meta.height} / {meta.fps:g} FPS / {meta.frame_count:,}フレーム")
                if meta.frame_count <= 0:
                    st.warning("フレーム数不明の動画は現在サンプリングできません。")
                else:
                    f0, f1, f2 = st.columns(3)
                    start = int(f0.number_input("校正範囲の開始フレーム", 0, meta.frame_count - 1,
                                                0, 1, key="lens_cal_start"))
                    stop = int(f1.number_input("校正範囲の最終フレーム（含む）", start,
                                               meta.frame_count - 1, meta.frame_count - 1, 1,
                                               key="lens_cal_stop"))
                    sample_count = int(f2.number_input("検出候補フレーム数", 3, 300, 30, 1,
                                                        key="lens_cal_samples"))
                    expected_samples = min(sample_count, stop - start + 1)
                    inputs = ("video", cal_video, start, stop, sample_count)
            except (ValueError, RuntimeError) as exc:
                st.error(f"校正用動画を開けません: {exc}")
    else:
        images_mode = st.radio("画像の入力方法", ["複数ファイルを選択", "PC上の画像フォルダ"],
                               horizontal=True, key="lens_cal_image_mode")
        if images_mode == "複数ファイルを選択":
            uploads = st.file_uploader("異なる姿勢のボード画像を複数選択", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
                                       accept_multiple_files=True, key="lens_cal_images")
            expected_samples = len(uploads)
            if uploads:
                inputs = ("uploads", uploads)
        else:
            folder_text = st.text_input("画像が入ったフォルダの絶対パス", key="lens_cal_folder",
                                        placeholder=r"D:\Calibration\dot_images")
            folder = Path(folder_text.strip().strip('"')).expanduser() if folder_text.strip() else None
            if folder and folder.is_dir():
                count = sum(1 for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
                st.caption(f"画像：{count}枚（300枚以内）")
                expected_samples = count
                inputs = ("folder", folder)
            elif folder:
                st.warning("指定フォルダが見つかりません。")

    if st.button("ドットを検出してカメラを校正", type="primary", key="lens_calibrate", disabled=inputs is None):
        progress = JobProgress("ドット検出・カメラ校正", unit="画像")
        try:
            assert inputs is not None
            if inputs[0] == "video":
                frames = iter_video_samples(inputs[1], first_frame=inputs[2],
                                            last_frame=inputs[3], max_samples=inputs[4])
            elif inputs[0] == "uploads":
                frames = _uploaded_images(inputs[1])
            else:
                frames = _folder_images(inputs[1])
            model = calibrate_dot_grid(
                frames, board,
                on_progress=lambda done, _: progress.update(done, expected_samples,
                                                              stage="ドット中心を検出中"),
            )
            progress.finish(f"{len(model.accepted_labels)}姿勢を採用")
            st.session_state["lens_model"] = model
            st.session_state.pop("lens_png", None)
            st.session_state.pop("lens_video_path", None)
            st.session_state.pop("lens_video_preview", None)
            st.success("カメラ校正が完了しました。")
        except Exception as exc:
            progress.fail()
            st.error(f"校正に失敗: {exc}")

    with st.expander("保存済みの校正パラメータを読み込む（JSON）"):
        json_file = st.file_uploader("以前のVideoLab校正JSON", type=["json"], key="lens_json_upload")
        if st.button("JSONを読み込んで補正に使用", disabled=json_file is None, key="lens_load_json"):
            try:
                assert json_file is not None
                if len(json_file.getvalue()) > 1_000_000:
                    raise ValueError("JSONファイルは1MB以下にしてください。")
                model = calibration_from_dict(json.loads(json_file.getvalue().decode("utf-8-sig")))
                st.session_state["lens_model"] = model
                st.session_state.pop("lens_png", None)
                st.session_state.pop("lens_video_path", None)
                st.session_state.pop("lens_video_preview", None)
                st.success("校正パラメータを読み込みました。")
            except (ValueError, KeyError, TypeError, UnicodeDecodeError) as exc:
                st.error(f"パラメータの読込失敗: {exc}")

    model: CalibrationResult | None = st.session_state.get("lens_model")
    if model is None:
        st.info("校正が完了すると、レンズひずみ補正と保存の操作が可能になります。")
        return
    st.markdown("#### 3. 校正結果")
    c0, c1, c2 = st.columns(3)
    c0.metric("検出・採用した姿勢数", f"{len(model.accepted_labels)} / {model.attempted}")
    c1.metric("再投影RMS", f"{model.rms_px:.3f} px")
    c2.metric("校正画像の解像度", f"{model.image_size[0]}×{model.image_size[1]}")
    st.caption("RMSは検出ドット中心とモデル投影位置の平均的な差（px）です。"
               "小さい値だけで校正の精度を保証するものではありません。視野全体を異なる角度で撮影してください。")
    st.dataframe([
        {"パラメータ": k, "値": float(v)} for k, v in zip(
            ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2", "k3"],
            [model.camera_matrix[0, 0], model.camera_matrix[1, 1],
             model.camera_matrix[0, 2], model.camera_matrix[1, 2],
             *model.distortion.reshape(-1)],
        )
    ], use_container_width=True, hide_index=True)
    if model.sample_overlay_png is not None:
        st.image(model.sample_overlay_png, caption="検出したドット中心（最初の採用画像）", use_container_width=True)
    if model.rejected_labels:
        with st.expander(f"検出できなかった・重複した画像（{len(model.rejected_labels)}件）"):
            st.write("\n".join(model.rejected_labels))
    if model.accepted_labels:
        with st.expander("採用したフレームの誤差一覧"):
            st.dataframe([
                {"撮影画像／フレーム": label, "再投影誤差 [px]": round(error, 4)}
                for label, error in zip(model.accepted_labels, model.per_view_rmse_px)
            ], hide_index=True, use_container_width=True)
    json_bytes = json.dumps(model.as_dict(), ensure_ascii=False, indent=2).encode("utf-8")
    st.download_button("校正パラメータをJSONで保存", data=json_bytes,
                       file_name="videolab_dot_calibration.json", mime="application/json",
                       key="lens_download_json")

    st.markdown("#### 4. 補正したい画像・動画を選んで出力")
    st.caption("元画像・元動画を変更せず、新しいファイルを作ります。校正時と同じ画角・解像度で撮影してください。")
    canvas_choice = st.radio(
        "補正後の出力範囲",
        ["全体像を保持（解像度を自動拡張・推奨）", "元の解像度に固定（周辺が欠ける場合あり）"],
        horizontal=True, index=0, key="lens_canvas_choice",
    )
    expand_canvas = canvas_choice.startswith("全体像")
    alpha = 0.0
    if not expand_canvas:
        alpha = float(st.slider(
            "固定解像度時の画角（0：周辺をカット、1：黒い余白を増やして広く表示）",
            0.0, 1.0, 1.0, 0.05, key="lens_alpha",
        ))
    st.caption(
        "自動拡張では、元画像の四辺全体を補正座標に変換して必要なキャンバスサイズを算出し、"
        "周辺を切り落とさずに出力します。画像の外側や四隅に黒い余白ができることがあります。"
        "元の画素を追加生成する処理ではありません。"
    )
    try:
        _, predicted_size, _ = undistort_output_geometry(
            model, model.image_size, alpha=alpha, expand_canvas=expand_canvas,
        )
        st.info(
            f"出力予定解像度：**{model.image_size[0]}×{model.image_size[1]} px**"
            f" → **{predicted_size[0]}×{predicted_size[1]} px**"
        )
    except ValueError as exc:
        st.error(f"出力画像サイズを求められません: {exc}")
        return
    output_type = st.radio("補正対象", ["画像→補正PNG", "動画→補正MP4"],
                           horizontal=True, key="lens_output_type")
    if output_type == "画像→補正PNG":
        input_kind = st.radio("補正画像の指定方法", ["画像をアップロード", "PC上の画像パス"],
                              horizontal=True, key="lens_output_image_mode")
        upload = st.file_uploader("補正したい画像", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"],
                                  key="lens_target_image") if input_kind == "画像をアップロード" else None
        image_text = st.text_input("補正したい画像の絶対パス", key="lens_target_image_path") if input_kind != "画像をアップロード" else ""
        if st.button("レンズひずみを補正してPNGを作成", disabled=(upload is None and not image_text.strip()),
                     type="primary", key="lens_undistort_png"):
            try:
                name, frame = _load_target_image(upload, image_text)
                corrected = undistort_image(
                    frame, model, alpha=alpha, expand_canvas=expand_canvas,
                )
                ok, png = cv2.imencode(".png", corrected)
                if not ok:
                    raise RuntimeError("補正画像をPNGに変換できません。")
                st.session_state["lens_png"] = bytes(png)
                st.session_state["lens_png_name"] = Path(name).stem + "_undistorted.png"
                st.session_state["lens_png_settings"] = (expand_canvas, alpha)
                st.session_state["lens_preview_before"] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                st.session_state["lens_preview"] = cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB)
                st.success("画像の補正が完了しました。")
            except Exception as exc:
                st.error(f"補正失敗: {exc}")
        if (st.session_state.get("lens_png")
                and st.session_state.get("lens_png_settings") == (expand_canvas, alpha)):
            before_col, after_col = st.columns(2)
            before_col.image(st.session_state["lens_preview_before"], caption="元画像", use_container_width=True)
            after_col.image(st.session_state["lens_preview"], caption="レンズひずみ補正後", use_container_width=True)
            st.download_button("補正PNGをダウンロード", data=st.session_state["lens_png"],
                               file_name=st.session_state["lens_png_name"], mime="image/png",
                               key="lens_png_download")
    else:
        video_mode = st.radio("補正動画の指定", ["上部で読み込んだ動画", "別動画の絶対パス"],
                              horizontal=True, key="lens_target_video_mode")
        if video_mode == "上部で読み込んだ動画":
            target_video = source_path
        else:
            input_text = st.text_input("補正したい動画の絶対パス", key="lens_target_video_path",
                                       placeholder=r"D:\Videos\measurement.avi")
            target_video = Path(input_text.strip().strip('"')).expanduser() if input_text.strip() else None
        a, b = st.columns(2)
        crf = int(a.slider("補正動画の画質（CRF）", 0, 51, 18, 1, key="lens_video_crf"))
        preset = b.selectbox("エンコード速度", ["ultrafast", "veryfast", "medium"],
                             index=1, key="lens_video_preset")
        default_filename = ((target_video.stem if target_video is not None else "video") + "_undistorted.mp4")
        output_text = st.text_input("補正MP4の保存先（Streamlit実行PCの絶対パス）",
                                    value=str(Path.home() / "Downloads" / default_filename),
                                    key="lens_target_video_out")
        st.caption("動画はフレームごとに補正してH.264 MP4に再エンコードします。音声は出力しません。"
                   "大容量動画はブラウザにアップロードせず、絶対パスを使用してください。")
        if st.button("先頭フレームで補正前後をプレビュー", key="lens_video_show_preview",
                     disabled=target_video is None or not target_video.is_file()):
            cap = None
            try:
                assert target_video is not None
                cap = cv2.VideoCapture(str(target_video))
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("動画の先頭フレームを読み込めません。")
                corrected = undistort_image(
                    frame, model, alpha=alpha, expand_canvas=expand_canvas,
                )
                st.session_state["lens_video_preview"] = (
                    str(target_video), alpha, expand_canvas,
                    cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
                    cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB),
                )
            except Exception as exc:
                st.error(f"プレビューを作成できません: {exc}")
            finally:
                if cap is not None:
                    cap.release()
        video_preview = st.session_state.get("lens_video_preview")
        if video_preview is not None and target_video is not None and video_preview[:3] == (str(target_video), alpha, expand_canvas):
            before_col, after_col = st.columns(2)
            before_col.image(video_preview[3], caption="元動画の先頭フレーム", use_container_width=True)
            after_col.image(video_preview[4], caption="補正後の先頭フレーム", use_container_width=True)
        if st.button("補正済みMP4を書き出す", type="primary", key="lens_undistort_video",
                     disabled=target_video is None or not target_video.is_file()):
            progress = JobProgress("レンズひずみ補正動画")
            try:
                assert target_video is not None
                destination = _absolute_path(output_text, require_existing=False)
                if destination.suffix.lower() != ".mp4":
                    raise ValueError("保存先の拡張子は.mp4にしてください。")
                if not destination.parent.is_dir():
                    raise ValueError("保存先フォルダが存在しません。")
                count = undistort_video(
                    target_video, destination, model,
                    alpha=alpha, expand_canvas=expand_canvas,
                    crf=crf, preset=preset,
                    on_progress=progress.update,
                )
                progress.finish(f"{count:,}フレーム出力")
                st.session_state["lens_video_path"] = str(destination)
                st.success(
                    f"補正済み動画を保存しました: {destination}"
                    f"（{predicted_size[0]}×{predicted_size[1]} px）"
                )
            except Exception as exc:
                progress.fail()
                st.error(f"動画補正失敗: {exc}")
        saved = st.session_state.get("lens_video_path")
        if saved and Path(saved).is_file():
            size = Path(saved).stat().st_size
            st.caption(f"保存済みMP4：{saved}（{size / 1024**2:.1f} MiB）")
            if size <= MAX_BROWSER_DOWNLOAD:
                st.download_button("補正MP4をブラウザからダウンロード", data=Path(saved).read_bytes(),
                                   file_name=Path(saved).name, mime="video/mp4",
                                   key="lens_video_download")
            else:
                st.info("128 MiBを超えるためブラウザDLは省略しました。保存先のMP4をご利用ください。")
