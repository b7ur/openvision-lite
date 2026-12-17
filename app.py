"""OpenVision-Lite: Zero-code Industrial Vision Unsupervised Inspection MVP.

Gradio Web UI with 3 tabs:
1. Unsupervised Model Training (Good-only images)
2. Production-Line Inference & Heatmap Localization (Upload / Mock Camera + PLC + NG archival)
3. PLC TCP/IP Communication Configuration & Testing
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path
from typing import Any, Generator, Optional

import cv2
import gradio as gr
import numpy as np

from core.camera import MockFolderCamera
from core.engine import VisionEngine, get_device_info, list_saved_models
from core.plc_comm import TCPPlcClient
from scripts.gen_mock_data import generate_dataset

PROJECT_ROOT = Path(__file__).resolve().parent
WORKSPACE_DIR = PROJECT_ROOT / "workspace"
DEFAULT_DATASET_DIR = WORKSPACE_DIR / "datasets" / "demo_part"
DEFAULT_MOCK_CAM_DIR = DEFAULT_DATASET_DIR / "test"
MODELS_DIR = WORKSPACE_DIR / "models"
RESULTS_DIR = WORKSPACE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Global stateful services for the single-station MVP
engine = VisionEngine(models_root=MODELS_DIR)
plc_client = TCPPlcClient(host="127.0.0.1", port=9000, timeout=2.0)
mock_camera: Optional[MockFolderCamera] = None
mock_camera_dir: str = ""


def _resolve_path(path_str: str) -> Path:
    p = Path(path_str.strip())
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def _get_model_choices() -> tuple[list[str], Optional[str]]:
    models = list_saved_models(MODELS_DIR)
    choices = [m["model_id"] for m in models]
    active = engine.active_model_id
    if active in choices:
        return choices, active
    return choices, (choices[0] if choices else None)


def _render_result_banner(
    is_ok: Optional[bool],
    score: Optional[float] = None,
    raw_score: Optional[float] = None,
    latency_ms: Optional[float] = None,
    model_id: str = "",
    source_name: str = "",
    plc_msg: str = "",
    saved_path: str = "",
    error_msg: str = "",
) -> str:
    if error_msg:
        return f"""
        <div style="padding:18px;border-radius:10px;background:#fff1f2;border:2px solid #e11d48;color:#9f1239;">
            <div style="font-size:22px;font-weight:700;">检测异常</div>
            <div style="margin-top:6px;font-size:14px;">{error_msg}</div>
        </div>
        """
    if is_ok is None:
        return """
        <div style="padding:18px;border-radius:10px;background:#f8fafc;border:1px solid #cbd5e1;color:#475569;text-align:center;">
            <div style="font-size:20px;font-weight:600;">等待检测</div>
            <div style="margin-top:4px;font-size:13px;">请上传测试图或点击“从模拟相机抓拍并检测”</div>
        </div>
        """

    bg = "#ecfdf5" if is_ok else "#fef2f2"
    border = "#10b981" if is_ok else "#ef4444"
    color = "#065f46" if is_ok else "#991b1b"
    verdict = "OK（良品）" if is_ok else "NG（缺陷）"

    extras = []
    if source_name:
        extras.append(f"来源: <code>{source_name}</code>")
    if plc_msg:
        extras.append(f"PLC: {plc_msg}")
    if saved_path:
        extras.append(f"NG 留存: <code>{saved_path}</code>")
    extra_html = "<br/>".join(extras)

    return f"""
    <div style="padding:18px 22px;border-radius:12px;background:{bg};border:2px solid {border};color:{color};">
        <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:12px;">
            <span style="font-size:34px;font-weight:800;letter-spacing:1px;">{verdict}</span>
            <span style="font-size:16px;font-weight:600;">
                异常分数: {score:.4f} &nbsp;|&nbsp; 原始分: {raw_score:.3f} &nbsp;|&nbsp; 耗时: {latency_ms:.1f} ms &nbsp;|&nbsp; 模型: {model_id}
            </span>
        </div>
        {f'<div style="margin-top:10px;font-size:13px;line-height:1.6;">{extra_html}</div>' if extra_html else ''}
    </div>
    """


def _save_ng_artifact(
    orig_rgb: np.ndarray,
    heatmap_rgb: np.ndarray,
    result: dict[str, Any],
    source_name: str,
) -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    out_dir = RESULTS_DIR / datetime.datetime.now().strftime("%Y%m%d")
    out_dir.mkdir(parents=True, exist_ok=True)

    stem = f"NG_{ts}_{result['model_id']}_s{result['score']:.3f}"
    concat_rgb = np.hstack([orig_rgb, heatmap_rgb])
    img_path = out_dir / f"{stem}.png"
    cv2.imwrite(str(img_path), cv2.cvtColor(concat_rgb, cv2.COLOR_RGB2BGR))

    meta_path = out_dir / f"{stem}.json"
    meta_path.write_text(
        json.dumps(
            {
                "timestamp": ts,
                "verdict": "NG",
                "score": result["score"],
                "raw_score": result["raw_score"],
                "latency_ms": result["latency_ms"],
                "model_id": result["model_id"],
                "source": source_name,
                "image": img_path.name,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return str(img_path.relative_to(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Tab 1 Handlers: Training
# ---------------------------------------------------------------------------
def handle_generate_demo_data() -> str:
    counts = generate_dataset(DEFAULT_DATASET_DIR)
    return (
        f"已生成模拟汽配金属垫片数据集：{DEFAULT_DATASET_DIR}\n"
        f"- train/good: {counts['train_good']} 张\n"
        f"- test/good: {counts['test_good']} 张\n"
        f"- test/defect: {counts['test_defect']} 张"
    )


def handle_train(
    data_dir_str: str,
    part_name: str,
    model_name: str,
) -> Generator[tuple[str, Any], None, None]:
    logs: list[str] = []

    def append_log(msg: str) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        logs.append(f"[{ts}] {msg}")

    if not data_dir_str or not data_dir_str.strip():
        choices, active = _get_model_choices()
        yield "请填写良品图文件夹路径。", gr.update(choices=choices, value=active)
        return

    data_path = _resolve_path(data_dir_str)
    append_log(f"开始无监督训练任务 -> 路径: {data_path} | 模型: {model_name}")
    choices, active = _get_model_choices()
    yield "\n".join(logs), gr.update(choices=choices, value=active)

    try:
        meta = engine.train(
            data_dir=data_path,
            model_name=model_name,
            save_dir=MODELS_DIR,
            part_name=part_name,
            progress_cb=append_log,
        )
        append_log(
            f"模型已保存至: {meta['model_dir']}，可切换至“产线推理与测试”标签页立即验证。"
        )
        choices, active = _get_model_choices()
        yield "\n".join(logs), gr.update(choices=choices, value=meta["model_id"])
    except Exception as exc:
        append_log(f"[ERROR] 训练失败: {exc}")
        choices, active = _get_model_choices()
        yield "\n".join(logs), gr.update(choices=choices, value=active)


# ---------------------------------------------------------------------------
# Tab 2 Handlers: Inference
# ---------------------------------------------------------------------------
def handle_refresh_models() -> Any:
    choices, active = _get_model_choices()
    return gr.update(choices=choices, value=active)


def _run_inference_on_rgb(
    rgb_img: Optional[np.ndarray],
    selected_model: Optional[str],
    threshold: float,
    enable_plc: bool,
    save_ng: bool,
    source_name: str = "手动上传",
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    if rgb_img is None:
        return None, None, _render_result_banner(None, error_msg="请先上传图像或使用模拟相机抓拍。")

    try:
        if selected_model and selected_model != engine.active_model_id:
            engine.load_model(selected_model)

        res = engine.predict(rgb_img, threshold=threshold)
        plc_msg = "未启用"
        if enable_plc:
            plc_status = plc_client.send_result(is_ok=res["is_ok"], score=res["score"])
            plc_msg = plc_status.message

        saved_rel = ""
        if save_ng and not res["is_ok"]:
            saved_rel = _save_ng_artifact(rgb_img, res["heatmap_img"], res, source_name)

        banner = _render_result_banner(
            is_ok=res["is_ok"],
            score=res["score"],
            raw_score=res["raw_score"],
            latency_ms=res["latency_ms"],
            model_id=res["model_id"],
            source_name=source_name,
            plc_msg=plc_msg,
            saved_path=saved_rel,
        )
        return rgb_img, res["heatmap_img"], banner
    except Exception as exc:
        return rgb_img, None, _render_result_banner(None, error_msg=str(exc))


def handle_infer_uploaded(
    rgb_img: Optional[np.ndarray],
    selected_model: Optional[str],
    threshold: float,
    enable_plc: bool,
    save_ng: bool,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], str]:
    return _run_inference_on_rgb(
        rgb_img=rgb_img,
        selected_model=selected_model,
        threshold=threshold,
        enable_plc=enable_plc,
        save_ng=save_ng,
        source_name="手动上传图像",
    )


def handle_grab_and_infer(
    cam_folder_str: str,
    selected_model: Optional[str],
    threshold: float,
    enable_plc: bool,
    save_ng: bool,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[np.ndarray], str]:
    global mock_camera, mock_camera_dir
    folder = _resolve_path(cam_folder_str)
    folder_key = str(folder)

    if mock_camera is None or mock_camera_dir != folder_key:
        if mock_camera is not None:
            mock_camera.disconnect()
        mock_camera = MockFolderCamera(folder, recursive=True)
        mock_camera.connect()
        mock_camera_dir = folder_key

    try:
        frame_rgb, frame_path = mock_camera.grab_frame()
        rel_src = (
            str(Path(frame_path).relative_to(PROJECT_ROOT))
            if Path(frame_path).is_relative_to(PROJECT_ROOT)
            else frame_path
        )
    except Exception as exc:
        return None, None, None, _render_result_banner(None, error_msg=f"模拟相机抓拍失败: {exc}")

    orig, heatmap, banner = _run_inference_on_rgb(
        rgb_img=frame_rgb,
        selected_model=selected_model,
        threshold=threshold,
        enable_plc=enable_plc,
        save_ng=save_ng,
        source_name=f"模拟相机 ({rel_src})",
    )
    return frame_rgb, orig, heatmap, banner


# ---------------------------------------------------------------------------
# Tab 3 Handlers: PLC Config
# ---------------------------------------------------------------------------
def handle_save_plc_config(host: str, port: float, timeout: float) -> str:
    plc_client.update_config(host=host, port=int(port), timeout=float(timeout))
    return f"已更新 PLC 配置 -> {plc_client.host}:{plc_client.port} (超时 {plc_client.timeout:.1f}s)"


def handle_test_plc(host: str, port: float, timeout: float, send_ok: bool) -> str:
    plc_client.update_config(host=host, port=int(port), timeout=float(timeout))
    score = 0.12 if send_ok else 0.89
    status = plc_client.send_result(is_ok=send_ok, score=score)
    prefix = "[成功]" if status.success else "[失败]"
    return f"{prefix} {status.message}"


# ---------------------------------------------------------------------------
# Build Gradio UI
# ---------------------------------------------------------------------------
def build_app() -> gr.Blocks:
    dev = get_device_info()
    init_choices, init_active = _get_model_choices()

    with gr.Blocks(title="OpenVision-Lite 工业视觉无监督质检") as demo:
        gr.Markdown(
            f"""
            # OpenVision-Lite 工业视觉无监督质检平台（MVP）
            面向汽配表面缺陷检测的开源零代码工具（Apache 2.0 / MIT 依赖） | 当前计算设备：**{dev['device_name']}** (`{dev['device']}`)
            """
        )

        with gr.Tabs():
            # ==================== Tab 1: Training ====================
            with gr.Tab("1. 模型训练（无监督）"):
                gr.Markdown(
                    "仅需提供**良品图像**目录即可完成训练（自动识别 `train/good/`、`good/` 或目录内图片），无需 NG 缺陷样本。"
                )
                with gr.Row():
                    with gr.Column(scale=2):
                        train_data_dir = gr.Textbox(
                            label="良品图文件夹路径",
                            value="workspace/datasets/demo_part",
                            placeholder="例如: workspace/datasets/demo_part 或任意良品图目录",
                        )
                        with gr.Row():
                            train_part_name = gr.Textbox(
                                label="工件/模型标识（可选）",
                                value="",
                                placeholder="留空自动使用数据集目录名，如 demo_part",
                            )
                            train_model_name = gr.Radio(
                                label="无监督检测算法",
                                choices=["Padim", "PatchCore"],
                                value="Padim",
                            )
                        with gr.Row():
                            btn_train = gr.Button("一键开始训练", variant="primary")
                            btn_gen_demo = gr.Button("重新生成模拟汽配数据集")
                    with gr.Column(scale=3):
                        train_log = gr.Textbox(
                            label="训练日志与状态",
                            lines=12,
                            interactive=False,
                            placeholder="点击“一键开始训练”查看实时进度与耗时...",
                        )

            # ==================== Tab 2: Inference ====================
            with gr.Tab("2. 产线推理与测试"):
                with gr.Row():
                    infer_model_dd = gr.Dropdown(
                        label="选择已训练模型",
                        choices=init_choices,
                        value=init_active,
                        scale=3,
                    )
                    btn_refresh_models = gr.Button("刷新模型列表", scale=1)
                    infer_threshold = gr.Slider(
                        label="异常判定阈值（分数 >= 阈值判为 NG）",
                        minimum=0.0,
                        maximum=1.0,
                        step=0.01,
                        value=0.50,
                        scale=3,
                    )

                with gr.Row():
                    infer_enable_plc = gr.Checkbox(label="联动 PLC 发送 OK/NG 信号", value=False)
                    infer_save_ng = gr.Checkbox(label="自动留存 NG 检测图到 workspace/results/", value=True)
                    mock_cam_dir_input = gr.Textbox(
                        label="模拟相机图库目录",
                        value="workspace/datasets/demo_part/test",
                        scale=2,
                    )

                with gr.Row():
                    with gr.Column(scale=1):
                        infer_input_img = gr.Image(
                            label="测试图像输入（拖拽上传或由模拟相机填充）",
                            type="numpy",
                            height=280,
                        )
                        with gr.Row():
                            btn_infer_upload = gr.Button("检测当前图像", variant="primary")
                            btn_grab_camera = gr.Button("从模拟相机抓拍并检测", variant="secondary")

                    with gr.Column(scale=2):
                        infer_banner = gr.HTML(value=_render_result_banner(None))
                        with gr.Row():
                            infer_orig_out = gr.Image(label="原图", type="numpy", height=280)
                            infer_heat_out = gr.Image(label="缺陷热力图定位（叠加）", type="numpy", height=280)

            # ==================== Tab 3: PLC Config ====================
            with gr.Tab("3. PLC 通信配置"):
                gr.Markdown(
                    """
                    采用 TCP 短连接发送检测结果，报文格式为 `OK,0.1234\\n` 或 `NG,0.8912\\n`。  
                    本地验证前，可在终端运行 `python scripts/mock_plc_server.py` 启动模拟 PLC 接收端。
                    """
                )
                with gr.Row():
                    plc_host = gr.Textbox(label="PLC IP 地址", value="127.0.0.1")
                    plc_port = gr.Number(label="端口", value=9000, precision=0)
                    plc_timeout = gr.Number(label="超时时间（秒）", value=2.0)

                with gr.Row():
                    btn_plc_save = gr.Button("保存配置")
                    btn_plc_test_ok = gr.Button("测试连接并发送模拟 OK 信号", variant="primary")
                    btn_plc_test_ng = gr.Button("测试连接并发送模拟 NG 信号", variant="stop")

                plc_status_box = gr.Textbox(label="通信反馈", lines=4, interactive=False)

        # Event bindings
        btn_gen_demo.click(fn=handle_generate_demo_data, outputs=[train_log])
        btn_train.click(
            fn=handle_train,
            inputs=[train_data_dir, train_part_name, train_model_name],
            outputs=[train_log, infer_model_dd],
        )

        btn_refresh_models.click(fn=handle_refresh_models, outputs=[infer_model_dd])
        btn_infer_upload.click(
            fn=handle_infer_uploaded,
            inputs=[infer_input_img, infer_model_dd, infer_threshold, infer_enable_plc, infer_save_ng],
            outputs=[infer_orig_out, infer_heat_out, infer_banner],
        )
        btn_grab_camera.click(
            fn=handle_grab_and_infer,
            inputs=[mock_cam_dir_input, infer_model_dd, infer_threshold, infer_enable_plc, infer_save_ng],
            outputs=[infer_input_img, infer_orig_out, infer_heat_out, infer_banner],
        )

        btn_plc_save.click(
            fn=handle_save_plc_config,
            inputs=[plc_host, plc_port, plc_timeout],
            outputs=[plc_status_box],
        )
        btn_plc_test_ok.click(
            fn=lambda h, p, t: handle_test_plc(h, p, t, True),
            inputs=[plc_host, plc_port, plc_timeout],
            outputs=[plc_status_box],
        )
        btn_plc_test_ng.click(
            fn=lambda h, p, t: handle_test_plc(h, p, t, False),
            inputs=[plc_host, plc_port, plc_timeout],
            outputs=[plc_status_box],
        )

    return demo


def main() -> None:
    demo = build_app()
    demo.launch(server_name="127.0.0.1", server_port=7860, inbrowser=False)


if __name__ == "__main__":
    main()
