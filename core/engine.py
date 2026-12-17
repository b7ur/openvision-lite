"""Anomalib-based unsupervised anomaly detection engine for OpenVision-Lite.

Supports:
- Pure good-only unsupervised training (no NG images required)
- Padim and PatchCore models via anomalib (Apache 2.0)
- Automatic CUDA detection with seamless CPU fallback
- Safe weights_only=True PyTorch state_dict persistence under workspace/models/<model_id>/
- Calibrated 0~1 anomaly score normalization and heatmap overlay
"""

from __future__ import annotations

import datetime
import json
import math
import shutil
import tempfile
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import torch
from PIL import Image

from anomalib.data import Folder
from anomalib.data.utils.split import TestSplitMode, ValSplitMode
from anomalib.engine import Engine
from anomalib.models import Padim, Patchcore

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Suppress noisy upstream deprecation warnings from timm/anomalib internals
warnings.filterwarnings("ignore", category=FutureWarning, module="timm")
warnings.filterwarnings("ignore", category=FutureWarning, module="anomalib")


def get_device_info() -> dict[str, Any]:
    """Return active compute device metadata (auto CUDA with CPU fallback)."""
    cuda_ok = torch.cuda.is_available()
    return {
        "device": "cuda" if cuda_ok else "cpu",
        "cuda_available": cuda_ok,
        "device_name": torch.cuda.get_device_name(0) if cuda_ok else "CPU",
    }


def resolve_good_image_dir(data_dir: str | Path) -> Path:
    """Resolve the directory containing good training images.

    Accepts:
    - A dataset root containing `train/good/`
    - A folder containing `good/`
    - A flat directory directly containing good images
    """
    root = Path(data_dir).resolve()
    if not root.exists():
        raise FileNotFoundError(f"数据集路径不存在: {root}")

    candidates = [root / "train" / "good", root / "good", root]
    for cand in candidates:
        if cand.is_dir():
            imgs = [p for p in cand.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
            if imgs:
                return cand
    raise FileNotFoundError(
        f"在 {root}（及其 train/good、good 子目录）下未找到任何图像文件。"
    )


def list_saved_models(models_root: str | Path) -> list[dict[str, Any]]:
    """Scan workspace/models/ and return metadata for all valid saved models."""
    root = Path(models_root)
    if not root.exists():
        return []

    items: list[dict[str, Any]] = []
    for meta_path in sorted(root.glob("*/metadata.json"), reverse=True):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            weights_path = meta_path.parent / meta.get("weights_rel_path", "weights.pt")
            if weights_path.exists():
                meta["model_dir"] = str(meta_path.parent)
                meta["weights_path"] = str(weights_path)
                items.append(meta)
        except Exception:
            continue
    items.sort(key=lambda m: m.get("created_at", ""), reverse=True)
    return items


class VisionEngine:
    """Wrapper around Anomalib 2.x for training and real-time inference."""

    SUPPORTED_MODELS = ("Padim", "PatchCore")

    def __init__(self, models_root: str | Path = "workspace/models") -> None:
        self.models_root = Path(models_root)
        self.models_root.mkdir(parents=True, exist_ok=True)
        self.device_info = get_device_info()
        self.device = self.device_info["device"]

        self._model: Optional[torch.nn.Module] = None
        self._active_meta: Optional[dict[str, Any]] = None

    @property
    def active_model_id(self) -> Optional[str]:
        return self._active_meta.get("model_id") if self._active_meta else None

    @property
    def active_metadata(self) -> Optional[dict[str, Any]]:
        return self._active_meta

    @staticmethod
    def _build_model(model_name: str, pre_trained: bool = True):
        key = model_name.strip().lower()
        if key == "padim":
            return Padim(
                backbone="resnet18",
                pre_trained=pre_trained,
                post_processor=False,
                evaluator=False,
                visualizer=False,
            )
        if key == "patchcore":
            return Patchcore(
                backbone="wide_resnet50_2",
                pre_trained=pre_trained,
                coreset_sampling_ratio=0.1,
                post_processor=False,
                evaluator=False,
                visualizer=False,
            )
        raise ValueError(f"不支持的模型类型: {model_name}，可选: {VisionEngine.SUPPORTED_MODELS}")

    @staticmethod
    def _load_state_dict_flex(model: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> None:
        """Load state_dict while resizing dynamic buffers (e.g. PatchCore memory_bank / Padim Gaussian)."""
        named_modules = dict(model.named_modules())
        for full_key, tensor in state_dict.items():
            if "." in full_key:
                mod_name, buf_name = full_key.rsplit(".", 1)
            else:
                mod_name, buf_name = "", full_key
            mod = named_modules.get(mod_name)
            if mod is not None and buf_name in getattr(mod, "_buffers", {}):
                cur = mod._buffers[buf_name]
                if cur is None or cur.shape != tensor.shape:
                    mod.register_buffer(buf_name, torch.empty_like(tensor))
        model.load_state_dict(state_dict, strict=True)

    @staticmethod
    def _extract_raw_outputs(prediction: Any) -> tuple[float, np.ndarray]:
        """Extract scalar raw anomaly score and 2D float32 anomaly map from model output."""
        raw_score_t = getattr(prediction, "pred_score", None)
        amap_t = getattr(prediction, "anomaly_map", None)

        if amap_t is not None:
            amap = amap_t.detach().cpu().float().numpy()
            while amap.ndim > 2:
                amap = amap[0]
        else:
            amap = np.zeros((256, 256), dtype=np.float32)

        if raw_score_t is not None:
            raw_score = float(raw_score_t.detach().cpu().float().reshape(-1)[0].item())
        else:
            raw_score = float(np.max(amap))

        return raw_score, amap

    def _infer_rgb_raw(self, model: torch.nn.Module, rgb_img: np.ndarray) -> tuple[float, np.ndarray]:
        """Run a single forward pass on an RGB uint8 numpy image."""
        tensor = (
            torch.from_numpy(np.ascontiguousarray(rgb_img))
            .permute(2, 0, 1)
            .float()
            .div(255.0)
            .unsqueeze(0)
            .to(self.device)
        )
        with torch.inference_mode():
            prediction = model(tensor)
        return self._extract_raw_outputs(prediction)

    @staticmethod
    def _normalize_score(raw_score: float, calibration: dict[str, float]) -> float:
        """Map raw anomaly score into (0.0, 1.0) using good-only calibration statistics."""
        ref = calibration.get("score_ref_threshold", 1.0)
        scale = max(calibration.get("score_scale", 0.25), 1e-5)
        z = (raw_score - ref) / scale
        z = max(-30.0, min(30.0, z))
        return float(1.0 / (1.0 + math.exp(-z)))

    @staticmethod
    def _render_heatmap_overlay(
        rgb_img: np.ndarray,
        anomaly_map: np.ndarray,
        calibration: dict[str, float],
        alpha: float = 0.42,
    ) -> np.ndarray:
        """Overlay jet heatmap on the original RGB image using calibrated intensity bounds."""
        h, w = rgb_img.shape[:2]
        amap_resized = cv2.resize(anomaly_map.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

        p_min = float(calibration.get("pixel_min", 0.0))
        p_ref_max = float(calibration.get("pixel_ref_max", 1.0))
        denom = max(max(p_ref_max, float(np.max(amap_resized))) - p_min, 1e-5)

        norm_map = np.clip((amap_resized - p_min) / denom, 0.0, 1.0)
        heat_u8 = (norm_map * 255.0).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)

        blended = cv2.addWeighted(rgb_img, 1.0 - alpha, heat_rgb, alpha, 0.0)
        return blended

    def train(
        self,
        data_dir: str | Path,
        model_name: str = "Padim",
        save_dir: Optional[str | Path] = None,
        part_name: Optional[str] = None,
        progress_cb: Optional[Callable[[str], None]] = None,
    ) -> dict[str, Any]:
        """Train an unsupervised anomaly model using only good images and save safe weights."""
        t0 = time.perf_counter()
        log = progress_cb or (lambda _msg: None)

        good_dir = resolve_good_image_dir(data_dir)
        good_images = sorted(
            p for p in good_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if len(good_images) < 2:
            raise ValueError(f"良品图像数量不足（当前 {len(good_images)} 张），至少需要 2 张。")

        resolved_part = (part_name or "").strip()
        if not resolved_part:
            p = Path(data_dir).resolve()
            if p.name.lower() == "good" and p.parent.name.lower() == "train":
                resolved_part = p.parent.parent.name
            else:
                resolved_part = p.name

        safe_part = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in resolved_part)
        model_id = f"{safe_part}_{model_name.strip().lower()}"

        base_save = Path(save_dir) if save_dir else self.models_root
        model_dir = base_save / model_id
        model_dir.mkdir(parents=True, exist_ok=True)

        log(f"[1/4] 已定位良品目录: {good_dir}（共 {len(good_images)} 张），计算设备: {self.device_info['device_name']}")

        # Hold out ~20% good images for out-of-sample calibration (prevents in-sample overfitting bias)
        if len(good_images) >= 10:
            n_calib = max(2, min(10, int(round(len(good_images) * 0.2))))
            fit_images = good_images[:-n_calib]
            calib_images = good_images[-n_calib:]
            out_of_sample = True
        else:
            fit_images = good_images
            calib_images = good_images
            out_of_sample = False

        batch_size = max(1, min(16, len(fit_images)))
        with tempfile.TemporaryDirectory(prefix="ov_fit_") as tmp_dir:
            fit_dir = Path(tmp_dir)
            for idx, src in enumerate(fit_images):
                shutil.copy2(src, fit_dir / f"{idx:04d}{src.suffix.lower()}")

            datamodule = Folder(
                name=safe_part,
                normal_dir=fit_dir,
                abnormal_dir=None,
                test_split_mode=TestSplitMode.NONE,
                val_split_mode=ValSplitMode.NONE,
                train_batch_size=batch_size,
                eval_batch_size=batch_size,
                num_workers=0,
            )
            datamodule.setup()

            log(
                f"[2/4] 初始化 {model_name} 模型并开始无监督特征拟合"
                f"（拟合 {len(fit_images)} 张，留出 {len(calib_images)} 张良品标定）..."
            )
            model = self._build_model(model_name, pre_trained=True)
            engine = Engine(
                accelerator="gpu" if self.device == "cuda" else "cpu",
                devices=1,
                default_root_dir=model_dir / "_lightning_runs",
                logger=False,
                enable_progress_bar=False,
                num_sanity_val_steps=0,
                limit_val_batches=0,
            )
            engine.fit(model=model, train_dataloaders=datamodule.train_dataloader())

        log("[3/4] 保存推理权重 (weights.pt, weights_only 安全格式)...")
        model.eval()
        model.to(self.device)
        weights_path = model_dir / "weights.pt"
        torch.save(model.state_dict(), weights_path)

        log("[4/4] 基于留出良品集标定异常分数分布（用于 0~1 归一化）...")
        good_raw_scores: list[float] = []
        pixel_mins: list[float] = []
        pixel_maxs: list[float] = []

        for img_p in calib_images:
            rgb = self._load_rgb_image(img_p)
            raw_s, amap = self._infer_rgb_raw(model, rgb)
            good_raw_scores.append(raw_s)
            pixel_mins.append(float(np.min(amap)))
            pixel_maxs.append(float(np.max(amap)))

        scores_arr = np.asarray(good_raw_scores, dtype=np.float64)
        s_mean = float(np.mean(scores_arr))
        s_std = float(np.std(scores_arr))
        s_min = float(np.min(scores_arr))
        s_max = float(np.max(scores_arr))
        s_p95 = float(np.percentile(scores_arr, 95))

        if out_of_sample:
            score_ref = max(s_max * 1.6, s_mean + 4.0 * s_std, s_max + 1e-4)
            score_scale = max(s_std * 3.0, (s_max - s_min) * 0.8, score_ref * 0.30, 1e-4)
        else:
            # Conservative margin when too few images to hold out a calibration split
            score_ref = max(s_max * 3.0, s_mean + 6.0 * s_std, s_max + 1e-4)
            score_scale = max(score_ref * 0.35, 1e-4)

        p_min = float(np.percentile(pixel_mins, 5))
        p_max = float(np.percentile(pixel_maxs, 95))
        pixel_ref_max = max(p_max * 1.5, p_min + 1e-4)

        calibration = {
            "score_mean": s_mean,
            "score_std": s_std,
            "score_min": s_min,
            "score_max": s_max,
            "score_p95": s_p95,
            "score_ref_threshold": float(score_ref),
            "score_scale": float(score_scale),
            "pixel_min": p_min,
            "pixel_ref_max": float(pixel_ref_max),
        }

        elapsed_s = time.perf_counter() - t0
        metadata = {
            "model_id": model_id,
            "part_name": safe_part,
            "model_name": model_name,
            "num_train_images": len(good_images),
            "good_dir": str(good_dir),
            "device": self.device_info["device_name"],
            "train_time_s": round(elapsed_s, 2),
            "created_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "weights_rel_path": "weights.pt",
            "calibration": calibration,
        }

        meta_path = model_dir / "metadata.json"
        meta_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")

        metadata["model_dir"] = str(model_dir)
        metadata["weights_path"] = str(weights_path)
        self._model = model
        self._active_meta = metadata

        log(
            f"训练完成！模型 ID: {model_id} | 耗时: {elapsed_s:.2f}s | "
            f"良品原始分数均值: {s_mean:.3f} (最大: {s_max:.3f})"
        )
        return metadata

    def load_model(self, model_id_or_dir: str | Path) -> dict[str, Any]:
        """Load a previously trained model by model_id or directory path (weights_only=True)."""
        candidate = Path(model_id_or_dir)
        if not candidate.exists():
            candidate = self.models_root / str(model_id_or_dir)
        meta_path = candidate / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"未找到模型元数据: {meta_path}")

        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        weights_path = candidate / metadata.get("weights_rel_path", "weights.pt")
        if not weights_path.exists():
            raise FileNotFoundError(f"未找到模型权重文件: {weights_path}")

        model = self._build_model(metadata["model_name"], pre_trained=False)
        state_dict = torch.load(weights_path, map_location=self.device, weights_only=True)
        self._load_state_dict_flex(model, state_dict)
        model.eval()
        model.to(self.device)

        metadata["model_dir"] = str(candidate)
        metadata["weights_path"] = str(weights_path)
        self._model = model
        self._active_meta = metadata
        return metadata

    @staticmethod
    def _load_rgb_image(image_path_or_array: str | Path | np.ndarray | Image.Image) -> np.ndarray:
        if isinstance(image_path_or_array, (str, Path)):
            bgr = cv2.imread(str(image_path_or_array), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"无法读取图像文件: {image_path_or_array}")
            return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if isinstance(image_path_or_array, Image.Image):
            return np.asarray(image_path_or_array.convert("RGB"), dtype=np.uint8)
        if isinstance(image_path_or_array, np.ndarray):
            arr = image_path_or_array
            if arr.ndim == 2:
                return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
            if arr.shape[2] == 4:
                return cv2.cvtColor(arr, cv2.COLOR_RGBA2RGB)
            return arr.astype(np.uint8)
        raise TypeError(f"不支持的图像输入类型: {type(image_path_or_array)}")

    def predict(
        self,
        image_path_or_array: str | Path | np.ndarray | Image.Image,
        threshold: float = 0.5,
    ) -> dict[str, Any]:
        """Run inference on a single image and return OK/NG judgment, score, heatmap, and latency."""
        if self._model is None or self._active_meta is None:
            saved = list_saved_models(self.models_root)
            if not saved:
                raise RuntimeError("尚未加载任何已训练模型，请先在“模型训练”页面完成训练。")
            self.load_model(saved[0]["model_dir"])

        rgb_img = self._load_rgb_image(image_path_or_array)
        t0 = time.perf_counter()
        raw_score, anomaly_map = self._infer_rgb_raw(self._model, rgb_img)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        calibration = self._active_meta.get("calibration", {})
        norm_score = self._normalize_score(raw_score, calibration)
        is_ok = bool(norm_score < float(threshold))
        heatmap_img = self._render_heatmap_overlay(rgb_img, anomaly_map, calibration)

        return {
            "is_ok": is_ok,
            "score": round(norm_score, 4),
            "raw_score": round(raw_score, 4),
            "heatmap_img": heatmap_img,
            "latency_ms": round(latency_ms, 2),
            "model_id": self._active_meta.get("model_id", ""),
        }
