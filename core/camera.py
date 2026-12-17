"""Camera abstraction layer for OpenVision-Lite.

Provides:
- BaseCamera: abstract interface for industrial & mock cameras
- MockFolderCamera: cycles through images in a local directory (supports nested folders)
- HikvisionCamera: reserved stub for future Hikrobot MVS SDK integration
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


class BaseCamera(ABC):
    """Abstract base class for industrial cameras."""

    @abstractmethod
    def connect(self) -> bool:
        """Establish connection to the camera source."""

    @abstractmethod
    def grab_frame(self) -> tuple[np.ndarray, str]:
        """Grab a single frame in RGB uint8 format along with a frame identifier/source name."""

    @abstractmethod
    def disconnect(self) -> None:
        """Release camera resources."""


class MockFolderCamera(BaseCamera):
    """Simulates a production-line camera by cycling through images in a folder."""

    def __init__(self, folder_path: str | Path, recursive: bool = True) -> None:
        self.folder_path = Path(folder_path)
        self.recursive = recursive
        self._image_paths: list[Path] = []
        self._index: int = 0
        self._connected: bool = False

    def _scan_images(self) -> list[Path]:
        if not self.folder_path.exists():
            return []
        iterator = self.folder_path.rglob("*") if self.recursive else self.folder_path.glob("*")
        paths = [
            p for p in sorted(iterator)
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ]
        return paths

    def connect(self) -> bool:
        self._image_paths = self._scan_images()
        self._index = 0
        self._connected = len(self._image_paths) > 0
        return self._connected

    def grab_frame(self) -> tuple[np.ndarray, str]:
        if not self._connected or not self._image_paths:
            if not self.connect():
                raise FileNotFoundError(
                    f"No image files found in mock camera folder: {self.folder_path}"
                )

        img_path = self._image_paths[self._index]
        self._index = (self._index + 1) % len(self._image_paths)

        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise RuntimeError(f"Failed to read image: {img_path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return rgb, str(img_path)

    def disconnect(self) -> None:
        self._connected = False
        self._image_paths = []
        self._index = 0

    @property
    def image_count(self) -> int:
        return len(self._image_paths)


class HikvisionCamera(BaseCamera):
    """Reserved stub for Hikrobot (海康机器人) MVS SDK industrial cameras.

    TODO(MVS-Integration):
    1. Install Hikrobot MVS SDK and import `MvCameraControl_class` (from MVS Python samples).
    2. In `connect()`: enumerate GigE/USB3 devices via `MV_CC_EnumDevices`, match `device_ip`
       or `serial_number`, create handle, open device, and call `MV_CC_StartGrabbing`.
    3. In `grab_frame()`: call `MV_CC_GetOneFrameTimeout` (or `MV_CC_GetImageBuffer`),
       convert pixel format (Mono8 / BayerRG8 / RGB8) to RGB `np.ndarray`.
    4. In `disconnect()`: call `MV_CC_StopGrabbing`, `MV_CC_CloseDevice`, `MV_CC_DestroyHandle`.
    """

    def __init__(
        self,
        device_ip: Optional[str] = None,
        serial_number: Optional[str] = None,
        timeout_ms: int = 1000,
    ) -> None:
        self.device_ip = device_ip
        self.serial_number = serial_number
        self.timeout_ms = timeout_ms

    def connect(self) -> bool:
        raise NotImplementedError(
            "HikvisionCamera is a reserved stub. Integrate Hikrobot MVS SDK before use."
        )

    def grab_frame(self) -> tuple[np.ndarray, str]:
        raise NotImplementedError(
            "HikvisionCamera is a reserved stub. Integrate Hikrobot MVS SDK before use."
        )

    def disconnect(self) -> None:
        return None
