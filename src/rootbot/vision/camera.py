"""Камера: RealSense на руці (через PipeWire) або кадри з теки (для роботи без заліза).

create_camera(cfg) обирає за config: camera.source (pipewire | folder) і camera.folder.
Решта коду знає лише Protocol Camera, а не конкретний клас.

Камера на USB 2, де librealsense (pyrealsense2) кадрів не віддає (#87), тому кольоровий потік
RealSense береться через PipeWire (Linux, GStreamer `pipewiresrc`): без експозиції й балансу білого.
Перевірити камеру й дошку на кадрі: scripts/check_camera.py.
"""

import json
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from rootbot.common.errors import FatalError, TemporaryError
from rootbot.config import ROOT

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}

Frame = npt.NDArray[np.uint8]  # кадр BGR, як у OpenCV


class Camera(Protocol):
    """Що вміє будь-яка камера (PipeWire, тека з кадрами, фейк у тестах)."""

    def capture(self) -> Frame: ...

    def close(self) -> None: ...


class FolderCamera:
    """Кадри з теки замість камери: віддає файли по черзі."""

    def __init__(self, folder: Path) -> None:
        self.frames = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
        self._next = 0

    def capture(self) -> Frame:
        """Наступний кадр з теки; після останнього знову перший."""
        import cv2  # optional dependency (vision)

        path = self.frames[self._next % len(self.frames)]
        self._next += 1
        image: Any = cv2.imread(str(path))
        if image is None:
            raise TemporaryError(f"cannot read frame {path}")
        return np.asarray(image, dtype=np.uint8)

    def close(self) -> None:
        pass


class PipeWireCamera:
    """Кольоровий потік через PipeWire (BGR): gst-launch-1.0 пише сирі кадри в stdout.

    Окремий потік безперервно читає кадри й тримає останній, тож черга не накопичується.
    Після старту чекає warmup_frames кадрів, поки автоекспозиція підлаштовується.
    capture() чекає новий кадр, прочитаний уже після виклику (рука стоїть ще з camera.settle_s).
    """

    def __init__(
        self,
        command: list[str],
        *,
        resolution: tuple[int, int],
        warmup_frames: int = 0,
        timeout_ms: int = 5000,
    ) -> None:
        self.command = command
        self.width, self.height = resolution
        self.timeout_ms = timeout_ms
        self._frame: Frame | None = None
        self._count = 0  # скільки кадрів прочитано
        self._error: str | None = None
        self._new_frame = threading.Condition()
        self._stderr = tempfile.TemporaryFile()
        try:
            self.process = subprocess.Popen(
                command, stdout=subprocess.PIPE, stderr=self._stderr, stdin=subprocess.DEVNULL
            )
        except OSError as e:
            raise FatalError(f"PipeWire: cannot run {command[0]} ({e})") from e
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()
        try:
            self._wait(warmup_frames + 1)  # хоч один кадр: камера справді працює
        except TemporaryError:
            self.close()
            raise

    def capture(self) -> Frame:
        """Свіжий кадр, прочитаний після виклику."""
        self._wait(1)
        with self._new_frame:
            assert self._frame is not None
            return self._frame.copy()  # copy: буфер з pipe лише для читання

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self._reader.join(timeout=2)
        self._stderr.close()

    def _read(self) -> None:
        """Потік-читач: кадр за кадром зі stdout, поки процес не завершиться."""
        size = self.width * self.height * 3
        assert self.process.stdout is not None
        while True:
            data = self.process.stdout.read(size)
            # причину — до lock: _exit_reason чекає процес до 2 с, capture() стільки чекав би lock
            error = self._exit_reason() if len(data) < size else None
            with self._new_frame:
                if error is not None:
                    self._error = error
                else:
                    shape = (self.height, self.width, 3)
                    self._frame = np.frombuffer(data, dtype=np.uint8).reshape(shape)
                    self._count += 1
                self._new_frame.notify_all()
            if self._error is not None:
                return

    def _wait(self, frames: int) -> None:
        """Дочекатися ще `frames` кадрів; timeout_ms — на кожен кадр окремо."""
        with self._new_frame:
            target = self._count + frames
            while self._count < target:
                if self._error is not None:
                    raise TemporaryError(f"PipeWire: camera stopped ({self._error})")
                if not self._new_frame.wait(self.timeout_ms / 1000):
                    raise TemporaryError(f"PipeWire: no frame in {self.timeout_ms} ms")

    def _exit_reason(self) -> str:
        try:
            code = self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            return "stdout closed"
        self._stderr.seek(0)
        lines = self._stderr.read().decode(errors="replace").strip().splitlines()
        return f"exit code {code}" + (f": {lines[-1]}" if lines else "")


def pipewire_command(node: str, resolution: tuple[int, int], fps: int) -> list[str]:
    """gst-launch-1.0: вузол PipeWire -> сирі кадри BGR у stdout."""
    width, height = resolution
    caps = f"video/x-raw,width={width},height={height},framerate={fps}/1"
    return [
        "gst-launch-1.0",
        "-q",
        "pipewiresrc",
        f"target-object={node}",
        "!",
        caps,
        "!",
        "videoconvert",
        "!",
        "video/x-raw,format=BGR",
        "!",
        "fdsink",
        "fd=1",
    ]


def find_pipewire_node(dump: list[dict], match: str, pixel_format: str) -> str | None:
    """Вузол-джерело відео з `match` у назві, що віддає `pixel_format` (у RealSense колір — YUY2).

    dump — вивід `pw-dump`. Назва вузла залежить від USB-порту, тому шукаємо щоразу.
    """
    for obj in dump:
        info = obj.get("info") or {}
        props = info.get("props") or {}
        if props.get("media.class") != "Video/Source":
            continue
        if match not in props.get("node.description", ""):
            continue
        formats = (info.get("params") or {}).get("EnumFormat") or []
        if any(f.get("format") == pixel_format for f in formats):
            return props.get("node.name")
    return None


def create_pipewire_camera(cfg: dict) -> PipeWireCamera:
    c = cfg["camera"]
    p = c["pipewire"]
    if shutil.which("gst-launch-1.0") is None:
        raise FatalError("gst-launch-1.0 not found: install GStreamer with the PipeWire plugin")
    node = p.get("node")
    if not node:
        if shutil.which("pw-dump") is None:
            raise FatalError("pw-dump not found: is PipeWire installed?")
        result = subprocess.run(["pw-dump"], capture_output=True, text=True, timeout=10)
        node = find_pipewire_node(json.loads(result.stdout or "[]"), p["match"], p["format"])
        if node is None:
            raise TemporaryError(
                f"PipeWire: no video source {p['match']!r} with {p['format']}; "
                "is the camera connected? (wpctl status)"
            )
    width, height = c["resolution"]
    return PipeWireCamera(
        pipewire_command(node, (width, height), c["fps"]),
        resolution=(width, height),
        warmup_frames=c["warmup_frames"],
        timeout_ms=c["timeout_ms"],
    )


def create_camera(cfg: dict) -> Camera:
    source = cfg["camera"].get("source", "pipewire")
    if source == "folder":
        folder = ROOT / cfg["camera"]["folder"]
        if not folder.is_dir():
            raise FatalError(f"camera.folder: folder {folder} does not exist")
        camera = FolderCamera(folder)
        if not camera.frames:
            raise FatalError(f"camera.folder: no frames (.jpg / .png) in {folder}")
        return camera
    if source == "pipewire":
        return create_pipewire_camera(cfg)
    raise FatalError(f"camera.source: unknown value {source!r} (pipewire | folder)")
