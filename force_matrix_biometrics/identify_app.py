"""Live identification app: press the sensor and see who it is, or "unknown".

Separate from the recording app (desktop_app.py), which needs neither PyTorch nor a model. The
model and the scoring live in identification.py; this file is only the sensor and the window.

Background threads never touch Tk. They leave their results in plain attributes, and _tick()
picks them up on the main thread.
"""
from __future__ import annotations

import threading
import time
import tkinter as tk
from dataclasses import replace
from tkinter import ttk

import numpy as np
import serial
import serial.tools.list_ports

from .config import SerialProfile
from .identification import DEFAULT_THRESHOLD, CNNIdentifier, IdentificationResult, decide
from .profiles import HEATMAP_PROFILE
from .serial_io import open_serial, packet_to_grid, read_one_packet

CAPTURE_TIMEOUT_SECONDS = 10.0
TICK_MS = 40
RESULT_COLORS = {"identified": "#1a7f37", "unknown": "#b42318", "retry": "#6b6b6b"}


class SensorReader:
    """Reads the sensor on a background thread: keeps the latest frame for the heatmap and, on
    request, collects the next frames for one identification."""

    def __init__(self, profile: SerialProfile) -> None:
        self.status = "尚未連線"
        self._profile = profile
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._latest: np.ndarray | None = None
        self._frame_number = 0
        self._capture: list[np.ndarray] | None = None
        self._capture_target = 0

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def set_port(self, port: str) -> None:
        with self._lock:
            self._profile = replace(self._profile, port=port)

    def latest(self) -> tuple[int, np.ndarray | None]:
        with self._lock:
            return self._frame_number, self._latest

    def start_capture(self, frame_count: int) -> None:
        with self._lock:
            self._capture = []
            self._capture_target = frame_count

    def captured_count(self) -> int:
        with self._lock:
            return len(self._capture or ())

    def end_capture(self) -> list[np.ndarray]:
        """Stop collecting and return what was collected."""
        with self._lock:
            frames, self._capture = self._capture or [], None
            return frames

    def _run(self) -> None:
        connection: serial.Serial | None = None
        port = ""
        try:
            while not self._stop.is_set():
                with self._lock:
                    profile = self._profile
                if connection is not None and port != profile.port:
                    connection.close()
                    connection = None
                if connection is None:
                    port = profile.port
                    try:
                        connection = open_serial(profile)
                    except (serial.SerialException, ValueError) as exc:
                        self.status = f"等待 {port}：{exc}"
                        self._stop.wait(1.0)
                        continue
                    self.status = f"已連線 {port}"

                try:
                    packet = read_one_packet(connection, profile, deadline=time.monotonic() + profile.timeout)
                except serial.SerialException as exc:
                    self.status = f"{port} 中斷：{exc}"
                    connection.close()
                    connection = None
                    self._stop.wait(0.5)
                    continue
                if packet is None:
                    continue

                frame = packet_to_grid(packet, profile)
                with self._lock:
                    self._latest = frame
                    self._frame_number += 1
                    if self._capture is not None and len(self._capture) < self._capture_target:
                        self._capture.append(frame)
        finally:
            if connection is not None:
                connection.close()


class Heatmap(tk.Canvas):
    """The sensor grid as colored cells. Plain Tk: a matplotlib redraw takes 50 ms or more, longer
    than a tick, which would leave the window lagging behind the sensor."""

    LOW, HIGH = (247, 251, 255), (8, 48, 107)  # ends of the recording app's "Blues" colors

    def __init__(self, parent: tk.Misc, profile: SerialProfile) -> None:
        super().__init__(parent, width=420, height=420, highlightthickness=0)
        self._max = profile.vmax
        self._frame = np.zeros((profile.rows or 4, profile.cols or 4))
        self._cells = [
            [(self.create_rectangle(0, 0, 0, 0, outline="white"), self.create_text(0, 0, font=("Segoe UI", 12, "bold")))
             for _ in row]
            for row in self._frame
        ]
        self.bind("<Configure>", self._on_resize)
        self.show(self._frame)

    def _on_resize(self, event: tk.Event) -> None:
        rows, cols = self._frame.shape
        size = min(event.width / cols, event.height / rows)
        left, top = (event.width - size * cols) / 2, (event.height - size * rows) / 2
        for r, row in enumerate(self._cells):
            for c, (cell, text) in enumerate(row):
                x, y = left + c * size, top + r * size
                self.coords(cell, x, y, x + size, y + size)
                self.coords(text, x + size / 2, y + size / 2)

    def show(self, frame: np.ndarray) -> None:
        for row, values in zip(self._cells, frame):
            for (cell, text), value in zip(row, values):
                level = min(max(float(value) / self._max, 0.0), 1.0)
                color = "#%02x%02x%02x" % tuple(round(a + (b - a) * level) for a, b in zip(self.LOW, self.HIGH))
                self.itemconfigure(cell, fill=color)
                self.itemconfigure(text, text=str(int(value)), fill="white" if level > 0.5 else "black")


class IdentifyApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Pressure Matrix 即時辨識")
        self.geometry("980x560")
        self.minsize(900, 500)

        self.port_var = tk.StringVar(value=HEATMAP_PROFILE.port)
        self.connection_var = tk.StringVar()
        self.status_var = tk.StringVar(value="正在載入 CNN 模型…")
        self.progress_var = tk.DoubleVar(value=0.0)
        self.result_var = tk.StringVar(value="—")
        self.detail_var = tk.StringVar()
        self.threshold_var = tk.DoubleVar(value=DEFAULT_THRESHOLD)
        self.threshold_text_var = tk.StringVar(value=f"{DEFAULT_THRESHOLD:.2f}")

        self._identifier: CNNIdentifier | None = None
        self._capture_started: float | None = None
        # The last scored press, so moving the threshold re-decides it.
        self._last_similarities: tuple[tuple[str, float], ...] = ()
        self._drawn_frame_number = 0
        # Written by background threads, read and cleared by _tick().
        self._loaded: CNNIdentifier | Exception | None = None
        self._scored: IdentificationResult | Exception | None = None

        self._build_layout()
        self._reader = SensorReader(HEATMAP_PROFILE)
        self._refresh_ports()
        self._reader.start()
        threading.Thread(target=self._load_identifier, daemon=True).start()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(TICK_MS, self._tick)

    # ------------------------------------------------------------ layout

    def _build_layout(self) -> None:
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(1, weight=1)

        port_frame = ttk.Frame(self, padding=16)
        port_frame.grid(row=0, column=0, columnspan=2, sticky="ew")
        port_frame.columnconfigure(3, weight=1)
        ttk.Label(port_frame, text="COM Port").grid(row=0, column=0, sticky="w")
        self.port_box = ttk.Combobox(port_frame, textvariable=self.port_var, state="readonly", width=12)
        self.port_box.grid(row=0, column=1, padx=8)
        self.port_box.bind("<<ComboboxSelected>>", lambda _event: self._reader.set_port(self.port_var.get()))
        ttk.Button(port_frame, text="重新整理", command=self._refresh_ports).grid(row=0, column=2)
        ttk.Label(port_frame, textvariable=self.connection_var, wraplength=560).grid(row=0, column=3, sticky="w", padx=(16, 0))

        panel = ttk.LabelFrame(self, text="CNN 即時辨識", padding=16)
        panel.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 16))
        panel.columnconfigure(1, weight=1)

        self.identify_button = ttk.Button(panel, text="開始辨識", state="disabled", command=self._start_identification)
        self.identify_button.grid(row=0, column=0, sticky="w")
        ttk.Label(panel, textvariable=self.status_var, wraplength=280).grid(
            row=0, column=1, columnspan=2, sticky="w", padx=(12, 0),
        )
        ttk.Progressbar(panel, variable=self.progress_var, maximum=1.0).grid(
            row=1, column=0, columnspan=3, sticky="ew", pady=(12, 0),
        )

        self.result_label = ttk.Label(panel, textvariable=self.result_var, font=("Microsoft JhengHei UI", 32, "bold"))
        self.result_label.grid(row=2, column=0, columnspan=3, sticky="w", pady=(16, 0))
        ttk.Label(panel, textvariable=self.detail_var, wraplength=400).grid(row=3, column=0, columnspan=3, sticky="w")

        ttk.Label(panel, text="門檻").grid(row=4, column=0, sticky="w", pady=(20, 0))
        ttk.Scale(
            panel, from_=0.5, to=1.0, variable=self.threshold_var, command=self._on_threshold_changed,
        ).grid(row=4, column=1, sticky="ew", padx=(12, 8), pady=(20, 0))
        ttk.Label(panel, textvariable=self.threshold_text_var, width=5).grid(row=4, column=2, sticky="e", pady=(20, 0))
        ttk.Label(
            panel,
            text="門檻越高越嚴格：陌生人越難通過，但本人也越常被判為「不認識」。",
            foreground="#6b6b6b",
            wraplength=400,
        ).grid(row=5, column=0, columnspan=3, sticky="w", pady=(4, 0))

        self._heatmap = Heatmap(self, HEATMAP_PROFILE)
        self._heatmap.grid(row=1, column=1, sticky="nsew", padx=(0, 16), pady=(0, 16))

    def _refresh_ports(self) -> None:
        ports = [port.device for port in serial.tools.list_ports.comports()]
        self.port_box["values"] = ports
        if ports and self.port_var.get() not in ports:
            self.port_var.set(ports[0])
        self._reader.set_port(self.port_var.get())

    # ------------------------------------------------------------ background threads

    def _load_identifier(self) -> None:
        try:
            self._loaded = CNNIdentifier()
        except Exception as exc:  # shown in the window
            self._loaded = exc

    def _score(self, identifier: CNNIdentifier, frames: list[np.ndarray]) -> None:
        try:
            self._scored = identifier.identify(frames)
        except Exception as exc:  # shown in the window
            self._scored = exc

    # ------------------------------------------------------------ main thread

    def _tick(self) -> None:
        if self.connection_var.get() != self._reader.status:
            self.connection_var.set(self._reader.status)

        number, frame = self._reader.latest()
        if frame is not None and number != self._drawn_frame_number:
            self._drawn_frame_number = number
            self._heatmap.show(frame)

        if self._loaded is not None:
            loaded, self._loaded = self._loaded, None
            if isinstance(loaded, Exception):
                self.status_var.set(f"CNN 載入失敗 · {loaded}")
            else:
                self._identifier = loaded
                self.status_var.set(f"模型已載入（{len(loaded.labels)} 人）。按「開始辨識」後按壓感測器。")
                self.identify_button.configure(state="normal")

        if self._capture_started is not None:
            self._check_capture()

        if self._scored is not None:
            scored, self._scored = self._scored, None
            if isinstance(scored, Exception):
                scored = IdentificationResult("retry", None, (), f"辨識發生錯誤：{scored}")
            self._finish(scored)

        self.after(TICK_MS, self._tick)

    def _start_identification(self) -> None:
        if self._identifier is None:
            return
        self.identify_button.configure(state="disabled")
        self.status_var.set("收集中，請按壓感測器…")
        self.progress_var.set(0.0)
        self._last_similarities = ()
        self.result_var.set("—")
        self.result_label.configure(foreground="")
        self.detail_var.set("")
        self._capture_started = time.monotonic()
        self._reader.start_capture(self._identifier.recording_frames)

    def _check_capture(self) -> None:
        assert self._identifier is not None and self._capture_started is not None
        target = self._identifier.recording_frames
        count = self._reader.captured_count()
        self.progress_var.set(count / target)
        if count >= target:
            self._capture_started = None
            self.status_var.set("CNN 判定中…")
            frames = self._reader.end_capture()
            threading.Thread(target=self._score, args=(self._identifier, frames), daemon=True).start()
        elif time.monotonic() - self._capture_started > CAPTURE_TIMEOUT_SECONDS:
            self._capture_started = None
            self._reader.end_capture()
            self._finish(IdentificationResult(
                "retry", None, (), f"{CAPTURE_TIMEOUT_SECONDS:.0f} 秒內只收到 {count}/{target} 個影格，請檢查感測器連線。",
            ))

    def _finish(self, result: IdentificationResult) -> None:
        self._last_similarities = result.similarities
        if result.similarities:
            result = decide(result.similarities, self._threshold())
        self._show(result)
        self.status_var.set("完成。拖動門檻可重新判定這次按壓。" if result.similarities else "請再試一次。")
        self.identify_button.configure(state="normal")

    def _show(self, result: IdentificationResult) -> None:
        self.result_var.set({"identified": result.name, "unknown": "不認識", "retry": "請重測"}[result.outcome])
        self.result_label.configure(foreground=RESULT_COLORS[result.outcome])
        ranking = " · ".join(f"{name} {score:.3f}" for name, score in result.similarities[:3])
        self.detail_var.set(f"{result.detail}\n相似度前三：{ranking}" if ranking else result.detail)

    def _threshold(self) -> float:
        return round(self.threshold_var.get(), 2)

    def _on_threshold_changed(self, _value: str) -> None:
        self.threshold_text_var.set(f"{self._threshold():.2f}")
        if self._last_similarities:
            self._show(decide(self._last_similarities, self._threshold()))

    def _on_close(self) -> None:
        self._reader.stop()
        self.destroy()


def main() -> None:
    IdentifyApp().mainloop()
