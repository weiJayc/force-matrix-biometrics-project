from __future__ import annotations

from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

from AI.authentication.average_eer_offline_rf_recognizer.recognizer import (
    RecognitionError,
    available_model_types,
    load_model,
)
from realtime_authentication.pressure_sources import (
    CsvReplayPressureSource,
    SerialPressureSource,
)

from .config import RECORDS_DIR, RealtimeRFConfig, build_realtime_config
from .service import RealtimeRFAuthenticationService


class RealtimeAverageEERAuthenticationApp(tk.Tk):
    CSV_REPLAY_MODE = "CSV Replay"
    HARDWARE_MODE = "Hardware"

    def __init__(self) -> None:
        super().__init__()
        self.title("Realtime 8-Class Average EER RF Authentication")
        self.geometry("1180x760")
        self.minsize(1000, 680)

        self.model_types = available_model_types()
        self.model_type = tk.StringVar(
            value=self.model_types[0] if self.model_types else ""
        )
        self.mode = tk.StringVar(value=self.CSV_REPLAY_MODE)
        self.model_status = tk.StringVar(value="Loading selected model...")
        self.threshold_status = tk.StringVar(value="-")
        self.serial_status = tk.StringVar(value="Not connected")
        self.mode_status = tk.StringVar(value=self.CSV_REPLAY_MODE)
        self.recognition_status = tk.StringVar(value="Waiting")
        self.frame_count = tk.StringVar(value="0 / 50")
        self.source_status = tk.StringVar(value="No CSV selected")
        self.file_status = tk.StringVar(value="No CSV selected")
        self.sensor_values = tk.StringVar(value="No frame received")
        self.predicted_identity = tk.StringVar(value="-")
        self.confidence = tk.StringVar(value="-")
        self.result_threshold = tk.StringVar(value="-")
        self.decision = tk.StringVar(value="-")
        self.error_message = tk.StringVar(value="")

        self.model = None
        self.metadata: dict[str, Any] | None = None
        self.config: RealtimeRFConfig | None = None
        self.selected_csv: Path | None = None
        self.stop_event: threading.Event | None = None
        self.start_event: threading.Event | None = None
        self.cancel_capture_event: threading.Event | None = None
        self.worker: threading.Thread | None = None
        self.collecting = False
        self.recognizing = False
        self.serial_connected = False
        self.event_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self.last_record: dict[str, Any] | None = None
        self._heatmap_rectangles: list[list[int]] = []
        self._heatmap_text: list[list[int]] = []
        self._closing = False

        self._build_layout()
        self._load_model()
        self._update_controls()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._drain_events)

    def _build_layout(self) -> None:
        root = ttk.Frame(self, padding=12)
        root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=1)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(2, weight=1)

        status = ttk.LabelFrame(root, text="System Status", padding=8)
        status.grid(row=0, column=0, columnspan=2, sticky="ew")
        for column in range(5):
            status.columnconfigure(column, weight=1)
        self._status_label(status, "Model", self.model_status, 0)
        self._status_label(status, "Threshold", self.threshold_status, 1)
        self._status_label(status, "Serial", self.serial_status, 2)
        self._status_label(status, "Mode", self.mode_status, 3)
        self._status_label(status, "Recognition", self.recognition_status, 4)

        controls = ttk.LabelFrame(root, text="Controls", padding=8)
        controls.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Label(controls, text="Model").grid(row=0, column=0, sticky="w")
        self.model_box = ttk.Combobox(
            controls,
            textvariable=self.model_type,
            values=self.model_types,
            state="readonly",
            width=18,
        )
        self.model_box.grid(row=0, column=1, sticky="w", padx=(6, 14))
        self.model_box.bind("<<ComboboxSelected>>", self._on_model_changed)
        ttk.Label(controls, text="Mode").grid(row=0, column=2, sticky="w")
        self.mode_box = ttk.Combobox(
            controls,
            textvariable=self.mode,
            values=(self.CSV_REPLAY_MODE, self.HARDWARE_MODE),
            state="readonly",
            width=14,
        )
        self.mode_box.grid(row=0, column=3, sticky="w", padx=(6, 14))
        self.mode_box.bind("<<ComboboxSelected>>", self._on_mode_changed)

        self.select_csv_button = ttk.Button(
            controls, text="選擇 CSV", command=self._select_csv
        )
        self.select_csv_button.grid(row=0, column=4, sticky="w")
        ttk.Label(controls, textvariable=self.file_status).grid(
            row=0, column=5, sticky="w", padx=(6, 12)
        )
        self.connect_button = ttk.Button(
            controls, text="連接 Serial", command=self._connect_serial
        )
        self.connect_button.grid(row=1, column=0, sticky="w", pady=(8, 0))
        self.disconnect_button = ttk.Button(
            controls,
            text="中斷 Serial",
            command=self._disconnect_serial,
            state="disabled",
        )
        self.disconnect_button.grid(row=1, column=1, sticky="w", pady=(8, 0))
        self.start_button = ttk.Button(
            controls,
            text="開始辨識",
            command=self._start_recognition,
            state="disabled",
        )
        self.start_button.grid(row=1, column=2, sticky="w", pady=(8, 0))
        self.stop_button = ttk.Button(
            controls,
            text="停止辨識",
            command=self._stop_recognition,
            state="disabled",
        )
        self.stop_button.grid(row=1, column=3, sticky="w", pady=(8, 0))
        self.clear_button = ttk.Button(
            controls, text="清除結果", command=self._clear_result
        )
        self.clear_button.grid(row=1, column=4, sticky="w", pady=(8, 0))

        data = ttk.LabelFrame(root, text="Data Collection", padding=8)
        data.grid(row=2, column=0, sticky="nsew", padx=(0, 4), pady=(8, 0))
        data.columnconfigure(1, weight=1)
        data.rowconfigure(4, weight=1)
        self._value_row(data, "Frame progress", self.frame_count, 0)
        self._value_row(data, "Data source", self.source_status, 1)
        self.heatmap = tk.Canvas(data, width=260, height=260, highlightthickness=0)
        self.heatmap.grid(row=4, column=0, columnspan=2, sticky="nsew", pady=(8, 4))
        self._build_heatmap()
        ttk.Label(data, text="Sensor values (row-major)").grid(
            row=5, column=0, columnspan=2, sticky="w"
        )
        ttk.Label(
            data,
            textvariable=self.sensor_values,
            font=("Consolas", 9),
            justify="left",
        ).grid(row=6, column=0, columnspan=2, sticky="w")

        result = ttk.LabelFrame(root, text="Recognition Result", padding=8)
        result.grid(row=2, column=1, sticky="nsew", padx=(4, 0), pady=(8, 0))
        result.columnconfigure(1, weight=1)
        for row, (label, variable) in enumerate(
            (
                ("Predicted Identity", self.predicted_identity),
                ("Confidence", self.confidence),
                ("Threshold", self.result_threshold),
                ("Final Result", self.decision),
            )
        ):
            ttk.Label(result, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Label(result, textvariable=variable).grid(
                row=row, column=1, sticky="w", padx=(12, 0), pady=3
            )
        ttk.Label(result, text="Class probabilities (descending)").grid(
            row=4, column=0, columnspan=2, sticky="w", pady=(8, 4)
        )
        self.probabilities = tk.Text(result, height=13, width=42, state="disabled")
        self.probabilities.grid(row=5, column=0, columnspan=2, sticky="nsew")
        result.rowconfigure(5, weight=1)

        footer = ttk.Frame(root)
        footer.grid(row=3, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        ttk.Label(
            footer,
            textvariable=self.error_message,
            foreground="red",
            wraplength=950,
        ).pack(anchor="w")
        ttk.Label(
            footer,
            text=(
                "Prototype only: an eight-class confidence threshold does not guarantee "
                "that every unknown person will be rejected. Thresholds were derived from "
                "seven-class All Unknowns models and have not been independently calibrated "
                "for the eight-class models."
            ),
            wraplength=950,
        ).pack(anchor="w", pady=(6, 0))
        ttk.Label(
            footer,
            text=f"Realtime recordings: {RECORDS_DIR}",
            wraplength=950,
        ).pack(anchor="w", pady=(4, 0))

    def _build_heatmap(self) -> None:
        cell = 60
        for row in range(4):
            rectangle_row: list[int] = []
            text_row: list[int] = []
            for col in range(4):
                x0, y0 = col * cell, row * cell
                rectangle_row.append(
                    self.heatmap.create_rectangle(
                        x0 + 2,
                        y0 + 2,
                        x0 + cell - 2,
                        y0 + cell - 2,
                        fill="#dceeff",
                        outline="#64748b",
                    )
                )
                text_row.append(
                    self.heatmap.create_text(
                        x0 + cell / 2,
                        y0 + cell / 2,
                        text="0",
                        fill="#17324d",
                        font=("Consolas", 10),
                    )
                )
            self._heatmap_rectangles.append(rectangle_row)
            self._heatmap_text.append(text_row)

    @staticmethod
    def _status_label(
        parent: ttk.LabelFrame,
        title: str,
        variable: tk.StringVar,
        column: int,
    ) -> None:
        ttk.Label(parent, text=f"{title}:").grid(row=0, column=column, sticky="w")
        ttk.Label(parent, textvariable=variable, wraplength=205).grid(
            row=1, column=column, sticky="w"
        )

    @staticmethod
    def _value_row(
        parent: ttk.LabelFrame,
        title: str,
        variable: tk.StringVar,
        row: int,
    ) -> None:
        ttk.Label(parent, text=title).grid(row=row, column=0, sticky="w", pady=2)
        ttk.Label(parent, textvariable=variable).grid(
            row=row, column=1, sticky="w", padx=(12, 0), pady=2
        )

    def _load_model(self) -> None:
        self.model = None
        self.metadata = None
        self.config = None
        self.model_status.set("Loading selected 8-class model...")
        self.threshold_status.set("-")
        try:
            self.model, self.metadata = load_model(self.model_type.get())
            self.config = build_realtime_config(self.metadata)
        except (RecognitionError, KeyError, TypeError, ValueError) as error:
            self.model_status.set("Model load failed.")
            self.error_message.set(str(error))
            return

        self.model_status.set(
            f"{self.metadata['model_type']} | {len(self.model.classes_)} classes | "
            f"{self.model.n_features_in_} features"
        )
        self.threshold_status.set(
            f"Mean-curve EER {self.metadata['average_eer']:.6f} | "
            f"Threshold {self.metadata['threshold']:.8f}"
        )
        self.error_message.set("")

    def _on_model_changed(self, _event=None) -> None:
        if self._worker_is_alive() or self.collecting or self.recognizing:
            return
        self._load_model()
        self._clear_result()
        self._update_controls()

    def _on_mode_changed(self, _event=None) -> None:
        if self._worker_is_alive() or self.collecting or self.recognizing:
            return
        self.mode_status.set(self.mode.get())
        self.serial_status.set(
            "Not connected"
            if self.mode.get() == self.HARDWARE_MODE
            else "Not required (CSV Replay)"
        )
        self.source_status.set(
            self.selected_csv.name
            if self.mode.get() == self.CSV_REPLAY_MODE and self.selected_csv
            else "No CSV selected"
            if self.mode.get() == self.CSV_REPLAY_MODE
            else "COM4 pressure sensor"
        )
        self._update_controls()

    def _worker_is_alive(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def _select_csv(self) -> None:
        filename = filedialog.askopenfilename(
            title="Select a recorded 50x16 pressure CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if filename:
            self.selected_csv = Path(filename)
            self.file_status.set(self.selected_csv.name)
            self.source_status.set(self.selected_csv.name)
            self.error_message.set("")
            self._update_controls()

    def _connect_serial(self) -> None:
        if self.mode.get() != self.HARDWARE_MODE:
            return
        if self.model is None or self.metadata is None or self.config is None:
            messagebox.showerror("Model unavailable", "Load a valid model first.")
            return
        if self._worker_is_alive():
            return
        self._start_worker(
            SerialPressureSource(self.config),
            single_capture=False,
            start_immediately=False,
        )
        self.serial_status.set(f"Connecting to {self.config.pressure_port}")
        self.source_status.set(f"COM{self.config.pressure_port.removeprefix('COM')}")
        self.recognition_status.set("Connecting")
        self._update_controls()

    def _disconnect_serial(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()
        if self.start_event is not None:
            self.start_event.clear()
        if self.cancel_capture_event is not None:
            self.cancel_capture_event.set()
        self.serial_status.set("Disconnecting")
        self.recognition_status.set("Disconnecting")
        self._update_controls()

    def _start_recognition(self) -> None:
        if self.collecting or self.recognizing:
            return
        if self.model is None or self.metadata is None or self.config is None:
            messagebox.showerror("Model unavailable", "Load a valid model first.")
            return

        self._clear_result()
        self.frame_count.set("0 / 50")
        self.error_message.set("")
        if self.mode.get() == self.CSV_REPLAY_MODE:
            if self.selected_csv is None:
                messagebox.showerror("CSV required", "Select a CSV file first.")
                return
            pressure = CsvReplayPressureSource(
                self.selected_csv,
                self.config.simulation_frame_interval_seconds,
            )
            self._start_worker(
                pressure,
                single_capture=True,
                start_immediately=True,
            )
        else:
            if not self.serial_connected or not self._worker_is_alive():
                messagebox.showerror(
                    "Serial disconnected", "Connect COM4 before starting recognition."
                )
                return
            if self.start_event is None or self.cancel_capture_event is None:
                messagebox.showerror(
                    "Service unavailable", "The Serial service is not ready."
                )
                return
            self.cancel_capture_event.clear()
            self.start_event.set()

        self.collecting = True
        self.recognition_status.set("Collecting")
        self._update_controls()

    def _start_worker(
        self,
        pressure,
        *,
        single_capture: bool,
        start_immediately: bool,
    ) -> None:
        if self.model is None or self.metadata is None or self.config is None:
            raise RuntimeError("Cannot start collection without a loaded model.")
        self.stop_event = threading.Event()
        self.start_event = threading.Event()
        self.cancel_capture_event = threading.Event()
        if start_immediately:
            self.start_event.set()
        service = RealtimeRFAuthenticationService(
            self.config,
            pressure,
            self.model,
            self.metadata,
        )
        self.worker = threading.Thread(
            target=service.run,
            args=(
                self.stop_event,
                self.start_event,
                self.cancel_capture_event,
                self.event_queue.put,
                single_capture,
            ),
            daemon=True,
        )
        self.worker.start()

    def _stop_recognition(self) -> None:
        if not self.collecting:
            return
        if self.start_event is not None:
            self.start_event.clear()
        if self.cancel_capture_event is not None:
            self.cancel_capture_event.set()
        self.recognition_status.set("Stopping; discarding incomplete frames")
        self.stop_button.configure(state="disabled")

    def _clear_result(self) -> None:
        self.predicted_identity.set("-")
        self.confidence.set("-")
        self.result_threshold.set("-")
        self.decision.set("-")
        self._set_probability_text("")
        self.last_record = None
        self.error_message.set("")

    def _update_controls(self) -> None:
        worker_alive = self._worker_is_alive()
        model_loaded = self.model is not None
        csv_mode = self.mode.get() == self.CSV_REPLAY_MODE
        hardware_mode = self.mode.get() == self.HARDWARE_MODE
        busy = self.collecting or self.recognizing
        idle = not busy and not worker_alive

        self.model_box.configure(
            state="disabled" if worker_alive or busy else "readonly"
        )
        self.mode_box.configure(
            state="disabled" if worker_alive or busy else "readonly"
        )
        self.select_csv_button.configure(
            state="normal" if csv_mode and idle else "disabled"
        )
        self.connect_button.configure(
            state=(
                "normal"
                if hardware_mode and model_loaded and idle
                else "disabled"
            )
        )
        self.disconnect_button.configure(
            state=(
                "normal"
                if hardware_mode and worker_alive and self.serial_connected
                else "disabled"
            )
        )
        can_start = (
            model_loaded
            and not busy
            and (
                (csv_mode and self.selected_csv is not None and not worker_alive)
                or (hardware_mode and self.serial_connected and worker_alive)
            )
        )
        self.start_button.configure(state="normal" if can_start else "disabled")
        self.stop_button.configure(
            state="normal" if self.collecting else "disabled"
        )

    def _drain_events(self) -> None:
        try:
            while True:
                self._handle_event(self.event_queue.get_nowait())
        except queue.Empty:
            pass

        if self.worker is not None and not self.worker.is_alive():
            self.worker = None
            if self.mode.get() == self.HARDWARE_MODE:
                self.serial_connected = False
                self.serial_status.set("Not connected")
            elif self.mode.get() == self.CSV_REPLAY_MODE:
                self.serial_status.set("Not required (CSV Replay)")
            if not self.collecting:
                if self.mode.get() == self.HARDWARE_MODE:
                    self.recognition_status.set(
                        "Error"
                        if self.recognition_status.get() == "Error"
                        else "Disconnected"
                    )
        self._update_controls()
        if self._closing and not self._worker_is_alive():
            self.destroy()
            return
        self.after(100, self._drain_events)

    def _handle_event(self, event: dict[str, Any]) -> None:
        event_type = event.get("type")
        if event_type == "status":
            pressure_status = event.get("pressure")
            if pressure_status:
                if self.mode.get() == self.HARDWARE_MODE:
                    self.serial_status.set(pressure_status)
                    self.serial_connected = pressure_status != "Disconnected"
                else:
                    self.serial_status.set("Not required (CSV Replay)")
            if event.get("recognition") not in (None, "Disconnected"):
                self.recognition_status.set(event["recognition"])
        elif event_type == "capture_started":
            self.collecting = True
            self.frame_count.set("0 / 50")
            self.source_status.set(event["source"])
            self.recognition_status.set("Collecting")
            self._reset_live_reading()
        elif event_type == "frame":
            self.frame_count.set(f"{event['frame_index']} / {event['target_frame_count']}")
            values = event["values"]
            rows = [
                "  ".join(f"{value:6d}" for value in values[index : index + 4])
                for index in range(0, 16, 4)
            ]
            self.sensor_values.set("\n".join(rows))
            self._update_heatmap(values)
        elif event_type == "capture_cancelled":
            self.collecting = False
            self.recognizing = False
            self.frame_count.set("0 / 50")
            self._reset_live_reading()
            self.recognition_status.set("Waiting")
            self.error_message.set(event["message"])
        elif event_type == "recognizing":
            self.collecting = False
            self.recognizing = True
            self.recognition_status.set("Recognizing")
        elif event_type == "recognition_result":
            self.collecting = False
            self.recognizing = False
            self.last_record = event
            result = event.get("result")
            if result is not None:
                self._show_result(result)
                self.recognition_status.set("Completed")
                self.error_message.set("")
            else:
                self.predicted_identity.set("-")
                self.confidence.set("-")
                self.result_threshold.set(f"{event['threshold']:.8f}")
                self.decision.set("Not recognized")
                self.recognition_status.set("Error")
                self.error_message.set(event.get("error") or event["display_status"])
        elif event_type in {
            "sensor_error",
            "fatal_error",
            "persistence_error",
        }:
            self.collecting = False
            self.recognizing = False
            self.error_message.set(event.get("message", "Unknown realtime error"))
            self.recognition_status.set("Error")

    def _show_result(self, result: dict[str, Any]) -> None:
        self.predicted_identity.set(result["predicted_user"])
        self.confidence.set(f"{result['recognition_score']:.6f}")
        self.result_threshold.set(f"{result['threshold']:.8f}")
        self.decision.set(
            "Accepted (candidate)"
            if result["decision"] == "Accept"
            else "Rejected"
        )
        lines = [
            f"{name:<12} {probability:.6f}"
            for name, probability in result["probabilities"]
        ]
        self._set_probability_text("\n".join(lines))

    def _set_probability_text(self, text: str) -> None:
        self.probabilities.configure(state="normal")
        self.probabilities.delete("1.0", "end")
        self.probabilities.insert("1.0", text)
        self.probabilities.configure(state="disabled")

    def _update_heatmap(self, values: list[int]) -> None:
        maximum = max(max(values), 1)
        for index, value in enumerate(values):
            row, col = divmod(index, 4)
            ratio = min(value / maximum, 1.0)
            red = int(220 - 160 * ratio)
            green = int(238 - 90 * ratio)
            blue = int(255 - 25 * ratio)
            color = f"#{red:02x}{green:02x}{blue:02x}"
            self.heatmap.itemconfigure(self._heatmap_rectangles[row][col], fill=color)
            self.heatmap.itemconfigure(
                self._heatmap_text[row][col],
                text=str(value),
                fill="#17324d" if ratio < 0.65 else "#ffffff",
            )

    def _reset_live_reading(self) -> None:
        self.sensor_values.set("No frame received")
        self._update_heatmap([0] * 16)

    def _on_close(self) -> None:
        self._closing = True
        if self.stop_event is not None:
            self.stop_event.set()
        if self.start_event is not None:
            self.start_event.clear()
        if self.cancel_capture_event is not None:
            self.cancel_capture_event.set()
        if not self._worker_is_alive():
            self.destroy()


def main() -> None:
    RealtimeAverageEERAuthenticationApp().mainloop()


if __name__ == "__main__":
    main()
