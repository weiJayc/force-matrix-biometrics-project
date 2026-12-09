from __future__ import annotations

from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from AI.authentication.offline_rf_recognition.recognizer import (
    RecognitionError,
    load_model,
    recognize,
)

from .config import RealtimeConfig
from .pressure_sources import CsvReplayPressureSource, SerialPressureSource
from .service import RealtimeAuthenticationService
from .ultrasonic import ManualUltrasonicSimulator


class RealtimeAuthenticationApp(tk.Tk):
    SIMULATION_MODE = "Software simulation (CSV replay)"
    SERIAL_TEST_MODE = "Pressure serial + simulated ultrasonic"

    def __init__(self) -> None:
        super().__init__()
        self.title("Realtime Random Forest Authentication Prototype")
        self.geometry("1120x760")
        self.minsize(980, 680)

        self.config = RealtimeConfig()
        self.event_queue: queue.Queue[dict] = queue.Queue()
        self.stop_event: threading.Event | None = None
        self.worker: threading.Thread | None = None
        self.model = None
        self.ultrasonic = ManualUltrasonicSimulator()
        self.selected_csv: Path | None = None
        self.last_record: dict | None = None
        self._heatmap_rectangles: list[list[int]] = []
        self._heatmap_text: list[list[int]] = []

        self.model_status = tk.StringVar(value="Loading...")
        self.pressure_status = tk.StringVar(value="Disconnected")
        self.ultrasonic_status = tk.StringVar(value="Manual simulator; physical adapter unavailable")
        self.system_status = tk.StringVar(value="Stopped")
        self.distance_status = tk.StringVar(value="--")
        self.threshold_status = tk.StringVar(
            value=f"{self.config.ultrasonic_trigger_distance_cm:.1f} cm"
        )
        self.file_status = tk.StringVar(value="No replay CSV selected")
        self.mode = tk.StringVar(value=self.SIMULATION_MODE)
        self.frame_count = tk.StringVar(value="0")
        self.grip_status = tk.StringVar(value="NO_CONTACT")
        self.sensor_values = tk.StringVar(value="No frame received")
        self.predicted_identity = tk.StringVar(value="-")
        self.confidence = tk.StringVar(value="-")
        self.decision = tk.StringVar(value="-")
        self.threshold_result = tk.StringVar(value=f"{self.config.eer_threshold:.6f}")
        self.error_message = tk.StringVar(value="")
        self.record_summary = tk.StringVar(value="No recognition record yet.")
        self.near_button_text = tk.StringVar(value="Simulate person near")

        self._build_layout()
        self._load_model()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._drain_events)

    def _build_layout(self) -> None:
        root = ttk.Frame(self, padding=12)
        root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=1)
        root.columnconfigure(1, weight=1)
        root.rowconfigure(2, weight=1)
        root.rowconfigure(3, weight=1)

        status = ttk.LabelFrame(root, text="System status", padding=8)
        status.grid(row=0, column=0, columnspan=2, sticky="ew")
        for column in range(4):
            status.columnconfigure(column, weight=1)
        self._status_label(status, "Model", self.model_status, 0)
        self._status_label(status, "Pressure sensor", self.pressure_status, 1)
        self._status_label(status, "Ultrasonic sensor", self.ultrasonic_status, 2)
        self._status_label(status, "System", self.system_status, 3)

        controls = ttk.LabelFrame(root, text="Controls", padding=8)
        controls.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        controls.columnconfigure(1, weight=1)
        ttk.Label(controls, text="Mode").grid(row=0, column=0, sticky="w")
        self.mode_box = ttk.Combobox(
            controls,
            textvariable=self.mode,
            values=(self.SIMULATION_MODE, self.SERIAL_TEST_MODE),
            state="readonly",
            width=38,
        )
        self.mode_box.grid(row=0, column=1, sticky="w", padx=(8, 16))
        ttk.Button(controls, text="Select replay CSV", command=self._select_csv).grid(
            row=0, column=2, padx=4
        )
        ttk.Label(controls, textvariable=self.file_status).grid(
            row=0, column=3, sticky="w", padx=(8, 12)
        )
        self.start_button = ttk.Button(controls, text="Start system", command=self._start)
        self.start_button.grid(row=0, column=4, padx=4)
        self.stop_button = ttk.Button(
            controls, text="Stop system", command=self._stop, state="disabled"
        )
        self.stop_button.grid(row=0, column=5, padx=4)
        self.manual_test_button = ttk.Button(
            controls, text="Manual CSV recognition", command=self._manual_test
        )
        self.manual_test_button.grid(row=0, column=6, padx=4)
        self.near_button = ttk.Button(
            controls,
            textvariable=self.near_button_text,
            command=self._toggle_simulated_distance,
        )
        self.near_button.grid(row=1, column=0, sticky="w", pady=(8, 0))
        ttk.Label(
            controls,
            text="Simulation/manual trigger only; the physical ultrasonic device and protocol are not configured.",
            wraplength=680,
        ).grid(row=1, column=1, columnspan=6, sticky="w", padx=(8, 0), pady=(8, 0))

        live = ttk.LabelFrame(root, text="Live sensor and grip state", padding=8)
        live.grid(row=2, column=0, sticky="nsew", padx=(0, 4), pady=(8, 0))
        live.columnconfigure(0, weight=1)
        live.rowconfigure(3, weight=1)
        ttk.Label(live, text="Ultrasonic distance").grid(row=0, column=0, sticky="w")
        ttk.Label(live, textvariable=self.distance_status).grid(row=0, column=1, sticky="w")
        ttk.Label(live, text="Trigger threshold").grid(row=1, column=0, sticky="w")
        ttk.Label(live, textvariable=self.threshold_status).grid(row=1, column=1, sticky="w")
        ttk.Label(live, text="Collected frames").grid(row=2, column=0, sticky="w")
        ttk.Label(live, textvariable=self.frame_count).grid(row=2, column=1, sticky="w")
        ttk.Label(live, text="Grip detector").grid(row=3, column=0, sticky="nw", pady=(8, 0))
        ttk.Label(live, textvariable=self.grip_status).grid(row=3, column=1, sticky="nw", pady=(8, 0))
        self.heatmap = tk.Canvas(live, width=260, height=260, highlightthickness=0)
        self.heatmap.grid(row=4, column=0, columnspan=2, sticky="nsew", pady=(8, 4))
        self._build_heatmap()
        ttk.Label(live, text="Sensor values (row-major)").grid(
            row=5, column=0, columnspan=2, sticky="w"
        )
        ttk.Label(
            live,
            textvariable=self.sensor_values,
            font=("Consolas", 9),
            justify="left",
        ).grid(row=6, column=0, columnspan=2, sticky="w")

        result = ttk.LabelFrame(root, text="Recognition result", padding=8)
        result.grid(row=2, column=1, sticky="nsew", padx=(4, 0), pady=(8, 0))
        result.columnconfigure(1, weight=1)
        for row, (title, variable) in enumerate(
            (
                ("Predicted identity", self.predicted_identity),
                ("Confidence", self.confidence),
                ("EER threshold", self.threshold_result),
                ("Decision", self.decision),
            )
        ):
            ttk.Label(result, text=title).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Label(result, textvariable=variable).grid(
                row=row, column=1, sticky="w", padx=(12, 0), pady=3
            )
        ttk.Label(result, text="Class probabilities (descending)").grid(
            row=4, column=0, columnspan=2, sticky="w", pady=(8, 4)
        )
        self.probabilities = tk.Text(result, height=11, width=42, state="disabled")
        self.probabilities.grid(row=5, column=0, columnspan=2, sticky="nsew")
        result.rowconfigure(5, weight=1)

        footer = ttk.Frame(root)
        footer.grid(row=3, column=0, columnspan=2, sticky="nsew", pady=(8, 0))
        footer.columnconfigure(0, weight=1)
        ttk.Label(footer, text="Most recent record").grid(row=0, column=0, sticky="w")
        ttk.Label(footer, textvariable=self.record_summary, wraplength=900).grid(
            row=1, column=0, sticky="w"
        )
        ttk.Label(
            footer,
            textvariable=self.error_message,
            foreground="red",
            wraplength=900,
        ).grid(row=2, column=0, sticky="w", pady=(6, 0))
        ttk.Button(
            footer,
            text="View latest record",
            command=self._view_latest_record,
        ).grid(row=1, column=1, sticky="e", padx=(8, 0))
        ttk.Label(
            footer,
            text="Prototype only: EER is an experimental operating point, not a deployment security threshold.",
            wraplength=900,
        ).grid(row=3, column=0, sticky="w", pady=(6, 0))

    @staticmethod
    def _status_label(
        parent: ttk.LabelFrame,
        title: str,
        variable: tk.StringVar,
        column: int,
    ) -> None:
        ttk.Label(parent, text=f"{title}:").grid(row=0, column=column, sticky="w")
        ttk.Label(parent, textvariable=variable, wraplength=220).grid(
            row=1, column=column, sticky="w"
        )

    def _build_heatmap(self) -> None:
        cell = 60
        for row in range(4):
            rect_row: list[int] = []
            text_row: list[int] = []
            for col in range(4):
                x0, y0 = col * cell, row * cell
                rectangle = self.heatmap.create_rectangle(
                    x0 + 2,
                    y0 + 2,
                    x0 + cell - 2,
                    y0 + cell - 2,
                    fill="#dceeff",
                    outline="#64748b",
                    width=1,
                )
                text = self.heatmap.create_text(
                    x0 + cell / 2,
                    y0 + cell / 2,
                    text="0",
                    fill="#17324d",
                    font=("Consolas", 10),
                )
                rect_row.append(rectangle)
                text_row.append(text)
            self._heatmap_rectangles.append(rect_row)
            self._heatmap_text.append(text_row)

    def _load_model(self) -> None:
        try:
            self.model = load_model()
            self.model_status.set("Loaded: 7 classes / 67 features")
        except RecognitionError as error:
            self.model_status.set("Load failed")
            self.error_message.set(str(error))
            self.start_button.configure(state="disabled")
            self.manual_test_button.configure(state="disabled")

    def _select_csv(self) -> None:
        filename = filedialog.askopenfilename(
            title="Select an existing 50x16 pressure CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if filename:
            self.selected_csv = Path(filename)
            self.file_status.set(self.selected_csv.name)
            self.error_message.set("")

    def _start(self) -> None:
        if self.model is None:
            messagebox.showerror("Model error", "The trained Random Forest model is not loaded.")
            return
        if self.selected_csv is None and self.mode.get() == self.SIMULATION_MODE:
            messagebox.showerror("CSV required", "Select an existing CSV for pressure replay.")
            return
        if self.worker is not None and self.worker.is_alive():
            return

        if self.mode.get() == self.SIMULATION_MODE:
            pressure = CsvReplayPressureSource(
                self.selected_csv,
                self.config.simulation_frame_interval_seconds,
            )
        else:
            pressure = SerialPressureSource(self.config)

        self.stop_event = threading.Event()
        service = RealtimeAuthenticationService(
            self.config,
            self.ultrasonic,
            pressure,
            self.model,
        )
        self.worker = threading.Thread(
            target=service.run,
            args=(self.stop_event, self.event_queue.put),
            daemon=True,
        )
        self.worker.start()
        self.system_status.set("Starting")
        self.pressure_status.set("Connecting" if self.mode.get() != self.SIMULATION_MODE else "Replay ready")
        self.ultrasonic_status.set("Manual simulator (not physical hardware)")
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        self.manual_test_button.configure(state="disabled")
        self.error_message.set("")

    def _stop(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()
            self.system_status.set("Stopping")
            self.stop_button.configure(state="disabled")

    def _toggle_simulated_distance(self) -> None:
        near = not self.ultrasonic.person_near
        self.ultrasonic.set_person_near(near)
        self.near_button_text.set(
            "Simulate person away" if near else "Simulate person near"
        )

    def _manual_test(self) -> None:
        if self.model is None:
            return
        filename = filedialog.askopenfilename(
            title="Select a 50x16 CSV for one-off recognition",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not filename:
            return
        self.manual_test_button.configure(state="disabled")
        self.error_message.set("")
        thread = threading.Thread(
            target=self._manual_test_worker,
            args=(Path(filename),),
            daemon=True,
        )
        thread.start()

    def _manual_test_worker(self, csv_path: Path) -> None:
        try:
            result = recognize(
                csv_path,
                self.model,
                threshold=self.config.eer_threshold,
            )
            self.event_queue.put(
                {"type": "manual_result", "result": result, "csv_path": str(csv_path)}
            )
        except RecognitionError as error:
            self.event_queue.put({"type": "manual_error", "message": str(error)})

    def _drain_events(self) -> None:
        try:
            while True:
                self._handle_event(self.event_queue.get_nowait())
        except queue.Empty:
            pass

        if self.worker is not None and not self.worker.is_alive():
            self.worker = None
            self.start_button.configure(state="normal" if self.model is not None else "disabled")
            self.stop_button.configure(state="disabled")
            self.manual_test_button.configure(
                state="normal" if self.model is not None else "disabled"
            )
        self.after(100, self._drain_events)

    def _handle_event(self, event: dict) -> None:
        event_type = event.get("type")
        if event_type == "status":
            if "pressure" in event:
                self.pressure_status.set(event["pressure"])
            if "ultrasonic" in event:
                self.ultrasonic_status.set("Manual simulator (not physical hardware)")
            if "system" in event:
                self.system_status.set(event["system"])
        elif event_type == "telemetry":
            distance = event.get("distance_cm")
            self.distance_status.set("--" if distance is None else f"{distance:.2f} cm")
            if not self.system_status.get().startswith("Capturing"):
                self.system_status.set(
                    "Waiting for person" if event.get("armed") else "Waiting to rearm"
                )
        elif event_type == "capture_started":
            self.frame_count.set("0")
            self.grip_status.set("NO_CONTACT")
            self.system_status.set("Capturing grip")
            self.record_summary.set(f"Capture started: {event['record_id']}")
        elif event_type == "frame":
            values = event["values"]
            self.frame_count.set(str(event["frame_index"]))
            self.grip_status.set(event["grip_state"])
            rows = [
                "  ".join(f"{value:6d}" for value in values[index : index + 4])
                for index in range(0, 16, 4)
            ]
            self.sensor_values.set("\n".join(rows))
            self._update_heatmap(values)
        elif event_type == "recognition_result":
            self.last_record = event
            result = event.get("result")
            self.system_status.set("Recognition complete")
            self.record_summary.set(
                f"{event['record_id']} | {event['frame_count']} frames | "
                f"{event.get('raw_csv_path') or 'no raw CSV'}"
            )
            if result:
                self._show_result(result)
                self.error_message.set("")
            else:
                self.predicted_identity.set("-")
                self.confidence.set("-")
                self.decision.set(event["display_status"])
                self.error_message.set(event.get("error") or "Recognition was not performed.")
        elif event_type == "manual_result":
            self._show_result(event["result"])
            self.record_summary.set(f"Manual CSV test: {event['csv_path']}")
            self.manual_test_button.configure(state="normal")
            self.error_message.set("")
        elif event_type == "manual_error":
            self.error_message.set(event["message"])
            self.manual_test_button.configure(state="normal")
        elif event_type in {"sensor_error", "sensor_warning", "fatal_error", "persistence_error"}:
            self.error_message.set(event.get("message", "Unknown realtime error"))
            if event_type == "fatal_error":
                self.system_status.set("Error")

    def _show_result(self, result: dict) -> None:
        self.predicted_identity.set(result["predicted_identity"])
        self.confidence.set(f"{result['confidence']:.6f}")
        self.threshold_result.set(f"{result['threshold']:.6f}")
        self.decision.set(
            "ACCEPT - 實驗門檻通過"
            if result["acceptance"] == "Accept"
            else "拒絕辨識"
        )
        lines = [
            f"{name:<12} {probability:.6f}"
            for name, probability in result["probabilities"]
        ]
        self.probabilities.configure(state="normal")
        self.probabilities.delete("1.0", "end")
        self.probabilities.insert("1.0", "\n".join(lines))
        self.probabilities.configure(state="disabled")

    def _view_latest_record(self) -> None:
        if self.last_record is None:
            messagebox.showinfo("Latest record", "No completed record is available.")
            return
        result = self.last_record.get("result")
        lines = [
            f"Record ID: {self.last_record.get('record_id')}",
            f"Frames: {self.last_record.get('frame_count')}",
            f"Trigger distance: {self.last_record.get('trigger_distance_cm')} cm",
            f"Raw CSV: {self.last_record.get('raw_csv_path') or 'not written'}",
        ]
        if result:
            lines.extend(
                [
                    f"Predicted identity: {result['predicted_identity']}",
                    f"Confidence: {result['confidence']:.6f}",
                    f"Threshold: {result['threshold']:.6f}",
                    f"Decision: {result['acceptance']}",
                    "Probabilities:",
                    *[
                        f"  {name}: {probability:.6f}"
                        for name, probability in result["probabilities"]
                    ],
                ]
            )
        else:
            lines.append(f"Recognition status: {self.last_record.get('error')}")
        messagebox.showinfo("Latest recognition record", "\n".join(lines))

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

    def _on_close(self) -> None:
        if self.stop_event is not None:
            self.stop_event.set()
        self.destroy()


def main() -> None:
    RealtimeAuthenticationApp().mainloop()


if __name__ == "__main__":
    main()
