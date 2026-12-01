from __future__ import annotations

from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

from .recognizer import (
    RecognitionError,
    append_batch_log,
    available_model_types,
    load_model,
    recognize_many,
)


class AverageEEROfflineRFApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Average EER Offline RF Recognizer")
        self.geometry("1080x760")
        self.minsize(900, 640)

        model_types = available_model_types()
        self.model_type = tk.StringVar(value=model_types[0] if model_types else "")
        self.model_status = tk.StringVar(value="Select a model type.")
        self.class_count = tk.StringVar(value="-")
        self.feature_count = tk.StringVar(value="-")
        self.average_eer = tk.StringVar(value="-")
        self.threshold = tk.StringVar(value="-")
        self.files_status = tk.StringVar(value="No CSV files selected")
        self.batch_summary = tk.StringVar(value="No recognition run yet.")
        self.message = tk.StringVar(value="")
        self.detail_title = tk.StringVar(
            value="Select a result row to view class probabilities."
        )

        self.model = None
        self.metadata: dict[str, Any] | None = None
        self.csv_paths: tuple[Path, ...] = ()
        self.results: list[dict[str, Any]] = []
        self.event_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self._build_layout()
        self._load_selected_model()
        self.protocol("WM_DELETE_WINDOW", self.destroy)
        self.after(100, self._drain_events)

    def _build_layout(self) -> None:
        root = ttk.Frame(self, padding=14)
        root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)
        root.rowconfigure(3, weight=1)

        model_frame = ttk.LabelFrame(root, text="Model selection and status", padding=10)
        model_frame.grid(row=0, column=0, sticky="ew")
        model_frame.columnconfigure(1, weight=1)

        ttk.Label(model_frame, text="Model Type").grid(row=0, column=0, sticky="w")
        self.model_type_box = ttk.Combobox(
            model_frame,
            textvariable=self.model_type,
            values=available_model_types(),
            state="readonly",
            width=22,
        )
        self.model_type_box.grid(row=0, column=1, sticky="w", padx=(8, 24))
        self.model_type_box.bind("<<ComboboxSelected>>", self._on_model_type_changed)
        ttk.Label(model_frame, text="Model Status").grid(
            row=0, column=2, sticky="w"
        )
        ttk.Label(model_frame, textvariable=self.model_status).grid(
            row=0, column=3, sticky="w", padx=(8, 0)
        )

        info_frame = ttk.Frame(model_frame)
        info_frame.grid(row=1, column=0, columnspan=4, sticky="ew", pady=(10, 0))
        for column, (label, variable) in enumerate(
            (
                ("Number of Classes", self.class_count),
                ("Number of Features", self.feature_count),
                ("Average EER (mean curves)", self.average_eer),
                ("Average EER Threshold", self.threshold),
            )
        ):
            item = ttk.Frame(info_frame)
            item.grid(row=0, column=column, sticky="w", padx=(0, 24))
            ttk.Label(item, text=label).pack(anchor="w")
            ttk.Label(item, textvariable=variable).pack(anchor="w")

        file_frame = ttk.LabelFrame(root, text="CSV selection and recognition", padding=10)
        file_frame.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        file_frame.columnconfigure(1, weight=1)
        self.select_button = ttk.Button(
            file_frame, text="Select CSV file(s)", command=self._select_csvs
        )
        self.select_button.grid(row=0, column=0, sticky="w")
        ttk.Label(file_frame, textvariable=self.files_status).grid(
            row=0, column=1, sticky="w", padx=(10, 0)
        )
        self.clear_button = ttk.Button(
            file_frame, text="Clear selection", command=self._clear_csvs
        )
        self.clear_button.grid(row=0, column=2, padx=(8, 0))
        self.run_button = ttk.Button(
            file_frame, text="Run Recognition", command=self._run_batch
        )
        self.run_button.grid(row=0, column=3, padx=(8, 0))
        ttk.Label(
            file_frame,
            text=(
                "Choose one or more 50-frame CSVs. Labels are read only after prediction "
                "for optional evaluation; they do not affect the model or decision."
            ),
            wraplength=950,
        ).grid(row=1, column=0, columnspan=4, sticky="w", pady=(8, 0))

        result_frame = ttk.LabelFrame(root, text="Recognition results", padding=8)
        result_frame.grid(row=2, column=0, sticky="nsew", pady=(10, 0))
        result_frame.columnconfigure(0, weight=1)
        result_frame.rowconfigure(1, weight=1)
        ttk.Label(result_frame, textvariable=self.batch_summary).grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )

        columns = (
            "file",
            "label",
            "predicted",
            "score",
            "threshold",
            "decision",
            "verification",
            "status",
        )
        self.result_table = ttk.Treeview(
            result_frame,
            columns=columns,
            show="headings",
            selectmode="browse",
            height=12,
        )
        headings = {
            "file": ("CSV file", 190),
            "label": ("Label (evaluation only)", 150),
            "predicted": ("Predicted User", 145),
            "score": ("Recognition Score", 115),
            "threshold": ("Threshold", 105),
            "decision": ("Accept / Reject", 115),
            "verification": ("Verification Result", 165),
            "status": ("Status", 85),
        }
        for column, (heading, width) in headings.items():
            self.result_table.heading(column, text=heading)
            self.result_table.column(column, width=width, minwidth=70, anchor="w")
        self.result_table.grid(row=1, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(
            result_frame, orient="vertical", command=self.result_table.yview
        )
        scrollbar.grid(row=1, column=1, sticky="ns")
        self.result_table.configure(yscrollcommand=scrollbar.set)
        self.result_table.bind("<<TreeviewSelect>>", self._show_selected_details)

        details_frame = ttk.LabelFrame(root, text="Selected result details", padding=8)
        details_frame.grid(row=3, column=0, sticky="nsew", pady=(10, 0))
        details_frame.columnconfigure(0, weight=1)
        details_frame.rowconfigure(1, weight=1)
        ttk.Label(details_frame, textvariable=self.detail_title, wraplength=950).grid(
            row=0, column=0, sticky="w", pady=(0, 5)
        )
        self.probability_text = tk.Text(
            details_frame, height=8, wrap="word", state="disabled"
        )
        self.probability_text.grid(row=1, column=0, sticky="nsew")

        footer = ttk.Frame(root)
        footer.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        footer.columnconfigure(0, weight=1)
        ttk.Label(
            footer,
            textvariable=self.message,
            foreground="red",
            wraplength=950,
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            footer,
            text=(
                "Experimental threshold transfer: the EER curves used seven-class "
                "scenario models; the selected model has eight classes. This prototype "
                "uses the requested paired threshold, but its eight-class calibration "
                "has not been independently measured."
            ),
            wraplength=950,
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))

    def _on_model_type_changed(self, _event=None) -> None:
        self._load_selected_model()
        self._clear_results()

    def _load_selected_model(self) -> None:
        self.model = None
        self.metadata = None
        self.model_status.set("Loading saved model and paired EER threshold...")
        self.class_count.set("-")
        self.feature_count.set("-")
        self.average_eer.set("-")
        self.threshold.set("-")
        self.run_button.configure(state="disabled")
        try:
            model, metadata = load_model(self.model_type.get())
        except RecognitionError as error:
            self.model_status.set("Model load failed.")
            self.message.set(str(error))
            return

        self.model = model
        self.metadata = metadata
        self.model_status.set(f"Loaded {metadata['model_type']} 8-class model.")
        self.class_count.set(str(len(model.classes_)))
        self.feature_count.set(str(model.n_features_in_))
        self.average_eer.set(f"{metadata['average_eer']:.8f}")
        self.threshold.set(f"{metadata['threshold']:.8f}")
        self.message.set("")
        if self.csv_paths and (self.worker is None or not self.worker.is_alive()):
            self.run_button.configure(state="normal")

    def _select_csvs(self) -> None:
        filenames = filedialog.askopenfilenames(
            title="Select one or more 50x16 pressure CSV files",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if filenames:
            self.csv_paths = tuple(Path(filename) for filename in filenames)
            self.files_status.set(f"{len(self.csv_paths)} CSV file(s) selected")
            self.message.set("")
            self._clear_results()
            self.run_button.configure(
                state="normal" if self.model is not None else "disabled"
            )

    def _clear_csvs(self) -> None:
        self.csv_paths = ()
        self.files_status.set("No CSV files selected")
        self._clear_results()
        self.run_button.configure(state="disabled")
        self.message.set("")

    def _clear_results(self) -> None:
        for item in self.result_table.get_children():
            self.result_table.delete(item)
        self.results = []
        self.batch_summary.set("No recognition run yet.")
        self.detail_title.set("Select a result row to view class probabilities.")
        self._set_probability_text("")

    def _run_batch(self) -> None:
        if self.model is None or self.metadata is None:
            messagebox.showerror("Model unavailable", "The selected model is not loaded.")
            return
        if not self.csv_paths:
            messagebox.showerror("No CSV selected", "Select one or more CSV files first.")
            return
        if self.worker is not None and self.worker.is_alive():
            return

        model = self.model
        metadata = self.metadata
        paths = self.csv_paths
        self.run_button.configure(state="disabled")
        self.model_type_box.configure(state="disabled")
        self.select_button.configure(state="disabled")
        self.clear_button.configure(state="disabled")
        self.model_status.set("Recognizing CSV batch...")
        self.message.set("")

        def run_in_background() -> None:
            try:
                results, summary = recognize_many(paths, model, metadata)
                log_path = append_batch_log(results, summary, metadata)
            except (OSError, ValueError, TypeError, RecognitionError) as error:
                self.event_queue.put({"error": str(error)})
                return
            self.event_queue.put(
                {"results": results, "summary": summary, "log_path": log_path}
            )

        self.worker = threading.Thread(target=run_in_background, daemon=True)
        self.worker.start()

    def _drain_events(self) -> None:
        try:
            while True:
                event = self.event_queue.get_nowait()
                if "error" in event:
                    self.model_status.set("Recognition failed.")
                    self.message.set(event["error"])
                    self.model_type_box.configure(state="readonly")
                    self.select_button.configure(state="normal")
                    self.clear_button.configure(state="normal")
                    if self.model is not None and self.csv_paths:
                        self.run_button.configure(state="normal")
                    continue
                self.results = event["results"]
                self._populate_results()
                summary = event["summary"]
                accuracy = summary["labeled_decision_accuracy"]
                accuracy_text = "N/A" if accuracy is None else f"{accuracy:.1%}"
                self.batch_summary.set(
                    f"Total: {summary['total']} | Processed: {summary['processed']} | "
                    f"Errors: {summary['errors']} | Accept: {summary['accepted']} | "
                    f"Reject: {summary['rejected']} | Labeled decision accuracy: {accuracy_text}"
                )
                self.model_status.set(f"Loaded {self.model_type.get()} 8-class model.")
                self.message.set(f"Recognition log appended: {event['log_path']}")
                self.model_type_box.configure(state="readonly")
                self.select_button.configure(state="normal")
                self.clear_button.configure(state="normal")
                if self.csv_paths:
                    self.run_button.configure(state="normal")
        except queue.Empty:
            pass
        self.after(100, self._drain_events)

    def _populate_results(self) -> None:
        for item in self.result_table.get_children():
            self.result_table.delete(item)
        for index, result in enumerate(self.results):
            score = (
                "-"
                if result["recognition_score"] is None
                else f"{result['recognition_score']:.6f}"
            )
            self.result_table.insert(
                "",
                "end",
                iid=str(index),
                values=(
                    result["csv_file"],
                    result["true_label"] or "-",
                    result["predicted_user"] or "-",
                    score,
                    f"{result['threshold']:.8f}",
                    result["decision"] or "-",
                    result["verification_result"],
                    result["status"],
                ),
            )

    def _show_selected_details(self, _event=None) -> None:
        selection = self.result_table.selection()
        if not selection:
            return
        result = self.results[int(selection[0])]
        self.detail_title.set(
            f"{result['csv_file']} | Verification: {result['verification_result']} | "
            f"Label role: {result['label_role']}"
        )
        if result["status"] == "Error":
            self._set_probability_text(result["error"] or "Unable to process this CSV.")
            return
        lines = [
            f"{name}: {probability:.6f}"
            for name, probability in result["probabilities"]
        ]
        self._set_probability_text("\n".join(lines))

    def _set_probability_text(self, text: str) -> None:
        self.probability_text.configure(state="normal")
        self.probability_text.delete("1.0", "end")
        self.probability_text.insert("1.0", text)
        self.probability_text.configure(state="disabled")


def main() -> None:
    AverageEEROfflineRFApp().mainloop()


if __name__ == "__main__":
    main()
