from __future__ import annotations

from pathlib import Path
import queue
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any

from .recognizer import (
    ScenarioModel,
    append_batch_log,
    available_model_types,
    available_scenarios,
    load_scenario,
    recognize_many,
)


class AllUnknownsOfflineRFApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("All Unknowns EER Offline RF Recognizer")
        self.geometry("1060x760")
        self.minsize(900, 640)

        model_types = available_model_types()
        self.model_type = tk.StringVar(value=model_types[0] if model_types else "")
        self.unknown_user = tk.StringVar(value="")
        self.model_status = tk.StringVar(value="Select an experiment scenario.")
        self.model_info = tk.StringVar(value="")
        self.files_status = tk.StringVar(value="No CSV files selected")
        self.batch_summary = tk.StringVar(value="No test run yet.")
        self.message = tk.StringVar(value="")
        self.detail_title = tk.StringVar(value="Select a result row to view class probabilities.")

        self.scenario: ScenarioModel | None = None
        self.csv_paths: tuple[Path, ...] = ()
        self.results: list[dict[str, Any]] = []
        self.event_queue: queue.Queue[dict[str, Any]] = queue.Queue()
        self.worker: threading.Thread | None = None
        self._build_layout()
        self._refresh_scenarios(load=True)
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._drain_events)

    def _build_layout(self) -> None:
        root = ttk.Frame(self, padding=14)
        root.pack(fill="both", expand=True)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(2, weight=1)
        root.rowconfigure(3, weight=1)

        model_frame = ttk.LabelFrame(root, text="Model selection", padding=10)
        model_frame.grid(row=0, column=0, sticky="ew")
        model_frame.columnconfigure(1, weight=1)
        model_frame.columnconfigure(3, weight=1)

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

        ttk.Label(model_frame, text="Unknown scenario (held-out user)").grid(
            row=0, column=2, sticky="w"
        )
        self.unknown_box = ttk.Combobox(
            model_frame,
            textvariable=self.unknown_user,
            state="readonly",
            width=20,
        )
        self.unknown_box.grid(row=0, column=3, sticky="w", padx=(8, 12))
        self.unknown_box.bind("<<ComboboxSelected>>", self._on_scenario_changed)

        ttk.Label(model_frame, text="Model status").grid(
            row=1, column=0, sticky="w", pady=(10, 0)
        )
        ttk.Label(
            model_frame,
            textvariable=self.model_status,
            wraplength=800,
        ).grid(row=1, column=1, columnspan=3, sticky="w", padx=(8, 0), pady=(10, 0))
        ttk.Label(model_frame, textvariable=self.model_info, wraplength=900).grid(
            row=2, column=0, columnspan=4, sticky="w", pady=(6, 0)
        )

        file_frame = ttk.LabelFrame(root, text="CSV selection and recognition", padding=10)
        file_frame.grid(row=1, column=0, sticky="ew", pady=(10, 0))
        file_frame.columnconfigure(1, weight=1)
        ttk.Button(file_frame, text="Select CSV file(s)", command=self._select_csvs).grid(
            row=0, column=0, sticky="w"
        )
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
                "The selected scenario fixes the model and its own EER threshold. "
                "CSV labels are used only for post-prediction evaluation."
            ),
            wraplength=900,
        ).grid(row=1, column=0, columnspan=4, sticky="w", pady=(8, 0))

        result_frame = ttk.LabelFrame(root, text="Per-file results", padding=8)
        result_frame.grid(row=2, column=0, sticky="nsew", pady=(10, 0))
        result_frame.columnconfigure(0, weight=1)
        result_frame.rowconfigure(1, weight=1)
        ttk.Label(result_frame, textvariable=self.batch_summary).grid(
            row=0, column=0, sticky="w", pady=(0, 6)
        )

        columns = (
            "file",
            "label",
            "label_role",
            "candidate",
            "confidence",
            "threshold",
            "decision",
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
            "file": ("CSV file", 180),
            "label": ("Label (evaluation only)", 135),
            "label_role": ("Label role", 140),
            "candidate": ("Predicted candidate", 145),
            "confidence": ("Confidence", 95),
            "threshold": ("Threshold", 95),
            "decision": ("Decision", 110),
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
        ttk.Label(details_frame, textvariable=self.detail_title, wraplength=900).grid(
            row=0, column=0, sticky="w", pady=(0, 5)
        )
        self.probability_text = tk.Text(
            details_frame,
            height=8,
            wrap="word",
            state="disabled",
        )
        self.probability_text.grid(row=1, column=0, sticky="nsew")

        footer = ttk.Frame(root)
        footer.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        footer.columnconfigure(0, weight=1)
        ttk.Label(
            footer,
            textvariable=self.message,
            foreground="red",
            wraplength=900,
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            footer,
            text=(
                "Prototype evaluation only: EER thresholds come from each scenario's fixed test predictions; "
                "they are not independent deployment calibration."
            ),
            wraplength=900,
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))

    def _on_model_type_changed(self, _event=None) -> None:
        self._refresh_scenarios(load=True)

    def _on_scenario_changed(self, _event=None) -> None:
        self._load_selected_scenario()

    def _refresh_scenarios(self, load: bool) -> None:
        self.scenario = None
        self.model_status.set("Loading saved scenarios...")
        self.model_info.set("")
        try:
            scenarios = available_scenarios(self.model_type.get())
        except RecognitionError as error:
            self.unknown_box.configure(values=())
            self.unknown_user.set("")
            self.model_status.set("No scenario models available.")
            self.message.set(str(error))
            self.run_button.configure(state="disabled")
            return

        self.unknown_box.configure(values=scenarios)
        current = self.unknown_user.get()
        selected = current if current in scenarios else ("Joanna" if "Joanna" in scenarios else (scenarios[0] if scenarios else ""))
        self.unknown_user.set(selected)
        if not selected:
            self.model_status.set("No saved scenario models found.")
            self.message.set("The experiment output folder contains no scenario PKLs.")
            self.run_button.configure(state="disabled")
            return
        if load:
            self._load_selected_scenario()

    def _load_selected_scenario(self) -> None:
        self.scenario = None
        self.model_info.set("")
        self.model_status.set("Loading selected saved PKL and scenario threshold...")
        self.run_button.configure(state="disabled")
        try:
            scenario = load_scenario(self.model_type.get(), self.unknown_user.get())
        except RecognitionError as error:
            self.model_status.set("Model load failed.")
            self.message.set(str(error))
            return

        self.scenario = scenario
        self.model_status.set(
            f"Loaded {scenario.model_type}; held-out Unknown: {scenario.unknown_user}"
        )
        eer_text = "N/A" if scenario.eer is None else f"{scenario.eer:.6f}"
        self.model_info.set(
            f"Registered classes ({len(scenario.enrolled_users)}): "
            f"{', '.join(scenario.enrolled_users)} | "
            f"Scenario EER: {eer_text} | "
            f"Scenario EER threshold: {scenario.threshold:.8f} "
            f"({scenario.eer_method}) | "
            f"Trees: {scenario.model.n_estimators} | "
            f"Features: {scenario.model.n_features_in_}"
        )
        self.message.set("")
        if self.worker is None or not self.worker.is_alive():
            self.run_button.configure(
                state="normal" if self.csv_paths else "disabled"
            )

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
                state="normal" if self.scenario is not None else "disabled"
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
        self.batch_summary.set("No test run yet.")
        self.detail_title.set("Select a result row to view class probabilities.")
        self._set_probability_text("")

    def _run_batch(self) -> None:
        if self.scenario is None:
            messagebox.showerror("Model unavailable", "Select a valid saved model scenario first.")
            return
        if not self.csv_paths:
            messagebox.showerror("No CSV selected", "Select one or more CSV files first.")
            return
        if self.worker is not None and self.worker.is_alive():
            return

        self._clear_results()
        self.message.set("Running offline recognition...")
        self.run_button.configure(state="disabled")
        self.model_type_box.configure(state="disabled")
        self.unknown_box.configure(state="disabled")
        paths = self.csv_paths
        scenario = self.scenario
        self.worker = threading.Thread(
            target=self._recognize_worker,
            args=(paths, scenario),
            daemon=True,
        )
        self.worker.start()

    def _recognize_worker(
        self,
        paths: tuple[Path, ...],
        scenario: ScenarioModel,
    ) -> None:
        try:
            results, summary = recognize_many(paths, scenario)
            log_error = None
            try:
                append_batch_log(results, summary, scenario)
            except OSError as error:
                log_error = f"Recognition completed, but the batch log could not be saved: {error}"
            self.event_queue.put(
                {
                    "type": "batch_complete",
                    "results": results,
                    "summary": summary,
                    "log_error": log_error,
                }
            )
        except Exception as error:
            self.event_queue.put({"type": "batch_error", "message": str(error)})

    def _drain_events(self) -> None:
        try:
            while True:
                event = self.event_queue.get_nowait()
                if event["type"] == "batch_complete":
                    self._display_batch(event)
                elif event["type"] == "batch_error":
                    self.message.set(f"Batch recognition failed: {event['message']}")
        except queue.Empty:
            pass

        if self.worker is not None and not self.worker.is_alive():
            self.worker = None
            self.model_type_box.configure(state="readonly")
            self.unknown_box.configure(state="readonly")
            if self.scenario is not None and self.csv_paths:
                self.run_button.configure(state="normal")
        self.after(100, self._drain_events)

    def _display_batch(self, event: dict[str, Any]) -> None:
        self.results = event["results"]
        summary = event["summary"]
        accuracy = summary["labeled_decision_accuracy"]
        accuracy_text = (
            "N/A"
            if accuracy is None
            else f"{accuracy * 100:.2f}% ({summary['correct_labeled_decisions']}/{summary['scored_labeled']})"
        )
        self.batch_summary.set(
            f"Total: {summary['total']} | Processed: {summary['processed']} | "
            f"Errors: {summary['errors']} | Accepted: {summary['accepted']} | "
            f"Rejected: {summary['rejected']} | "
            f"Registered correct accepts: {summary['correct_registered_accepts']}/"
            f"{summary['registered_labeled']} | "
            f"Held-out Unknown correctly rejected: {summary['correct_unknown_rejections']}/"
            f"{summary['held_out_unknown_labeled']} | "
            f"Labeled decision accuracy: {accuracy_text}"
        )

        for index, row in enumerate(self.results):
            decision = (
                "ACCEPT"
                if row.get("acceptance") == "Accept"
                else "REJECT"
                if row.get("acceptance") == "Reject"
                else "ERROR"
            )
            confidence = (
                f"{row['confidence']:.6f}" if row.get("confidence") is not None else "-"
            )
            threshold = (
                f"{row['threshold']:.6f}" if row.get("threshold") is not None else "-"
            )
            self.result_table.insert(
                "",
                "end",
                iid=str(index),
                values=(
                    row["csv_file"],
                    row.get("true_label") or "-",
                    row.get("label_role", "-"),
                    row.get("predicted_identity") or "-",
                    confidence,
                    threshold,
                    decision,
                    row["status"],
                ),
            )
        self.message.set(
            event.get("log_error")
            or "Completed. Labels are shown for evaluation only and did not select or affect the model prediction."
        )
        if self.results:
            first = self.result_table.get_children()[0]
            self.result_table.selection_set(first)
            self._show_selected_details()

    def _show_selected_details(self, _event=None) -> None:
        selection = self.result_table.selection()
        if not selection:
            return
        index = int(selection[0])
        row = self.results[index]
        self.detail_title.set(
            f"{row['csv_file']} | Model: {row.get('model_type')} / "
            f"Unknown={row.get('scenario_unknown_user')} | "
            f"Ground truth (evaluation only): {row.get('true_label') or 'Unavailable'} | "
            f"{row.get('error') or 'No input-format error'}"
        )
        probabilities = row.get("probabilities", [])
        if probabilities:
            text = "\n".join(
                f"{class_name:<14} {probability:.8f}"
                for class_name, probability in probabilities
            )
        else:
            text = row.get("error") or "No probability values."
        self._set_probability_text(text)

    def _set_probability_text(self, text: str) -> None:
        self.probability_text.configure(state="normal")
        self.probability_text.delete("1.0", "end")
        self.probability_text.insert("1.0", text)
        self.probability_text.configure(state="disabled")

    def _on_close(self) -> None:
        self.destroy()


def main() -> None:
    AllUnknownsOfflineRFApp().mainloop()


if __name__ == "__main__":
    main()
