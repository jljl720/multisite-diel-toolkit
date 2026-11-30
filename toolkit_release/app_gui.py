"""English Qt desktop front end for the multisite diel analysis toolkit."""
from __future__ import annotations

import json
import queue
import sys
import threading
import traceback
from pathlib import Path

import pandas as pd
from PyQt5.QtCore import QTimer
from PyQt5.QtWidgets import (
    QApplication, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QComboBox,
    QVBoxLayout, QWidget,
)

REQUIRED = ["site_id_std", "date", "hour", "candidate_label_richness"]
OPTIONAL = ["site_name_raw", "longitude", "latitude", "effort_verified"]
APP_DIR = Path(__file__).resolve().parent
PROJECT = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else APP_DIR.parent
ENGINE = PROJECT / "pipelines" / "paper_network" / "code"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))
import toolkit as T  # noqa: E402
import gothenburg_validation as GV


class App(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Multisite Diel Analysis Toolkit")
        self.resize(940, 730)
        self.setMinimumSize(820, 620)
        self.events: queue.Queue = queue.Queue()
        central = QWidget(self)
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(22, 20, 22, 18)
        title = QLabel("Multisite Diel Analysis Toolkit")
        title.setObjectName("title")
        layout.addWidget(title)
        subtitle = QLabel("Conditional prediction and optional evaluation")
        subtitle.setObjectName("subtitle")
        layout.addWidget(subtitle)

        form = QFormLayout()
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(10)
        self.input_edit = self._file_row(form, "Analysis file (CSV)", self._browse_input)
        self.validation_mode = QComboBox()
        self.validation_mode.addItem('Fit and predict targets', 'predict')
        self.validation_mode.addItem('Paper Gothenburg: two application pathways', 'paper')
        self.validation_mode.addItem('Validate application pathways (own CSV)', 'own')
        form.addRow('Analysis mode', self.validation_mode)
        self.target_edit = self._file_row(form, "Optional target file (CSV)", self._browse_targets)
        self.truth_edit = self._file_row(form, "Optional held-out truth (CSV)", self._browse_truth)
        self.output_edit = self._folder_row(form, "Output folder", str(PROJECT / "runs" / "gui_analysis"))
        self.bootstrap = QSpinBox()
        self.bootstrap.setRange(0, 5000)
        self.bootstrap.setSingleStep(50)
        self.bootstrap.setValue(100)
        form.addRow("Bootstrap replicates", self.bootstrap)
        layout.addLayout(form)
        self.mode_hint = QLabel()
        self.mode_hint.setWordWrap(True)
        self.mode_hint.setObjectName("hint")
        layout.addWidget(self.mode_hint)
        self.validation_mode.currentIndexChanged.connect(self._update_mode)
        self._update_mode()

        actions = QHBoxLayout()
        self.check_btn = QPushButton("Check Input")
        self.check_btn.clicked.connect(self.check_input)
        self.run_btn = QPushButton("Run Analysis")
        self.run_btn.setObjectName("primary")
        self.run_btn.clicked.connect(self.run_analysis)
        actions.addWidget(self.check_btn)
        actions.addWidget(self.run_btn)
        actions.addStretch(1)
        self.status = QLabel("Ready")
        self.status.setObjectName("status")
        actions.addWidget(self.status)
        layout.addLayout(actions)

        section = QLabel("Validation and missingness report")
        section.setObjectName("section")
        layout.addWidget(section)
        self.report = QPlainTextEdit()
        self.report.setReadOnly(True)
        self.report.setPlaceholderText("Select an analysis CSV and click Check Input.")
        layout.addWidget(self.report, 1)
        footer = QLabel("Required fields: site_id_std, date, hour, candidate_label_richness. Listed rows describe positive exports. An effort schedule is required to quantify recording gaps.")
        footer.setWordWrap(True)
        footer.setObjectName("hint")
        layout.addWidget(footer)
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #f7f9fc; color: #172334; font-family: 'Segoe UI'; font-size: 10pt; }
            QLabel#title { font-size: 19pt; font-weight: 700; color: #14253b; }
            QLabel#subtitle, QLabel#hint { color: #5c6b7e; }
            QLabel#subtitle { margin-bottom: 13px; }
            QLabel#section { font-size: 11pt; font-weight: 600; margin-top: 8px; }
            QLineEdit, QPlainTextEdit, QSpinBox { background: white; border: 1px solid #cbd4df; border-radius: 5px; padding: 7px; }
            QPlainTextEdit { font-family: Consolas, monospace; font-size: 9pt; }
            QPushButton { background: #e8eef6; border: 1px solid #cad5e3; border-radius: 5px; padding: 7px 14px; }
            QPushButton:hover { background: #dce7f4; }
            QPushButton#primary { background: #1f6feb; color: white; border: 0; font-weight: 600; }
            QPushButton#primary:hover { background: #1759c5; }
            QLabel#status { color: #275f43; font-weight: 600; }
        """)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._poll)
        self.timer.start(150)

    def _file_row(self, form, label, browse):
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        edit = QLineEdit()
        edit.setClearButtonEnabled(True)
        button = QPushButton("Browse...")
        button.clicked.connect(browse)
        h.addWidget(edit, 1)
        h.addWidget(button)
        form.addRow(label, row)
        return edit

    def _folder_row(self, form, label, default):
        row = QWidget()
        h = QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        edit = QLineEdit(default)
        button = QPushButton("Browse...")
        button.clicked.connect(lambda: self._browse_output(edit))
        h.addWidget(edit, 1)
        h.addWidget(button)
        form.addRow(label, row)
        return edit

    def _browse_input(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select analysis CSV", str(PROJECT / "data"), "CSV files (*.csv);;All files (*.*)")
        if path:
            self.input_edit.setText(path)

    def _browse_targets(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select target CSV", str(PROJECT / "data"), "CSV files (*.csv);;All files (*.*)")
        if path:
            self.target_edit.setText(path)

    def _browse_truth(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select held-out truth CSV", str(PROJECT / "data"), "CSV files (*.csv)")
        if path:
            self.truth_edit.setText(path)

    def _update_mode(self):
        mode = self.validation_mode.currentData()
        for edit in (self.target_edit, self.truth_edit):
            edit.parentWidget().setEnabled(mode == 'predict')
        self.bootstrap.setEnabled(mode == 'predict')
        hints = {
            'predict': 'Fit all analysis rows and predict supported target keys. Leave held-out truth blank for predictions only. Bootstrap 0 skips curve intervals.',
            'paper': 'Reproduce network thinning and new-site calibration using the full 3,136-row Gothenburg CSV. The protocol generates its own fixed test targets.',
            'own': 'Evaluate both application pathways on your observed CSV. Use at least two sites with three or more recorded dates each.',
        }
        self.mode_hint.setText(hints[mode])

    def _browse_output(self, edit):
        path = QFileDialog.getExistingDirectory(self, "Select output folder", edit.text())
        if path:
            edit.setText(path)

    def _load_input(self):
        path = Path(self.input_edit.text()).expanduser()
        if not path.is_file():
            raise FileNotFoundError("Select an existing CSV analysis file.")
        return T.read_input_csv(path, "Analysis CSV")

    def check_input(self):
        try:
            d = self._load_input()
            qc = T.check(d)
            absent = [c for c in REQUIRED if c not in d.columns]
            lines = [f"File: {self.input_edit.text()}", f"Rows: {len(d):,}    Columns: {len(d.columns):,}",
                     f"Required fields: {'PASS' if not absent else 'FAIL — missing ' + ', '.join(absent)}",
                     f"Optional metadata present: {', '.join(c for c in OPTIONAL if c in d.columns) or 'none'}",
                     "", "Column missingness (blank/NA values):"]
            for col in d.columns:
                n = int(d[col].isna().sum())
                lines.append(f"  {col}: {n:,}/{len(d):,} ({(100*n/len(d) if len(d) else 0):.2f}%)")
            if all(c in d.columns for c in ["site_id_std", "date", "hour"]):
                dates = pd.to_datetime(d["date"], errors="coerce")
                keys = pd.DataFrame({"site": d["site_id_std"], "date": dates.dt.date, "hour": pd.to_numeric(d["hour"], errors="coerce")})
                nday = keys.drop_duplicates(["site", "date"]).shape[0]
                lines += ["", f"Sites: {d['site_id_std'].nunique(dropna=True):,}", f"Date range: {dates.min()} to {dates.max()}",
                          f"Duplicate site-date-hour keys: {int(keys.duplicated().sum()):,}",
                          f"Exported rows / nominal 24-hour site-date grid: {len(d):,}/{nday*24:,} ({100*len(d)/(nday*24) if nday else 0:.1f}%)",
                          "  Interpretation: descriptive row coverage only; absent hours may be unmonitored, invalid, or unexported."]
            lines += ["", f"QC route: {qc.get('route', 'c')}"]
            if qc.get("errors"):
                lines += ["Errors:"] + ["  - " + str(e) for e in qc["errors"]]
            if qc.get("warnings"):
                lines += ["Warnings:"] + ["  - " + str(w) for w in qc["warnings"]]
            if not qc.get("errors") and self.validation_mode.currentData() == 'predict':
                targets, truth = T.load_prediction_inputs(
                    T.prepare(d), self.target_edit.text().strip(), self.truth_edit.text().strip())
                lines += ["", f"Target CSV: {len(targets):,} valid keys." if targets is not None else "Target CSV: not provided.",
                          f"Held-out truth CSV: {len(truth):,} valid observations, separate from training."
                          if truth is not None else "Held-out truth CSV: not provided; no target error will be calculated."]
            self.report.setPlainText("\n".join(lines))
            self.status.setText("Input check failed" if qc.get("errors") else "Input check complete")
            self.status.setStyleSheet("color: #9b1c1c" if qc.get("errors") else "color: #275f43")
            return not qc.get("errors")
        except Exception as exc:
            self.report.setPlainText(f"Input check failed\n{exc}")
            self.status.setText("Input check failed")
            self.status.setStyleSheet("color: #9b1c1c")
            return False

    def run_analysis(self):
        if not self.check_input():
            return
        mode = self.validation_mode.currentData()
        targets = self.target_edit.text().strip() if mode == 'predict' else ''
        truth = self.truth_edit.text().strip() if mode == 'predict' else ''
        out = Path(self.output_edit.text()).expanduser()
        try:
            out.mkdir(parents=True, exist_ok=True)
        except Exception as exc:
            QMessageBox.critical(self, "Output settings", str(exc))
            return
        self.run_btn.setEnabled(False)
        self.check_btn.setEnabled(False)
        self.validation_mode.setEnabled(False)
        self.status.setText("Running...")
        self.report.setPlainText("Analysis is running.")
        threading.Thread(
            target=self._worker,
            args=(out, self.bootstrap.value(), self.input_edit.text(), targets, truth, mode),
            daemon=True,
        ).start()

    def _worker(self, out: Path, nboot: int, input_csv: str, target_csv: str, truth_csv: str, mode: str):
        try:
            if mode in ('paper', 'own'):
                report = GV.run(input_csv, out, paper=(mode == 'paper'))
                self.events.put((True, out, mode, report))
                return
            argv = [input_csv, "--output", str(out), "--bootstrap", str(nboot),
                    "--validation", "none"]
            if target_csv:
                argv += ["--targets", target_csv]
            if truth_csv:
                argv += ["--target-truth", truth_csv]
            T.main(argv)
            self.events.put((True, out, mode, ""))
        except ValueError as exc:
            self.events.put((False, out, mode, str(exc)))
        except Exception:
            self.events.put((False, out, mode, traceback.format_exc()))

    def _poll(self):
        try:
            ok, out, mode, message = self.events.get_nowait()
            self.run_btn.setEnabled(True)
            self.check_btn.setEnabled(True)
            self.validation_mode.setEnabled(True)
            if ok and mode in ('paper', 'own'):
                self.report.setPlainText(message + f'\n\nOutput: {out / GV.OUTPUT_DIRS[mode == "paper"]}')
                self.status.setText('Completed')
                self.status.setStyleSheet("color: #275f43")
                return
            if ok:
                lines = [f"Analysis completed. Output folder: {out}"]
                completion = out / 'completion.csv'
                if completion.is_file():
                    targets = pd.read_csv(completion)
                    n = targets.conditional_prediction.notna().sum()
                    lines += [f"Target predictions: {n}/{len(targets)}. See completion.csv for status by target."]
                metrics = out / 'target_validation.csv'
                if metrics.is_file():
                    v = pd.read_csv(metrics).sort_values('RMSE')
                    first = v.iloc[0]
                    lines += ["", f"Held-out target comparison: {int(first.n_scored)}/{int(first.n_requested)} targets scored for every method."]
                    lines += [f"  {r.method}: RMSE {r.RMSE:.4f} | MAE {r.MAE:.4f} | bias {r.bias:+.4f}" for r in v.itertuples()]
                    lines.append("See target_validation.csv and target_validation_predictions.csv.")
                else:
                    lines += ["", "Supply held-out observed responses to score target predictions."]
                qpath = out / "quality.json"
                if qpath.exists():
                    q = json.loads(qpath.read_text(encoding="utf-8"))
                    lines += ["", f"QC status: {'PASS' if not q.get('errors') else 'FAIL'}"]
                self.report.setPlainText("\n".join(lines))
                self.status.setText("Completed")
                self.status.setStyleSheet("color: #275f43")
            else:
                self.report.setPlainText(f"Analysis failed\n{message}")
                self.status.setText("Analysis failed")
                self.status.setStyleSheet("color: #9b1c1c")
        except queue.Empty:
            pass


def self_test():
    goth = PROJECT / "data" / "public" / "gothenburg" / "acoustic_hour_subset.csv"
    goth_train = PROJECT / "data" / "public" / "gothenburg" / "acoustic_hour_demo_train.csv"
    goth_targets = PROJECT / "data" / "public" / "gothenburg" / "acoustic_hour_demo_targets.csv"
    outcomes = {}
    for label, path in [("Gothenburg_public_full", goth),
                        ("Gothenburg_completion_demo", goth_train)]:
        d = pd.read_csv(path, dtype={"site_id_std": str})
        qc = T.check(d)
        outcomes[label] = {"exists": path.exists(), "rows": len(d), "required_fields": [c for c in REQUIRED if c in d.columns],
                           "errors": qc.get("errors", []), "warnings": qc.get("warnings", []), "route": qc.get("route")}
    target = pd.read_csv(goth_targets, dtype={"site_id_std": str})
    outcomes["Gothenburg_completion_demo"]["target_file_exists"] = goth_targets.is_file()
    outcomes["Gothenburg_completion_demo"]["target_rows"] = len(target)
    outcomes["Gothenburg_completion_demo"]["target_keys_valid"] = set(["site_id_std", "date", "hour"]) <= set(target.columns)
    payload = json.dumps(outcomes, ensure_ascii=False, indent=2)
    if sys.stdout is None:
        qa = PROJECT / "toolkit_release" / "qa"
        qa.mkdir(parents=True, exist_ok=True)
        (qa / "bundled_self_test.json").write_text(payload, encoding="utf-8")
    else:
        print(payload)
    return 0 if (all(x["exists"] and not x["errors"] for x in outcomes.values())
                 and outcomes["Gothenburg_completion_demo"]["target_file_exists"]
                 and outcomes["Gothenburg_completion_demo"]["target_keys_valid"]) else 1


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        raise SystemExit(self_test())
    app = QApplication(sys.argv)
    window = App()
    window.show()
    raise SystemExit(app.exec_())
