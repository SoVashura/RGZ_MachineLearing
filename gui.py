import sys
import os
import threading
import traceback
from dataclasses import asdict

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget,
    QVBoxLayout, QHBoxLayout,
    QPushButton, QTextEdit, QLabel,
    QSpinBox, QCheckBox,
    QTabWidget, QTableWidget, QTableWidgetItem,
    QFileDialog, QMessageBox, QHeaderView, QListWidget
)
from PySide6.QtCore import Signal, QObject, Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QGroupBox, QGridLayout

import finrem
import pandas as pd


class GuiLogger(QObject):
    log_signal = Signal(str)

    def write(self, msg):
        if msg.strip():
            self.log_signal.emit(msg)

    def flush(self):
        pass


class Worker(QObject):
    finished = Signal(pd.DataFrame, str, list, dict, list)
    error = Signal(str)

    def __init__(self, params):
        super().__init__()
        self.params = params

    def run(self):
        try:
            entries = finrem.collect(
                max_per_feed=self.params["max_per_feed"],
                max_total=self.params["max_total"],
                fetch_full_text=self.params["fetch_full_text"]
            )

            df = pd.DataFrame([asdict(e) for e in entries])
            if df.empty:
                raise RuntimeError("No data collected")

            df = finrem.add_processed(df)
            out_prefix = finrem.save_all(df)

            tfidf = finrem.top_tfidf(df, top_n=25)
            report, matrix = finrem.nb_classify_jurisdiction(df)

            self.finished.emit(df, out_prefix, tfidf, report, matrix)


        except Exception:
            self.error.emit(traceback.format_exc())


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("LLM Regulation Analyzer")
        self.resize(1100, 700)

        root = QWidget()
        self.setCentralWidget(root)
        main_layout = QVBoxLayout(root)

        controls = QHBoxLayout()

        self.max_total = QSpinBox()
        self.max_total.setRange(10, 500)
        self.max_total.setValue(100)

        self.max_per_feed = QSpinBox()
        self.max_per_feed.setRange(5, 100)
        self.max_per_feed.setValue(30)

        self.fetch_text = QCheckBox("Fetch full text")
        self.fetch_text.setChecked(True)

        self.run_btn = QPushButton("Run")
        self.run_btn.clicked.connect(self.run_analysis)

        controls.addWidget(QLabel("Max total"))
        controls.addWidget(self.max_total)
        controls.addWidget(QLabel("Max per feed"))
        controls.addWidget(self.max_per_feed)
        controls.addWidget(self.fetch_text)
        controls.addWidget(self.run_btn)

        main_layout.addLayout(controls)

        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs)

        self.tab_data = QWidget()
        data_layout = QVBoxLayout(self.tab_data)

        self.table = QTableWidget()
        self.table.setColumnCount(6)
        self.table.setHorizontalHeaderLabels([
            "Jurisdiction", "Source", "Title", "Published", "URL", "Text length"
        ])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.setSelectionBehavior(QTableWidget.SelectRows)

        data_layout.addWidget(self.table)
        self.tabs.addTab(self.tab_data, "Data")

        self.tab_plots = QWidget()
        plots_layout = QHBoxLayout(self.tab_plots)

        self.plot_list = QListWidget()
        self.plot_list.currentTextChanged.connect(self.show_plot)

        self.plot_view = QLabel("No plot selected")
        self.plot_view.setAlignment(Qt.AlignCenter)

        plots_layout.addWidget(self.plot_list, 1)
        plots_layout.addWidget(self.plot_view, 3)

        self.tabs.addTab(self.tab_plots, "Plots")

        self.tab_logs = QWidget()
        logs_layout = QVBoxLayout(self.tab_logs)

        self.log = QTextEdit()
        self.log.setReadOnly(True)
        logs_layout.addWidget(self.log)

        self.tabs.addTab(self.tab_logs, "Logs")

        self.logger = GuiLogger()
        self.logger.log_signal.connect(self.log.append)
        sys.stdout = self.logger
        sys.stderr = self.logger

        self.tab_results = QWidget()
        results_layout = QVBoxLayout(self.tab_results)

        tfidf_group = QGroupBox("TF-IDF Top Terms")
        tfidf_layout = QVBoxLayout(tfidf_group)

        self.tfidf_table = QTableWidget()
        self.tfidf_table.setColumnCount(2)
        self.tfidf_table.setHorizontalHeaderLabels(["Term", "Score"])
        self.tfidf_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tfidf_table.setEditTriggers(QTableWidget.NoEditTriggers)

        tfidf_layout.addWidget(self.tfidf_table)
        results_layout.addWidget(tfidf_group)

        nb_group = QGroupBox("Naive Bayes (EU vs US)")
        nb_layout = QGridLayout(nb_group)

        self.nb_accuracy = QLabel("-")
        self.nb_macro = QLabel("-")
        self.nb_weighted = QLabel("-")

        nb_layout.addWidget(QLabel("Accuracy:"), 0, 0)
        nb_layout.addWidget(self.nb_accuracy, 0, 1)
        nb_layout.addWidget(QLabel("Macro F1:"), 1, 0)
        nb_layout.addWidget(self.nb_macro, 1, 1)
        nb_layout.addWidget(QLabel("Weighted F1:"), 2, 0)
        nb_layout.addWidget(self.nb_weighted, 2, 1)

        self.cm_table = QTableWidget()
        self.cm_table.setRowCount(2)
        self.cm_table.setColumnCount(2)
        self.cm_table.setHorizontalHeaderLabels(["Pred EU", "Pred US"])
        self.cm_table.setVerticalHeaderLabels(["True EU", "True US"])
        self.cm_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.cm_table.setEditTriggers(QTableWidget.NoEditTriggers)

        nb_layout.addWidget(self.cm_table, 3, 0, 1, 2)

        results_layout.addWidget(nb_group)
        self.tabs.addTab(self.tab_results, "Results")


        self.output_prefix = None

    def fill_results(self, tfidf, report, matrix):
        self.tfidf_table.setRowCount(len(tfidf))
        for i, (term, score) in enumerate(tfidf):
            self.tfidf_table.setItem(i, 0, QTableWidgetItem(term))
            self.tfidf_table.setItem(i, 1, QTableWidgetItem(f"{score:.4f}"))

        if report:
            self.nb_accuracy.setText(f"{report['accuracy']:.2f}")
            self.nb_macro.setText(f"{report['macro avg']['f1-score']:.2f}")
            self.nb_weighted.setText(f"{report['weighted avg']['f1-score']:.2f}")

        for r in range(2):
            for c in range(2):
                self.cm_table.setItem(r, c, QTableWidgetItem(str(matrix[r][c])))



    def run_analysis(self):
        self.log.clear()
        self.table.setRowCount(0)
        self.plot_list.clear()
        self.plot_view.setText("No plot selected")

        self.run_btn.setEnabled(False)

        params = {
            "max_total": self.max_total.value(),
            "max_per_feed": self.max_per_feed.value(),
            "fetch_full_text": self.fetch_text.isChecked()
        }

        self.worker = Worker(params)
        self.thread = threading.Thread(target=self.worker.run, daemon=True)

        self.worker.finished.connect(self.on_done)
        self.worker.error.connect(self.on_error)

        self.thread.start()

    def on_done(self, df, out_prefix, tfidf, report, matrix):
        self.run_btn.setEnabled(True)
        self.output_prefix = out_prefix
        self.fill_results(tfidf, report, matrix)
        self.fill_table(df)
        self.load_plots(out_prefix)

        QMessageBox.information(self, "Done", "Analysis completed")

    def on_error(self, err):
        self.run_btn.setEnabled(True)
        QMessageBox.critical(self, "Error", err)


    def fill_table(self, df: pd.DataFrame):
        self.table.setRowCount(len(df))

        for i, row in df.iterrows():
            self.table.setItem(i, 0, QTableWidgetItem(row["jurisdiction"]))
            self.table.setItem(i, 1, QTableWidgetItem(row["source"]))
            self.table.setItem(i, 2, QTableWidgetItem(row["title"]))
            self.table.setItem(i, 3, QTableWidgetItem(row.get("published", "")))
            self.table.setItem(i, 4, QTableWidgetItem(row["url"]))
            self.table.setItem(i, 5, QTableWidgetItem(str(len(row["raw_for_nlp"]))))

    def load_plots(self, prefix: str):
        for suffix in ["_key_terms.png", "_aspects.png"]:
            path = f"{prefix}{suffix}"
            if os.path.exists(path):
                self.plot_list.addItem(path)

    def show_plot(self, path: str):
        if not path or not os.path.exists(path):
            return
        pix = QPixmap(path)
        self.plot_view.setPixmap(
            pix.scaled(
                self.plot_view.size(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation
            )
        )



if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = MainWindow()
    w.show()
    sys.exit(app.exec())
