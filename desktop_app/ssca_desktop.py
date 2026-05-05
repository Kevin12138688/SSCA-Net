from __future__ import annotations

import base64
import io
import importlib.util
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from tkinter import (
    BOTH, BOTTOM, END, LEFT, RIGHT, TOP, X, Y,
    Button, Entry, Frame, Label, Listbox, StringVar, Text, Tk, Canvas,
    filedialog, messagebox, ttk, Scrollbar, VERTICAL, HORIZONTAL,
)

from PIL import Image, ImageDraw, ImageFont, ImageTk

_PYINSTALLER_KEEP = (ImageDraw, ImageFont)


def z(s: str) -> str:
    return s.encode("ascii").decode("unicode_escape")


CN = {
    "title": z(r"\u7cbe\u9274\u667a\u773c\uff1a\u9762\u5411\u7ec6\u9897\u7c92\u7f3a\u9677\u5ba1\u67e5\u7684\u8f7b\u91cf\u9ad8\u7cbe\u5ea6\u89c6\u89c9\u7b97\u6cd5"),
    "subtitle": z(r"\u6a21\u578b\u8bad\u7ec3\u00b7\u6570\u636e\u5206\u6790\u00b7\u7ec6\u9897\u7c92\u7f3a\u9677\u68c0\u6d4b\u00b7\u8fc1\u79fb\u6269\u5c55"),
    "console": z(r"\u667a\u80fd\u8d28\u68c0\u5de5\u4f5c\u53f0"),
    "choose_image": z(r"\u9009\u62e9\u56fe\u7247"),
    "choose_images": z(r"\u9009\u62e9\u591a\u5f20"),
    "choose_folder": z(r"\u9009\u62e9\u6587\u4ef6\u5939"),
    "open_sample": z(r"\u6253\u5f00\u6837\u672c"),
    "import_dataset": z(r"\u5bfc\u5165\u6570\u636e\u96c6"),
    "import_samples": z(r"\u5bfc\u5165\u6837\u672c\u6587\u4ef6\u5939"),
    "detect": z(r"\u5f00\u59cb\u8bc6\u522b"),
    "batch_detect": z(r"\u6279\u91cf\u68c0\u6d4b"),
    "video_detect": z(r"\u89c6\u9891\u68c0\u6d4b"),
    "benchmark": z(r"\u6279\u91cf\u6d4b\u901f FPS"),
    "benchmarking": z(r"\u6b63\u5728\u6279\u91cf\u6d4b\u901f\uff0c\u4f1a\u81ea\u52a8\u8fdb\u884c\u9884\u70ed\u5e76\u7edf\u8ba1\u5e73\u5747 FPS..."),
    "confidence": z(r"\u7f6e\u4fe1\u5ea6"),
    "sample_library": z(r"\u5185\u7f6e\u6837\u672c\u5e93"),
    "matched_samples": z(r"\u5f53\u524d\u6a21\u578b\u5339\u914d\u6837\u672c"),
    "original": z(r"\u539f\u59cb\u56fe\u50cf"),
    "result": z(r"\u8bc6\u522b\u7ed3\u679c"),
    "waiting_image": z(r"\u8bf7\u9009\u62e9\u56fe\u7247\u6216\u4ece\u6837\u672c\u5e93\u6253\u5f00"),
    "waiting_result": z(r"\u7b49\u5f85\u8bc6\u522b"),
    "class": z(r"\u7f3a\u9677\u7c7b\u522b"),
    "conf": z(r"\u7f6e\u4fe1\u5ea6"),
    "bbox": z(r"\u4f4d\u7f6e"),
    "overview": z(r"\u6982\u89c8"),
    "data": z(r"\u6570\u636e"),
    "jobs": z(r"\u8bad\u7ec3"),
    "models": z(r"\u6a21\u578b"),

    "dataset_yaml": z(r"\u6570\u636e\u96c6 YAML"),
    "classes": z(r"\u7c7b\u522b\u540d\u79f0"),
    "model_profile": z(r"\u6a21\u578b\u6863\u6848"),
    "current_model": z(r"\u5f53\u524d\u68c0\u6d4b\u6a21\u578b"),
    "base_model": z(r"\u8bad\u7ec3\u57fa\u7840\u6a21\u578b"),
    "package_hint": z(r"\u9009\u62e9\u6a21\u578b\u5e93\u6863\u6848\u5373\u53ef\u5207\u6362 best.pt\uff1b\u6210\u529f\u5fae\u8c03\u540e\u53ef\u4e00\u952e\u767b\u8bb0\u4e3a\u65b0\u6863\u6848\u3002"),
    "epochs": z(r"\u8f6e\u6570"),
    "imgsz": z(r"\u5c3a\u5bf8"),
    "batch": z(r"\u6279\u91cf"),
    "lr": z(r"\u5b66\u4e60\u7387"),
    "freeze": z(r"\u51bb\u7ed3\u5c42"),
    "bench_count": z(r"\u6d4b\u901f\u5f20\u6570"),
    "browse": z(r"\u6d4f\u89c8"),
    "analyze": z(r"\u89e3\u6790\u6570\u636e\u96c6"),
    "source_train": z(r"\u6e90\u57df\u8bad\u7ec3"),
    "transfer_train": z(r"\u8fc1\u79fb\u8bad\u7ec3"),
    "fine_tune": z(r"\u7cbe\u7ec6\u5fae\u8c03"),
    "register_model": z(r"\u767b\u8bb0\u6a21\u578b\u6743\u91cd"),
    "promote_run": z(r"\u767b\u8bb0\u8bad\u7ec3\u7ed3\u679c"),
    "run_dir": z(r"\u8bad\u7ec3\u8f93\u51fa\u76ee\u5f55"),
    "optimizer": z(r"\u4f18\u5316\u5668"),
    "patience": z(r"\u65e9\u505c"),
    "cos_lr": z(r"\u4f59\u5f26LR"),
    "preset_safe": z(r"\u7a33\u5065\u5fae\u8c03"),
    "preset_fast": z(r"\u5feb\u901f\u9002\u914d"),
    "preset_deep": z(r"\u6df1\u5ea6\u5fae\u8c03"),
    "ready": z(r"\u5c31\u7eea"),
    "tip": z(r"\u63d0\u793a"),
    "select_first": z(r"\u8bf7\u5148\u9009\u62e9\u56fe\u7247\u3002"),
    "param_error": z(r"\u53c2\u6570\u9519\u8bef"),
    "conf_number": z(r"\u7f6e\u4fe1\u5ea6\u5fc5\u987b\u662f\u6570\u5b57\u3002"),
    "detecting": z(r"\u6b63\u5728\u8bc6\u522b\uff0c\u9996\u6b21\u52a0\u8f7d\u6a21\u578b\u53ef\u80fd\u9700\u8981\u51e0\u79d2\u949f..."),
    "no_detection": z(r"\u672a\u8bc6\u522b\u5230\u76ee\u6807"),
    "real": z(r"\u771f\u5b9e\u6a21\u578b"),
    "demo": z(r"\u6f14\u793a\u6a21\u5f0f"),
    "inspect_flow": z(r"\u68c0\u6d4b\u5de5\u4f5c\u6d41"),
    "train_flow": z(r"\u8bad\u7ec3\u5de5\u4f5c\u6d41"),
    "real_hint": z(r"\u5148\u9009\u62e9\u6a21\u578b\u6863\u6848\uff0c\u6837\u672c\u5e93\u4f1a\u81ea\u52a8\u5207\u5230\u5bf9\u5e94\u6570\u636e\u57df\uff1b\u771f\u5b9e\u6743\u91cd\u53ef\u7528\u65f6\u8f93\u51fa\u5b9e\u6d4b FPS\u3002"),
    "batch_result": z(r"\u6279\u91cf\u68c0\u6d4b\u7ed3\u679c"),
    "total_images": z(r"\u603b\u56fe\u7247\u6570"),
    "start_train": z(r"\u542f\u52a8\u8bad\u7ec3"),
    "stop_train": z(r"\u505c\u6b62\u8bad\u7ec3"),
    "training_status": z(r"\u8bad\u7ec3\u72b6\u6001"),
    "current_epoch": z(r"\u5f53\u524d\u8f6e\u6b21"),
    "eta": z(r"\u9884\u8ba1\u5269\u4f59"),

    "device": z(r"\u8bbe\u5907"),
    "save_model": z(r"\u4fdd\u5b58\u8bad\u7ec3\u6a21\u578b"),
    "model_name": z(r"\u6a21\u578b\u540d\u79f0"),
    "model_name_hint": z(r"\u8bf7\u8f93\u5165\u6a21\u578b\u540d\u79f0\uff0c\u4f8b\u5982\uff1aPCB\u7f3a\u9677\u68c0\u6d4b\u6a21\u578b\u3001\u7eba\u7ec7\u75b5\u70b9\u68c0\u6d4b\u6a21\u578b"),
    "save_model_prompt": z(r"\u8bad\u7ec3\u5df2\u5b8c\u6210\uff0c\u662f\u5426\u4fdd\u5b58\u4e3a\u72ec\u7acb\u6a21\u578b\uff1f"),
    "about": z(r"\u5173\u4e8e"),
    "about_title": z(r"SSCA-Net \u5de5\u4e1a\u7f3a\u9677\u68c0\u6d4b\u5e73\u53f0"),
    "about_desc": z(r"\u7cbe\u9274\u667a\u773c\uff1a\u9762\u5411\u7ec6\u9897\u7c92\u7f3a\u9677\u5ba1\u67e5\u7684\u8f7b\u91cf\u9ad8\u7cbe\u5ea6\u89c6\u89c9\u7b97\u6cd5\n\u57fa\u4e8e YOLOv13 \u6539\u8fdb | ShuffleNetV2 + SlideLoss + CAA + \u4e09\u9636\u6bb5\u8fc1\u79fb\u5b66\u4e60"),
}


COLORS = {
    "app": "#080d17",
    "panel": "#0b1220",
    "panel2": "#0e1626",
    "card": "#111d2f",
    "card2": "#0a1322",
    "line": "#1e3050",
    "text": "#e8f0f8",
    "muted": "#7a94b0",
    "accent": "#38bdf8",
    "accent2": "#2dd4bf",
    "warn": "#fbbf24",
    "danger": "#f87171",
    "white": "#f8fafc",
    "success": "#4ade80",
}


def app_root() -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
    return Path(__file__).resolve().parents[1]


ROOT = app_root()


def load_backend_module():
    backend_path = ROOT / "desktop_app" / "backend.py"
    spec = importlib.util.spec_from_file_location("ssca_backend", backend_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load backend module from {backend_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


server = load_backend_module()


class App:
    def __init__(self) -> None:
        server.ensure_dirs()
        self.root = Tk()
        self.root.title(CN["title"])
        self.root.geometry("1480x900")
        self.root.minsize(1280, 800)
        self.config = server.load_config()
        self.model_records = server.read_model_registry()
        self.model_names = []
        self.train_model_names = []
        self.refresh_model_lists()
        self.samples = []
        self.external_image_dir: Path | None = None
        self.batch_image_paths: list[Path] = []
        self.image_path: Path | None = None
        self.preview_photo = None
        self.result_photo = None
        self._video_stop_flag = False
        self.video_path: Path | None = None

        # Detection vars
        self.conf_var = StringVar(value="0.25")
        self.status_var = StringVar(value=CN["ready"])
        self.profile_var = StringVar(value=self.model_names[0] if self.model_names else self.config["model"].get("profile_name", self.config["model"]["name"]))
        self.train_profile_var = StringVar(value=self.profile_var.get())
        self.weight_var = StringVar(value=str(server.resolve_path(self.config["model"]["weights"])))
        self.dataset_var = StringVar(value="")
        self.class_var = StringVar(value=", ".join(self.config["model"]["classes"]))

        # Training vars
        # Default training params from paper: epochs=500, batch=16, imgsz=640, lr0=0.01, SGD
        self.train_strategy_var = StringVar(value="源域训练")
        self.epochs_var = StringVar(value="500")
        self.imgsz_var = StringVar(value="640")
        self.batch_var = StringVar(value="16")
        self.lr_var = StringVar(value="0.01")
        self.freeze_var = StringVar(value="")
        self.optimizer_var = StringVar(value="SGD")
        self.patience_var = StringVar(value="50")
        self.cos_lr_var = StringVar(value="1")
        self.run_dir_var = StringVar(value="")
        self.workers_var = StringVar(value="8")
        self.device_var = StringVar(value="0")
        self.bench_limit_var = StringVar(value="30")
        self.new_model_name_var = StringVar(value="")

        # Status vars
        self.fps_var = StringVar(value="-")
        self.latency_var = StringVar(value="-")
        self.objects_var = StringVar(value="-")
        self.mode_var = StringVar(value="-")
        self.health_var = StringVar(value="MODEL READY")

        # Training monitor vars
        self.train_epoch_var = StringVar(value="- / -")
        self.train_eta_var = StringVar(value="--")
        self.train_map_var = StringVar(value="--")
        self.train_loss_var = StringVar(value="--")
        self.train_status_var = StringVar(value="未启动")
        self.current_train_job_id: str | None = None
        self._train_poll_after_id: str | None = None

        self.setup_style()
        self.build_ui()
        self.render_all()

    def setup_style(self) -> None:
        self.root.configure(bg=COLORS["app"])
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("Treeview", rowheight=28, font=("Microsoft YaHei", 9), background="#0d1522", fieldbackground="#0d1522", foreground=COLORS["text"], borderwidth=0)
        style.configure("Treeview.Heading", font=("Microsoft YaHei", 9, "bold"), background="#1a2e4a", foreground="#c8ecff", relief="flat")
        style.map("Treeview", background=[("selected", "#0e4a6e")], foreground=[("selected", "#ffffff")])
        # TNotebook styles removed — using custom tab bar instead
        style.configure("TCombobox", fieldbackground="#0a1322", background="#162540", foreground=COLORS["text"], arrowcolor=COLORS["accent"])
        style.configure("Horizontal.TProgressbar", troughcolor="#0a1322", background=COLORS["accent"], borderwidth=0)

    def build_ui(self) -> None:
        # Header with accent line
        header = Frame(self.root, bg=COLORS["app"], padx=24, pady=18)
        header.pack(side=TOP, fill=X)
        top_line = Frame(header, bg=COLORS["app"])
        top_line.pack(fill=X)
        Label(top_line, text="🔬 " + CN["console"], bg=COLORS["app"], fg=COLORS["accent"], font=("Microsoft YaHei", 10, "bold")).pack(side=LEFT)
        self.health_label = Label(top_line, textvariable=self.health_var, bg="#083344", fg="#67e8f9", font=("Microsoft YaHei", 9, "bold"), padx=12, pady=4)
        self.health_label.pack(side=RIGHT)
        Label(header, text=CN["title"], bg=COLORS["app"], fg=COLORS["white"], font=("Microsoft YaHei", 22, "bold")).pack(anchor="w", pady=(6, 0))
        Label(header, text=CN["subtitle"], bg=COLORS["app"], fg="#7a94b0", font=("Microsoft YaHei", 10)).pack(anchor="w", pady=(4, 0))
        accent_bar = Frame(header, bg=COLORS["accent"], height=2)
        accent_bar.pack(fill=X, pady=(10, 0))

        body = Frame(self.root, bg=COLORS["app"], padx=16, pady=10)
        body.pack(fill=BOTH, expand=True)

        # Left: main workspace with detection / training tabs
        left = Frame(body, bg=COLORS["app"])
        left.pack(side=LEFT, fill=BOTH, expand=True, padx=(0, 12))
        left_tab_bar = Frame(left, bg="#0a1322", padx=6, pady=6)
        left_tab_bar.pack(fill=X)
        self._left_tab_frames: dict[str, Frame] = {}
        self._left_tab_labels: dict[str, Label] = {}
        left_tab_specs = [
            ("detect", "🎯 检测"),
            ("train", "🎓 训练"),
        ]
        for idx, (key, text) in enumerate(left_tab_specs):
            lbl = Label(left_tab_bar, text=text, bg="#1a3050" if key == "detect" else "#111e33",
                        fg="#e8f0f8" if key == "detect" else "#7a94b0", font=("Microsoft YaHei", 10, "bold"),
                        padx=20, pady=6, cursor="hand2")
            lbl.pack(side=LEFT, padx=(0, 6) if idx == 0 else 0)
            lbl.bind("<Button-1>", lambda e, k=key: self._switch_left_tab(k))
            lbl.bind("<Enter>", lambda e, l=lbl: l.config(bg="#264b73"))
            lbl.bind("<Leave>", lambda e, l=lbl, k=key: l.config(bg="#1a3050" if self._active_left_tab == k else "#111e33"))
            self._left_tab_labels[key] = lbl
        left_content = Frame(left, bg=COLORS["panel"], padx=14, pady=14, highlightthickness=1, highlightbackground=COLORS["line"])
        left_content.pack(fill=BOTH, expand=True)
        self.detect_frame = Frame(left_content, bg=COLORS["panel"])
        self.train_frame = Frame(left_content, bg=COLORS["panel"])
        for f in (self.detect_frame, self.train_frame):
            f.place(relwidth=1, relheight=1)
        self._left_tab_frames = {
            "detect": self.detect_frame,
            "train": self.train_frame,
        }
        self._active_left_tab = "detect"
        self._switch_left_tab("detect")
        self.build_detection_panel(self.detect_frame)
        self._build_train_tab(self.train_frame)

        # Right: info panel (overview / data / models)
        right = Frame(body, bg=COLORS["panel"], padx=14, pady=14, width=400, highlightthickness=1, highlightbackground="#1e3a5f")
        right.pack(side=RIGHT, fill=BOTH)
        right.pack_propagate(False)
        self.build_info_panel(right)

        footer = Frame(self.root, bg=COLORS["card2"], padx=18, pady=10)
        footer.pack(side=TOP, fill=X)
        Label(footer, textvariable=self.status_var, bg=COLORS["card2"], fg="#9fbcd4", font=("Microsoft YaHei", 9)).pack(side=LEFT)
        self.about_btn = self.secondary(footer, "ℹ️ " + CN["about"], self.show_about)
        self.about_btn.pack(side=RIGHT)

    def build_detection_panel(self, parent: Frame) -> None:
        Label(parent, text="🎯 " + CN["inspect_flow"], bg=COLORS["panel"], fg=COLORS["white"], font=("Microsoft YaHei", 14, "bold")).pack(anchor="w")
        Label(parent, text=CN["real_hint"], bg=COLORS["panel"], fg=COLORS["muted"], font=("Microsoft YaHei", 9), wraplength=830, justify=LEFT).pack(anchor="w", pady=(4, 10))

        toolbar = Frame(parent, bg=COLORS["card"], padx=10, pady=10, highlightthickness=1, highlightbackground=COLORS["line"])
        toolbar.pack(fill=X)
        # Row 1: file operations + confidence
        row1 = Frame(toolbar, bg=COLORS["card"])
        row1.pack(fill=X)
        self.primary(row1, "📁 " + CN["choose_image"], self.choose_image).pack(side=LEFT)
        self.secondary(row1, "📂 " + CN["choose_images"], self.choose_multiple_images).pack(side=LEFT, padx=(8, 0))
        self.secondary(row1, "🗂️ " + CN["choose_folder"], self.choose_image_folder).pack(side=LEFT, padx=(8, 0))
        self.secondary(row1, "📎 " + CN["open_sample"], self.open_selected_sample).pack(side=LEFT, padx=(8, 0))
        Label(row1, text=CN["confidence"], bg=COLORS["card"], fg=COLORS["muted"]).pack(side=LEFT, padx=(16, 4))
        self.entry(row1, self.conf_var, width=8).pack(side=LEFT)
        # Row 2: detect actions + benchmark
        row2 = Frame(toolbar, bg=COLORS["card"])
        row2.pack(fill=X, pady=(8, 0))
        self.primary(row2, "🔍 " + CN["detect"], self.detect_image).pack(side=LEFT)
        self.secondary(row2, "📦 " + CN["batch_detect"], self.run_batch_detect).pack(side=LEFT, padx=(8, 0))
        self.secondary(row2, "🎬 " + CN["video_detect"], self.run_video_detect).pack(side=LEFT, padx=(8, 0))
        Label(row2, text=CN["bench_count"], bg=COLORS["card"], fg=COLORS["muted"]).pack(side=LEFT, padx=(16, 4))
        self.entry(row2, self.bench_limit_var, width=6).pack(side=LEFT)
        self.secondary(row2, "⚡ " + CN["benchmark"], self.run_benchmark).pack(side=LEFT, padx=(8, 0))

        stats = Frame(parent, bg=COLORS["panel"])
        stats.pack(fill=X, pady=(14, 0))
        self.stat_card(stats, "⚡ FPS", self.fps_var).pack(side=LEFT, fill=X, expand=True, padx=(0, 8))
        self.stat_card(stats, "⏱️ " + z(r"\u5ef6\u8fdf"), self.latency_var).pack(side=LEFT, fill=X, expand=True, padx=(0, 8))
        self.stat_card(stats, "🎯 " + z(r"\u76ee\u6807"), self.objects_var).pack(side=LEFT, fill=X, expand=True, padx=(0, 8))
        self.stat_card(stats, "🔧 " + z(r"\u6a21\u5f0f"), self.mode_var).pack(side=LEFT, fill=X, expand=True)

        content = Frame(parent, bg=COLORS["panel"])
        content.pack(fill=BOTH, expand=True, pady=(14, 10))
        sample_panel = Frame(content, bg=COLORS["card"], width=230, highlightthickness=1, highlightbackground=COLORS["line"])
        sample_panel.pack(side=LEFT, fill="y", padx=(0, 10))
        sample_panel.pack_propagate(False)
        Label(sample_panel, text="📋 " + CN["matched_samples"], bg=COLORS["card"], fg=COLORS["white"], font=("Microsoft YaHei", 11, "bold")).pack(anchor="w", padx=10, pady=(10, 6))
        self.sample_list = Listbox(sample_panel, bg="#0a1322", fg="#c8ddf0", selectbackground="#0e4a6e", selectforeground="#ffffff", bd=0, highlightthickness=0, font=("Consolas", 9))
        self.sample_list.pack(fill=BOTH, expand=True, padx=10, pady=(0, 10))
        self.sample_list.bind("<Double-Button-1>", lambda _event: self.open_selected_sample())

        image_area = Frame(content, bg=COLORS["panel"])
        image_area.pack(side=LEFT, fill=BOTH, expand=True)
        image_frame = Frame(image_area, bg=COLORS["panel"])
        image_frame.pack(fill=BOTH, expand=True)
        self.preview_label = self.image_box(image_frame, "🖼️ " + CN["original"], CN["waiting_image"], LEFT)
        self.result_label = self.image_box(image_frame, "📊 " + CN["result"], CN["waiting_result"], RIGHT)
        self.det_table = ttk.Treeview(image_area, columns=("class", "confidence", "bbox"), show="headings", height=6)
        for col, text, width in [("class", CN["class"], 170), ("confidence", CN["conf"], 100), ("bbox", CN["bbox"], 430)]:
            self.det_table.heading(col, text=text)
            self.det_table.column(col, width=width)
        self.det_table.pack(fill=X, pady=(10, 0))

    def image_box(self, parent: Frame, title: str, placeholder: str, side) -> Label:
        box = Frame(parent, bg=COLORS["card"], highlightthickness=1, highlightbackground=COLORS["line"])
        box.pack(side=side, fill=BOTH, expand=True, padx=(0, 6) if side == LEFT else (6, 0))
        top = Frame(box, bg=COLORS["card"])
        top.pack(fill=X, padx=10, pady=8)
        Label(top, text=title, bg=COLORS["card"], fg=COLORS["white"], font=("Microsoft YaHei", 11, "bold")).pack(side=LEFT)
        dot = Frame(top, bg=COLORS["accent"], width=6, height=6)
        dot.pack(side=RIGHT)
        label = Label(box, text=placeholder, bg=COLORS["card2"], fg=COLORS["muted"], font=("Microsoft YaHei", 10))
        label.pack(fill=BOTH, expand=True, padx=10, pady=(0, 10))
        return label

    def build_info_panel(self, parent: Frame) -> None:
        # Custom tab bar with emoji icons
        tab_bar = Frame(parent, bg="#0a1322", padx=6, pady=6)
        tab_bar.pack(fill=X)
        self._tab_frames: dict[str, Frame] = {}
        self._tab_labels: dict[str, Label] = {}
        tab_specs = [
            ("overview", "📊 " + CN["overview"]),
            ("data", "📁 " + CN["data"]),
            ("models", "🤖 " + CN["models"]),
        ]
        for idx, (key, text) in enumerate(tab_specs):
            lbl = Label(tab_bar, text=text, bg="#111e33", fg="#7a94b0", font=("Microsoft YaHei", 10),
                        padx=16, pady=6, cursor="hand2")
            lbl.pack(side=LEFT, padx=(0, 6) if idx < 2 else 0)
            lbl.bind("<Button-1>", lambda e, k=key: self._switch_tab(k))
            lbl.bind("<Enter>", lambda e, l=lbl: l.config(bg="#1a3050", fg="#e8f0f8"))
            lbl.bind("<Leave>", lambda e, l=lbl, k=key: l.config(bg="#1a3050" if self._active_tab == k else "#111e33", fg="#e8f0f8" if self._active_tab == k else "#7a94b0"))
            self._tab_labels[key] = lbl

        content = Frame(parent, bg=COLORS["panel2"])
        content.pack(fill=BOTH, expand=True)

        self.overview_tab = Frame(content, bg=COLORS["panel2"], padx=10, pady=10)
        self.data_tab = Frame(content, bg=COLORS["panel2"], padx=10, pady=10)
        self.model_tab = Frame(content, bg=COLORS["panel2"], padx=10, pady=10)
        for f in (self.overview_tab, self.data_tab, self.model_tab):
            f.place(relwidth=1, relheight=1)
        self._tab_frames = {
            "overview": self.overview_tab,
            "data": self.data_tab,
            "models": self.model_tab,
        }
        self._active_tab = "overview"
        self._switch_tab("overview")

        # Overview tab — 只显示当前模型信息，切换请去「模型」tab
        Label(self.overview_tab, text="📊 当前检测模型", bg=COLORS["panel2"], fg=COLORS["white"], font=("Microsoft YaHei", 13, "bold")).pack(anchor="w")
        self.current_model_label = Label(self.overview_tab, textvariable=self.profile_var, bg=COLORS["panel2"], fg=COLORS["accent"], font=("Microsoft YaHei", 11, "bold"))
        self.current_model_label.pack(anchor="w", pady=(8, 12))
        quick = Frame(self.overview_tab, bg=COLORS["panel2"])
        quick.pack(fill=X, pady=(0, 10))
        self.secondary(quick, "📁 选图检测", self.choose_image).pack(side=LEFT, fill=X, expand=True, padx=(0, 6))
        self.secondary(quick, "📦 批量检测", self.run_batch_detect).pack(side=LEFT, fill=X, expand=True)
        self.metric_text = self.text_box(self.overview_tab)

        # Data tab
        self.form_row(self.data_tab, CN["dataset_yaml"], self.dataset_var, browse=True)
        data_actions = Frame(self.data_tab, bg=COLORS["panel2"])
        data_actions.pack(fill=X, pady=(10, 10))
        self.secondary(data_actions, "📈 " + CN["analyze"], self.analyze_dataset).pack(side=LEFT, fill=X, expand=True, padx=(0, 6))
        self.secondary(data_actions, "📂 " + CN["import_samples"], self.import_sample_dir).pack(side=LEFT, fill=X, expand=True)
        self.dataset_text = self.text_box(self.data_tab)
        self.dataset_text.insert(END, z(r"\u63d0\u793a\uff1a\u5e73\u53f0\u542f\u52a8\u65f6\u4e0d\u52a0\u8f7d\u6570\u636e\u96c6\u3002\n\u8bf7\u70b9\u51fb\u300c\u6d4f\u89c8\u300d\u9009\u62e9 YOLO \u683c\u5f0f\u7684 data.yaml\uff0c\n\u6216\u70b9\u51fb\u300c\u5bfc\u5165\u6837\u672c\u6587\u4ef6\u5939\u300d\u52a0\u8f7d\u56fe\u7247\u8fdb\u884c\u68c0\u6d4b\u3002"))

        # Model tab
        Label(self.model_tab, text="🤖 " + CN["model_profile"], bg=COLORS["panel2"], fg=COLORS["white"], font=("Microsoft YaHei", 13, "bold")).pack(anchor="w")
        Label(self.model_tab, text="选择下方模型后点击「切换」即可用于左侧检测", bg=COLORS["panel2"], fg=COLORS["muted"], font=("Microsoft YaHei", 9), wraplength=460, justify=LEFT).pack(anchor="w", pady=(4, 8))
        self.model_combo_var = StringVar(value=self.profile_var.get())
        self.model_combo = ttk.Combobox(self.model_tab, textvariable=self.model_combo_var, values=self.model_names, state="readonly")
        self.model_combo.pack(fill=X, pady=(8, 8))
        self.model_combo.bind("<<ComboboxSelected>>", lambda _event: self.select_registered_model())
        self.primary(self.model_tab, "🔄 切换为检测模型", self.select_registered_model).pack(fill=X, pady=(0, 8))
        self.model_text = self.text_box(self.model_tab)
        self.secondary(self.model_tab, "📝 " + CN["register_model"], self.register_model).pack(fill=X, pady=(10, 0))

    def _switch_tab(self, key: str) -> None:
        self._active_tab = key
        for k, frame in self._tab_frames.items():
            if k == key:
                frame.lift()
            else:
                frame.lower()
        for k, lbl in self._tab_labels.items():
            if k == key:
                lbl.config(bg="#1a3050", fg="#e8f0f8")
            else:
                lbl.config(bg="#111e33", fg="#7a94b0")

    def _switch_left_tab(self, key: str) -> None:
        self._active_left_tab = key
        for k, frame in self._left_tab_frames.items():
            if k == key:
                frame.lift()
            else:
                frame.lower()
        for k, lbl in self._left_tab_labels.items():
            if k == key:
                lbl.config(bg="#1a3050", fg="#e8f0f8")
            else:
                lbl.config(bg="#111e33", fg="#7a94b0")

        # Core tabs only: overview, data, jobs, models

    def _build_train_tab(self, parent: Frame) -> None:
        canvas = ScrollableFrame(parent, bg=COLORS["panel2"])
        canvas.pack(fill=BOTH, expand=True)
        f = canvas.scrollable_frame

        Label(f, text=CN["train_flow"], bg=COLORS["panel2"], fg=COLORS["white"], font=("Microsoft YaHei", 13, "bold")).pack(anchor="w")
        Label(f, text=CN["package_hint"], bg=COLORS["panel2"], fg=COLORS["muted"], font=("Microsoft YaHei", 9), wraplength=520, justify=LEFT).pack(anchor="w", pady=(2, 6))

        self._compact_form_row(f, CN["dataset_yaml"], self.dataset_var, browse=True)
        self._compact_form_row(f, CN["classes"], self.class_var)

        # Training strategy selector
        Label(f, text="训练策略", bg=COLORS["panel2"], fg=COLORS["muted"], font=("Microsoft YaHei", 9)).pack(anchor="w", pady=(4, 2))
        self.strategy_combo = ttk.Combobox(f, textvariable=self.train_strategy_var, values=["源域训练", "迁移训练", "精细微调"], state="readonly")
        self.strategy_combo.pack(fill=X)
        self.strategy_combo.bind("<<ComboboxSelected>>", lambda _event: self.on_strategy_change())

        # Base model — only shown for transfer/finetune
        self.base_model_frame = Frame(f, bg=COLORS["panel2"])
        self.base_model_frame.pack(fill=X)
        Label(self.base_model_frame, text=CN["base_model"], bg=COLORS["panel2"], fg=COLORS["muted"], font=("Microsoft YaHei", 9)).pack(anchor="w", pady=(4, 2))
        self.train_profile_combo = ttk.Combobox(self.base_model_frame, textvariable=self.train_profile_var, values=self.train_model_names, state="readonly")
        self.train_profile_combo.pack(fill=X)
        self.train_profile_combo.bind("<<ComboboxSelected>>", lambda _event: self.select_train_base_model())
        self.base_model_hint = Label(self.base_model_frame, text="", bg=COLORS["panel2"], fg="#5a7390", font=("Microsoft YaHei", 8))
        self.base_model_hint.pack(anchor="w", pady=(2, 0))
        self.weight_row = self._compact_form_row(self.base_model_frame, z(r"best.pt \u8def\u5f84\uff08\u53ef\u624b\u52a8\u66ff\u6362\uff09"), self.weight_var, browse=True, command=self.choose_weight)
        Label(f, text=CN["model_name"], bg=COLORS["panel2"], fg=COLORS["muted"], font=("Microsoft YaHei", 9)).pack(anchor="w", pady=(4, 2))
        name_row = Frame(f, bg=COLORS["panel2"])
        name_row.pack(fill=X)
        Entry(name_row, textvariable=self.new_model_name_var, relief="flat", bd=0, bg="#0b1628", fg="#e5eef8", insertbackground=COLORS["accent"], highlightthickness=1, highlightbackground="#24405f", highlightcolor=COLORS["accent"]).pack(side=LEFT, fill=X, expand=True)
        Label(f, text=CN["model_name_hint"], bg=COLORS["panel2"], fg="#5a7390", font=("Microsoft YaHei", 8), wraplength=520, justify=LEFT).pack(anchor="w", pady=(2, 0))

        # Compact 3-column parameter grid
        param_grid = Frame(f, bg=COLORS["panel2"])
        param_grid.pack(fill=X, pady=(6, 0))
        params = [
            (CN["epochs"], self.epochs_var), (CN["imgsz"], self.imgsz_var), (CN["batch"], self.batch_var),
            (CN["lr"], self.lr_var), (CN["freeze"], self.freeze_var), (CN["cos_lr"], self.cos_lr_var),
            (CN["optimizer"], self.optimizer_var), (CN["patience"], self.patience_var), (CN["device"], self.device_var),
        ]
        for idx, (label, var) in enumerate(params):
            row = idx // 3
            col = idx % 3
            cell = Frame(param_grid, bg=COLORS["panel2"])
            cell.grid(row=row, column=col, sticky="ew", padx=(0, 8) if col < 2 else 0, pady=(0, 6))
            cell.grid_columnconfigure(0, weight=1)
            Label(cell, text=label, bg=COLORS["panel2"], fg=COLORS["muted"], font=("Microsoft YaHei", 9)).pack(anchor="w")
            self.entry(cell, var, width=8).pack(fill=X)
        for c in range(3):
            param_grid.grid_columnconfigure(c, weight=1)

        # Presets
        presets = Frame(f, bg=COLORS["panel2"])
        presets.pack(fill=X, pady=(6, 0))
        self.secondary(presets, CN["preset_safe"], lambda: self.set_finetune_preset("safe")).pack(side=LEFT, fill=X, expand=True, padx=(0, 6))
        self.secondary(presets, CN["preset_fast"], lambda: self.set_finetune_preset("fast")).pack(side=LEFT, fill=X, expand=True, padx=(0, 6))
        self.secondary(presets, CN["preset_deep"], lambda: self.set_finetune_preset("deep")).pack(side=LEFT, fill=X, expand=True)

        # Train control: single start button + stop
        train_actions = Frame(f, bg=COLORS["panel2"])
        train_actions.pack(fill=X, pady=(8, 4))
        self.primary(train_actions, "▶️ " + CN["start_train"], self.start_training).pack(side=LEFT, fill=X, expand=True, padx=(0, 6))
        self.secondary(train_actions, "⏹️ " + CN["stop_train"], self.stop_training).pack(side=LEFT, fill=X, expand=True)

        # Training status monitor
        status_frame = Frame(f, bg=COLORS["card"], padx=8, pady=8, highlightthickness=1, highlightbackground=COLORS["line"])
        status_frame.pack(fill=X, pady=(4, 6))
        top = Frame(status_frame, bg=COLORS["card"])
        top.pack(fill=X)
        Label(top, text="📊 " + CN["training_status"], bg=COLORS["card"], fg=COLORS["white"], font=("Microsoft YaHei", 11, "bold")).pack(side=LEFT)
        self.train_status_label = Label(top, textvariable=self.train_status_var, bg=COLORS["card"], fg=COLORS["accent"], font=("Microsoft YaHei", 10, "bold"))
        self.train_status_label.pack(side=RIGHT, padx=(0, 6))
        self.train_dot = Frame(top, bg=COLORS["accent2"], width=8, height=8)
        self.train_dot.pack(side=RIGHT)
        self._status_grid(status_frame)

        # Run dir display — auto-filled when training starts, read-only
        run_dir_frame = Frame(f, bg=COLORS["panel2"])
        run_dir_frame.pack(fill=X)
        Label(run_dir_frame, text=CN["run_dir"], bg=COLORS["panel2"], fg=COLORS["muted"], font=("Microsoft YaHei", 9)).pack(anchor="w", pady=(4, 2))
        self.run_dir_label = Label(run_dir_frame, textvariable=self.run_dir_var, bg="#0b1628", fg="#e5eef8", font=("Microsoft YaHei", 9), anchor="w", padx=8, pady=4)
        self.run_dir_label.pack(fill=X)
        save_actions = Frame(f, bg=COLORS["panel2"])
        save_actions.pack(fill=X, pady=(4, 6))
        self.secondary(save_actions, "💾 " + CN["save_model"], self.save_training_model).pack(side=LEFT, fill=X, expand=True, padx=(0, 6))
        self.secondary(save_actions, CN["promote_run"], self.promote_run).pack(side=LEFT, fill=X, expand=True)
        self.job_text = self.text_box(f)
        # Initial state: strategy controls base model visibility
        self.on_strategy_change()

    def _status_grid(self, parent: Frame) -> None:
        grid = Frame(parent, bg=COLORS["card"])
        grid.pack(fill=X, pady=(6, 0))
        for idx, (title, var) in enumerate([
            (CN["current_epoch"], self.train_epoch_var),
            (CN["eta"], self.train_eta_var),
            ("mAP@50", self.train_map_var),
            (z(r"\u635f\u5931"), self.train_loss_var),
        ]):
            c = Frame(grid, bg=COLORS["card2"], padx=8, pady=5)
            c.pack(side=LEFT, fill=X, expand=True, padx=(0, 6) if idx < 3 else 0)
            Label(c, text=title, bg=COLORS["card2"], fg=COLORS["muted"], font=("Microsoft YaHei", 9)).pack(anchor="w")
            Label(c, textvariable=var, bg=COLORS["card2"], fg=COLORS["accent"], font=("Microsoft YaHei", 12, "bold")).pack(anchor="w")


    def text_box(self, parent: Frame) -> Text:
        text = Text(parent, wrap="word", relief="flat", bg="#0f1b2d", fg="#dbeafe", insertbackground=COLORS["accent"], padx=10, pady=8, font=("Microsoft YaHei", 9))
        text.pack(fill=BOTH, expand=True)
        return text

    def primary(self, parent: Frame, text: str, command):
        return RoundedButton(parent, text=text, command=command, bg="#0891b2", fg="#ffffff",
                             hover_bg="#06b6d4", font=("Microsoft YaHei", 9, "bold"))

    def secondary(self, parent: Frame, text: str, command):
        return RoundedButton(parent, text=text, command=command, bg="#1e3a5f", fg="#c8ddf0",
                             hover_bg="#264b73", font=("Microsoft YaHei", 9))

    def stat_card(self, parent: Frame, title: str, var: StringVar) -> Frame:
        card = Frame(parent, bg=COLORS["card"], padx=12, pady=10, highlightthickness=1, highlightbackground=COLORS["line"])
        top = Frame(card, bg=COLORS["card"])
        top.pack(fill=X)
        Label(top, text=title, bg=COLORS["card"], fg=COLORS["muted"], font=("Microsoft YaHei", 9)).pack(side=LEFT)
        dot = Frame(top, bg=COLORS["accent"], width=6, height=6)
        dot.pack(side=RIGHT)
        Label(card, textvariable=var, bg=COLORS["card"], fg=COLORS["accent"], font=("Microsoft YaHei", 18, "bold")).pack(anchor="w", pady=(4, 0))
        return card

    def form_row(self, parent: Frame, label: str, var: StringVar, browse: bool = False, command=None) -> None:
        Label(parent, text=label, bg=COLORS["panel2"], fg=COLORS["muted"]).pack(anchor="w", pady=(8, 3))
        row = Frame(parent, bg=COLORS["panel2"])
        row.pack(fill=X)
        self.entry(row, var).pack(side=LEFT, fill=X, expand=True)
        if browse:
            self.secondary(row, CN["browse"], command or self.choose_dataset).pack(side=RIGHT, padx=(6, 0))

    def _compact_form_row(self, parent: Frame, label: str, var: StringVar, browse: bool = False, command=None) -> Frame:
        wrapper = Frame(parent, bg=COLORS["panel2"])
        wrapper.pack(fill=X)
        Label(wrapper, text=label, bg=COLORS["panel2"], fg=COLORS["muted"], font=("Microsoft YaHei", 9)).pack(anchor="w", pady=(4, 2))
        row = Frame(wrapper, bg=COLORS["panel2"])
        row.pack(fill=X)
        self.entry(row, var).pack(side=LEFT, fill=X, expand=True)
        if browse:
            self.secondary(row, CN["browse"], command or self.choose_dataset).pack(side=RIGHT, padx=(6, 0))
        return wrapper

    def entry(self, parent: Frame, var: StringVar, width: int | None = None) -> Entry:
        kwargs = {"width": width} if width is not None else {}
        return Entry(parent, textvariable=var, relief="flat", bd=0, bg="#0b1628", fg="#e5eef8", insertbackground=COLORS["accent"], highlightthickness=1, highlightbackground="#24405f", highlightcolor=COLORS["accent"], **kwargs)

    def render_all(self) -> None:
        self.refresh_model_records()
        self.on_profile_change(silent=True)
        self.render_overview()
        self.render_jobs()
        self.render_models()
        self.refresh_samples()

    def render_overview(self) -> None:
        profile = self.selected_model()
        env = server.environment_status(self.config)
        lines: list[str] = []

        # Model identity — all models have this
        model_name = profile.get("name", self.config["model"]["profile_name"]) if profile else self.config["model"]["profile_name"]
        lines.append(f"当前模型: {model_name}")
        if profile:
            if profile.get("domain"):
                lines.append(f"领域: {profile['domain']}")
            src = profile.get("source", "-")
            lines.append(f"来源: {'内置' if src == 'built-in' else src}")
            if profile.get("classes"):
                lines.append(f"检测类别: {', '.join(profile['classes'])} ({len(profile['classes'])}类)")
        lines.append("")

        # Performance metrics — ONLY show what this model actually has
        has_metrics = False
        if profile and profile.get("metrics_summary"):
            ms = profile["metrics_summary"]
            if any(ms.get(k) is not None for k in ("best_map50", "best_precision", "best_recall", "best_map50_95")):
                has_metrics = True
                lines.append("【模型性能】")
                if ms.get("best_map50") is not None:
                    lines.append(f"mAP@50: {ms['best_map50']:.4f}")
                if ms.get("best_precision") is not None:
                    lines.append(f"Precision: {ms['best_precision']:.4f}")
                if ms.get("best_recall") is not None:
                    lines.append(f"Recall: {ms['best_recall']:.4f}")
                if ms.get("best_map50_95") is not None:
                    lines.append(f"mAP@50:95: {ms['best_map50_95']:.4f}")

        # Built-in showcase model — static config metrics are trustworthy
        if profile and profile.get("source") == "built-in":
            m = self.config["metrics"]["source_domain"]
            d = self.config["metrics"]["deployment"]
            lines.append("【基准性能】")
            lines.append(f"mAP@50: {m['map50']:.4f}  |  mAP@50:95: {m['map50_95']:.4f}")
            lines.append(f"Precision: {m['precision']:.4f}  |  Recall: {m['recall']:.4f}")
            lines.append(f"参数量: {m['params_m']:.2f}M  |  GFLOPs: {m['gflops']:.2f}")
            lines.append(f"推理速度: {m['fps']:.1f} FPS  |  延迟: {d['inference_latency_ms']:.1f} ms")

        if not has_metrics and (not profile or profile.get("source") != "built-in"):
            lines.append("【模型性能】")
            lines.append("性能指标: 未记录（训练完成后自动保存）")

        # Training info — only for user-trained/registered models
        if profile and profile.get("source") not in ("built-in", None):
            lines.append("")
            lines.append("【训练信息】")
            tc = profile.get("training_config", {})
            if tc.get("strategy"):
                lines.append(f"训练策略: {tc['strategy']}")
            cfg_parts = []
            for k in ("epochs", "batch", "imgsz", "lr0", "optimizer"):
                v = tc.get(k)
                if v not in (None, ""):
                    cfg_parts.append(f"{k}={v}")
            if cfg_parts:
                lines.append(f"训练配置: {', '.join(cfg_parts)}")
            ds = profile.get("dataset_info", {})
            if ds.get("num_images"):
                lines.append(f"训练数据: {ds['num_images']} 张图片, {ds.get('num_classes', '-')} 类")

        # Status
        lines.append("")
        ready = self.model_is_ready(profile) if profile else env["weights"]["exists"]
        lines.append(f"权重状态: {'可用' if ready else '缺失'}")
        lines.append(f"算法源码: {'可用' if env['workspace']['exists'] else '缺失'}")

        self.metric_text.delete("1.0", END)
        self.metric_text.insert(END, "\n".join(lines))

    def import_sample_dir(self) -> None:
        dirname = filedialog.askdirectory(title=CN["import_samples"], parent=self.root)
        if not dirname:
            return
        self.external_image_dir = Path(dirname)
        self.batch_image_paths = list(self.external_image_dir.rglob("*"))
        self.batch_image_paths = [p for p in self.batch_image_paths if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
        self.refresh_samples()
        self.status_var.set(f"imported samples: {dirname}, {len(self.batch_image_paths)} images")
        self.dataset_text.delete("1.0", END)
        self.dataset_text.insert(END, f"样本文件夹: {dirname}\n图片数量: {len(self.batch_image_paths)}\n")
        self.dataset_text.insert(END, "提示: 已加载为当前检测样本，可直接进行单图/批量检测。\n")
        self.dataset_text.insert(END, "若需训练，请选择 YOLO 格式的 data.yaml。")

    def render_jobs(self) -> None:
        self.job_text.delete("1.0", END)
        jobs = server.read_jobs()
        if not jobs:
            self.job_text.insert(END, z(r"\u6682\u65e0\u4efb\u52a1\u3002\u6e90\u57df\u8bad\u7ec3\u4ece SSCA \u7ed3\u6784\u5f00\u59cb\uff1b\u8fc1\u79fb/\u5fae\u8c03\u8bad\u7ec3\u9700\u5148\u5728\u4e0b\u65b9\u9009\u62e9\u57fa\u7840\u6a21\u578b\u3002"))
            return
        for job in jobs[:8]:
            self.job_text.insert(END, f"{job['id']}  {job['status']}\n")
            self.job_text.insert(END, f"strategy: {job.get('strategy', '-')}\n")
            self.job_text.insert(END, f"dataset: {job['dataset_path']}\n")
            self.job_text.insert(END, f"classes: {', '.join(job['class_names'])}\n")
            self.job_text.insert(END, f"output: {job.get('run_dir', '-')}\n")
            self.job_text.insert(END, f"script: {job.get('script_path', '-')}\n")
            self.job_text.insert(END, f"dataset snapshot: {job.get('dataset_snapshot', '-')}\n")
            self.job_text.insert(END, f"lr0: {job.get('lr0')}, freeze: {job.get('freeze') or '-'}\n")
            self.job_text.insert(END, f"command: {job.get('command', '-')}\n\n")

    def render_models(self) -> None:
        self.refresh_model_records(update_combo=True)
        self.model_text.delete("1.0", END)
        for model in self.model_records:
            ready = self.model_is_ready(model)
            badge = "READY" if ready else "TRAIN REQUIRED"
            self.model_text.insert(END, f"[{badge}] {model['name']}\n")
            self.model_text.insert(END, f"source: {model.get('source', '-')}")
            if model.get("architecture"):
                self.model_text.insert(END, f"  |  arch: {model['architecture']}")
            self.model_text.insert(END, "\n")
            self.model_text.insert(END, f"domain: {model.get('domain', '-')}\n")
            self.model_text.insert(END, f"weights: {model.get('packaged_weights') or model.get('weights') or '-'}\n")
            if model.get("packaged_weights"):
                self.model_text.insert(END, f"package: {model.get('package_dir', '-')}\n")
            if model.get("strategy"):
                self.model_text.insert(END, f"strategy: {model.get('strategy')}\n")
            if model.get("classes"):
                self.model_text.insert(END, f"classes: {', '.join(model['classes'])} ({model.get('num_classes', len(model['classes']))} classes)\n")
            if model.get("dataset"):
                self.model_text.insert(END, f"dataset: {model.get('dataset')}\n")
            if model.get("sample_images"):
                self.model_text.insert(END, f"samples: {model.get('sample_images')}\n")
            # Training details for saved models
            tc = model.get("training_config", {})
            if tc:
                cfg_parts = [f"{k}={v}" for k, v in tc.items() if v not in (None, "")]
                self.model_text.insert(END, f"training: {', '.join(cfg_parts)}\n")
            ds = model.get("dataset_info", {})
            if ds:
                self.model_text.insert(END, f"dataset_info: {ds.get('num_images', 0)} images, {ds.get('num_classes', 0)} classes\n")
            ms = model.get("metrics_summary", {}) or model.get("metrics", {})
            if ms and isinstance(ms, dict):
                metric_parts = []
                for k in ["best_map50", "best_precision", "best_recall", "best_map50_epoch", "final_map50"]:
                    v = ms.get(k)
                    if v is not None:
                        metric_parts.append(f"{k}={v}")
                if metric_parts:
                    self.model_text.insert(END, f"metrics: {', '.join(metric_parts)}\n")
            self.model_text.insert(END, "\n")

    @staticmethod
    def model_is_ready(model: dict) -> bool:
        return bool(model.get("packaged_weights") or model.get("weights"))

    def refresh_model_lists(self) -> None:
        self.model_names = [m["name"] for m in self.model_records if self.model_is_ready(m)]
        self.train_model_names = [m["name"] for m in self.model_records if self.model_is_ready(m)]
        self.train_model_names.append("➕ 选择迁移权重...")

    def refresh_model_records(self, update_combo: bool = False) -> None:
        self.model_records = server.read_model_registry()
        self.refresh_model_lists()
        if not getattr(self, "model_combo", None):
            return
        if update_combo:
            self.model_combo.configure(values=self.model_names)
            self.train_profile_combo.configure(values=self.train_model_names)

    def selected_model(self, name: str | None = None) -> dict | None:
        selected = name or self.profile_var.get()
        return next((m for m in self.model_records if m.get("name") == selected), None)

    def selected_train_model(self) -> dict | None:
        return self.selected_model(self.train_profile_var.get())

    def analyze_dataset(self) -> None:
        try:
            analysis = server.analyze_dataset(self.dataset_var.get().strip())
        except Exception as exc:
            self.dataset_text.delete("1.0", END)
            self.dataset_text.insert(END, f"error: {exc}")
            return
        self.dataset_text.delete("1.0", END)
        self.dataset_text.insert(END, f"data.yaml: {analysis['yaml']}\n")
        self.dataset_text.insert(END, f"root: {analysis['root']}\n")
        self.dataset_text.insert(END, f"nc: {analysis['nc']}\n")
        self.dataset_text.insert(END, f"images: {analysis['total_images']}, labels: {analysis['total_labels']}\n\n")
        health = analysis.get("health", {})
        self.dataset_text.insert(END, "health check:\n")
        self.dataset_text.insert(END, f"- status: {health.get('status', '-')}\n")
        self.dataset_text.insert(END, f"- missing labels: {health.get('missing_labels', 0)}\n")
        self.dataset_text.insert(END, f"- empty labels: {health.get('empty_labels', 0)}\n")
        self.dataset_text.insert(END, f"- invalid rows: {health.get('invalid_rows', 0)}\n")
        self.dataset_text.insert(END, f"- imbalance ratio: {health.get('class_imbalance_ratio', '-')}\n")
        for issue in health.get("issues", []):
            self.dataset_text.insert(END, f"  warning: {issue}\n")
        self.dataset_text.insert(END, "\n")
        self.dataset_text.insert(END, "splits:\n")
        for split, info in analysis["splits"].items():
            self.dataset_text.insert(END, f"- {split}: images {info['images']}, labels {info['labels']}, missing {info.get('missing_labels', 0)}, empty {info.get('empty_labels', 0)}\n")
        self.dataset_text.insert(END, "\nclasses:\n")
        for cls in analysis["classes"]:
            self.dataset_text.insert(END, f"- {cls['id']} {cls['name']}: images {cls['images']}, boxes {cls['boxes']}\n")
        if analysis["names"]:
            self.class_var.set(", ".join(analysis["names"]))

    def refresh_samples(self, profile: dict | None = None) -> None:
        if self.external_image_dir:
            samples = self.samples_from_dir(self.external_image_dir)
        else:
            profile = profile or self.selected_model()
            samples = profile.get("samples", []) if profile else []
            if not samples:
                samples = server.sample_images(self.config, limit=80)
        self.samples = samples
        self.sample_list.delete(0, END)
        for sample in self.samples:
            self.sample_list.insert(END, f"{sample['group']}: {sample['name']}")

    @staticmethod
    def samples_from_dir(root: Path, limit: int = 300) -> list[dict]:
        images = [
            p for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        ]
        images.sort(key=lambda p: p.name)
        return [{"group": root.name, "name": p.name, "path": str(p)} for p in images[:limit]]

    def on_profile_change(self, silent: bool = False) -> None:
        profile = self.selected_model()
        if not profile:
            return
        if not self.model_is_ready(profile):
            self.status_var.set(z(r"\u8be5\u6863\u6848\u9700\u5148\u8bad\u7ec3\u6216\u767b\u8bb0 best.pt\uff0c\u6682\u4e0d\u80fd\u7528\u4e8e\u76f4\u63a5\u68c0\u6d4b\u3002"))
            return
        # Detection model switch: only affects detection-related state,
        # NEVER touches training dataset or training base model.
        self.model_combo_var.set(profile["name"])
        self.refresh_samples(profile)
        self.render_overview()
        self.health_var.set("MODEL READY")
        if not silent:
            self.status_var.set(f"检测模型: {profile['name']}")

    def select_registered_model(self) -> None:
        self.profile_var.set(self.model_combo_var.get())
        self.on_profile_change()

    def on_strategy_change(self) -> None:
        strategy = self.train_strategy_var.get()
        if strategy == "源域训练":
            self.base_model_frame.pack_forget()
            # Reset weight to empty for source training
            self.weight_var.set("")
            if getattr(self, "base_model_hint", None):
                self.base_model_hint.config(text="源域训练从头开始，不需要预训练权重")
        else:
            self.base_model_frame.pack(fill=X)
            hint = "请选择迁移起点权重" if strategy == "迁移训练" else "请选择微调起点权重"
            if getattr(self, "base_model_hint", None):
                self.base_model_hint.config(text=hint)
            # Auto-select source pretrained weights as default transfer/finetune base
            if not self.weight_var.get().strip():
                default = next((n for n in self.train_model_names if "预训练" in n or "source" in n.lower()), None)
                if default:
                    self.train_profile_var.set(default)
                    self.select_train_base_model()

    def select_train_base_model(self) -> None:
        selected = self.train_profile_var.get()
        if selected == "➕ 选择迁移权重...":
            self.choose_weight()
            return
        profile = self.selected_train_model()
        if not profile:
            return
        if self.model_is_ready(profile):
            self.weight_var.set(str(server.resolve_path(profile.get("packaged_weights") or profile.get("weights", ""))))
            # Do NOT overwrite user's dataset — base model is just the starting weights
            if profile.get("classes"):
                self.class_var.set(", ".join(profile["classes"]))
            hint = ""
            name = profile.get("name", "")
            if "预训练" in name:
                hint = "已加载预训练权重（适合迁移训练起点）"
            elif "迁移" in name:
                hint = "已加载迁移权重（适合基于该域进行精细微调）"
            if getattr(self, "base_model_hint", None):
                self.base_model_hint.config(text=hint)
            self.status_var.set(f"base model: {profile['name']}")
        else:
            self.weight_var.set("")
            if getattr(self, "base_model_hint", None):
                self.base_model_hint.config(text="")
            self.status_var.set(z(r"\u81ea\u5b9a\u4e49\u6863\u6848\u9700\u5148\u8bad\u7ec3\u6216\u624b\u52a8\u9009\u62e9 best.pt\u3002"))

    def choose_image(self) -> None:
        filename = filedialog.askopenfilename(title=CN["choose_image"], filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")], parent=self.root)
        if filename:
            self.load_image(Path(filename))

    def choose_multiple_images(self) -> None:
        filenames = filedialog.askopenfilenames(title=CN["choose_images"], filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp"), ("All files", "*.*")], parent=self.root)
        if filenames:
            self.batch_image_paths = [Path(f) for f in filenames]
            self.status_var.set(f"selected {len(filenames)} images for batch detection")
            messagebox.showinfo(CN["batch_detect"], f"已选择 {len(filenames)} 张图片，点击「批量检测」开始。")

    def choose_image_folder(self) -> None:
        dirname = filedialog.askdirectory(title=CN["choose_folder"], parent=self.root)
        if dirname:
            self.external_image_dir = Path(dirname)
            self.batch_image_paths = list(self.external_image_dir.rglob("*"))
            self.batch_image_paths = [p for p in self.batch_image_paths if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}]
            self.refresh_samples()
            self.status_var.set(f"folder: {dirname}, {len(self.batch_image_paths)} images")

    def open_selected_sample(self) -> None:
        selection = self.sample_list.curselection()
        if not selection:
            messagebox.showinfo(CN["sample_library"], z(r"\u8bf7\u5148\u9009\u62e9\u6837\u672c\u56fe\u7247\u3002"))
            return
        self.load_image(Path(self.samples[selection[0]]["path"]))

    def load_image(self, path: Path) -> None:
        self.image_path = path
        image = Image.open(path).convert("RGB")
        self.preview_photo = self.to_photo(image, 500, 420)
        self.preview_label.configure(image=self.preview_photo, text="")
        self.result_label.configure(image="", text=CN["waiting_result"])
        self.status_var.set(f"image: {path}")

    def choose_dataset(self) -> None:
        filename = filedialog.askopenfilename(title=CN["dataset_yaml"], filetypes=[("YAML files", "*.yaml *.yml"), ("All files", "*.*")], parent=self.root)
        if filename:
            self.dataset_var.set(filename)
            self.analyze_dataset()

    def choose_weight(self) -> None:
        filename = filedialog.askopenfilename(title="选择迁移权重 (best.pt)", filetypes=[("PyTorch weights", "*.pt"), ("All files", "*.*")], parent=self.root)
        if filename:
            self.weight_var.set(filename)
            self.train_profile_var.set("➕ 选择迁移权重...")
            if getattr(self, "base_model_hint", None):
                self.base_model_hint.config(text=f"已加载自定义迁移权重: {Path(filename).name}")
            self.status_var.set(f"base weights: {filename}")

    def choose_run_dir(self) -> None:
        dirname = filedialog.askdirectory(title=CN["run_dir"], parent=self.root)
        if dirname:
            self.run_dir_var.set(dirname)

    def set_finetune_preset(self, preset: str) -> None:
        if preset == "safe":
            self.epochs_var.set("100")
            self.lr_var.set("0.001")
            self.freeze_var.set("10")
            self.patience_var.set("30")
            self.cos_lr_var.set("1")
        elif preset == "fast":
            self.epochs_var.set("50")
            self.lr_var.set("0.0005")
            self.freeze_var.set("15")
            self.patience_var.set("15")
            self.cos_lr_var.set("1")
        else:
            # Deep fine-tune: paper best lr0=0.0044 for transfer domain (SGD)
            self.epochs_var.set("200")
            self.lr_var.set("0.0044")
            self.freeze_var.set("")
            self.patience_var.set("50")
            self.cos_lr_var.set("1")
        self.optimizer_var.set("SGD")
        self.status_var.set(f"fine-tune preset: {preset}")

    def detect_image(self) -> None:
        if not self.image_path:
            messagebox.showwarning(CN["tip"], CN["select_first"])
            return
        try:
            conf = float(self.conf_var.get())
        except ValueError:
            messagebox.showerror(CN["param_error"], CN["conf_number"])
            return
        self.status_var.set(CN["detecting"])
        threading.Thread(target=self._detect_worker, args=(conf,), daemon=True).start()

    def _detect_worker(self, conf: float) -> None:
        try:
            payload = {
                "image": "data:image;base64," + base64.b64encode(self.image_path.read_bytes()).decode("ascii"),
                "filename": self.image_path.name,
                "conf": conf,
                "iou": 0.45,
                "weights": self.weight_var.get().strip(),
            }
            result = server.run_detection(payload)
            self.root.after(0, lambda: self.show_detection_result(result))
        except Exception as exc:
            self.root.after(0, lambda: messagebox.showerror("detect failed", str(exc)))
            self.root.after(0, lambda: self.status_var.set("detect failed"))

    def show_detection_result(self, result: dict) -> None:
        image = Image.open(io.BytesIO(base64.b64decode(result["annotated_image"].split(",", 1)[1]))).convert("RGB")
        self.result_photo = self.to_photo(image, 500, 420)
        self.result_label.configure(image=self.result_photo, text="")
        for item in self.det_table.get_children():
            self.det_table.delete(item)
        if result["detections"]:
            for det in result["detections"]:
                bbox = ", ".join(str(int(float(v))) for v in det["bbox"])
                self.det_table.insert("", END, values=(det["class_name"], f"{det['confidence'] * 100:.1f}%", bbox))
        else:
            self.det_table.insert("", END, values=(CN["no_detection"], "-", "-"))
        ms = float(result["inference_time_ms"])
        self.latency_var.set(f"{ms:.1f} ms")
        self.fps_var.set(f"{1000.0 / ms:.1f}" if ms > 0 else "-")
        self.objects_var.set(str(result["num_detections"]))
        mode = CN["real"] if result["mode"] == "real" else CN["demo"]
        self.mode_var.set(mode)
        self.health_var.set("REAL INFERENCE" if result["mode"] == "real" else "DEMO FALLBACK")
        self.status_var.set(f"{mode}: {result['num_detections']} objects, {ms:.1f} ms")

    def run_benchmark(self) -> None:
        try:
            limit = int(self.bench_limit_var.get())
            if not 1 <= limit <= 200:
                raise ValueError
        except ValueError:
            messagebox.showerror(CN["param_error"], z(r"\u6d4b\u901f\u5f20\u6570\u9700\u8981\u662f 1-200 \u4e4b\u95f4\u7684\u6574\u6570\u3002"))
            return
        self.status_var.set(CN["benchmarking"])
        threading.Thread(target=self._benchmark_worker, args=(limit,), daemon=True).start()

    def _benchmark_worker(self, limit: int) -> None:
        try:
            profile = self.selected_model()
            image_dir = (profile.get("benchmark_images") or "") if profile else ""
            # 如果配置文件中的路径不存在，回退到用户导入的数据集
            if image_dir:
                try:
                    if not server.resolve_path(image_dir).exists():
                        image_dir = ""
                except Exception:
                    image_dir = ""
            # Fallback to imported sample dir if no built-in benchmark images
            if not image_dir:
                if self.external_image_dir and self.external_image_dir.exists():
                    image_dir = str(self.external_image_dir)
                elif self.batch_image_paths:
                    image_dir = str(self.batch_image_paths[0].parent)
            if not image_dir:
                self.root.after(0, lambda: messagebox.showwarning(CN["tip"], z(r"\u6ca1\u6709\u53ef\u7528\u7684\u6d4b\u901f\u56fe\u7247\u76ee\u5f55\u3002\u8bf7\u5148\u9009\u62e9\u56fe\u7247\u6587\u4ef6\u5939\u6216\u5bfc\u5165\u6837\u672c\u3002")))
                self.root.after(0, lambda: self.status_var.set("no benchmark images"))
                return
            resolved = server.resolve_path(image_dir)
            if not resolved.exists():
                self.root.after(0, lambda: messagebox.showwarning(CN["tip"], f"测速图片目录不存在:\n{resolved}"))
                self.root.after(0, lambda: self.status_var.set("benchmark dir not found"))
                return
            result = server.benchmark_images(
                {
                    "image_dir": str(resolved),
                    "limit": limit,
                    "conf": float(self.conf_var.get()),
                    "weights": self.weight_var.get().strip(),
                    "warmup": 1,
                }
            )
            self.root.after(0, lambda: self.show_benchmark(result))
        except Exception as exc:
            self.root.after(0, lambda: messagebox.showerror("benchmark failed", str(exc)))
            self.root.after(0, lambda: self.status_var.set("benchmark failed"))

    def show_benchmark(self, result: dict) -> None:
        self.fps_var.set(str(result["fps"]))
        self.latency_var.set(f"{result['avg_ms']} ms")
        self.objects_var.set(str(result["total_detections"]))
        mode = CN["real"] if result.get("mode") == "real" else CN["demo"]
        self.mode_var.set(f"{mode}/benchmark")
        self.health_var.set("FPS VERIFIED" if result.get("mode") == "real" else "DEMO BENCHMARK")
        suffix = f", fallback: {result['fallback_reason']}" if result.get("fallback_reason") else ""
        self.status_var.set(f"benchmark: {result['images']} images, {result['fps']} FPS, P95 {result['p95_ms']} ms{suffix}")

    def run_batch_detect(self) -> None:
        paths = getattr(self, "batch_image_paths", [])
        if not paths:
            messagebox.showwarning(CN["tip"], z(r"\u8bf7\u5148\u9009\u62e9\u56fe\u7247\u6216\u6587\u4ef6\u5939\u3002"))
            return
        try:
            conf = float(self.conf_var.get())
        except ValueError:
            messagebox.showerror(CN["param_error"], CN["conf_number"])
            return
        self.status_var.set(z(r"\u6279\u91cf\u68c0\u6d4b\u4e2d..."))
        threading.Thread(target=self._batch_detect_worker, args=([str(p) for p in paths], conf), daemon=True).start()

    def _batch_detect_worker(self, image_paths: list[str], conf: float) -> None:
        try:
            payload = {
                "image_paths": image_paths,
                "conf": conf,
                "iou": 0.45,
                "weights": self.weight_var.get().strip(),
            }
            result = server.batch_detect(payload)
            self.root.after(0, lambda: self.show_batch_result(result))
        except Exception as exc:
            self.root.after(0, lambda: messagebox.showerror("batch detect failed", str(exc)))
            self.root.after(0, lambda: self.status_var.set("batch detect failed"))

    def show_batch_result(self, result: dict) -> None:
        self.fps_var.set(str(result.get("fps", "-")))
        self.latency_var.set(f"{result.get('avg_ms', '-')} ms")
        self.objects_var.set(str(result.get("total_detections", "-")))
        mode = CN["real"] if result.get("mode") == "real" else CN["demo"]
        self.mode_var.set(f"{mode}/batch")
        self.health_var.set("BATCH DONE")

        # Show summary in a popup
        summary = f"{CN['total_images']}: {result['images']}\nFPS: {result['fps']}\n{CN['batch_detect']}: {result['total_detections']}\n"
        if result.get("class_counts"):
            summary += "\n" + z(r"\u5404\u7c7b\u7f3a\u9677\u6570\u91cf\uff1a") + "\n"
            for cls, count in result["class_counts"].items():
                summary += f"  {cls}: {count}\n"
        self.status_var.set(f"batch: {result['images']} images, {result['fps']} FPS, {result['total_detections']} detections")

        # Optional: export CSV
        if messagebox.askyesno(CN["batch_result"], summary + "\n" + z(r"\u662f\u5426\u5bfc\u51faCSV\uff1f")):
            self._export_batch_csv(result)

    def _export_batch_csv(self, result: dict) -> None:
        filename = filedialog.asksaveasfilename(defaultextension=".csv", filetypes=[("CSV files", "*.csv")])
        if not filename:
            return
        import csv
        with open(filename, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["filename", "class_name", "confidence", "x1", "y1", "x2", "y2"])
            for item in result.get("results", []):
                for det in item.get("detections", []):
                    bbox = det["bbox"]
                    writer.writerow([item["filename"], det["class_name"], det["confidence"], *bbox])
        self.status_var.set(f"exported: {filename}")

    def choose_video(self) -> None:
        filename = filedialog.askopenfilename(
            title=CN["video_detect"],
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")],
        )
        if filename:
            self.video_path = Path(filename)
            self.status_var.set(f"video: {filename}")

    def run_video_detect(self) -> None:
        if not self.video_path or not self.video_path.exists():
            self.choose_video()
        if not self.video_path or not self.video_path.exists():
            return
        save_path = ""
        if messagebox.askyesno(CN["video_detect"], z(r"\u662f\u5426\u4fdd\u5b58\u5e26\u6807\u6ce8\u7684\u7ed3\u679c\u89c6\u9891\uff1f")):
            save_path = filedialog.asksaveasfilename(
                defaultextension=".mp4",
                filetypes=[("MP4 files", "*.mp4"), ("AVI files", "*.avi")],
                title=z(r"\u4fdd\u5b58\u7ed3\u679c\u89c6\u9891"),
            )
        try:
            conf = float(self.conf_var.get())
        except ValueError:
            messagebox.showerror(CN["param_error"], CN["conf_number"])
            return
        self._video_stop_flag = False
        self.status_var.set(z(r"\u89c6\u9891\u68c0\u6d4b\u5f00\u59cb..."))
        threading.Thread(
            target=self._video_detect_worker,
            args=(str(self.video_path), save_path, conf),
            daemon=True,
        ).start()

    def _video_detect_worker(self, video_path: str, save_path: str, conf: float) -> None:
        import cv2
        try:
            model, _ = server.model_for_weights(self.weight_var.get().strip())
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                raise RuntimeError(z(r"\u65e0\u6cd5\u6253\u5f00\u89c6\u9891"))

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            writer = None
            if save_path:
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(save_path, fourcc, video_fps, (width, height))

            frame_count = 0
            detect_count = 0
            class_counts: dict[str, int] = {}
            process_times: list[float] = []

            while True:
                if self._video_stop_flag:
                    break
                ret, frame = cap.read()
                if not ret:
                    break

                start = time.perf_counter()
                results = model(frame, conf=conf, iou=0.45, verbose=False)
                elapsed = (time.perf_counter() - start) * 1000
                process_times.append(elapsed)

                annotated = frame.copy()
                if results and results[0].boxes is not None:
                    detect_count += len(results[0].boxes)
                    names = getattr(model, "names", {})
                    for box in results[0].boxes:
                        cls_id = int(box.cls[0])
                        cls_name = names.get(cls_id, str(cls_id))
                        class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
                        xyxy = [int(v) for v in box.xyxy[0].detach().cpu().tolist()]
                        conf_val = float(box.conf[0])
                        cv2.rectangle(annotated, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 0), 2)
                        label = f"{cls_name} {conf_val:.2f}"
                        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                        cv2.rectangle(annotated, (xyxy[0], xyxy[1] - th - 6), (xyxy[0] + tw, xyxy[1]), (0, 255, 0), -1)
                        cv2.putText(annotated, label, (xyxy[0], xyxy[1] - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)

                if writer:
                    writer.write(annotated)

                frame_count += 1
                if frame_count % 5 == 0:
                    rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(rgb)
                    self.root.after(
                        0,
                        lambda img=pil_img, fc=frame_count, tf=total_frames, dc=detect_count:
                        self._show_video_frame(img, fc, tf, dc),
                    )

            cap.release()
            if writer:
                writer.release()

            avg_ms = sum(process_times) / len(process_times) if process_times else 0
            proc_fps = 1000.0 / avg_ms if avg_ms > 0 else 0
            stats = {
                "frames": frame_count,
                "detections": detect_count,
                "class_counts": class_counts,
                "avg_ms": round(avg_ms, 2),
                "fps": round(proc_fps, 2),
                "save_path": save_path,
            }
            self.root.after(0, lambda: self._finish_video_detect(stats))
        except Exception as exc:
            self.root.after(0, lambda e=exc: messagebox.showerror("video detect failed", str(e)))
            self.root.after(0, lambda: self.status_var.set("video detect failed"))

    def _show_video_frame(self, pil_img: Image.Image, frame_count: int, total_frames: int, detect_count: int) -> None:
        self.result_photo = self.to_photo(pil_img, 500, 420)
        self.result_label.configure(image=self.result_photo, text="")
        progress = f"{frame_count}/{total_frames}" if total_frames > 0 else str(frame_count)
        self.status_var.set(f"video: {progress}, detections: {detect_count}")
        self.objects_var.set(str(detect_count))

    def _finish_video_detect(self, stats: dict) -> None:
        self.fps_var.set(str(stats["fps"]))
        self.latency_var.set(f"{stats['avg_ms']} ms")
        self.objects_var.set(str(stats["detections"]))
        self.mode_var.set("real/video")
        self.health_var.set("VIDEO DONE")
        msg = f"{z(r'\u89c6\u9891\u68c0\u6d4b\u5b8c\u6210')}\n{z(r'\u5e27\u6570')}: {stats['frames']}\n{z(r'\u603b\u68c0\u6d4b\u6570')}: {stats['detections']}\n{z(r'\u5e73\u5747FPS')}: {stats['fps']}"
        if stats.get("class_counts"):
            msg += "\n" + z(r"\u5404\u7c7b\u7f3a\u9677\u6570\u91cf\uff1a") + "\n"
            for cls, count in stats["class_counts"].items():
                msg += f"  {cls}: {count}\n"
        if stats.get("save_path"):
            msg += f"\n{z(r'\u7ed3\u679c\u89c6\u9891\u5df2\u4fdd\u5b58')}\n{stats['save_path']}"
        self.status_var.set(f"video done: {stats['frames']} frames, {stats['fps']} FPS")
        messagebox.showinfo(CN["video_detect"], msg)

    def start_training(self) -> None:
        strategy_map = {"源域训练": "source", "迁移训练": "transfer", "精细微调": "finetune"}
        strategy = strategy_map.get(self.train_strategy_var.get(), "source")
        # Auto-apply safe preset for fine-tune if freeze not set
        if strategy == "finetune" and not self.freeze_var.get().strip():
            self.set_finetune_preset("safe")
        payload = {
            "strategy": strategy,
            "base_weights": self.weight_var.get().strip(),
            "dataset_path": self.dataset_var.get().strip(),
            "class_names": self.class_var.get().strip(),
            "epochs": self.epochs_var.get().strip(),
            "imgsz": self.imgsz_var.get().strip(),
            "batch": self.batch_var.get().strip(),
            "lr0": self.lr_var.get().strip(),
            "freeze": self.freeze_var.get().strip(),
            "optimizer": self.optimizer_var.get().strip(),
            "patience": self.patience_var.get().strip(),
            "cos_lr": self.cos_lr_var.get().strip() in {"1", "true", "True", "yes", "Y", "y"},
            "workers": self.workers_var.get().strip(),
            "device": self.device_var.get().strip(),
        }
        if not payload["dataset_path"]:
            msg = z(r"\u8bf7\u5148\u9009\u62e9\u6570\u636e\u96c6 YAML\u3002")
            self.status_var.set(f"训练未启动: {msg}")
            messagebox.showwarning(CN["tip"], msg)
            return
        if strategy in ("transfer", "finetune") and not payload["base_weights"]:
            msg = z(r"\u8fc1\u79fb/\u5fae\u8c03\u8bad\u7ec3\u9700\u5148\u9009\u62e9\u57fa\u7840\u6a21\u578b\u6216\u81ea\u5b9a\u4e49 best.pt\u3002")
            self.status_var.set(f"训练未启动: {msg}")
            messagebox.showwarning(CN["tip"], msg)
            return
        self.status_var.set(f"starting {strategy} training...")
        self.root.update_idletasks()
        try:
            job = server.start_real_training(payload)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            self.status_var.set(f"训练启动失败: {err}")
            messagebox.showerror("train start failed", err)
            return
        self.current_train_job_id = job["id"]
        self.train_status_var.set("running")
        self.status_var.set(f"training started: {job['id']}")
        # Auto-fill run_dir so user can save model without manual selection
        if job.get("run_dir"):
            self.run_dir_var.set(str(job["run_dir"]))
        self.render_jobs()
        self._poll_training_status()

    def stop_training(self) -> None:
        if not self.current_train_job_id:
            messagebox.showinfo(CN["tip"], z(r"\u6ca1\u6709\u6b63\u5728\u8fd0\u884c\u7684\u8bad\u7ec3\u4efb\u52a1\u3002"))
            return
        try:
            result = server.stop_real_training(self.current_train_job_id)
        except Exception as exc:
            messagebox.showerror("stop failed", str(exc))
            return
        self.train_status_var.set("stopped")
        self.status_var.set(f"training stopped: {self.current_train_job_id}")
        self.render_jobs()

    def _poll_training_status(self) -> None:
        if not self.current_train_job_id:
            return
        try:
            status = server.get_training_status(self.current_train_job_id)
            if status.get("exists"):
                self.train_epoch_var.set(f"{status.get('current_epoch', 0)} / {status.get('total_epochs', 0)}")
                self.train_eta_var.set(status.get("eta_text", "--"))
                metrics = status.get("latest_metrics", {})
                self.train_map_var.set(str(metrics.get("metrics/mAP50(B)", "--"))[:6])
                self.train_loss_var.set(str(metrics.get("train/box_loss", "--"))[:6])
                self.train_status_var.set(status.get("status", "unknown"))
                # Update status dot color
                st = status.get("status", "unknown")
                dot_color = COLORS["accent2"] if st == "running" else COLORS["success"] if st == "finished" else COLORS["danger"]
                self.train_dot.configure(bg=dot_color)
                if st in ("finished", "failed", "stopped"):
                    self.current_train_job_id = None
                    if st == "finished" and status.get("best_pt_exists"):
                        self.root.after(500, lambda: self._prompt_save_model(status))
                    elif st == "failed":
                        err = status.get("returncode", "unknown")
                        self.status_var.set(f"training failed (code: {err}), check train_log.txt")
                        # Try to show last error line from log
                        try:
                            log_path = Path(status.get("run_dir", "")) / "train_log.txt"
                            if log_path.exists():
                                lines = log_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                                err_lines = [l for l in lines if "error" in l.lower() or "exception" in l.lower()]
                                if err_lines:
                                    messagebox.showerror("训练失败", f"训练进程异常退出 (code: {err})\n\n最后错误:\n{err_lines[-1]}")
                                else:
                                    messagebox.showerror("训练失败", f"训练进程异常退出 (code: {err})\n\n请查看 {log_path}")
                        except Exception:
                            messagebox.showerror("训练失败", f"训练进程异常退出 (code: {err})")
                    return
        except Exception as exc:
            self.status_var.set(f"poll error: {exc}")
        self._train_poll_after_id = self.root.after(3000, self._poll_training_status)

    def _prompt_save_model(self, status: dict) -> None:
        """Auto-save trained model to registry with a default name."""
        run_dir = self.run_dir_var.get().strip()
        if not run_dir:
            self.status_var.set("训练完成，但无法自动保存：未找到训练输出目录")
            return
        # Generate default name from strategy + timestamp
        strategy_name = self.train_strategy_var.get()
        ts = datetime.now().strftime("%m%d_%H%M")
        default_name = f"{strategy_name}_{ts}"
        self.new_model_name_var.set(default_name)
        # Auto-save without manual confirmation
        self.save_training_model()

    def save_training_model(self) -> None:
        run_dir = self.run_dir_var.get().strip()
        if not run_dir:
            messagebox.showwarning(CN["tip"], z(r"\u8bf7\u5148\u9009\u62e9\u8bad\u7ec3\u8f93\u51fa\u76ee\u5f55\u3002"))
            return
        name = self.new_model_name_var.get().strip()
        if not name:
            messagebox.showwarning(CN["tip"], CN["model_name_hint"])
            return
        classes = self.class_var.get().strip()
        payload = {
            "run_dir": run_dir,
            "name": name,
            "domain": "",
            "classes": classes,
        }
        try:
            model = server.save_trained_model(payload)
        except Exception as exc:
            messagebox.showerror("save failed", str(exc))
            return
        self.render_models()
        self.status_var.set(f"模型已自动归档: {model['name']} | 位置: {model.get('package_dir', '-')}")
        msg = f"模型已保存并切换为检测模型: {model['name']}\n"
        msg += f"路径: {model.get('package_dir', '')}\n"
        msg += f"best mAP@50: {model.get('metrics_summary', {}).get('best_map50', '-')}\n"
        msg += f"best epoch: {model.get('metrics_summary', {}).get('best_map50_epoch', '-')}"
        messagebox.showinfo(CN["save_model"], msg)

    def register_model(self) -> None:
        payload = {
            "weights": self.weight_var.get().strip(),
            "name": "custom-" + Path(self.weight_var.get().strip()).stem,
            "domain": "user trained model",
            "classes": self.class_var.get().strip(),
            "package": True,
        }
        try:
            model = server.register_model(payload)
        except Exception as exc:
            messagebox.showerror("register failed", str(exc))
            return
        self.render_models()
        self.profile_var.set(model["name"])
        self.model_combo_var.set(model["name"])
        self.train_profile_var.set(model["name"])
        self.on_profile_change()
        self.status_var.set(f"registered: {model['name']}")

    def promote_run(self) -> None:
        payload = {
            "run_dir": self.run_dir_var.get().strip(),
            "name": "fine-tuned-" + Path(self.run_dir_var.get().strip()).name,
            "domain": "fine-tuned defect model",
            "classes": self.class_var.get().strip(),
            "strategy": "fine_tune",
        }
        try:
            model = server.promote_training_run(payload)
        except Exception as exc:
            messagebox.showerror("promote failed", str(exc))
            return
        self.render_models()
        self.model_combo_var.set(model["name"])
        self.train_profile_var.set(model["name"])
        self.select_registered_model()
        self.status_var.set(f"promoted: {model['name']}")

    @staticmethod
    def to_photo(image: Image.Image, max_w: int, max_h: int):
        img = image.copy()
        img.thumbnail((max_w, max_h))
        return ImageTk.PhotoImage(img)

    def show_about(self) -> None:
        win = Tk()
        win.title(CN["about"])
        win.geometry("520x400")
        win.configure(bg=COLORS["app"])
        win.resizable(False, False)
        f = Frame(win, bg=COLORS["app"], padx=24, pady=24)
        f.pack(fill=BOTH, expand=True)
        Label(f, text="🔬", bg=COLORS["app"], fg=COLORS["accent"], font=("Segoe UI Emoji", 32)).pack()
        Label(f, text=CN["about_title"], bg=COLORS["app"], fg=COLORS["white"], font=("Microsoft YaHei", 16, "bold")).pack(pady=(8, 4))
        Label(f, text=CN["about_desc"], bg=COLORS["app"], fg=COLORS["muted"], font=("Microsoft YaHei", 10), wraplength=440, justify=CENTER).pack()
        info = [
            ("源域 mAP@50", "80.12%"),
            ("目标域 mAP@50", "65.40%"),
            ("参数量", "2.36M"),
            ("推理速度", "93.5 FPS"),
        ]
        grid = Frame(f, bg=COLORS["app"], pady=16)
        grid.pack()
        for idx, (k, v) in enumerate(info):
            c = Frame(grid, bg=COLORS["card"], padx=14, pady=10, highlightthickness=1, highlightbackground=COLORS["line"])
            c.grid(row=0, column=idx, padx=(0, 8) if idx < 3 else 0)
            Label(c, text=k, bg=COLORS["card"], fg=COLORS["muted"], font=("Microsoft YaHei", 9)).pack()
            Label(c, text=v, bg=COLORS["card"], fg=COLORS["accent"], font=("Microsoft YaHei", 14, "bold")).pack()
        Label(f, text="内蒙古大学 计算机学院 软件工程系", bg=COLORS["app"], fg="#5a7390", font=("Microsoft YaHei", 9)).pack(pady=(8, 0))
        self.secondary(f, "关闭", win.destroy).pack(pady=(16, 0))

    def run(self) -> None:
        self.root.mainloop()


class RoundedButton(Canvas):
    """A rounded-corner button with subtle shadow using Canvas."""

    def __init__(self, parent, text, command, bg="#0891b2", fg="#ffffff", hover_bg="#06b6d4",
                 font=("Microsoft YaHei", 9, "bold"), radius=8, padx=16, pady=9, **kwargs):
        super().__init__(parent, bg=parent.cget("bg"), highlightthickness=0, height=pady*2+22, **kwargs)
        self.command = command
        self.bg = bg
        self.hover_bg = hover_bg
        self.fg = fg
        self.radius = radius
        self.text = text
        self.font = font
        self._padx = padx
        self._pady = pady
        self._draw()
        for ev, cb in [("<Enter>", lambda _e: self._set_color(self.hover_bg)),
                       ("<Leave>", lambda _e: self._set_color(self.bg)),
                       ("<Button-1>", lambda _e: self._on_click()),
                       ("<ButtonRelease-1>", lambda _e: self._set_color(self.hover_bg))]:
            self.bind(ev, cb)
            self.tag_bind("all", ev, cb)

    def _draw(self):
        self.delete("all")
        w = max(80, len(self.text) * 14 + self._padx * 2)
        h = self._pady * 2 + 22
        self.config(width=w, height=h)
        self.create_rounded_rect(0, 0, w, h, self.radius, fill=self.bg, outline="#1e3a5f", tags="rect")
        self.create_text(w//2, h//2, text=self.text, fill=self.fg, font=self.font, tags="txt")

    def create_rounded_rect(self, x1, y1, x2, y2, radius, **kwargs):
        points = [
            x1+radius, y1, x2-radius, y1, x2, y1, x2, y1+radius,
            x2, y2-radius, x2, y2, x2-radius, y2, x1+radius, y2,
            x1, y2, x1, y2-radius, x1, y1+radius, x1, y1,
        ]
        return self.create_polygon(points, smooth=True, **kwargs)

    def _set_color(self, color):
        self.itemconfig("rect", fill=color)

    def _on_click(self):
        self._set_color(self.bg)
        if self.command:
            self.command()


class ScrollableFrame(Frame):
    """A scrollable frame using canvas + a slim dark vertical scrollbar."""

    def __init__(self, parent, bg=None, **kwargs):
        super().__init__(parent, **kwargs)
        self.canvas = Canvas(self, bg=bg or COLORS["panel2"], highlightthickness=0)
        self.vscrollbar = Scrollbar(
            self, orient=VERTICAL, command=self.canvas.yview,
            bg="#1e3a5f", troughcolor="#0a1322", activebackground=COLORS["accent"],
            width=8, bd=0, highlightthickness=0, elementborderwidth=0,
        )
        self.scrollable_frame = Frame(self.canvas, bg=bg or COLORS["panel2"])
        self._canvas_window = self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw", tags="inner")
        self.scrollable_frame.bind("<Configure>", self._on_frame_configure)
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.canvas.configure(yscrollcommand=self.vscrollbar.set)
        self.vscrollbar.pack(side=RIGHT, fill=Y)
        self.canvas.pack(side=LEFT, fill=BOTH, expand=True)
        # Mouse wheel support
        self.canvas.bind("<Enter>", lambda _e: self.canvas.bind_all("<MouseWheel>", self._on_mousewheel))
        self.canvas.bind("<Leave>", lambda _e: self.canvas.unbind_all("<MouseWheel>"))

    def _on_frame_configure(self, event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_canvas_configure(self, event):
        self.canvas.itemconfig(self._canvas_window, width=event.width)

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")


def main() -> None:
    App().run()


if __name__ == "__main__":
    main()
