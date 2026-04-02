"""
gui/app.py â€” Interface principale de l'outil Dofus HDV
=======================================================
v4 â€” Hash cache :
    _rerun_ocr() injecte le cache hash dans config_dict (mÃªme logique que
    pipeline.start()). Les items connus bÃ©nÃ©ficient de l'OCR prix only.
    Le flag "_from_cache" prÃ©serve leur id avant run_multipass_matching().
    _update_loop() affiche le compteur de cache hits (ðŸ’¾) dans les stats.
"""

from __future__ import annotations

import logging
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from multiprocessing import cpu_count
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext
import tkinter as tk
from tkinter import ttk
from typing import Optional

from PIL import Image

from capture import ClickCapture
from config import (
    get_config_manager, get_config,
    load_dict_paths, load_output_paths, save_output_path,
)
from gui.ui_state import (
    AppUIState,
    build_action_flags,
    build_status_summary,
    format_capture_status,
    format_pipeline_stats,
    format_pipeline_summary,
    resolve_ui_mode,
)
from gui.preview_cache import PreviewCache
from gui.widgets import (
    TextHandler,
    ZoomableCanvas,
    build_preview_hint,
    configure_shell_styles,
)
from gui.wizard import CoordinatesWizard
from hash_cache import load_hash_cache
from ocr_engine import (
    ocr_resource_image, ocr_equipment_image,
    OCR_SCALE,
)
from pipeline import ContinuousPipeline

log = logging.getLogger("DofusHDV")

_BASE_DIR = Path(__file__).parent.parent


def _coerce_number(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def compute_row_tag(mode: str, result: dict) -> str:
    prix_moyen = _coerce_number(result.get("prix_moyen"))
    if prix_moyen is None or prix_moyen <= 0:
        return ""

    if mode == "ressources":
        pairs = [
            (result.get("prix_1"), 1),
            (result.get("prix_10"), 10),
            (result.get("prix_100"), 100),
            (result.get("prix_1000"), 1000),
        ]
    else:
        pairs = [(result.get("prix"), 1)]

    valid_pairs = []
    for prix_lot, quantite in pairs:
        prix_lot_num = _coerce_number(prix_lot)
        if prix_lot_num is None or prix_lot_num <= 0:
            continue
        valid_pairs.append((prix_lot_num, quantite))
    if not valid_pairs:
        return ""

    for prix_lot, quantite in valid_pairs:
        prix_unitaire = prix_lot / quantite
        ecart = abs(prix_unitaire - prix_moyen) / prix_moyen
        if ecart > 0.50:
            return "bad"

    return "ok"


def filter_results_by_level(results: list[dict], level_min: int, level_max: int) -> list[dict]:
    filtered: list[dict] = []
    for result in results:
        niveau = result.get("niveau")
        if niveau is None:
            filtered.append(result)
            continue
        try:
            niveau_int = int(niveau)
        except (TypeError, ValueError):
            continue
        if level_min <= niveau_int <= level_max:
            filtered.append(result)
    return filtered


def row_values(mode: str, result: dict) -> tuple:
    def _value(value):
        return "" if value is None else value

    if mode == "ressources":
        return (
            _value(result.get("source")),
            _value(result.get("nom")),
            _value(result.get("niveau")),
            _value(result.get("type")),
            _value(result.get("prix_moyen")),
            _value(result.get("prix_1")),
            _value(result.get("prix_10")),
            _value(result.get("prix_100")),
            _value(result.get("prix_1000")),
            _value(result.get("id")),
        )
    return (
        _value(result.get("source")),
        _value(result.get("nom")),
        _value(result.get("niveau")),
        _value(result.get("type")),
        _value(result.get("prix_moyen")),
        _value(result.get("prix")),
        _value(result.get("id")),
    )


# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
#  APPLICATION PRINCIPALE
# â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

class DofusHDVApp:
    """
    FenÃªtre principale de l'outil Dofus HDV.

    Structure de l'interface :
        â”Œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”
        â”‚ ðŸŽ® Dofus HDV Tool                  [Config] â”‚
        â”œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¤
        â”‚ âš™ Config (dossier, Scale, CPU)    [Valider] â”‚
        â”œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¤
        â”‚ ðŸ“¸ Capture auto                             â”‚
        â”œâ”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”¤
        â”‚ [ðŸ“¦ Ressources] [âš” Ã‰quipements] [ðŸ“‹ Logs]  â”‚
        â””â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”˜
    """

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Dofus HDV Tool")
        self.root.geometry("1100x850")
        self.root.minsize(950, 700)

        coords_exist   = get_config_manager().load()
        processing_cfg = get_config_manager().config.processing

        self.source_dir    = tk.StringVar(
            value=str(Path.home() / "Pictures" / "Screenshots")
        )
        self.workers       = tk.IntVar(value=processing_cfg.cpu_workers)
        self.batch_size    = tk.IntVar(value=processing_cfg.batch_size)
        self.poll_interval = tk.DoubleVar(value=2.0)
        self.ocr_scale     = tk.IntVar(value=processing_cfg.ocr_scale or OCR_SCALE)

        self.tabs:        dict[str, dict] = {}
        self.active_mode: Optional[str]   = None
        self._preferred_mode: str = "ressources"

        cfg = get_config_manager().config.capture
        self.click_capture = ClickCapture(
            output_dir=self.source_dir.get(),
            config=cfg,
            on_capture=self._on_capture_done,
        )
        self.preview_cache = PreviewCache()
        self.preview_cache.rebuild(Path(self.source_dir.get()))
        self.ui_state = AppUIState(
            active_mode=None,
            pipeline_running=False,
            capture_active=False,
            capture_available=self._capture_dependencies_available(),
            has_results=False,
            has_selection=False,
            debug_enabled=False,
        )

        self._build_ui()
        self._setup_log_handler()
        self._refresh_ui_state()
        self._update_loop()

        if not coords_exist:
            self.root.after(200, self._open_wizard)

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    #  CONSTRUCTION DE L'INTERFACE
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def _build_ui(self) -> None:
        self._apply_styles()
        self.root.configure(bg="#11161d")
        main = ttk.Frame(self.root, padding=12, style="Shell.TFrame")
        main.pack(fill=tk.BOTH, expand=True)
        self._build_header(main)
        self._build_status_band(main)
        controls_row = ttk.Frame(main, style="Shell.TFrame")
        controls_row.pack(fill=tk.X, pady=(0, 10))
        self._build_config_panel(controls_row)
        self._build_capture_panel(controls_row)
        self._build_notebook(main)

    def _apply_styles(self) -> None:
        style = ttk.Style()
        style.theme_use("clam")
        configure_shell_styles(style)
        style.configure("Title.TLabel", font=("Segoe UI", 14, "bold"), background="#10161d", foreground="#f6f1e8")
        style.configure("Stats.TLabel", font=("Consolas", 10), background="#10161d", foreground="#cdd8e4")
        style.configure("Start.TButton", font=("Segoe UI", 11, "bold"), padding=10)
        style.configure("Stop.TButton", font=("Segoe UI", 11, "bold"), padding=10)
        style.configure("Action.TButton", font=("Segoe UI", 10, "bold"), padding=7)
        style.configure("TLabelframe.Label", font=("Segoe UI", 10, "bold"))

    def _build_header(self, parent: ttk.Frame) -> None:
        header_row = ttk.Frame(parent, style="ShellHeader.TFrame", padding=(18, 16))
        header_row.pack(fill=tk.X, pady=(0, 10))
        title_col = ttk.Frame(header_row, style="ShellHeader.TFrame")
        title_col.pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Label(title_col, text="Dofus HDV Control Deck", style="Hero.TLabel").pack(anchor="w")
        ttk.Label(
            title_col,
            text="Capture, OCR, tri et export dans un shell unique.",
            style="SubHero.TLabel",
        ).pack(anchor="w", pady=(4, 0))
        self._config_button = ttk.Button(header_row, text="Paramètres", command=self._open_wizard)
        self._config_button.pack(side=tk.RIGHT)

    def _build_status_band(self, parent: ttk.Frame) -> None:
        band = ttk.Frame(parent, style="StatusBand.TFrame", padding=(16, 10))
        band.pack(fill=tk.X, pady=(0, 10))
        self._global_status_label = ttk.Label(
            band,
            text=build_status_summary(self.ui_state),
            style="BannerValue.TLabel",
        )
        self._global_status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)
        metrics = ttk.Frame(band, style="StatusBand.TFrame")
        metrics.pack(side=tk.RIGHT)
        source_card = ttk.Frame(metrics, style="ShellMetric.TFrame", padding=(10, 6))
        source_card.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(source_card, text="DOSSIER", style="BannerCardLabel.TLabel").pack(anchor="w")
        self._global_source_label = ttk.Label(source_card, text=self.source_dir.get(), style="BannerCardValue.TLabel")
        self._global_source_label.pack(anchor="w")
        mode_card = ttk.Frame(metrics, style="ShellMetric.TFrame", padding=(10, 6))
        mode_card.pack(side=tk.LEFT)
        ttk.Label(mode_card, text="ÉTAT", style="BannerCardLabel.TLabel").pack(anchor="w")
        self._global_mode_label = ttk.Label(mode_card, text="ready", style="BannerCardValue.TLabel")
        self._global_mode_label.pack(anchor="w")

    def _build_config_panel(self, parent: ttk.Frame) -> None:
        config_frame = ttk.LabelFrame(parent, text="Configuration", padding=12, style="ShellPanel.TLabelframe")
        config_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))

        dir_row = ttk.Frame(config_frame, style="Shell.TFrame")
        dir_row.pack(fill=tk.X, pady=2)
        ttk.Label(dir_row, text="Dossier:", width=16).pack(side=tk.LEFT)
        ttk.Entry(dir_row, textvariable=self.source_dir).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5)
        )
        self._browse_source_button = ttk.Button(dir_row, text="Parcourir", command=self._browse_source_dir)
        self._browse_source_button.pack(side=tk.RIGHT)
        self.source_dir.trace_add("write", self._on_source_dir_changed)

        hw_row = ttk.Frame(config_frame, style="Shell.TFrame")
        hw_row.pack(fill=tk.X, pady=2)

        ttk.Label(hw_row, text="Scale OCR:", width=16, style="FieldLabel.TLabel").pack(side=tk.LEFT)
        ttk.Spinbox(hw_row, from_=1, to=4, textvariable=self.ocr_scale, width=4).pack(side=tk.LEFT)
        ttk.Label(hw_row, text="  (1=rapide, 4=lent+précis)", foreground="gray").pack(side=tk.LEFT)

        ttk.Label(hw_row, text="  CPU:", style="FieldLabel.TLabel").pack(side=tk.LEFT, padx=(12, 0))
        ttk.Spinbox(hw_row, from_=1, to=cpu_count(), textvariable=self.workers, width=4).pack(side=tk.LEFT)
        ttk.Label(hw_row, text=f"/{cpu_count()}", style="Muted.TLabel").pack(side=tk.LEFT)

        ttk.Label(hw_row, text="  Images:", style="FieldLabel.TLabel").pack(side=tk.LEFT, padx=(12, 0))
        ttk.Spinbox(hw_row, from_=1, to=99, textvariable=self.batch_size, width=4).pack(side=tk.LEFT)
        ttk.Label(hw_row, text="par lot", style="Muted.TLabel").pack(side=tk.LEFT)

        ttk.Button(hw_row, text="✓ Valider", command=self._apply_config_settings).pack(
            side=tk.RIGHT, padx=(10, 0)
        )
        self._config_validated_label = ttk.Label(hw_row, text="", style="StatusOk.TLabel")
        self._config_validated_label.pack(side=tk.RIGHT, padx=(0, 8))

        crop = get_config_manager().config.crop.as_tuple
        self._crop_label = ttk.Label(config_frame, text=f"Crop : {crop}", style="Muted.TLabel")
        self._crop_label.pack(anchor="w", pady=(4, 0))

    def _build_capture_panel(self, parent: ttk.Frame) -> None:
        cap_frame = ttk.LabelFrame(parent, text="Capture", padding=12, style="ShellPanel.TLabelframe")
        cap_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(6, 0))

        cap_row = ttk.Frame(cap_frame, style="Shell.TFrame")
        cap_row.pack(fill=tk.X)

        self._capture_status_label = ttk.Label(
            cap_row, text="Prêt à démarrer avec le pipeline", font=("Consolas", 9)
        )
        self._capture_status_label.pack(side=tk.LEFT)

        self._capture_canvas = tk.Canvas(cap_row, width=16, height=16, highlightthickness=0)
        self._capture_canvas.pack(side=tk.RIGHT)
        self._capture_indicator_id = self._capture_canvas.create_oval(3, 3, 13, 13, fill="gray")

        self._manual_capture_button = ttk.Button(
            cap_row,
            text="Capture rapide",
            style="Accent.TButton",
            command=self._manual_capture,
        )
        self._manual_capture_button.pack(side=tk.RIGHT, padx=(0, 10))

        cfg         = get_config_manager().config.capture
        click_delay = cfg.click_delay

        delay_row = ttk.Frame(cap_frame, style="Shell.TFrame")
        delay_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(delay_row, text="Délai (s):", font=("Consolas", 8)).pack(side=tk.LEFT)

        self._click_delay_var = tk.DoubleVar(value=click_delay)
        delay_spin = ttk.Spinbox(
            delay_row, from_=0.1, to=5.0, increment=0.1,
            textvariable=self._click_delay_var, width=5, format="%.1f",
        )
        delay_spin.pack(side=tk.LEFT, padx=(4, 12))
        delay_spin.bind("<FocusOut>", lambda e: self._apply_click_delay())
        delay_spin.bind("<Return>",   lambda e: self._apply_click_delay())

        missing_deps = []
        try:
            import mss  # noqa
        except ImportError:
            missing_deps.append("mss")
        try:
            from pynput import mouse  # noqa
        except ImportError:
            missing_deps.append("pynput")

        self._capture_dependency_label = None
        if missing_deps:
            ttk.Label(
                cap_frame, text=f"Installer les dépendances : pip install {' '.join(missing_deps)}",
                foreground="red", font=("Segoe UI", 8),
            ).pack(anchor="w", pady=(6, 0))

    def _build_notebook(self, parent: ttk.Frame) -> None:
        self.notebook = ttk.Notebook(parent)
        self.notebook.pack(fill=tk.BOTH, expand=True)
        self.notebook.bind("<<NotebookTabChanged>>", self._on_notebook_changed)

        for mode, label in [
            ("ressources", "Ressources"),
            ("equipements", "Équipements"),
        ]:
            tab_frame = ttk.Frame(self.notebook)
            self.notebook.add(tab_frame, text=f"{label} (0)")
            self._build_tab(tab_frame, mode)

        log_frame = ttk.Frame(self.notebook)
        self.notebook.add(log_frame, text="Journal")

        log_toolbar = ttk.Frame(log_frame, style="Shell.TFrame")
        log_toolbar.pack(fill=tk.X, pady=(2, 0))

        self._debug_var = tk.BooleanVar(value=False)

        def _toggle_debug() -> None:
            lvl = logging.DEBUG if self._debug_var.get() else logging.INFO
            logging.getLogger("DofusHDV").setLevel(lvl)
            self._debug_status_label.configure(
                text="Mode debug actif, texte OCR brut visible" if self._debug_var.get() else ""
            )
            self._refresh_ui_state()

        ttk.Checkbutton(
            log_toolbar, text="Texte OCR brut",
            variable=self._debug_var, command=_toggle_debug,
        ).pack(side=tk.LEFT, padx=6)

        self._debug_status_label = ttk.Label(log_toolbar, text="", style="StatusOk.TLabel")
        self._debug_status_label.pack(side=tk.LEFT)

        ttk.Button(
            log_toolbar, text="Effacer le journal", style="Quiet.TButton",
            command=lambda: (
                self._log_widget.configure(state="normal"),
                self._log_widget.delete("1.0", tk.END),
                self._log_widget.configure(state="disabled"),
            ),
        ).pack(side=tk.RIGHT, padx=6)

        self._log_widget = scrolledtext.ScrolledText(
            log_frame,
            state="disabled",
            font=("Consolas", 9),
            bg="#0d1319",
            fg="#d7e0ea",
            insertbackground="#f5efe2",
            selectbackground="#d7a64a",
            selectforeground="#16110a",
        )
        self._log_widget.pack(fill=tk.BOTH, expand=True)

    def _build_tab(self, frame: ttk.Frame, mode: str) -> None:
        tab: dict = {}

        shell = ttk.Frame(frame, style="Shell.TFrame", padding=8)
        shell.pack(fill=tk.BOTH, expand=True)

        title_row = ttk.Frame(shell, style="Shell.TFrame")
        title_row.pack(fill=tk.X, pady=(0, 8))
        mode_label = "Ressources" if mode == "ressources" else "Équipements"
        ttk.Label(title_row, text=mode_label, style="SectionTitle.TLabel").pack(side=tk.LEFT)
        tab_summary = ttk.Label(title_row, text="Aucun résultat chargé", style="TableMeta.TLabel")
        tab_summary.pack(side=tk.RIGHT)
        tab["summary_label"] = tab_summary

        paned = ttk.PanedWindow(shell, orient=tk.HORIZONTAL)
        paned.pack(fill=tk.BOTH, expand=True)

        left_panel = ttk.LabelFrame(paned, text="Aperçu", padding=4, style="ShellPanel.TLabelframe")
        paned.add(left_panel, weight=0)

        preview_canvas = ZoomableCanvas(left_panel)
        preview_canvas.pack(fill=tk.BOTH, expand=True)
        tab["preview_canvas"] = preview_canvas

        right_panel = ttk.Frame(paned, style="Shell.TFrame")
        paned.add(right_panel, weight=1)
        frame = right_panel

        config_frame = ttk.LabelFrame(frame, text="Pilotage", padding=10, style="ShellPanel.TLabelframe")
        config_frame.pack(fill=tk.X, padx=5, pady=5)

        dict_row = ttk.Frame(config_frame)
        dict_row.pack(fill=tk.X, pady=2)
        ttk.Label(dict_row, text="Dictionnaire:", width=14, style="FieldLabel.TLabel").pack(side=tk.LEFT)
        saved_paths   = load_dict_paths()
        saved_path    = saved_paths.get(mode, "")
        fallback_path = (
            str(_BASE_DIR / "json" / "cache" / "ressources.json")
            if mode == "ressources"
            else str(_BASE_DIR / "json" / "cache" / "equipements.json")
        )
        dict_var = tk.StringVar(value=saved_path if saved_path else fallback_path)
        ttk.Entry(dict_row, textvariable=dict_var).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5)
        )
        ttk.Button(
            dict_row, text="Choisir", width=8,
            command=lambda v=dict_var: self._browse_dict_file(v),
        ).pack(side=tk.RIGHT)
        tab["dict_path"] = dict_var

        out_row = ttk.Frame(config_frame)
        out_row.pack(fill=tk.X, pady=2)
        ttk.Label(out_row, text="Sortie:", width=14, style="FieldLabel.TLabel").pack(side=tk.LEFT)
        saved_output_paths = load_output_paths()
        out_var = tk.StringVar(value=saved_output_paths.get(mode, ""))
        ttk.Entry(out_row, textvariable=out_var).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 5)
        )
        ttk.Button(
            out_row, text="Choisir", width=8,
            command=lambda v=out_var: self._browse_output_file(v),
        ).pack(side=tk.RIGHT)
        tab["output_path"] = out_var

        btn_row1 = ttk.Frame(frame, style="Shell.TFrame")
        btn_row1.pack(fill=tk.X, padx=5, pady=(6, 4))

        btn_start = ttk.Button(
            btn_row1, text="Démarrer", style="Start.TButton",
            command=lambda m=mode: self._start_pipeline(m),
        )
        btn_start.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 5))

        btn_stop = ttk.Button(
            btn_row1, text="Arrêter et exporter", style="Stop.TButton",
            command=lambda m=mode: self._stop_pipeline(m),
            state="disabled",
        )
        btn_stop.pack(side=tk.LEFT, expand=True, fill=tk.X)

        tab["btn_start"] = btn_start
        tab["btn_stop"]  = btn_stop

        btn_row2 = ttk.Frame(frame, style="Shell.TFrame")
        btn_row2.pack(fill=tk.X, padx=5, pady=(0, 6))

        btn_delete = ttk.Button(
            btn_row2, text="Supprimer la sélection", style="Action.TButton",
            command=lambda m=mode: self._delete_selected(m),
        )
        btn_delete.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 5))

        btn_rerun = ttk.Button(
            btn_row2, text="Relancer l'OCR", style="Action.TButton",
            command=lambda m=mode: self._rerun_ocr(m),
        )
        btn_rerun.pack(side=tk.LEFT, expand=True, fill=tk.X)

        tab["btn_delete"] = btn_delete
        tab["btn_rerun"]  = btn_rerun

        status_bar = ttk.Frame(frame, style="Shell.TFrame")
        status_bar.pack(fill=tk.X, padx=5, pady=(2, 6))

        status_label = ttk.Label(status_bar, text="En attente", style="Stats.TLabel", anchor="w")
        status_label.pack(side=tk.LEFT, fill=tk.X, expand=True)

        stats_label = ttk.Label(status_bar, text="", style="TableMeta.TLabel", anchor="e")
        stats_label.pack(side=tk.RIGHT)

        indicator_canvas = tk.Canvas(status_bar, width=16, height=16, highlightthickness=0)
        indicator_canvas.pack(side=tk.RIGHT, padx=(0, 5))
        indicator_id = indicator_canvas.create_oval(3, 3, 13, 13, fill="gray")

        tab["status_label"] = status_label
        tab["stats_label"]  = stats_label
        tab["indicator"]    = indicator_canvas
        tab["indicator_id"] = indicator_id
        tab["blink"]        = False

        filter_frame = ttk.LabelFrame(frame, text="Filtre niveau", padding=8, style="ShellPanel.TLabelframe")
        filter_frame.pack(fill=tk.X, padx=5, pady=(0, 5))

        ttk.Label(filter_frame, text="Min :", style="FieldLabel.TLabel").pack(side=tk.LEFT)
        level_min_var = tk.IntVar(value=0)
        ttk.Spinbox(filter_frame, from_=0, to=999, textvariable=level_min_var, width=5).pack(
            side=tk.LEFT, padx=(2, 10)
        )
        ttk.Label(filter_frame, text="Max :", style="FieldLabel.TLabel").pack(side=tk.LEFT)
        level_max_var = tk.IntVar(value=999)
        ttk.Spinbox(filter_frame, from_=0, to=999, textvariable=level_max_var, width=5).pack(
            side=tk.LEFT, padx=(2, 10)
        )
        filter_count_label = ttk.Label(filter_frame, text="Tous les résultats", style="TableMeta.TLabel")
        filter_count_label.pack(side=tk.LEFT, padx=(8, 0))

        ttk.Button(
            filter_frame, text="Réinitialiser",
            command=lambda mv=level_min_var, xv=level_max_var, m=mode: (
                mv.set(0), xv.set(999), self._apply_level_filter(m)
            ),
        ).pack(side=tk.RIGHT)

        ttk.Button(
            filter_frame, text="Trier couleur",
            command=lambda m=mode: self._sort_tree(m, "__color__"),
        ).pack(side=tk.RIGHT, padx=(0, 4))

        tab["level_min"]          = level_min_var
        tab["level_max"]          = level_max_var
        tab["filter_count_label"] = filter_count_label

        tree_frame = ttk.Frame(frame, style="Shell.TFrame")
        tree_frame.pack(fill=tk.BOTH, expand=True, padx=5, pady=(0, 5))

        if mode == "ressources":
            columns    = ("source", "nom", "niveau", "type",
                          "prix_moyen", "×1", "×10", "×100", "×1000", "id")
            col_widths = {
                "source": 92, "nom": 220, "niveau": 62, "type": 126,
                "prix_moyen": 108, "×1": 88, "×10": 88, "×100": 88, "×1000": 92,
                "id": 76,
            }
            heading_labels = {
                "source": "Source",
                "nom": "Nom",
                "niveau": "Niveau",
                "type": "Type",
                "prix_moyen": "Prix moyen",
                "×1": "×1",
                "×10": "×10",
                "×100": "×100",
                "×1000": "×1000",
                "id": "ID",
            }
        else:
            columns    = ("source", "nom", "niveau", "type", "prix_moyen", "prix", "id")
            col_widths = {
                "source": 92, "nom": 240, "niveau": 62,
                "type": 156, "prix_moyen": 118, "prix": 118, "id": 76,
            }
            heading_labels = {
                "source": "Source",
                "nom": "Nom",
                "niveau": "Niveau",
                "type": "Type",
                "prix_moyen": "Prix moyen",
                "prix": "Prix",
                "id": "ID",
            }

        tree = ttk.Treeview(
            tree_frame, columns=columns, show="headings",
            height=12, selectmode="extended",
        )
        left_aligned = {"source", "nom", "type"}
        right_aligned = {"prix_moyen", "prix", "×1", "×10", "×100", "×1000", "id"}

        for col in columns:
            tree.heading(
                col, text=heading_labels.get(col, col),
                command=lambda c=col, m=mode: self._sort_tree(m, c),
            )
            anchor = "center"
            if col in left_aligned:
                anchor = "w"
            elif col in right_aligned:
                anchor = "e"
            tree.column(col, width=col_widths.get(col, 80), minwidth=50, anchor=anchor)

        tree.tag_configure("ok", background="#14241d", foreground="#a9d7b5")
        tree.tag_configure("bad", background="#2a1918", foreground="#efb0a6")

        scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=scrollbar.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        ttk.Label(
            tree_frame,
            text="Ctrl+clic / Shift+clic pour sélectionner plusieurs lignes",
            style="TableMeta.TLabel",
        ).pack(anchor="e", pady=(2, 0))

        tree.bind("<Delete>", lambda e, m=mode: self._delete_selected(m))
        tree.bind("<<TreeviewSelect>>", lambda e, m=mode: self._on_tree_select(m))

        level_min_var.trace_add("write", lambda *_, m=mode: self._apply_level_filter(m))
        level_max_var.trace_add("write", lambda *_, m=mode: self._apply_level_filter(m))

        tab["tree"]         = tree
        tab["pipeline"]     = None
        tab["last_results"] = []
        tab["sort_col"]     = None
        tab["sort_reverse"] = False
        tab["color_map"]    = {}

        self.tabs[mode] = tab

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    #  PRÃ‰VISUALISATION
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def _on_tree_select(self, mode: str) -> None:
        tab  = self.tabs[mode]
        tree = tab["tree"]
        canvas = tab["preview_canvas"]
        selected = tree.selection()
        self._refresh_ui_state(mode=mode)
        if not selected:
            canvas.set_hint(build_preview_hint("idle"))
            return
        values = tree.item(selected[0], "values")
        if isinstance(values, dict):
            values = values.get("values")
        if not values:
            canvas.set_hint(build_preview_hint("empty"))
            return
        source_basename = str(values[0])
        image_path      = self._find_source_image(source_basename)
        if not image_path:
            canvas.set_hint(build_preview_hint("missing", source_basename))
            return
        image_path_obj = Path(image_path)
        if self.preview_cache.is_same_preview(mode, image_path_obj):
            return
        try:
            img = Image.open(image_path_obj).convert("RGB")
        except Exception as exc:
            canvas.set_hint(build_preview_hint("error", str(exc)))
            return
        overlays = self._build_preview_overlays(mode)
        canvas.set_image(img)
        canvas.set_overlays(overlays)
        canvas.set_hint(build_preview_hint("ready", source_basename))
        self.preview_cache.remember_last_preview(mode, image_path_obj)

    def _find_source_image(self, basename: str) -> Optional[str]:
        source_dir = Path(self.source_dir.get())
        resolved = self.preview_cache.resolve(basename)
        if resolved is not None:
            return str(resolved)
        self.preview_cache.rebuild(source_dir)
        resolved = self.preview_cache.resolve(basename)
        return str(resolved) if resolved is not None else None

    def _build_preview_overlays(self, mode: str) -> list[dict]:
        cfg    = get_config_manager().config
        popup  = cfg.popup_rects
        overlays: list[dict] = []

        overlays.append({"rect": popup.nom.as_tuple,        "color": "#4f4", "label": "nom",        "width": 2})
        overlays.append({"rect": popup.niveau.as_tuple,     "color": "#4af", "label": "niveau",     "width": 2})
        overlays.append({"rect": popup.type_item.as_tuple,  "color": "#f4f", "label": "type",       "width": 2})
        overlays.append({"rect": popup.prix_moyen.as_tuple, "color": "#fa0", "label": "prix moyen", "width": 2})

        if mode == "ressources":
            lot_labels = ["×1", "×10", "×100", "×1000"]
            for lot_rect, label in zip(popup.lots, lot_labels):
                overlays.append({"rect": lot_rect.lot.as_tuple,  "color": "#0cc", "label": label,          "width": 2})
                overlays.append({"rect": lot_rect.prix.as_tuple, "color": "#ff0", "label": f"prix {label}", "width": 2})
        else:
            for i, price_rect in enumerate(cfg.equip_price_rects):
                overlays.append({"rect": price_rect.as_tuple, "color": "#f44", "label": f"prix{i+1}", "width": 2})

        return overlays

    def _capture_dependencies_available(self) -> bool:
        try:
            import mss  # noqa: F401
            from pynput import mouse  # noqa: F401
        except ImportError:
            return False
        return True

    def _on_source_dir_changed(self, *_args) -> None:
        source = self.source_dir.get().strip()
        self.click_capture.update_output_dir(source)
        self.preview_cache.rebuild(Path(source))
        if hasattr(self, "_global_source_label"):
            self._global_source_label.configure(text=source or "Non configuré")
        self._refresh_ui_state()

    def _on_notebook_changed(self, _event=None) -> None:
        if not hasattr(self, "notebook"):
            return
        try:
            current_index = self.notebook.index(self.notebook.select())
        except tk.TclError:
            current_index = None
        if current_index == 0:
            self._preferred_mode = "ressources"
        elif current_index == 1:
            self._preferred_mode = "equipements"
        self._refresh_ui_state()

    def _current_mode_context(self) -> str | None:
        notebook_index = None
        if not hasattr(self, "notebook"):
            return resolve_ui_mode(self.active_mode, self._preferred_mode, notebook_index)
        try:
            notebook_index = self.notebook.index(self.notebook.select())
        except tk.TclError:
            notebook_index = None
        return resolve_ui_mode(self.active_mode, self._preferred_mode, notebook_index)

    def _refresh_ui_state(self, *, mode: str | None = None) -> None:
        active_mode = mode if mode is not None else self._current_mode_context()
        if active_mode in {"ressources", "equipements"}:
            self._preferred_mode = active_mode
        active_tab = self.tabs.get(active_mode) if active_mode else None
        pipeline = active_tab.get("pipeline") if active_tab else None
        pipeline_running = bool(pipeline and pipeline.is_running)
        stats = pipeline.stats if pipeline_running else {}
        result_count = len(active_tab["last_results"]) if active_tab else 0
        selection_count = len(active_tab["tree"].selection()) if active_tab else 0

        self.ui_state = AppUIState(
            active_mode=active_mode,
            pipeline_running=pipeline_running,
            capture_active=self.click_capture.is_active,
            capture_available=self._capture_dependencies_available(),
            has_results=result_count > 0,
            has_selection=selection_count > 0,
            debug_enabled=self._debug_var.get() if hasattr(self, "_debug_var") else False,
            cleaned_count=int(stats.get("cleaned", 0)),
            ocr_count=int(stats.get("ocr", 0)),
            cache_hits=int(stats.get("cache_hits", 0)),
            duplicates=int(stats.get("duplicates", 0)),
            result_count=result_count,
            selection_count=selection_count,
        )
        self._apply_ui_state()

    def _apply_ui_state(self) -> None:
        flags = build_action_flags(self.ui_state)

        for mode, tab in self.tabs.items():
            can_start = (
                flags["can_start_ressources"]
                if mode == "ressources"
                else flags["can_start_equipements"]
            )
            tab["btn_start"].configure(state="normal" if can_start else "disabled")

            can_finish = (
                (flags["can_stop"] and self.ui_state.active_mode == mode)
                or (
                    flags["can_export"]
                    and self.ui_state.active_mode in (None, mode)
                )
            )
            tab["btn_stop"].configure(state="normal" if can_finish else "disabled")

            can_rerun = flags["can_rerun"] and self.ui_state.active_mode in (None, mode)
            tab["btn_rerun"].configure(state="normal" if can_rerun else "disabled")

            can_delete = flags["can_delete_selection"] and self.ui_state.active_mode in (None, mode)
            tab["btn_delete"].configure(state="normal" if can_delete else "disabled")

        manual_state = "normal" if flags["can_capture"] else "disabled"
        self._manual_capture_button.configure(state=manual_state)
        self._browse_source_button.configure(
            state="disabled" if self.ui_state.pipeline_running else "normal"
        )
        self._config_button.configure(
            state="disabled" if self.ui_state.pipeline_running else "normal"
        )

        self._global_source_label.configure(text=self.source_dir.get().strip() or "Non configuré")
        self._global_mode_label.configure(text=self.ui_state.active_mode or "ready")
        self._global_status_label.configure(text=build_status_summary(self.ui_state))

    def _setup_log_handler(self) -> None:
        handler = TextHandler(self._log_widget)
        handler.setFormatter(
            logging.Formatter("%(asctime)s â”‚ %(message)s", datefmt="%H:%M:%S")
        )
        log.addHandler(handler)

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    #  NAVIGATION FICHIERS
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def _browse_source_dir(self) -> None:
        directory = filedialog.askdirectory(initialdir=self.source_dir.get())
        if directory:
            self.source_dir.set(directory)

    def _browse_dict_file(self, var: tk.StringVar) -> None:
        path = filedialog.askopenfilename(filetypes=[("JSON", "*.json")])
        if path:
            var.set(path)

    def _browse_output_file(self, var: tk.StringVar) -> None:
        path = filedialog.asksaveasfilename(
            defaultextension=".json", filetypes=[("JSON", "*.json")]
        )
        if path:
            var.set(path)

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    #  CONFIGURATION
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def _apply_config_settings(self) -> None:
        try:
            scale = max(1, min(4, int(self.ocr_scale.get())))
            self.ocr_scale.set(scale)
        except (tk.TclError, ValueError):
            self.ocr_scale.set(OCR_SCALE)
            scale = OCR_SCALE

        try:
            workers = max(1, min(cpu_count(), int(self.workers.get())))
            self.workers.set(workers)
        except (tk.TclError, ValueError):
            self.workers.set(min(cpu_count(), 4))
            workers = self.workers.get()

        try:
            batch_size = max(1, min(99, int(self.batch_size.get())))
            self.batch_size.set(batch_size)
        except (tk.TclError, ValueError):
            self.batch_size.set(4)
            batch_size = self.batch_size.get()

        cfg = get_config_manager().config
        cfg.processing.ocr_scale  = scale
        cfg.processing.cpu_workers = workers
        cfg.processing.batch_size  = batch_size
        get_config_manager().save(cfg)

        msg = f"✓ Scale×{scale}  CPU×{workers}  Lot×{batch_size}"
        self._config_validated_label.configure(text=msg)
        self.root.after(3000, lambda: self._config_validated_label.configure(text=""))
        log.info(f"âš™ Config validÃ©e â€” {msg}")
        self._refresh_ui_state()

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    #  CAPTURE
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def _manual_capture(self) -> None:
        cfg = get_config_manager().config
        self.click_capture.update_output_dir(self.source_dir.get())
        self.click_capture.update_config(crop=cfg.crop.to_list())
        self.click_capture.manual_capture()
        self._refresh_ui_state()

    def _apply_click_delay(self) -> None:
        try:
            raw = self._click_delay_var.get()
        except tk.TclError:
            return

        delay = max(0.1, min(5.0, round(float(raw), 1)))
        self._click_delay_var.set(delay)
        self.click_capture.update_config(click_delay=delay)

        if self.click_capture.is_active:
            self._capture_status_label.configure(text=format_capture_status("active", delay=delay))

        mgr = get_config_manager()
        mgr.config.capture.click_delay = delay
        try:
            raw_cfg = mgr.load_raw()
            if "capture" not in raw_cfg:
                raw_cfg["capture"] = {}
            raw_cfg["capture"]["click_delay"] = delay
            from config import COORDS_FILE
            COORDS_FILE.parent.mkdir(parents=True, exist_ok=True)
            import json as _json
            with COORDS_FILE.open("w", encoding="utf-8") as fh:
                _json.dump(raw_cfg, fh, ensure_ascii=False, indent=2)
        except Exception as exc:
            log.warning(f"Impossible de persister le délai : {exc}")
        log.info(f"Délai mis à jour : {delay}s")
        self._refresh_ui_state()

    def _on_capture_done(self, filepath: str) -> None:
        self.root.after(0, self._update_capture_status)

    def _update_capture_status(self) -> None:
        if self.click_capture.is_active:
            count = self.click_capture.capture_count
            self._capture_status_label.configure(text=f"Capture active | {count} captures")
        self._refresh_ui_state()

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    #  WIZARD
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def _open_wizard(self) -> None:
        if self.active_mode:
            messagebox.showwarning("Pipeline actif", "Arrêtez le pipeline avant de reconfigurer.")
            return
        CoordinatesWizard(
            parent=self.root,
            existing_data=get_config_manager().config.to_dict(),
            on_done=self._on_wizard_done,
        )

    def _on_wizard_done(self, data: Optional[dict]) -> None:
        crop = get_config_manager().config.crop.as_tuple
        self._crop_label.configure(text=f"Crop : {crop}")
        if data and "capture" in data:
            cap   = data["capture"]
            delay = cap.get("click_delay", 0.5)
            self.click_capture.update_config(
                click_delay=delay, debounce=cap.get("debounce"),
            )
            self._click_delay_var.set(round(float(delay), 1))
            crop = get_config_manager().config.crop
            self.click_capture.update_config(crop=crop.to_list())
        log.info(f"{'Config OK' if data else 'Défauts appliqués'}: crop={crop}")
        self._refresh_ui_state()

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    #  TRI
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def _sort_tree(self, mode: str, col: str) -> None:
        tab = self.tabs[mode]
        if tab["sort_col"] == col:
            tab["sort_reverse"] = not tab["sort_reverse"]
        else:
            tab["sort_col"]     = col
            tab["sort_reverse"] = False
        reverse = tab["sort_reverse"]

        col_key_map = {
            "source": "source", "nom": "nom", "niveau": "niveau",
            "type": "type", "prix_moyen": "prix_moyen",
            "×1": "prix_1", "×10": "prix_10",
            "×100": "prix_100", "×1000": "prix_1000",
            "prix": "prix", "id": "id",
        }

        if col == "__color__":
            color_order = {"bad": 0, "": 1, "ok": 2}
            tab["last_results"].sort(
                key=lambda r: color_order.get(compute_row_tag(mode, r), 1),
                reverse=reverse,
            )
            self._apply_level_filter(mode)
            return

        key = col_key_map.get(col, col)

        def sort_key(result: dict):
            val = result.get(key)
            if val is None:
                return (1, 0, "")
            if isinstance(val, (int, float)):
                return (0, val, "")
            return (0, 0, str(val).lower())

        tab["last_results"].sort(key=sort_key, reverse=reverse)

        tree = tab["tree"]
        for c in tree["columns"]:
            text = c.capitalize()
            if c == col:
                text += " â–¼" if reverse else " â–²"
            tree.heading(c, text=text)

        self._apply_level_filter(mode)
        self._refresh_ui_state(mode=mode)

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    #  SUPPRESSION
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def _delete_selected(self, mode: str) -> None:
        tab  = self.tabs[mode]
        tree = tab["tree"]
        selected_items = tree.selection()
        if not selected_items:
            return

        to_remove: set[tuple] = set()
        for item_id in selected_items:
            to_remove.add(tree.item(item_id, "values"))

        def matches(result: dict) -> bool:
            row = tuple(str(v) for v in row_values(mode, result))
            return row in to_remove

        before = len(tab["last_results"])
        tab["last_results"] = [r for r in tab["last_results"] if not matches(r)]
        removed = before - len(tab["last_results"])

        self._apply_level_filter(mode)
        self._update_tab_title(mode, len(tab["last_results"]))
        log.info(f"ðŸ—‘ {removed} item(s) supprimÃ©(s) ({mode})")

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    #  RELANCE OCR â€” avec cache hash
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def _rerun_ocr(self, mode: str) -> None:
        """
        Relance l'OCR sur les fichiers sources des rÃ©sultats restants.

        v4 â€” Hash cache :
            Le cache hash est chargÃ© depuis le fichier de sortie de l'onglet
            et injectÃ© dans config_dict avant de soumettre les workers.
            Les items dÃ©jÃ  identifiÃ©s bÃ©nÃ©ficient de l'OCR prix only.
            Le flag "_from_cache" prÃ©serve leur id lors du matching final.
        """
        if self.active_mode:
            messagebox.showwarning("Pipeline actif", "ArrÃªtez le pipeline avant de relancer.")
            return

        tab     = self.tabs[mode]
        results = tab["last_results"]

        if not results:
            messagebox.showinfo("Aucun résultat", "Aucun résultat à relancer.")
            return

        self._apply_config_settings()

        source_basenames: set[str] = {r["source"] for r in results if r.get("source")}
        source_dir = Path(self.source_dir.get())
        found_paths: list[str] = []
        for path in source_dir.rglob("*"):
            if path.is_file() and path.name in source_basenames:
                found_paths.append(str(path))

        if not found_paths:
            messagebox.showwarning(
                "Fichiers introuvables",
                "Aucun fichier source trouvÃ© dans le dossier.\n"
                "Les images ont peut-Ãªtre Ã©tÃ© dÃ©placÃ©es ou supprimÃ©es."
            )
            return

        try:
            ocr_scale_value = max(1, min(4, int(self.ocr_scale.get())))
        except (tk.TclError, ValueError):
            ocr_scale_value = OCR_SCALE
        self.ocr_scale.set(ocr_scale_value)

        config_dict              = get_config_manager().load_raw()
        config_dict["ocr_scale"] = ocr_scale_value

        # â”€â”€ Injection du cache hash â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
        # Charge le cache depuis le fichier de sortie configurÃ© dans l'onglet.
        # MÃªme logique que pipeline.start() â€” les workers bÃ©nÃ©ficient
        # de l'OCR prix only pour les items dÃ©jÃ  identifiÃ©s.
        output_path = tab["output_path"].get().strip()
        if not output_path:
            output_path = load_output_paths().get(mode, "")
        config_dict["hash_cache"] = load_hash_cache(output_path)

        workers    = max(1, min(cpu_count(), int(self.workers.get())))
        batch_size = max(1, min(99, int(self.batch_size.get())))
        ocr_fn     = ocr_resource_image if mode == "ressources" else ocr_equipment_image

        tab["btn_rerun"].configure(state="disabled")
        tab["status_label"].configure(text=f"Relance OCR | scale x{ocr_scale_value}")
        log.info(
            f"ðŸ” [{mode}] Relance OCR â€” {len(found_paths)} fichier(s), "
            f"scaleÃ—{ocr_scale_value}, {workers} worker(s), lotÃ—{batch_size}"
        )
        self._refresh_ui_state(mode=mode)

        def run_in_thread() -> None:
            new_results: list[dict] = []

            with ProcessPoolExecutor(max_workers=workers) as pool:
                for start in range(0, len(found_paths), batch_size):
                    batch_paths = found_paths[start:start + batch_size]
                    futures = {
                        pool.submit(ocr_fn, path, config_dict): path
                        for path in batch_paths
                    }
                    for future in as_completed(futures):
                        try:
                            result = future.result()
                            if result is not None:
                                new_results.append(result)
                        except Exception as exc:
                            log.error(f"ðŸ” Erreur OCR relance : {exc}")

            if new_results:
                import matching as _m

                new_results = _m.deduplicate_results(new_results)

                corrections = 0
                for r in new_results:
                    raw_type       = r.get("type") or ""
                    corrected_type = _m.correct_ocr_type(raw_type)
                    if corrected_type != raw_type:
                        r["type"] = corrected_type
                        corrections += 1
                if corrections:
                    log.info(f"ðŸ·ï¸  Relance â€” {corrections} type(s) corrigÃ©(s)")

                if not _m._item_list:
                    dict_path = tab["dict_path"].get().strip()
                    if dict_path and Path(dict_path).exists():
                        try:
                            count = _m.load_item_dictionary(dict_path)
                            _m.build_search_index()
                            log.info(f"ðŸ“š Dictionnaire chargÃ© pour relance : {count} items")
                        except Exception as exc:
                            log.warning(f"ðŸ“š Chargement dictionnaire Ã©chouÃ© : {exc}")

                if _m._item_list:
                    log.info(f"ðŸ“š Matching relance â€” {len(new_results)} rÃ©sultat(s)â€¦")

                    # â”€â”€ PrÃ©server les ids des items issus du cache â”€â”€â”€â”€â”€â”€
                    # Ne pas rÃ©initialiser id=None pour les items "_from_cache" :
                    # leur id a dÃ©jÃ  Ã©tÃ© vÃ©rifiÃ© lors d'une session prÃ©cÃ©dente.
                    from_cache_count = sum(1 for r in new_results if r.get("_from_cache"))
                    for r in new_results:
                        if not r.get("_from_cache"):
                            r["id"] = None
                    if from_cache_count:
                        log.info(
                            f"ðŸ’¾ Relance â€” {from_cache_count} item(s) issus du cache, "
                            f"id prÃ©servÃ©"
                        )

                    _m.run_multipass_matching(new_results)
                else:
                    log.warning("ðŸ“š Dictionnaire vide â€” matching ignorÃ© pour la relance")

                # Nettoyer le flag interne avant export
                for r in new_results:
                    r.pop("_from_cache", None)

            self.root.after(0, self._on_rerun_done, mode, new_results)

        threading.Thread(target=run_in_thread, daemon=True, name=f"Rerun-{mode}").start()

    def _on_rerun_done(self, mode: str, new_results: list[dict]) -> None:
        tab = self.tabs[mode]
        tab["btn_rerun"].configure(state="normal")
        tab["btn_stop"].configure(state="normal")

        if not new_results:
            tab["status_label"].configure(text="Relance terminée | aucun résultat")
            log.warning(f"🔁 [{mode}] Relance terminée sans résultat")
            self._refresh_ui_state(mode=mode)
            return

        tab["last_results"] = new_results
        tab["sort_col"]     = None
        tab["sort_reverse"] = False

        self._apply_level_filter(mode)
        self._update_tab_title(mode, len(new_results))
        tab["status_label"].configure(text=f"Relance OK | {len(new_results)} résultat(s)")
        log.info(f"Relance terminée [{mode}] | {len(new_results)} résultat(s)")
        self._refresh_ui_state(mode=mode)

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    #  PIPELINE â€” DÃ‰MARRAGE / ARRÃŠT
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def _start_pipeline(self, mode: str) -> None:
        if self.active_mode:
            messagebox.showwarning("Pipeline actif", "Un pipeline est dÃ©jÃ  en cours.")
            return

        source = self.source_dir.get()
        if not Path(source).is_dir():
            messagebox.showerror("Dossier introuvable", f"Le dossier n'existe pas :\n{source}")
            return

        self._apply_config_settings()

        self.active_mode = mode
        tab              = self.tabs[mode]

        for t in self.tabs.values():
            t["btn_start"].configure(state="disabled")
        tab["btn_stop"].configure(state="normal")
        tab["btn_rerun"].configure(state="disabled")

        tab["tree"].delete(*tab["tree"].get_children())
        tab["last_results"] = []
        tab["sort_col"]     = None
        tab["sort_reverse"] = False
        self._update_tab_title(mode, 0)

        self.click_capture.update_output_dir(source)
        cfg = get_config_manager().config
        try:
            spinbox_delay = max(0.1, min(5.0, round(float(self._click_delay_var.get()), 1)))
        except (tk.TclError, ValueError):
            spinbox_delay = cfg.capture.click_delay
        self.click_capture.update_config(
            crop=cfg.crop.to_list(),
            click_delay=spinbox_delay,
            debounce=cfg.capture.debounce,
        )
        if self.click_capture.start():
            self._capture_status_label.configure(
                text=format_capture_status("active", delay=self.click_capture.click_delay)
            )
            self._capture_canvas.itemconfigure(self._capture_indicator_id, fill="#0f8")
        else:
            self._capture_status_label.configure(text=format_capture_status("unavailable"))

        config_dict              = get_config_manager().load_raw()
        config_dict["ocr_scale"] = self.ocr_scale.get()

        pipeline = ContinuousPipeline(
            source_dir=source,
            dict_path=tab["dict_path"].get(),
            max_workers=self.workers.get(),
            batch_size=self.batch_size.get(),
            poll_interval=self.poll_interval.get(),
            mode=mode,
            on_image_ocr=lambda r, m=mode: self.root.after(0, self._add_result, m, r),
            on_status=lambda t, tb=tab: self.root.after(
                0, tb["status_label"].configure, {"text": t}
            ),
            on_stopped=lambda res, m=mode: self.root.after(
                0, self._on_pipeline_done, m, res
            ),
        )
        tab["pipeline"] = pipeline
        pipeline.start()
        self._refresh_ui_state(mode=mode)

    def _stop_pipeline(self, mode: str) -> None:
        tab      = self.tabs[mode]
        pipeline = tab.get("pipeline")

        if pipeline and pipeline.is_running:
            tab["btn_stop"].configure(state="disabled")
            pipeline.stop()
            self._stop_capture()
        else:
            tab["btn_stop"].configure(state="disabled")
            results = tab["last_results"]
            if results:
                self._export_results(mode, results)
            else:
                messagebox.showinfo("Aucun résultat", "Aucun résultat à exporter.")
        self._refresh_ui_state(mode=mode)

    def _stop_capture(self) -> None:
        if self.click_capture.is_active:
            count = self.click_capture.capture_count
            self.click_capture.stop()
            self._capture_status_label.configure(text=format_capture_status("stopped", count=count))
            self._capture_canvas.itemconfigure(self._capture_indicator_id, fill="gray")
        self._refresh_ui_state()

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    #  CALLBACKS PIPELINE
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def _add_result(self, mode: str, result: dict) -> None:
        tab = self.tabs[mode]
        tab["last_results"].append(result)

        try:
            level_min = int(tab["level_min"].get())
            level_max = int(tab["level_max"].get())
        except (tk.TclError, ValueError):
            level_min, level_max = 0, 999

        if filter_results_by_level([result], level_min, level_max):
            tag = compute_row_tag(mode, result)
            tab["tree"].insert(
                "", tk.END,
                values=row_values(mode, result),
                tags=(tag,) if tag else (),
            )
            children = tab["tree"].get_children()
            if children:
                tab["tree"].see(children[-1])

        self._update_tab_title(mode, len(tab["last_results"]))
        self._refresh_ui_state(mode=mode)

    def _on_pipeline_done(self, mode: str, results: list[dict]) -> None:
        tab = self.tabs[mode]
        self.active_mode = None

        for t in self.tabs.values():
            t["btn_start"].configure(state="normal")
        tab["btn_stop"].configure(state="disabled")
        tab["btn_rerun"].configure(state="normal")
        self._stop_capture()

        tab["last_results"] = results
        self._apply_level_filter(mode)
        self._update_tab_title(mode, len(results))

        stats      = tab["pipeline"].stats if tab["pipeline"] else {}
        duplicates = stats.get("duplicates", 0)
        cache_hits = stats.get("cache_hits", 0)
        tab["status_label"].configure(
            text=format_pipeline_summary(
                result_count=len(results),
                duplicates=duplicates,
                cache_hits=cache_hits,
            )
        )

        if results:
            self._export_results(mode, results)
            self.notebook.select(0 if mode == "ressources" else 1)
        self._refresh_ui_state(mode=mode)

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    #  HELPERS UI
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def _update_tab_title(self, mode: str, count: int) -> None:
        tab_index = 0 if mode == "ressources" else 1
        label = "Ressources" if mode == "ressources" else "Équipements"
        self.notebook.tab(tab_index, text=f"{label} ({count})")

    def _apply_level_filter(self, mode: str) -> None:
        tab = self.tabs.get(mode)
        if not tab:
            return

        try:
            level_min = int(tab["level_min"].get())
            level_max = int(tab["level_max"].get())
        except (tk.TclError, ValueError):
            return

        if level_min > level_max:
            return

        tree = tab["tree"]
        results = tab["last_results"]
        filtered_results = filter_results_by_level(results, level_min, level_max)

        tree.delete(*tree.get_children())
        for result in filtered_results:
            tag = compute_row_tag(mode, result)
            tree.insert(
                "", tk.END,
                values=row_values(mode, result),
                tags=(tag,) if tag else (),
            )

        total = len(results)
        if level_min == 0 and level_max == 999:
            tab["filter_count_label"].configure(text=f"{total} items")
        else:
            tab["filter_count_label"].configure(text=f"{len(filtered_results)} / {total} affichés")
        self._refresh_ui_state(mode=mode)

    def _export_results(self, mode: str, results: list[dict]) -> None:
        import json
        from pathlib import Path

        output_path = self.tabs[mode]["output_path"].get().strip()
        if not output_path:
            from config import DEFAULT_OUTPUT_NAMES
            output_path = DEFAULT_OUTPUT_NAMES.get(mode, f"{mode}_resultats.json")
            self.tabs[mode]["output_path"].set(output_path)

        try:
            merged, updated, added = self._merge_with_existing(output_path, results)

            with open(output_path, "w", encoding="utf-8") as fh:
                json.dump(merged, fh, ensure_ascii=False, indent=2)

            summary = f"{len(merged)} total ({updated} mis à jour, {added} ajouté(s))"
            log.info(f"{summary} -> {output_path}")
            save_output_path(mode, str(Path(output_path).resolve()))
            messagebox.showinfo("Export réussi", f"{summary}\n-> {output_path}")

        except Exception as exc:
            log.error(f"Export échoué : {exc}")
            messagebox.showerror("Erreur d'export", str(exc))

    @staticmethod
    def _merge_with_existing(
        output_path: str,
        new_results: list[dict],
    ) -> tuple[list[dict], int, int]:
        import json
        from pathlib import Path

        if not Path(output_path).exists():
            return new_results, 0, len(new_results)

        try:
            with open(output_path, encoding="utf-8") as fh:
                existing: list[dict] = json.load(fh)
            if not isinstance(existing, list):
                existing = []
        except Exception:
            existing = []

        index_by_id:     dict[int, int] = {}
        index_by_source: dict[str, int] = {}

        for pos, item in enumerate(existing):
            item_id = item.get("id")
            if item_id is not None:
                index_by_id[item_id] = pos
            source = item.get("source", "")
            if source:
                index_by_source[source] = pos

        merged  = [dict(item) for item in existing]
        updated = 0
        added   = 0

        for new_item in new_results:
            new_id     = new_item.get("id")
            new_source = new_item.get("source", "")

            pos = None
            if new_id is not None:
                pos = index_by_id.get(new_id)
            if pos is None and new_source:
                pos = index_by_source.get(new_source)

            if pos is not None:
                merged[pos] = {**merged[pos], **new_item}
                if new_id is not None:
                    index_by_id[new_id] = pos
                if new_source:
                    index_by_source[new_source] = pos
                updated += 1
            else:
                new_pos = len(merged)
                merged.append(new_item)
                if new_id is not None:
                    index_by_id[new_id] = new_pos
                if new_source:
                    index_by_source[new_source] = new_pos
                added += 1

        return merged, updated, added

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    #  BOUCLE DE MISE Ã€ JOUR â€” affiche les hits cache dans les stats
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def _update_loop(self) -> None:
        """
        RafraÃ®chissement Ã  1 Hz des indicateurs d'Ã©tat.

        Statistiques affichÃ©es :
            ðŸ§¹ images nettoyÃ©es
            ðŸ” OCR total (cache + complet)
            ðŸ’¾ hits cache (OCR prix only)
            ðŸ”„ doublons supprimÃ©s
            â± temps Ã©coulÃ©
        """
        for mode, tab in self.tabs.items():
            pipeline = tab.get("pipeline")

            if pipeline and pipeline.is_running:
                stats            = pipeline.stats
                tab["stats_label"].configure(
                    text=format_pipeline_stats(
                        cleaned=int(stats["cleaned"]),
                        ocr=int(stats["ocr"]),
                        cache_hits=int(stats.get("cache_hits", 0)),
                        duplicates=int(stats["duplicates"]),
                        elapsed_seconds=int(stats["elapsed"]),
                    )
                )
                tab["blink"] = not tab["blink"]
                tab["indicator"].itemconfigure(
                    tab["indicator_id"],
                    fill="#0f8" if tab["blink"] else "#084",
                )
            else:
                tab["indicator"].itemconfigure(tab["indicator_id"], fill="gray")

        if self.click_capture.is_active:
            current_fill = self._capture_canvas.itemcget(self._capture_indicator_id, "fill")
            new_fill = "#0f8" if current_fill == "#084" else "#084"
            self._capture_canvas.itemconfigure(self._capture_indicator_id, fill=new_fill)

        self._refresh_ui_state()
        self.root.after(1000, self._update_loop)

    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•
    #  NETTOYAGE
    # â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•â•

    def cleanup(self) -> None:
        self.click_capture.stop()
