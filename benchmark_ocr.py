"""
benchmark_ocr.py — Benchmark comparatif Tesseract CPU vs EasyOCR GPU
=====================================================================
Responsabilité unique : mesurer et comparer la précision et la
performance du moteur OCR actuel (Tesseract/pytesseract) contre
le candidat GPU (EasyOCR + CUDA) sur un corpus d'images HDV réelles.

Usage :
    python benchmark_ocr.py --images ./captures --config ./config.json

    --images   Dossier contenant les images PNG de popup HDV (défaut: ./captures)
    --config   Chemin vers config.json (optionnel — coordonnées popup)
    --scale    Facteur de zoom OCR (défaut: 3, identique à ocr_engine.py)
    --no-gpu   Forcer EasyOCR en mode CPU (pour comparaison)

Sortie :
    - Tableau ligne par ligne : image / champs Tesseract / champs EasyOCR
    - Résumé global : temps moyen, précision par champ, charge CPU, VRAM
    - Verdict final : ✅ GO ou ❌ NO GO

Critère GO :
    Le taux de champs valides d'EasyOCR doit être ≥ 95 % de celui
    de Tesseract sur l'ensemble du corpus.

Architecture de comparaison :
    image PNG
      → prétraitement OpenCV identique (zoom + gris + seuil 110)
      → [A] pytesseract.image_to_data  → extract_common_fields()
      → [B] easyocr.Reader.readtext()  → _normalize_easyocr()
      → comparaison champ à champ

Note importante — initialisation EasyOCR :
    Le Reader est créé UNE SEULE FOIS avant la boucle de benchmark.
    Cela reproduit le comportement de l'`initializer` du
    ProcessPoolExecutor prévu dans pipeline.py.
    Le premier appel (warm-up) est mesuré séparément.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

# ── Vérification des dépendances optionnelles ──────────────────────
try:
    import psutil
    _HAS_PSUTIL = True
except ImportError:
    _HAS_PSUTIL = False
    print("⚠️  psutil non installé — mesure CPU désactivée (pip install psutil)")

try:
    import pynvml
    pynvml.nvmlInit()
    _HAS_PYNVML = True
except Exception:
    _HAS_PYNVML = False
    print("⚠️  pynvml non installé ou GPU inaccessible — mesure VRAM désactivée (pip install pynvml)")

try:
    import pytesseract
    _HAS_TESSERACT = True
except ImportError:
    _HAS_TESSERACT = False
    print("⚠️  pytesseract non installé — baseline Tesseract désactivée")

try:
    import easyocr
    _HAS_EASYOCR = True
except ImportError:
    _HAS_EASYOCR = False
    print("❌  easyocr non installé — pip install easyocr")

try:
    import torch
    _CUDA_AVAILABLE = torch.cuda.is_available()
except ImportError:
    _CUDA_AVAILABLE = False
    print("❌  torch non installé — pip install torch==2.9.1 ...")


# ══════════════════════════════════════════════════════════════════
#  CONSTANTES — identiques à ocr_engine.py
#  Dupliquées ici pour que benchmark_ocr.py soit autonome.
# ══════════════════════════════════════════════════════════════════

OCR_SCALE:     int = 3
OCR_THRESHOLD: int = 110

_TESSERACT_CONFIG: str = "--psm 11 --oem 3"

_DEFAULT_POPUP_RECTS: dict = {
    "nom":        [83,  70, 380,  91],
    "niveau":     [83,  94, 143, 108],
    "type":       [145, 94, 380, 108],
    "prix_moyen": [169, 115, 244, 128],
}

# Seuil minimum de confiance EasyOCR (0–1) pour accepter un mot
_EASYOCR_MIN_CONF: float = 0.3

# Taux de champs valides EasyOCR requis vs Tesseract pour valider GO
_GO_THRESHOLD: float = 0.95

# Extensions d'images supportées
_IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp"})


# ══════════════════════════════════════════════════════════════════
#  CHARGEMENT D'IMAGE (unicode-safe — identique à ocr_engine.py)
# ══════════════════════════════════════════════════════════════════

def _read_image(filepath: str) -> Optional[np.ndarray]:
    """Charge une image BGR depuis un chemin Unicode."""
    try:
        return cv2.imdecode(
            np.fromfile(filepath, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════
#  PRÉTRAITEMENT — identique à run_tesseract() dans ocr_engine.py
# ══════════════════════════════════════════════════════════════════

def _preprocess(image: np.ndarray, scale: int) -> np.ndarray:
    """
    Applique le prétraitement OpenCV standard.

    Étapes : agrandissement × scale → niveaux de gris → binarisation.
    Identique au prétraitement de run_tesseract() dans ocr_engine.py.

    Returns:
        Image binaire uint8 prête pour l'OCR.
    """
    h, w = image.shape[:2]
    zoomed = cv2.resize(
        image,
        (w * scale, h * scale),
        interpolation=cv2.INTER_CUBIC,
    )
    gray = cv2.cvtColor(zoomed, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, OCR_THRESHOLD, 255, cv2.THRESH_BINARY)
    return binary


# ══════════════════════════════════════════════════════════════════
#  EXTRACTION TESSERACT
# ══════════════════════════════════════════════════════════════════

def _extract_words_in_rect_from_data(
    data:  dict[str, Any],
    x1: int, y1: int, x2: int, y2: int,
    scale: int,
) -> str:
    """
    Filtre les mots Tesseract dont le centre est dans le rectangle.
    Identique à extract_words_in_rect() dans ocr_engine.py.
    """
    inv = 1.0 / scale
    words: list[tuple[float, str]] = []

    for i, text in enumerate(data["text"]):
        if not text or not text.strip():
            continue
        if int(data["conf"][i]) < 0:
            continue
        cx = (data["left"][i] + data["width"][i]  * 0.5) * inv
        cy = (data["top"][i]  + data["height"][i] * 0.5) * inv
        if x1 <= cx <= x2 and y1 <= cy <= y2:
            words.append((cx, text))

    words.sort(key=lambda item: item[0])
    return " ".join(w for _, w in words)


def _run_tesseract_fields(
    image:       np.ndarray,
    popup_rects: dict,
    scale:       int,
) -> dict[str, str]:
    """
    Extrait les 4 champs communs via pytesseract.

    Returns:
        Dict {nom, niveau, type, prix_moyen} sous forme de chaînes brutes.
    """
    if not _HAS_TESSERACT:
        return {k: "" for k in ("nom", "niveau", "type", "prix_moyen")}

    binary = _preprocess(image, scale)
    data   = pytesseract.image_to_data(
        binary,
        config=_TESSERACT_CONFIG,
        output_type=pytesseract.Output.DICT,
    )

    return {
        field: _extract_words_in_rect_from_data(
            data, *popup_rects[field], scale=scale
        )
        for field in ("nom", "niveau", "type", "prix_moyen")
    }


# ══════════════════════════════════════════════════════════════════
#  NORMALISATION EASYOCR → FORMAT TESSERACT
# ══════════════════════════════════════════════════════════════════

def _normalize_easyocr(
    results: list,
    image_shape: tuple[int, int],
    scale: int,
) -> dict[str, Any]:
    """
    Convertit la sortie EasyOCR vers le format dict Tesseract.

    EasyOCR retourne :
        [([[x1,y1],[x2,y1],[x2,y2],[x1,y2]], "texte", conf), ...]

    Ce dict normalisé est directement consommable par
    _extract_words_in_rect_from_data() sans aucune modification.

    Args:
        results:     Sortie brute de easyocr.Reader.readtext().
        image_shape: (hauteur, largeur) de l'image AVANT zoom.
        scale:       Facteur de zoom utilisé lors de l'OCR.

    Returns:
        Dict avec clés : text, left, top, width, height, conf.
    """
    texts, lefts, tops, widths, heights, confs = [], [], [], [], [], []

    for bbox, text, conf in results:
        if conf < _EASYOCR_MIN_CONF:
            continue

        # bbox = [[x1,y1],[x2,y1],[x2,y2],[x1,y2]] en coordonnées zoomées
        xs = [pt[0] for pt in bbox]
        ys = [pt[1] for pt in bbox]
        x1_z, y1_z = int(min(xs)), int(min(ys))
        x2_z, y2_z = int(max(xs)), int(max(ys))

        texts.append(text)
        lefts.append(x1_z)
        tops.append(y1_z)
        widths.append(x2_z - x1_z)
        heights.append(y2_z - y1_z)
        confs.append(int(conf * 100))  # normalise 0-1 → 0-100

    return {
        "text":   texts,
        "left":   lefts,
        "top":    tops,
        "width":  widths,
        "height": heights,
        "conf":   confs,
    }


def _run_easyocr_fields(
    reader:      "easyocr.Reader",
    image:       np.ndarray,
    popup_rects: dict,
    scale:       int,
) -> dict[str, str]:
    """
    Extrait les 4 champs communs via EasyOCR.

    Utilise le même prétraitement que Tesseract (zoom + gris + seuil),
    puis normalise la sortie EasyOCR vers le format dict Tesseract.

    Returns:
        Dict {nom, niveau, type, prix_moyen} sous forme de chaînes brutes.
    """
    binary = _preprocess(image, scale)

    # EasyOCR attend une image RGB ou BGR — on reconvertit le binaire
    # en BGR 3 canaux pour compatibilité
    bgr_binary = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    raw_results = reader.readtext(bgr_binary, detail=1, paragraph=False)

    normalized = _normalize_easyocr(raw_results, image.shape[:2], scale)

    return {
        field: _extract_words_in_rect_from_data(
            normalized, *popup_rects[field], scale=scale
        )
        for field in ("nom", "niveau", "type", "prix_moyen")
    }


# ══════════════════════════════════════════════════════════════════
#  MESURE CPU ET VRAM
# ══════════════════════════════════════════════════════════════════

def _cpu_percent() -> float:
    """Retourne l'utilisation CPU du processus courant (%)."""
    if not _HAS_PSUTIL:
        return -1.0
    return psutil.Process(os.getpid()).cpu_percent(interval=None)


def _vram_used_mb() -> float:
    """Retourne la VRAM utilisée par le GPU 0 (Mo)."""
    if not _HAS_PYNVML:
        return -1.0
    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        info   = pynvml.nvmlDeviceGetMemoryInfo(handle)
        return info.used / (1024 ** 2)
    except Exception:
        return -1.0


# ══════════════════════════════════════════════════════════════════
#  CHARGEMENT DE LA CONFIGURATION
# ══════════════════════════════════════════════════════════════════

def _load_popup_rects(config_path: Optional[str]) -> dict:
    """
    Charge les coordonnées de popup depuis un fichier JSON.
    Retourne les coordonnées par défaut si aucun fichier n'est fourni
    ou si la lecture échoue.
    """
    if not config_path:
        return _DEFAULT_POPUP_RECTS

    try:
        with open(config_path, encoding="utf-8") as f:
            data = json.load(f)
        rects = data.get("popup_rects", _DEFAULT_POPUP_RECTS)
        # Ne conserver que les 4 champs du benchmark (pas les lots)
        return {
            k: rects[k]
            for k in ("nom", "niveau", "type", "prix_moyen")
            if k in rects
        }
    except Exception as exc:
        print(f"⚠️  Impossible de lire {config_path} : {exc} — coordonnées par défaut utilisées")
        return _DEFAULT_POPUP_RECTS


# ══════════════════════════════════════════════════════════════════
#  COLLECTE DES IMAGES
# ══════════════════════════════════════════════════════════════════

def _collect_images(folder: str) -> list[str]:
    """
    Retourne la liste triée des chemins d'images dans le dossier.
    Filtre les fichiers temporaires (préfixe 'temp_').
    """
    folder_path = Path(folder)
    if not folder_path.exists():
        print(f"❌  Dossier introuvable : {folder}")
        sys.exit(1)

    images = sorted([
        str(p) for p in folder_path.iterdir()
        if p.suffix.lower() in _IMAGE_EXTENSIONS
        and not p.stem.startswith("temp_")
    ])

    if not images:
        print(f"❌  Aucune image trouvée dans : {folder}")
        sys.exit(1)

    return images


# ══════════════════════════════════════════════════════════════════
#  ANALYSE DE PRÉCISION
# ══════════════════════════════════════════════════════════════════

def _is_field_valid(value: str) -> bool:
    """
    Un champ est considéré valide s'il contient au moins
    2 caractères non-espaces.
    """
    return len(value.strip()) >= 2


def _fields_match(tess_val: str, easy_val: str) -> bool:
    """
    Compare deux valeurs de champ en ignorant la casse et les
    espaces multiples.

    Critère souple : EasyOCR doit contenir au moins 80 % des mots
    de Tesseract (dans n'importe quel ordre).
    """
    t_words = set(tess_val.lower().split())
    e_words = set(easy_val.lower().split())

    if not t_words:
        return not e_words  # les deux vides = match

    common = t_words & e_words
    return len(common) / len(t_words) >= 0.80


# ══════════════════════════════════════════════════════════════════
#  AFFICHAGE
# ══════════════════════════════════════════════════════════════════

_COL_W = 28  # largeur des colonnes de champs

def _print_header() -> None:
    print()
    print("═" * 110)
    print(f"{'IMAGE':<30} {'CHAMP':<12} {'TESSERACT':<28} {'EASYOCR':<28} {'MATCH':<6}")
    print("─" * 110)


def _print_row(
    filename:  str,
    field:     str,
    tess_val:  str,
    easy_val:  str,
    is_match:  bool,
) -> None:
    match_icon = "✅" if is_match else "❌"
    t_display  = (tess_val[:25] + "…") if len(tess_val) > 26 else tess_val
    e_display  = (easy_val[:25] + "…") if len(easy_val) > 26 else easy_val
    name       = (filename[:27] + "…") if len(filename) > 28 else filename
    print(f"{name:<30} {field:<12} {t_display:<28} {e_display:<28} {match_icon}")


def _print_separator() -> None:
    print("─" * 110)


def _print_summary(
    n_images:          int,
    tess_valid_total:  int,
    easy_valid_total:  int,
    match_total:       int,
    tess_time_avg:     float,
    easy_time_avg:     float,
    tess_cpu_avg:      float,
    easy_cpu_avg:      float,
    easy_vram_avg:     float,
    use_gpu:           bool,
) -> None:
    n_fields = n_images * 4  # 4 champs par image

    tess_rate = tess_valid_total / n_fields * 100 if n_fields else 0
    easy_rate = easy_valid_total / n_fields * 100 if n_fields else 0
    match_rate = match_total      / n_fields * 100 if n_fields else 0

    # Ratio EasyOCR vs Tesseract — critère GO
    ratio = (easy_valid_total / tess_valid_total) if tess_valid_total else 0
    go    = ratio >= _GO_THRESHOLD

    print()
    print("═" * 60)
    print("  RÉSUMÉ DU BENCHMARK")
    print("═" * 60)
    print(f"  Images analysées         : {n_images}")
    print(f"  Champs évalués (total)   : {n_fields}")
    print()
    print(f"  {'MÉTRIQUE':<35} {'TESSERACT':>10}  {'EASYOCR':>10}")
    print(f"  {'─'*35} {'─'*10}  {'─'*10}")
    print(f"  {'Champs valides':<35} {tess_rate:>9.1f}%  {easy_rate:>9.1f}%")
    print(f"  {'Correspondance (mots communs ≥ 80%)':<35} {'—':>10}  {match_rate:>9.1f}%")
    print(f"  {'Temps moyen / image (s)':<35} {tess_time_avg:>10.3f}  {easy_time_avg:>10.3f}")

    speedup = tess_time_avg / easy_time_avg if easy_time_avg > 0 else 0
    print(f"  {'Accélération GPU':<35} {'—':>10}  {speedup:>9.1f}×")

    if _HAS_PSUTIL:
        print(f"  {'Charge CPU moyenne (%)':<35} {tess_cpu_avg:>9.1f}%  {easy_cpu_avg:>9.1f}%")

    if _HAS_PYNVML and use_gpu:
        print(f"  {'VRAM utilisée moy. (Mo)':<35} {'—':>10}  {easy_vram_avg:>9.1f}")

    print()
    print(f"  Ratio validité EasyOCR/Tesseract : {ratio:.3f}  (seuil GO : {_GO_THRESHOLD})")
    print()

    if go:
        print("  ✅  VERDICT : GO — EasyOCR GPU maintient la précision.")
        print("      La migration vers EasyOCR est VALIDÉE.")
    else:
        print("  ❌  VERDICT : NO GO — EasyOCR GPU est insuffisant.")
        print(f"      Ratio obtenu : {ratio:.3f} < seuil requis {_GO_THRESHOLD}.")
        print("      → Revoir les langues EasyOCR, le prétraitement,")
        print("        ou envisager un autre moteur (PaddleOCR, Surya…).")

    print("═" * 60)
    print()


# ══════════════════════════════════════════════════════════════════
#  BOUCLE PRINCIPALE
# ══════════════════════════════════════════════════════════════════

def run_benchmark(
    images_dir:  str,
    config_path: Optional[str],
    scale:       int,
    use_gpu:     bool,
) -> None:
    """
    Exécute le benchmark complet et affiche les résultats.

    Args:
        images_dir:  Dossier contenant les images PNG HDV.
        config_path: Chemin optionnel vers config.json.
        scale:       Facteur de zoom OCR (identique à ocr_engine.py).
        use_gpu:     True pour activer CUDA dans EasyOCR.
    """
    images      = _collect_images(images_dir)
    popup_rects = _load_popup_rects(config_path)
    gpu_flag    = use_gpu and _CUDA_AVAILABLE

    print()
    print("╔══════════════════════════════════════════╗")
    print("║  BENCHMARK OCR — Dofus HDV Tool          ║")
    print("╚══════════════════════════════════════════╝")
    print(f"  Images      : {len(images)}")
    print(f"  Scale       : ×{scale}")
    print(f"  CUDA dispo  : {'✅ OUI' if _CUDA_AVAILABLE else '❌ NON'}")
    print(f"  EasyOCR GPU : {'✅ ACTIVÉ' if gpu_flag else '⚠️  DÉSACTIVÉ (CPU)'}")
    print(f"  Tesseract   : {'✅ disponible' if _HAS_TESSERACT else '❌ absent'}")

    # ── Initialisation EasyOCR (UNE SEULE FOIS — simule l'initializer du pool) ─
    reader: Optional["easyocr.Reader"] = None
    if _HAS_EASYOCR:
        print()
        print("  ⏳ Initialisation EasyOCR (chargement modèles)…")
        t_init = time.perf_counter()
        reader = easyocr.Reader(
            ["fr", "en"],
            gpu=gpu_flag,
            verbose=False,
        )
        t_init_elapsed = time.perf_counter() - t_init
        print(f"  ✅ EasyOCR prêt en {t_init_elapsed:.2f}s")

        # Warm-up sur la première image (non comptabilisé dans les stats)
        first_img = _read_image(images[0])
        if first_img is not None:
            print("  🔥 Warm-up GPU…")
            _run_easyocr_fields(reader, first_img, popup_rects, scale)
            print("  ✅ Warm-up terminé")

    # ── Boucle de benchmark ────────────────────────────────────────
    _print_header()

    tess_times:  list[float] = []
    easy_times:  list[float] = []
    tess_cpus:   list[float] = []
    easy_cpus:   list[float] = []
    easy_vrams:  list[float] = []

    tess_valid_total = 0
    easy_valid_total = 0
    match_total      = 0

    FIELDS = ("nom", "niveau", "type", "prix_moyen")

    for image_path in images:
        filename = os.path.basename(image_path)
        image    = _read_image(image_path)

        if image is None:
            print(f"  ⚠️  Impossible de lire : {filename}")
            continue

        # ── Tesseract ─────────────────────────────────────────────
        tess_fields: dict[str, str] = {k: "" for k in FIELDS}
        if _HAS_TESSERACT:
            _cpu_percent()  # reset mesure CPU
            t0 = time.perf_counter()
            tess_fields = _run_tesseract_fields(image, popup_rects, scale)
            tess_elapsed = time.perf_counter() - t0
            tess_cpu = _cpu_percent()
            tess_times.append(tess_elapsed)
            tess_cpus.append(tess_cpu)

        # ── EasyOCR ───────────────────────────────────────────────
        easy_fields: dict[str, str] = {k: "" for k in FIELDS}
        if reader is not None:
            vram_before = _vram_used_mb()
            _cpu_percent()  # reset mesure CPU
            t0 = time.perf_counter()
            easy_fields = _run_easyocr_fields(reader, image, popup_rects, scale)
            easy_elapsed = time.perf_counter() - t0
            easy_cpu  = _cpu_percent()
            vram_after = _vram_used_mb()

            easy_times.append(easy_elapsed)
            easy_cpus.append(easy_cpu)
            if vram_before >= 0 and vram_after >= 0:
                easy_vrams.append(vram_after)

        # ── Affichage ligne par ligne ──────────────────────────────
        first_field = True
        for field in FIELDS:
            t_val  = tess_fields.get(field, "")
            e_val  = easy_fields.get(field, "")
            match  = _fields_match(t_val, e_val)

            if _is_field_valid(t_val):
                tess_valid_total += 1
            if _is_field_valid(e_val):
                easy_valid_total += 1
            if match and _is_field_valid(t_val):
                match_total += 1

            _print_row(
                filename if first_field else "",
                field, t_val, e_val, match,
            )
            first_field = False

        _print_separator()

    # ── Calcul des moyennes ────────────────────────────────────────
    def _avg(lst: list[float]) -> float:
        return sum(lst) / len(lst) if lst else 0.0

    _print_summary(
        n_images          = len(images),
        tess_valid_total  = tess_valid_total,
        easy_valid_total  = easy_valid_total,
        match_total       = match_total,
        tess_time_avg     = _avg(tess_times),
        easy_time_avg     = _avg(easy_times),
        tess_cpu_avg      = _avg(tess_cpus),
        easy_cpu_avg      = _avg(easy_cpus),
        easy_vram_avg     = _avg(easy_vrams),
        use_gpu           = gpu_flag,
    )


# ══════════════════════════════════════════════════════════════════
#  POINT D'ENTRÉE
# ══════════════════════════════════════════════════════════════════

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Tesseract CPU vs EasyOCR GPU — Dofus HDV Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemples :
  python benchmark_ocr.py --images ./captures
  python benchmark_ocr.py --images ./captures --config ./config.json
  python benchmark_ocr.py --images ./captures --no-gpu --scale 2
        """,
    )
    parser.add_argument(
        "--images",
        default="./captures",
        help="Dossier contenant les images PNG de popup HDV (défaut: ./captures)",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Chemin vers config.json pour les coordonnées popup (optionnel)",
    )
    parser.add_argument(
        "--scale",
        type=int,
        default=OCR_SCALE,
        help=f"Facteur de zoom OCR (défaut: {OCR_SCALE})",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Forcer EasyOCR en mode CPU (désactive CUDA)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_benchmark(
        images_dir  = args.images,
        config_path = args.config,
        scale       = args.scale,
        use_gpu     = not args.no_gpu,
    )
