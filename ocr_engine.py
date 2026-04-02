"""
ocr_engine.py — Moteur OCR Tesseract pour l'HDV Dofus
======================================================
Responsabilité unique : extraire les champs textuels et numériques
(nom, niveau, type, prix, lots) depuis une image recadrée de popup HDV,
en utilisant pytesseract avec OpenCV pour le prétraitement.

Architecture de traitement (v4 — Hash cache + OCR par zone + PSM différencié) :
    image PNG
      → compute_zone_hash(image, nom_rect)   : hash MD5 zone nom (pixels bruts)
      → lookup dans hash_cache               : item connu ?
          OUI → extract_resource_prices_only() / extract_equipment_price_only()
          NON → ocr_zone(image, rect, mode)  : recadrage + zoom + seuillage + OCR
              → extract_common_fields()      : nom / niveau / type / prix_moyen
              → extract_resource_fields()    : + lots ×1/×10/×100/×1000
              → extract_equipment_fields()   : + prix unique équipement
      → result["nom_hash"] = hash            : persisté dans le JSON export

Gain de performance (cache hit) :
    OCR complet  : ~8 zones × Tesseract = base 100 %
    OCR prix only: ~5 zones × Tesseract = ~40 % du temps
    Items connus : x2–3 plus rapide dès la 2e session

Modes OCR :
    _TESSERACT_TEXT : PSM 7, pas de whitelist
    _TESSERACT_NUM  : PSM 7, whitelist "0-9 "
    _TESSERACT_BLOCK: PSM 6, pas de whitelist

Dépendances internes :
    config.py     → coordonnées popup (dict brut pour pickling)
    hash_cache.py → compute_zone_hash
    text_utils.py → clean_item_name, clean_type_text, parse_integer
"""

from __future__ import annotations

import logging
import os
import json
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
import pytesseract

from hash_cache import compute_zone_hash
from matching import (
    build_search_index,
    correct_ocr_name,
    correct_ocr_type,
    infer_type_from_name_prefix,
    load_item_dictionary,
)
from text_utils import clean_item_name, clean_type_text, parse_integer, parse_first_integer

log = logging.getLogger("DofusHDV")


# ══════════════════════════════════════════════════════════════════
#  CONSTANTES OCR
# ══════════════════════════════════════════════════════════════════

OCR_SCALE:       int = 3
OCR_SCALE_FB:    int = 2
OCR_THRESHOLD:   int = 110
OCR_ZONE_MARGIN: int = 4
OCR_MIN_COMMON_SCORE: int = 5

_TESSERACT_TEXT:  str = "--psm 7 --oem 3"
_TESSERACT_BLOCK: str = "--psm 6 --oem 3"
_TESSERACT_NUM:   str = "--psm 7 --oem 3 -c tessedit_char_whitelist=0123456789 "

VALID_LOTS: frozenset[int] = frozenset({1, 10, 100, 1000})

_MAX_PRICE: int = 999_999_999
_MAX_LEVEL: int = 300

_DEFAULT_CROP: list[int] = [0, 0, 420, 420]
_DEFAULT_POPUP_RECTS: dict = {
    "nom":        [83,  70, 380,  91],
    "niveau":     [83,  94, 143, 108],
    "type":       [145, 94, 380, 108],
    "prix_moyen": [169, 115, 244, 128],
    "lots": [
        {"lot": [60, 250, 165, 272], "prix": [180, 250, 290, 272]},
        {"lot": [60, 282, 165, 312], "prix": [180, 282, 290, 312]},
        {"lot": [60, 322, 165, 352], "prix": [180, 322, 290, 352]},
        {"lot": [60, 362, 165, 383], "prix": [180, 362, 290, 383]},
    ],
}
_DEFAULT_EQUIP_PRICE_RECTS: list[list[int]] = [
    [131, 236, 283, 263],
    [131, 263, 283, 288],
]
_DICT_PATHS_FILE = Path(__file__).parent / "configs" / "dict_paths.json"
_NAME_DICT_READY: set[str] = set()


# ══════════════════════════════════════════════════════════════════
#  LECTURE D'IMAGE AVEC SUPPORT UNICODE
# ══════════════════════════════════════════════════════════════════

def read_image_unicode(filepath: str) -> Optional[np.ndarray]:
    """
    Charge une image OpenCV depuis un chemin pouvant contenir des
    caractères Unicode.

    cv2.imread() échoue silencieusement sur les chemins non-ASCII.
    Contournement via np.fromfile().
    """
    try:
        return cv2.imdecode(
            np.fromfile(filepath, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
    except Exception:
        return None


# ══════════════════════════════════════════════════════════════════
#  OCR PAR ZONE
# ══════════════════════════════════════════════════════════════════

def ocr_zone(
    image:   np.ndarray,
    rect:    tuple[int, int, int, int],
    config:  str = _TESSERACT_TEXT,
    scale:   int = OCR_SCALE,
    margin:  int = OCR_ZONE_MARGIN,
) -> str:
    """
    Extrait le texte d'une zone rectangulaire de l'image via zoom local.

    Prétraitement : zoom + inversion des couleurs (cv2.bitwise_not).
    L'inversion donne un fond blanc et du texte sombre, ce que Tesseract
    lit mieux que l'interface dorée/sombre de Dofus.
    """
    x1, y1, x2, y2 = rect
    h, w = image.shape[:2]

    y1c = max(0, y1 - margin)
    y2c = min(h, y2 + margin)
    x1c = max(0, x1 - margin)
    x2c = min(w, x2 + margin)

    crop = image[y1c:y2c, x1c:x2c]
    if crop.size == 0:
        return ""

    is_numeric = "tessedit_char_whitelist=0123456789" in config
    ch, cw     = crop.shape[:2]

    zoomed = cv2.resize(
        crop,
        (cw * scale, ch * scale),
        interpolation=cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA,
    )
    gray = cv2.cvtColor(zoomed, cv2.COLOR_BGR2GRAY)
    gray = cv2.bilateralFilter(gray, 5, 75, 75)
    gray = cv2.bitwise_not(gray)

    if is_numeric:
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4, 4))
        enhanced = clahe.apply(gray)
        _, processed = cv2.threshold(
            enhanced, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 1))
        processed = cv2.morphologyEx(processed, cv2.MORPH_CLOSE, kernel, iterations=1)
    else:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        normalized = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)
        processed  = cv2.adaptiveThreshold(
            normalized, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 51, 9,
        )
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 1))
        processed = cv2.morphologyEx(processed, cv2.MORPH_OPEN, kernel, iterations=1)

    return pytesseract.image_to_string(processed, config=config).strip()


def _build_zone_reader(
    image: np.ndarray,
    scale: int,
    margin: int = OCR_ZONE_MARGIN,
) -> Callable[[tuple[int, int, int, int], str], str]:
    """Retourne un lecteur OCR avec cache local par image/zone/config."""
    cache: dict[tuple[tuple[int, int, int, int], str, int], str] = {}

    def read(rect: tuple[int, int, int, int], config: str) -> str:
        key = (rect, config, margin)
        cached = cache.get(key)
        if cached is not None:
            return cached
        value = ocr_zone(image, rect, config=config, scale=scale, margin=margin)
        cache[key] = value
        return value

    return read


def ocr_zone_multi_scale(
    image:   np.ndarray,
    rect:    tuple[int, int, int, int],
    config:  str = _TESSERACT_NUM,
    scales:  tuple[int, ...] = (2, 3, 4),
    margin:  int = OCR_ZONE_MARGIN,
) -> str:
    """
    Extrait le texte d'une zone avec vote multi-échelle pour précision maximale.
    """
    is_numeric = "tessedit_char_whitelist=0123456789" in config
    results: list[str] = []

    for scale in scales:
        text = ocr_zone(image, rect, config=config, scale=scale, margin=margin)
        if text:
            results.append(text)

    if not results:
        return ""

    if is_numeric:
        values = [parse_first_integer(r) for r in results]
        valid_values = [v for v in values if v is not None]
        if valid_values:
            valid_values.sort()
            median = valid_values[len(valid_values) // 2]
            return str(median)
        return results[0]
    else:
        return max(results, key=len)


# ══════════════════════════════════════════════════════════════════
#  SNAP DE QUANTITÉ LOT
# ══════════════════════════════════════════════════════════════════

def _snap_lot_quantity(raw_value: Optional[int]) -> Optional[int]:
    """
    Mappe une quantité OCR vers la valeur de lot légale la plus proche.
    Les seules quantités légales en HDV sont {1, 10, 100, 1000}.
    """
    if raw_value is None or raw_value <= 0:
        return None

    closest   = min(VALID_LOTS, key=lambda v: abs(v - raw_value))
    tolerance = closest * 0.5

    if abs(raw_value - closest) <= tolerance:
        return closest

    return None


# ══════════════════════════════════════════════════════════════════
#  VALIDATION DU PRIX
# ══════════════════════════════════════════════════════════════════

def _validate_price(
    raw_value: Optional[int],
    *,
    allow_zero: bool = False,
) -> Optional[int]:
    """Valide qu'un prix extrait par OCR est dans la plage légale HDV."""
    if raw_value is None:
        return None
    if allow_zero and raw_value == 0:
        return 0
    if 0 < raw_value <= _MAX_PRICE:
        return raw_value
    return None


# ══════════════════════════════════════════════════════════════════
#  EXTRACTION DE CHAMPS COMMUNS
# ══════════════════════════════════════════════════════════════════

def extract_common_fields(
    image:       np.ndarray,
    popup_rects: dict,
    scale:       int = OCR_SCALE,
    reader:      Optional[Callable[[tuple[int, int, int, int], str], str]] = None,
) -> dict[str, Any]:
    """
    Extrait les champs communs aux ressources et équipements :
    nom, niveau, type, prix_moyen.
    """
    text_scale = max(1, scale - 1)
    num_scale  = scale

    text_reader = reader or _build_zone_reader(image, text_scale)
    num_reader  = text_reader if num_scale == text_scale else _build_zone_reader(image, num_scale)
    block_reader_alt = None if num_reader is text_reader else num_reader
    high_scale_reader = None if scale >= 4 else _build_zone_reader(image, scale + 1)

    def read_text(key: str) -> str:
        return text_reader(tuple(popup_rects[key]), _TESSERACT_TEXT)

    def read_block(key: str) -> str:
        return text_reader(tuple(popup_rects[key]), _TESSERACT_BLOCK)

    def read_num(key: str) -> str:
        return num_reader(tuple(popup_rects[key]), _TESSERACT_NUM)

    nom_raw        = read_text("nom")
    niveau_raw_txt = read_block("niveau")
    type_raw       = read_block("type")

    raw_prix_moyen = ocr_zone_multi_scale(
        image, tuple(popup_rects["prix_moyen"]), _TESSERACT_NUM,
        scales=(2, 3, 4) if scale <= 3 else (3, 4)
    )
    raw_prix_moyen_block = read_block("prix_moyen")

    name_candidates: list[str] = []
    for candidate in (
        clean_item_name(nom_raw),
        clean_item_name(read_block("nom")),
        clean_item_name(block_reader_alt(tuple(popup_rects["nom"]), _TESSERACT_BLOCK)) if block_reader_alt is not None else "",
        clean_item_name(block_reader_alt(tuple(popup_rects["nom"]), _TESSERACT_TEXT)) if block_reader_alt is not None else "",
    ):
        if candidate and candidate not in name_candidates:
            name_candidates.append(candidate)

    nom = max(name_candidates, key=len) if name_candidates else None

    niveau_raw = parse_integer(niveau_raw_txt)
    niveau     = niveau_raw if niveau_raw and 0 < niveau_raw < _MAX_LEVEL else None

    type_candidates: list[str] = []
    for candidate in (
        clean_type_text(type_raw),
        clean_type_text(read_text("type")),
        clean_type_text(block_reader_alt(tuple(popup_rects["type"]), _TESSERACT_BLOCK)) if block_reader_alt is not None else "",
        clean_type_text(block_reader_alt(tuple(popup_rects["type"]), _TESSERACT_TEXT)) if block_reader_alt is not None else "",
    ):
        if not candidate:
            continue
        corrected = correct_ocr_type(candidate)
        if corrected and corrected not in type_candidates:
            type_candidates.append(corrected)

    type_item = type_candidates[0] if type_candidates else None

    prix_moyen = _validate_price(parse_first_integer(raw_prix_moyen), allow_zero=True)
    if prix_moyen is None:
        prix_moyen = _validate_price(parse_first_integer(raw_prix_moyen_block), allow_zero=True)
    if high_scale_reader is not None:
        raw_prix_moyen_alt = high_scale_reader(tuple(popup_rects["prix_moyen"]), _TESSERACT_NUM)
        prix_moyen_alt = _validate_price(parse_first_integer(raw_prix_moyen_alt), allow_zero=True)
        if prix_moyen_alt is None:
            raw_prix_moyen_alt_block = high_scale_reader(tuple(popup_rects["prix_moyen"]), _TESSERACT_BLOCK)
            prix_moyen_alt = _validate_price(parse_first_integer(raw_prix_moyen_alt_block), allow_zero=True)
        if prix_moyen is not None and prix_moyen_alt is not None:
            if len(str(prix_moyen)) == len(str(prix_moyen_alt)) + 1 and str(prix_moyen).startswith(str(prix_moyen_alt)):
                prix_moyen = prix_moyen_alt

    if log.isEnabledFor(logging.DEBUG):
        log.debug(
            f"OCR brut — "
            f"nom={nom_raw!r} "
            f"niveau={niveau_raw_txt!r} "
            f"type={type_raw!r} "
            f"prix_moyen={raw_prix_moyen!r}"
        )

    return {
        "nom":        nom,
        "niveau":     niveau,
        "type":       type_item,
        "prix_moyen": prix_moyen,
    }


# ══════════════════════════════════════════════════════════════════
#  EXTRACTION RESSOURCES (+ lots ×1/×10/×100/×1000)
# ══════════════════════════════════════════════════════════════════

def extract_resource_fields(
    image:       np.ndarray,
    popup_rects: dict,
    scale:       int = OCR_SCALE,
) -> dict[str, Any]:
    """Extrait tous les champs d'une image ressource HDV (OCR complet)."""
    text_scale  = max(1, scale - 1)
    num_scale   = scale
    text_reader = _build_zone_reader(image, text_scale)
    num_reader  = text_reader if num_scale == text_scale else _build_zone_reader(image, num_scale)
    result      = extract_common_fields(image, popup_rects, scale, reader=text_reader)
    if not result.get("type") and result.get("nom"):
        inferred_type = infer_type_from_name_prefix(result["nom"])
        if inferred_type:
            result["type"] = inferred_type
    lots_config = popup_rects.get("lots", _DEFAULT_POPUP_RECTS["lots"])
    prices: dict[int, int] = {}

    for lot_row in lots_config:
        lot_text  = num_reader(tuple(lot_row["lot"]), _TESSERACT_NUM)
        prix_text = num_reader(tuple(lot_row["prix"]), _TESSERACT_NUM)
        log.debug(f"OCR lot brut — lot={lot_text!r} prix={prix_text!r}")
        quantite = _snap_lot_quantity(parse_integer(lot_text))
        prix     = _validate_price(parse_first_integer(prix_text))
        if quantite is not None and prix is not None:
            prices[quantite] = prix

    if 1 not in prices and len(lots_config) >= 2:
        lot0        = lots_config[0]
        lot1        = lots_config[1]
        row_spacing = lot1["lot"][1] - lot0["lot"][1]
        if row_spacing > 0:
            dy             = row_spacing
            proj_lot_rect  = (
                lot0["lot"][0],  lot0["lot"][1]  - dy,
                lot0["lot"][2],  lot0["lot"][3]  - dy,
            )
            proj_prix_rect = (
                lot0["prix"][0], lot0["prix"][1] - dy,
                lot0["prix"][2], lot0["prix"][3] - dy,
            )
            prix_proj = _validate_price(
                parse_first_integer(num_reader(proj_prix_rect, _TESSERACT_NUM))
            )
            if prix_proj is not None:
                prices[1] = prix_proj

    if not prices:
        for lot_qty, lot_row in zip([1, 10, 100, 1000], lots_config):
            prix = _validate_price(
                parse_first_integer(num_reader(tuple(lot_row["prix"]), _TESSERACT_NUM))
            )
            if prix is not None:
                prices[lot_qty] = prix

    result.update({
        "prix_1":    prices.get(1),
        "prix_10":   prices.get(10),
        "prix_100":  prices.get(100),
        "prix_1000": prices.get(1000),
    })
    result["prix_moyen"] = _refine_average_price(result.get("prix_moyen"), prices)
    return result


# ══════════════════════════════════════════════════════════════════
#  EXTRACTION ÉQUIPEMENTS (+ prix unique)
# ══════════════════════════════════════════════════════════════════

def extract_equipment_fields(
    image:             np.ndarray,
    popup_rects:       dict,
    equip_price_rects: list,
    scale:             int = OCR_SCALE,
) -> dict[str, Any]:
    """Extrait tous les champs d'une image équipement HDV (OCR complet)."""
    text_scale     = max(1, scale - 1)
    num_scale      = scale
    text_reader    = _build_zone_reader(image, text_scale)
    num_reader     = text_reader if num_scale == text_scale else _build_zone_reader(image, num_scale)
    result         = extract_common_fields(image, popup_rects, scale, reader=text_reader)
    result["prix"] = None

    for price_rect in equip_price_rects:
        raw_prix = num_reader(tuple(price_rect), _TESSERACT_NUM)
        log.debug(f"OCR équip prix brut — {raw_prix!r}")
        prix = _validate_price(parse_first_integer(raw_prix))
        if prix is None:
            raw_prix_block = num_reader(tuple(price_rect), _TESSERACT_BLOCK)
            log.debug(f"OCR équip prix bloc — {raw_prix_block!r}")
            prix = _validate_price(parse_first_integer(raw_prix_block))
        if prix is not None:
            result["prix"] = prix
            break

    return result


# ══════════════════════════════════════════════════════════════════
#  EXTRACTION PRIX UNIQUEMENT (cache hit — skip nom/niveau/type)
# ══════════════════════════════════════════════════════════════════

def extract_resource_prices_only(
    image:       np.ndarray,
    popup_rects: dict,
    scale:       int = OCR_SCALE,
) -> dict[str, Any]:
    """
    Extrait uniquement les prix d'une ressource (prix_moyen + lots).

    Utilisé quand le nom/type/niveau sont déjà connus via le cache hash.
    Évite d'exécuter Tesseract sur les zones textuelles (nom, niveau, type),
    qui représentent la majeure partie du temps d'OCR.

    Args:
        image:       Image BGR numpy complète.
        popup_rects: Dict des zones OCR (format brut JSON).
        scale:       Facteur de zoom Tesseract.

    Returns:
        Dict avec clés : prix_moyen, prix_1, prix_10, prix_100, prix_1000.
    """
    num_reader = _build_zone_reader(image, scale)

    # prix_moyen — multi-échelle pour précision maximale
    raw_prix_moyen = ocr_zone_multi_scale(
        image, tuple(popup_rects["prix_moyen"]), _TESSERACT_NUM,
        scales=(2, 3, 4) if scale <= 3 else (3, 4),
    )
    prix_moyen = _validate_price(parse_first_integer(raw_prix_moyen), allow_zero=True)

    # Lots
    lots_config = popup_rects.get("lots", _DEFAULT_POPUP_RECTS["lots"])
    prices: dict[int, int] = {}

    for lot_row in lots_config:
        lot_text  = num_reader(tuple(lot_row["lot"]),  _TESSERACT_NUM)
        prix_text = num_reader(tuple(lot_row["prix"]), _TESSERACT_NUM)
        quantite  = _snap_lot_quantity(parse_integer(lot_text))
        prix      = _validate_price(parse_first_integer(prix_text))
        if quantite is not None and prix is not None:
            prices[quantite] = prix

    # Lot ×1 manquant → zone projetée au-dessus
    if 1 not in prices and len(lots_config) >= 2:
        lot0        = lots_config[0]
        lot1        = lots_config[1]
        row_spacing = lot1["lot"][1] - lot0["lot"][1]
        if row_spacing > 0:
            dy             = row_spacing
            proj_prix_rect = (
                lot0["prix"][0], lot0["prix"][1] - dy,
                lot0["prix"][2], lot0["prix"][3] - dy,
            )
            prix_proj = _validate_price(
                parse_first_integer(num_reader(proj_prix_rect, _TESSERACT_NUM))
            )
            if prix_proj is not None:
                prices[1] = prix_proj

    return {
        "prix_moyen": _refine_average_price(prix_moyen, prices),
        "prix_1":     prices.get(1),
        "prix_10":    prices.get(10),
        "prix_100":   prices.get(100),
        "prix_1000":  prices.get(1000),
    }


def extract_equipment_price_only(
    image:             np.ndarray,
    popup_rects:       dict,
    equip_price_rects: list,
    scale:             int = OCR_SCALE,
) -> dict[str, Any]:
    """
    Extrait uniquement le prix d'un équipement (prix_moyen + prix).

    Utilisé quand le nom/type/niveau sont déjà connus via le cache hash.

    Args:
        image:             Image BGR numpy complète.
        popup_rects:       Dict des zones OCR (format brut JSON).
        equip_price_rects: Liste de tuples (x1,y1,x2,y2) pour le prix.
        scale:             Facteur de zoom Tesseract.

    Returns:
        Dict avec clés : prix_moyen, prix.
    """
    num_reader = _build_zone_reader(image, scale)

    raw_prix_moyen = ocr_zone_multi_scale(
        image, tuple(popup_rects["prix_moyen"]), _TESSERACT_NUM,
        scales=(2, 3, 4) if scale <= 3 else (3, 4),
    )
    prix_moyen = _validate_price(parse_first_integer(raw_prix_moyen), allow_zero=True)

    prix = None
    for price_rect in equip_price_rects:
        raw_prix = num_reader(tuple(price_rect), _TESSERACT_NUM)
        prix     = _validate_price(parse_first_integer(raw_prix))
        if prix is None:
            raw_prix_block = num_reader(tuple(price_rect), _TESSERACT_BLOCK)
            prix           = _validate_price(parse_first_integer(raw_prix_block))
        if prix is not None:
            break

    return {"prix_moyen": prix_moyen, "prix": prix}


# ══════════════════════════════════════════════════════════════════
#  HELPERS DE PARSING DE CONFIGURATION
# ══════════════════════════════════════════════════════════════════

def _parse_popup_rects_from_dict(config_dict: dict) -> dict:
    """Extrait et normalise les zones popup depuis un dict de configuration brut."""
    raw = config_dict.get("popup_rects", _DEFAULT_POPUP_RECTS)
    return {
        "nom":        tuple(raw["nom"]),
        "niveau":     tuple(raw["niveau"]),
        "type":       tuple(raw["type"]),
        "prix_moyen": tuple(raw["prix_moyen"]),
        "lots": [
            {"lot": tuple(r["lot"]), "prix": tuple(r["prix"])}
            for r in raw["lots"]
        ],
    }


def _parse_equip_price_rects_from_dict(config_dict: dict) -> list[tuple]:
    """Extrait les rectangles de prix équipement depuis un dict de config brut."""
    raw = config_dict.get("equip_price_rects", _DEFAULT_EQUIP_PRICE_RECTS)
    return [tuple(r) for r in raw]


def _validate_image_size(image: "np.ndarray", config_dict: dict) -> bool:
    """Vérifie que l'image a les dimensions attendues par la configuration."""
    crop       = config_dict.get("crop", _DEFAULT_CROP)
    expected_w = crop[2] - crop[0]
    expected_h = crop[3] - crop[1]
    actual_h, actual_w = image.shape[:2]
    return abs(actual_h - expected_h) <= 5 and abs(actual_w - expected_w) <= 5


def _score_common_fields(result: dict[str, Any]) -> int:
    return (
        (3 if result.get("nom") else 0) +
        (1 if result.get("niveau") else 0) +
        (2 if result.get("type") else 0) +
        (2 if result.get("prix_moyen") is not None else 0)
    )


def _score_resource_fields(result: dict[str, Any]) -> int:
    return _score_common_fields(result) + sum(
        1 for key in ("prix_1", "prix_10", "prix_100", "prix_1000")
        if result.get(key)
    )


def _score_equipment_fields(result: dict[str, Any]) -> int:
    return _score_common_fields(result) + (2 if result.get("prix") else 0)


def _refine_average_price(
    prix_moyen: Optional[int],
    prices: dict[int, int],
) -> Optional[int]:
    """Ajuste un prix moyen quand l'OCR a ajouté un chiffre final parasite."""
    if prix_moyen is None or not prices:
        return prix_moyen

    unit_prices = sorted(
        total_price / qty
        for qty, total_price in prices.items()
        if qty > 0 and total_price > 0
    )
    if not unit_prices:
        return prix_moyen

    median_unit = unit_prices[len(unit_prices) // 2]
    candidates = [prix_moyen]
    reduced = prix_moyen
    for _ in range(2):
        reduced //= 10
        if reduced > 0:
            candidates.append(reduced)

    def score(value: int) -> float:
        ratio = value / median_unit
        return ratio if ratio >= 1 else 1 / ratio

    best = min(candidates, key=score)
    if best != prix_moyen and score(prix_moyen) >= score(best) * 3:
        return best
    return prix_moyen


def _score_name_candidate(cleaned: str, raw: str) -> float:
    if not cleaned:
        return float("-inf")
    words = cleaned.split()
    score = 20.0
    score += len(words) * 4.0
    score += min(len(cleaned), 40) * 0.2
    score -= sum(raw.count(ch) for ch in "_[]{}|;=~") * 2.0
    if "'" in cleaned or "'" in cleaned:
        score += 1.5
    if len(words) == 1:
        score -= 6.0
    return score


def _extract_best_name(
    popup_rects: dict,
    text_reader: Callable[[tuple[int, int, int, int], str], str],
    block_reader: Callable[[tuple[int, int, int, int], str], str],
    block_reader_alt: Optional[Callable[[tuple[int, int, int, int], str], str]] = None,
    text_reader_alt: Optional[Callable[[tuple[int, int, int, int], str], str]] = None,
) -> Optional[str]:
    rect = tuple(popup_rects["nom"])
    candidates: list[tuple[str, str]] = [
        (text_reader(rect, _TESSERACT_TEXT), "text"),
        (block_reader(rect, _TESSERACT_BLOCK), "block"),
    ]
    if block_reader_alt is not None:
        candidates.append((block_reader_alt(rect, _TESSERACT_BLOCK), "block_alt"))
    if text_reader_alt is not None:
        candidates.append((text_reader_alt(rect, _TESSERACT_TEXT), "text_alt"))
        candidates.append((text_reader_alt(rect, _TESSERACT_BLOCK), "block_hi"))

    best_name: Optional[str] = None
    best_score = float("-inf")

    for raw, _label in candidates:
        cleaned = clean_item_name(raw)
        score = _score_name_candidate(cleaned, raw)
        if score > best_score:
            best_score = score
            best_name = cleaned or None

    return best_name


def _ensure_name_dictionary_loaded(mode: str) -> None:
    """Charge paresseusement le dictionnaire utile à la correction du nom."""
    if mode in _NAME_DICT_READY or not _DICT_PATHS_FILE.exists():
        return

    try:
        with _DICT_PATHS_FILE.open(encoding="utf-8") as fh:
            dict_paths = json.load(fh)
        dict_path = dict_paths.get(mode)
        if not dict_path:
            return
        load_item_dictionary(dict_path)
        build_search_index()
        _NAME_DICT_READY.add(mode)
    except Exception:
        return


def _should_attempt_name_dictionary_correction(name: str) -> bool:
    """N'active la correction fuzzy du nom que sur les cas ligatures probables."""
    lowered = name.lower()
    return any(
        token in lowered
        for token in ("œuf", "œil", "coeur", "cœur", " oeuf", " oeil", " coeur")
    )


# ══════════════════════════════════════════════════════════════════
#  FONCTIONS PUBLIQUES — NIVEAU MODULE (PICKLABLES)
# ══════════════════════════════════════════════════════════════════

def ocr_resource_image(
    image_path:  str,
    config_dict: dict,
) -> Optional[dict[str, Any]]:
    """
    Point d'entrée OCR pour une image de ressource HDV.

    Flux avec cache hash (v4) :
        1. Charger l'image
        2. Calculer compute_zone_hash() sur la zone nom
        3. Si hash dans config_dict["hash_cache"] :
               → extract_resource_prices_only() uniquement (x2–3 plus rapide)
               → fusionner avec les champs cachés (nom, type, niveau, id)
               → result["_from_cache"] = True  (pour _finalize)
        4. Sinon :
               → OCR complet extract_resource_fields()
               → result["nom_hash"] = hash  (persisté dans le JSON export)

    Args:
        image_path:  Chemin absolu vers l'image PNG nettoyée.
        config_dict: Dict de configuration brut incluant optionnellement
                     "hash_cache": {hash: {nom, type, niveau, id}}.

    Returns:
        Dict résultat, ou None si l'image est illisible ou de mauvaise taille.
    """
    image = read_image_unicode(image_path)
    if image is None:
        return None

    _ensure_name_dictionary_loaded("ressources")

    if not _validate_image_size(image, config_dict):
        return None

    popup_rects = _parse_popup_rects_from_dict(config_dict)
    scale       = int(config_dict.get("ocr_scale", OCR_SCALE))
    scale_fb    = max(1, scale - 1)

    # ── Vérification du cache de hash ──────────────────────────────
    nom_rect   = tuple(popup_rects["nom"])
    nom_hash   = compute_zone_hash(image, nom_rect)
    hash_cache = config_dict.get("hash_cache", {})

    if nom_hash and nom_hash in hash_cache:
        cached = hash_cache[nom_hash]
        log.debug(
            f"💾 Cache hit [{nom_hash}] → {cached.get('nom', '?')} "
            f"(OCR prix uniquement)"
        )
        try:
            prices = extract_resource_prices_only(image, popup_rects, scale)
        except Exception:
            try:
                prices = extract_resource_prices_only(image, popup_rects, scale_fb)
            except Exception:
                prices = {}

        result = {
            "nom":         cached["nom"],
            "type":        cached.get("type"),
            "niveau":      cached.get("niveau"),
            "id":          cached["id"],
            "nom_hash":    nom_hash,
            "_from_cache": True,   # Signale à _finalize de ne pas réinitialiser l'id
            "source":      os.path.basename(image_path),
            **prices,
        }
        return result

    # ── OCR complet ────────────────────────────────────────────────
    try:
        result = extract_resource_fields(image, popup_rects, scale)
    except Exception:
        result = None

    if result is None:
        try:
            result = extract_resource_fields(image, popup_rects, scale_fb)
        except Exception:
            return None
    elif scale_fb != scale and _score_resource_fields(result) < OCR_MIN_COMMON_SCORE:
        try:
            fallback = extract_resource_fields(image, popup_rects, scale_fb)
            if _score_resource_fields(fallback) > _score_resource_fields(result):
                result = fallback
        except Exception:
            pass

    result["id"]       = None
    result["nom_hash"] = nom_hash  # Sera persisté dans le JSON → cache sessions futures

    if result.get("nom"):
        should_correct = _should_attempt_name_dictionary_correction(result["nom"])
        if result.get("type") and result.get("niveau") is not None:
            should_correct = True
        if should_correct:
            result["nom"] = correct_ocr_name(
                result["nom"],
                raw_type=result.get("type") or "",
                raw_level=result.get("niveau"),
                threshold=0.83,
            )
    result["source"] = os.path.basename(image_path)
    return result


def ocr_equipment_image(
    image_path:  str,
    config_dict: dict,
) -> Optional[dict[str, Any]]:
    """
    Point d'entrée OCR pour une image d'équipement HDV.

    Même logique de cache hash que ocr_resource_image :
        cache hit  → extract_equipment_price_only()
        cache miss → OCR complet + stockage hash
    """
    image = read_image_unicode(image_path)
    if image is None:
        return None

    _ensure_name_dictionary_loaded("equipements")

    if not _validate_image_size(image, config_dict):
        return None

    popup_rects       = _parse_popup_rects_from_dict(config_dict)
    equip_price_rects = _parse_equip_price_rects_from_dict(config_dict)
    scale             = int(config_dict.get("ocr_scale", OCR_SCALE))
    scale_fb          = max(1, scale - 1)

    # ── Vérification du cache de hash ──────────────────────────────
    nom_rect   = tuple(popup_rects["nom"])
    nom_hash   = compute_zone_hash(image, nom_rect)
    hash_cache = config_dict.get("hash_cache", {})

    if nom_hash and nom_hash in hash_cache:
        cached = hash_cache[nom_hash]
        log.debug(
            f"💾 Cache hit [{nom_hash}] → {cached.get('nom', '?')} "
            f"(OCR prix uniquement)"
        )
        try:
            prices = extract_equipment_price_only(image, popup_rects, equip_price_rects, scale)
        except Exception:
            try:
                prices = extract_equipment_price_only(image, popup_rects, equip_price_rects, scale_fb)
            except Exception:
                prices = {}

        result = {
            "nom":         cached["nom"],
            "type":        cached.get("type"),
            "niveau":      cached.get("niveau"),
            "id":          cached["id"],
            "nom_hash":    nom_hash,
            "_from_cache": True,
            "source":      os.path.basename(image_path),
            **prices,
        }
        return result

    # ── OCR complet ────────────────────────────────────────────────
    try:
        result = extract_equipment_fields(image, popup_rects, equip_price_rects, scale)
    except Exception:
        result = None

    if result is None:
        try:
            result = extract_equipment_fields(image, popup_rects, equip_price_rects, scale_fb)
        except Exception:
            return None
    elif scale_fb != scale and _score_equipment_fields(result) < OCR_MIN_COMMON_SCORE:
        try:
            fallback = extract_equipment_fields(image, popup_rects, equip_price_rects, scale_fb)
            if _score_equipment_fields(fallback) > _score_equipment_fields(result):
                result = fallback
        except Exception:
            pass

    result["id"]       = None
    result["nom_hash"] = nom_hash

    if result.get("nom"):
        should_correct = _should_attempt_name_dictionary_correction(result["nom"])
        if result.get("type") and result.get("niveau") is not None:
            should_correct = True
        if should_correct:
            result["nom"] = correct_ocr_name(
                result["nom"],
                raw_type=result.get("type") or "",
                raw_level=result.get("niveau"),
                threshold=0.83,
            )
    result["source"] = os.path.basename(image_path)
    return result
