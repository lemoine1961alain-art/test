"""
hash_cache.py — Cache de hash pour l'identification rapide des items HDV
=========================================================================
Responsabilité unique : calculer le hash d'une zone image et charger
le cache des items déjà identifiés depuis le fichier de résultats JSON.

Principe :
    1re session  : OCR complet → hash stocké dans result["nom_hash"]
                   export JSON → {nom_hash, nom, type, niveau, id, prix...}
    Sessions suivantes : hash calculé sur zone nom → lookup dans le cache
                   cache hit  → OCR sur prix uniquement (x5–10 plus rapide)
                   cache miss → OCR complet → hash mis en cache

Calcul du hash :
    MD5 sur les pixels bruts (BGR numpy) de la zone nom.
    Indépendant du scale OCR — même capture = même hash.
    16 caractères hexadécimaux (64 bits d'entropie — collision négligeable).

Contenu du cache en mémoire :
    {
        "a3f2b1c4d5e6f7a8": {
            "nom":    "Poil de Corbac",
            "type":   "Poil",
            "niveau": 0,
            "id":     12345
        },
        ...
    }

Sécurité :
    Seuls les items avec id != None (matching effectué lors d'une session
    précédente) sont placés dans le cache. Un item non matché n'est jamais
    réutilisé sans re-vérification.

    Le flag interne "_from_cache" est ajouté aux résultats issus du cache
    pour que pipeline._finalize() et _rerun_ocr() préservent leur id sans
    le réinitialiser avant run_multipass_matching(). Il est supprimé avant
    l'export JSON.
"""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("DofusHDV")


def compute_zone_hash(
    image: np.ndarray,
    rect:  tuple[int, int, int, int],
) -> str:
    """
    Calcule un hash MD5 court des pixels bruts d'une zone rectangulaire.

    Le hash porte sur les pixels BRUTS (avant tout prétraitement OCR),
    ce qui le rend indépendant du facteur de zoom/scale configuré.
    Deux captures du même contenu à la même position produisent
    systématiquement le même hash.

    Args:
        image: Tableau numpy BGR complet (image capturée après crop mss).
        rect:  Zone cible (x1, y1, x2, y2) en coordonnées image.

    Returns:
        Hash MD5 hexadécimal de 16 caractères, ou "" si la zone est vide
        ou hors limites.
    """
    x1, y1, x2, y2 = rect
    h, w            = image.shape[:2]
    x1c, y1c        = max(0, x1), max(0, y1)
    x2c, y2c        = min(w, x2), min(h, y2)
    zone            = image[y1c:y2c, x1c:x2c]

    if zone.size == 0:
        return ""

    return hashlib.md5(zone.tobytes()).hexdigest()[:16]


def load_hash_cache(output_path: str) -> dict[str, dict]:
    """
    Construit le cache hash→item depuis un fichier de résultats JSON existant.

    Seuls les items complètement identifiés sont inclus :
        - champ "nom_hash" présent et non vide
        - champ "nom" non vide
        - champ "id" != None  (matching fuzzy effectué lors d'une session précédente)

    Les items sans id (non matchés) sont volontairement exclus : leur
    nom OCR n'a pas encore été vérifié contre le dictionnaire Dofus,
    les réutiliser sans re-vérification introduirait des faux positifs.

    Args:
        output_path: Chemin vers le fichier JSON de résultats (peut être vide
                     ou pointer vers un fichier inexistant — retourne {} dans
                     ce cas sans lever d'exception).

    Returns:
        Dict {nom_hash: {nom, type, niveau, id}} prêt à injecter dans
        config_dict sous la clé "hash_cache".
        Retourne {} si le fichier est absent, illisible ou ne contient
        aucun item éligible.
    """
    cache: dict[str, dict] = {}

    if not output_path:
        return cache

    path = Path(output_path)
    if not path.exists():
        return cache

    try:
        with path.open(encoding="utf-8") as fh:
            results = json.load(fh)

        if not isinstance(results, list):
            log.warning(f"💾 Cache hash : {path.name} n'est pas une liste JSON — ignoré")
            return cache

        for item in results:
            nom_hash = item.get("nom_hash")
            if not nom_hash:
                continue

            # Ne mettre en cache que les items avec id connu (post-matching)
            if not item.get("nom") or item.get("id") is None:
                continue

            cache[nom_hash] = {
                "nom":    item["nom"],
                "type":   item.get("type"),
                "niveau": item.get("niveau"),
                "id":     item["id"],
            }

        if cache:
            log.info(
                f"💾 Cache hash — {len(cache)} items connus "
                f"chargés depuis {path.name}"
            )
        else:
            log.debug(
                f"💾 Cache hash — aucun item éligible dans {path.name} "
                "(première session ou items non matchés)"
            )

    except Exception as exc:
        log.warning(f"💾 Erreur lecture cache hash ({output_path}) : {exc}")

    return cache
