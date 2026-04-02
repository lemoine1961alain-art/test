"""
pipeline.py — Pipeline de surveillance et traitement continu des images HDV
============================================================================
Responsabilité unique : orchestrer la boucle de surveillance d'un dossier,
le nettoyage des images capturées, leur OCR en parallèle, puis le matching
des résultats contre le dictionnaire de référence.

Optimisation v4 (hash cache) :
    Au démarrage, le pipeline charge le fichier de résultats JSON existant
    (via load_hash_cache()) et injecte le cache {hash→item} dans config_dict.
    Les workers OCR vérifient ce cache avant de lancer Tesseract :
        - cache hit  : OCR sur les zones prix uniquement (~40 % du temps)
        - cache miss : OCR complet + stockage du hash pour la prochaine fois

    Le flag "_from_cache" sur les résultats en cache empêche _finalize()
    de réinitialiser leur id avant run_multipass_matching().

Cycle de vie du pipeline :
    start()  → charge dict → charge cache hash → crée pool → lance thread
    _run_loop() → scan → clean (pool) → ocr (pool) → repeat
    stop()   → signal arrêt → attend fin → matching → on_stopped()
    cleanup()→ shutdown pool (sécurité atexit)
"""

from __future__ import annotations

import atexit
import logging
import os
import time
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from multiprocessing import cpu_count
from pathlib import Path
from typing import Any, Callable, Optional

from config import get_config_manager, CropConfig, save_dict_path, load_output_paths
from hash_cache import load_hash_cache
from image_processing import (
    clean_single_image,
    is_supported_image,
    is_temp_file,
)
from ocr_engine import ocr_resource_image, ocr_equipment_image
import matching as _matching_module
from matching import (
    load_item_dictionary,
    run_multipass_matching,
    deduplicate_results,
    build_search_index,
)

log = logging.getLogger("DofusHDV")

_FILE_STABILITY_DELAY: float = 0.15


# ══════════════════════════════════════════════════════════════════
#  PIPELINE CONTINU
# ══════════════════════════════════════════════════════════════════

class ContinuousPipeline:
    """
    Pipeline de traitement continu des captures HDV.

    Surveille un dossier source à intervalle régulier, nettoie les
    nouvelles images trouvées, les soumet à l'OCR en parallèle, puis
    réalise le matching fuzzy contre le dictionnaire de référence.

    Le pool de workers multiprocessing est maintenu en vie entre les
    batchs pour éviter le surcoût de fork répété.

    Le cache hash est chargé une seule fois au start() depuis le JSON
    de résultats existant et injecté dans config_dict (picklé vers les
    workers). Les items connus ne passent que par l'OCR des zones prix.
    """

    __slots__ = (
        "source_dir", "dict_path", "max_workers", "batch_size", "poll_interval", "mode",
        "on_image_ocr", "on_status", "on_stopped",
        "_stop_event", "_thread", "_pool",
        "_results", "_results_lock", "_seen",
        "_stats_cleaned", "_stats_ocr", "_stats_cache_hits", "_stats_duplicates",
        "_start_time",
        "_config_dict", "_crop",
        "_status_lock", "_last_status_update", "_status_debounce",
    )

    def __init__(
        self,
        source_dir:    str,
        dict_path:     str,
        max_workers:   int,
        batch_size:    int                          = 4,
        poll_interval: float                        = 0.1,
        mode:          str                          = "ressources",
        on_image_ocr:  Optional[Callable[[dict], None]]       = None,
        on_status:     Optional[Callable[[str], None]]        = None,
        on_stopped:    Optional[Callable[[list[dict]], None]] = None,
    ) -> None:
        self.source_dir    = source_dir
        self.dict_path     = dict_path
        self.max_workers   = max_workers
        self.batch_size    = batch_size
        self.poll_interval = poll_interval
        self.mode          = mode
        self.on_image_ocr  = on_image_ocr
        self.on_status     = on_status
        self.on_stopped    = on_stopped

        self._stop_event    = threading.Event()
        self._thread:  Optional[threading.Thread] = None
        self._pool:    Optional[ProcessPoolExecutor] = None

        self._results:       list[dict] = []
        self._results_lock   = threading.Lock()
        self._seen:          set[str]   = set()

        self._stats_cleaned:     int = 0
        self._stats_ocr:         int = 0
        self._stats_cache_hits:  int = 0  # items traités via cache hash
        self._stats_duplicates:  int = 0
        self._start_time: Optional[datetime] = None

        self._config_dict: dict = {}
        self._crop: CropConfig  = CropConfig()

        self._status_lock: threading.Lock = threading.Lock()
        self._last_status_update: float = 0.0
        self._status_debounce: float = 0.15

    # ── Propriétés publiques ───────────────────────────────────────

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    @property
    def results(self) -> list[dict]:
        with self._results_lock:
            return list(self._results)

    @property
    def stats(self) -> dict[str, Any]:
        elapsed = (
            (datetime.now() - self._start_time).total_seconds()
            if self._start_time else 0.0
        )
        return {
            "cleaned":    self._stats_cleaned,
            "ocr":        self._stats_ocr,
            "cache_hits": self._stats_cache_hits,
            "duplicates": self._stats_duplicates,
            "elapsed":    elapsed,
        }

    @property
    def mode_label(self) -> str:
        return "Ressources" if self.mode == "ressources" else "Équipements"

    def _update_status(self, message: str) -> None:
        if not self.on_status:
            return
        with self._status_lock:
            now = time.monotonic()
            if now - self._last_status_update >= self._status_debounce:
                self._last_status_update = now
                self.on_status(message)

    # ── Cycle de vie ───────────────────────────────────────────────

    def start(self) -> None:
        """
        Démarre le pipeline :
            1. Réinitialise l'état interne
            2. Charge le dictionnaire de matching
            3. Charge le cache hash depuis le JSON de résultats existant
            4. Crée le pool de workers persistant
            5. Lance le thread de surveillance en arrière-plan
        """
        if self.is_running:
            return

        self._stop_event.clear()
        with self._results_lock:
            self._results.clear()
        self._seen.clear()
        self._stats_cleaned    = 0
        self._stats_ocr        = 0
        self._stats_cache_hits = 0
        self._stats_duplicates = 0
        self._start_time       = datetime.now()

        # Configuration (dict brut — picklable par les workers)
        self._config_dict = get_config_manager().load_raw()
        processing_cfg = self._config_dict.get("processing", {})
        self._config_dict["ocr_scale"] = int(
            processing_cfg.get("ocr_scale", self._config_dict.get("ocr_scale", 3))
        )
        crop_list  = self._config_dict.get("crop", [0, 0, 420, 420])
        self._crop = CropConfig.from_list(crop_list)

        # Chargement du dictionnaire de matching
        dict_resolved = Path(self.dict_path).resolve() if self.dict_path else None
        if not dict_resolved:
            log.warning("📚 Aucun chemin de dictionnaire fourni — matching désactivé")
        elif not dict_resolved.exists():
            log.warning(f"📚 Dictionnaire introuvable : '{dict_resolved}' — matching désactivé")
        else:
            try:
                count = load_item_dictionary(str(dict_resolved))
                build_search_index()
                log.info(f"📚 Dictionnaire OK : {count} items chargés depuis {dict_resolved}")
                save_dict_path(self.mode, str(dict_resolved))
            except Exception as exc:
                log.error(f"📚 Erreur chargement dictionnaire : {exc}")

        # ── Chargement du cache hash ────────────────────────────────
        # Lit le JSON de résultats existant et construit {hash→item}.
        # Injecté dans config_dict → picklé vers les workers OCR.
        # Les items connus évitent l'OCR des zones textuelles (nom/type/niveau).
        output_paths = load_output_paths()
        output_path  = output_paths.get(self.mode, "")
        hash_cache   = load_hash_cache(output_path)
        self._config_dict["hash_cache"] = hash_cache

        # Création du pool persistant
        effective_workers = min(self.max_workers, cpu_count())
        self._pool = ProcessPoolExecutor(max_workers=effective_workers)
        atexit.register(self._shutdown_pool)

        self._thread = threading.Thread(
            target=self._run_loop, daemon=True, name=f"Pipeline-{self.mode}"
        )
        self._thread.start()

    def stop(self) -> None:
        if not self.is_running:
            return
        log.info(f"⏹ [{self.mode_label}] Arrêt demandé…")
        if self.on_status:
            self.on_status("Arrêt + matching…")
        self._stop_event.set()

    def cleanup(self) -> None:
        self._shutdown_pool()

    def _shutdown_pool(self) -> None:
        if self._pool is not None:
            try:
                self._pool.shutdown(wait=False, cancel_futures=True)
            except Exception:
                pass
            finally:
                self._pool = None

    # ── Boucle principale ──────────────────────────────────────────

    def _run_loop(self) -> None:
        log.info(f"🚀 [{self.mode_label}] Surveillance de {self.source_dir}")
        self._update_status(f"🔄 [{self.mode_label}]")

        while not self._stop_event.is_set():
            new_files = self._scan_for_new_files()

            if new_files:
                log.info(f"📥 [{self.mode_label}] {len(new_files)} nouvelle(s) image(s)")
                batches = self._chunk_paths(new_files)

                for index, batch in enumerate(batches, start=1):
                    if self._stop_event.is_set():
                        break

                    self._update_status(f"🔄 [{self.mode_label}] lot {index}/{len(batches)}")
                    cleaned_paths = self._clean_images(batch)

                    if cleaned_paths and not self._stop_event.is_set():
                        self._run_ocr(cleaned_paths)

                self._update_status(f"🔄 [{self.mode_label}] {self._stats_ocr}")
            else:
                self._update_status(f"👁 [{self.mode_label}] {self._stats_ocr}")

            self._stop_event.wait(timeout=self.poll_interval)

        self._finalize()

    # ── Scan du dossier ────────────────────────────────────────────

    def _scan_for_new_files(self) -> list[str]:
        try:
            candidates: list[tuple[str, int]] = []
            for entry in os.scandir(self.source_dir):
                if not entry.is_file():
                    continue
                if not is_supported_image(entry.name):
                    continue
                if is_temp_file(entry.name):
                    continue
                if entry.path in self._seen:
                    continue
                try:
                    size = entry.stat().st_size
                    if size > 0:
                        candidates.append((entry.path, size))
                except OSError:
                    continue
        except OSError:
            return []

        if not candidates:
            return []

        time.sleep(_FILE_STABILITY_DELAY)

        stable_files = []
        for path, original_size in candidates:
            try:
                if os.path.getsize(path) == original_size:
                    stable_files.append(path)
            except OSError:
                continue

        return stable_files

    def _chunk_paths(self, paths: list[str]) -> list[list[str]]:
        batch_size = max(1, int(self.batch_size))
        return [paths[i:i + batch_size] for i in range(0, len(paths), batch_size)]

    # ── Nettoyage ──────────────────────────────────────────────────

    def _clean_images(self, file_paths: list[str]) -> list[str]:
        if self._pool is None:
            return []

        cleaned_paths: list[str] = []

        futures = {
            self._pool.submit(clean_single_image, fp, self.source_dir, self._crop): fp
            for fp in file_paths
        }

        for future in as_completed(futures):
            source_path = futures[future]

            if self._stop_event.is_set():
                for pending in futures:
                    pending.cancel()
                break

            self._seen.add(source_path)

            try:
                success, message, destination = future.result()
                if success:
                    self._stats_cleaned += 1
                    cleaned_paths.append(destination)
                    log.info(f"🧹 {message}")
                else:
                    log.warning(f"🧹 {message}")
            except Exception as exc:
                log.error(f"🧹 Erreur nettoyage {os.path.basename(source_path)}: {exc}")

        return cleaned_paths

    # ── OCR ────────────────────────────────────────────────────────

    def _run_ocr(self, image_paths: list[str]) -> None:
        if self._pool is None:
            return

        ocr_function = (
            ocr_resource_image
            if self.mode == "ressources"
            else ocr_equipment_image
        )
        config_dict = self._config_dict

        futures = {
            self._pool.submit(ocr_function, path, config_dict): path
            for path in image_paths
        }

        for future in as_completed(futures):
            image_path = futures[future]

            if self._stop_event.is_set():
                for pending in futures:
                    pending.cancel()
                break

            try:
                result = future.result()

                if result is not None:
                    self._stats_ocr += 1

                    # Compter les hits cache pour les stats
                    if result.get("_from_cache"):
                        self._stats_cache_hits += 1

                    with self._results_lock:
                        self._results.append(result)

                    cache_indicator = "💾" if result.get("_from_cache") else "🔍"
                    log.info(
                        f"{cache_indicator} [{self._stats_ocr}] {result['source']} "
                        f"→ {result.get('nom', '?')}"
                    )

                    if self.on_image_ocr:
                        self.on_image_ocr(result)
                else:
                    log.warning(
                        f"🔍 {os.path.basename(image_path)} ignorée "
                        f"(OCR vide ou taille invalide)"
                    )

            except Exception as exc:
                log.error(f"🔍 Erreur OCR {os.path.basename(image_path)}: {exc}")

    # ── Finalisation ───────────────────────────────────────────────

    def _finalize(self) -> None:
        """
        Exécute le matching final après arrêt du pipeline.

        Étapes :
            1. Dédoublonnage des résultats
            2. Préservation des ids pour les résultats issus du cache hash
               (flag "_from_cache" — ne pas réinitialiser leur id à None)
            3. Matching fuzzy multi-passes pour les items non matchés
            4. Nettoyage du flag "_from_cache" (ne doit pas être exporté)
            5. Fermeture du pool
            6. Appel du callback on_stopped()
        """
        label = self.mode_label

        self._update_status(f"🔄 [{label}] Dédoublonnage + Matching…")

        with self._results_lock:
            results = list(self._results)

        # Dédoublonnage
        count_before           = len(results)
        results                = deduplicate_results(results)
        self._stats_duplicates = count_before - len(results)

        # Matching fuzzy
        item_count = len(_matching_module._item_list)
        if item_count == 0:
            log.warning(f"📚 [{label}] Dictionnaire vide — matching ignoré")
        elif not results:
            log.info(f"📚 [{label}] Aucun résultat à matcher")
        else:
            results.sort(key=lambda r: r.get("source", ""))

            # Réinitialiser l'id SAUF pour les items issus du cache hash.
            # Leur id a été établi lors d'une session précédente — pas besoin
            # de re-matcher. Les passer à None les ferait matcher à nouveau,
            # potentiellement avec un résultat différent (et faux).
            from_cache_count = 0
            for result in results:
                if result.get("_from_cache"):
                    from_cache_count += 1
                else:
                    result["id"] = None

            if from_cache_count:
                log.info(
                    f"💾 [{label}] {from_cache_count} item(s) issus du cache — "
                    f"id préservé, matching ignoré pour eux"
                )

            run_multipass_matching(results)

        # Nettoyer le flag interne avant export
        for result in results:
            result.pop("_from_cache", None)

        with self._results_lock:
            self._results = results

        self._shutdown_pool()

        elapsed = (
            (datetime.now() - self._start_time).total_seconds()
            if self._start_time else 0.0
        )
        cache_ratio = (
            f" | 💾{self._stats_cache_hits}/{self._stats_ocr} cache"
            if self._stats_ocr > 0 else ""
        )
        log.info(
            f"✅ [{label}] {elapsed:.1f}s — "
            f"{self._stats_cleaned}🧹 "
            f"{self._stats_duplicates}🔄 "
            f"{len(results)}🔍"
            f"{cache_ratio}"
        )

        if self.on_stopped:
            self.on_stopped(results)
