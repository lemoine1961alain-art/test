from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class AppUIState:
    active_mode: str | None
    pipeline_running: bool
    capture_active: bool
    capture_available: bool
    has_results: bool
    has_selection: bool
    debug_enabled: bool
    cleaned_count: int = 0
    ocr_count: int = 0
    cache_hits: int = 0
    duplicates: int = 0
    result_count: int = 0
    selection_count: int = 0


def build_action_flags(state: AppUIState) -> dict[str, bool]:
    running = state.pipeline_running
    return {
        "can_start_ressources": not running,
        "can_start_equipements": not running,
        "can_stop": running,
        "can_capture": state.capture_available and not running,
        "can_rerun": state.has_results and not running,
        "can_export": state.has_results and not running,
        "can_delete_selection": state.has_selection and not running,
    }


def resolve_ui_mode(
    active_mode: str | None,
    preferred_mode: str | None,
    notebook_index: int | None,
) -> str | None:
    if active_mode:
        return active_mode
    if notebook_index == 0:
        return "ressources"
    if notebook_index == 1:
        return "equipements"
    if preferred_mode in {"ressources", "equipements"}:
        return preferred_mode
    return None


def build_status_summary(state: AppUIState) -> str:
    mode = state.active_mode or "ready"
    if state.pipeline_running:
        status = "capture active" if state.capture_active else "pipeline active"
    elif not state.capture_available:
        status = "capture unavailable"
    else:
        status = "ready"

    parts = [mode, status]

    if state.pipeline_running or state.ocr_count or state.cache_hits or state.cleaned_count or state.duplicates:
        parts.extend(
            [
                f"OCR {state.ocr_count}",
                f"cache {state.cache_hits}",
                f"nettoyage {state.cleaned_count}",
                f"doublons {state.duplicates}",
            ]
        )

    if state.result_count:
        parts.append(f"résultats {state.result_count}")
    if state.selection_count:
        parts.append(f"selection {state.selection_count}")
    if state.debug_enabled:
        parts.append("debug")
    return " | ".join(parts)


def format_pipeline_stats(
    *,
    cleaned: int,
    ocr: int,
    cache_hits: int,
    duplicates: int,
    elapsed_seconds: int,
) -> str:
    minutes, seconds = divmod(int(elapsed_seconds), 60)
    parts = [
        f"Net {cleaned}",
        f"OCR {ocr}",
    ]
    if cache_hits > 0:
        parts.append(f"Cache {cache_hits}")
    parts.append(f"Doublons {duplicates}")
    parts.append(f"{minutes:02d}:{seconds:02d}")
    return " | ".join(parts)


def format_pipeline_summary(*, result_count: int, duplicates: int, cache_hits: int) -> str:
    parts = [f"{result_count} items", f"{duplicates} doublon(s)"]
    if cache_hits > 0:
        parts.append(f"cache {cache_hits}")
    return " | ".join(parts)


def format_capture_status(kind: str, *, count: int = 0, delay: float | None = None) -> str:
    if kind == "active":
        delay_text = f"{delay:.1f}s" if delay is not None else "?"
        return f"Capture active | clic+{delay_text}"
    if kind == "stopped":
        return f"Capture stoppée | {count} captures"
    if kind == "unavailable":
        return "Capture indisponible"
    return "Capture prête"
