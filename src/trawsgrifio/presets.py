"""Named model presets. --model overrides the model of any preset."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Preset:
    model: str
    language: str | None  # None: detect, then route with filters.pick_language


PRESETS = {
    # Bangor University's Techiaith fine-tune, chosen for the archive after an A/B review (2026-11-20).
    "cy": Preset("techiaith/whisper-large-ft-cy-en-ct2", "cy"),
    "es": Preset("large-v3-turbo", "es"),
    "auto": Preset("large-v3-turbo", None),
}
DETECT_MODEL = "large-v3-turbo"
