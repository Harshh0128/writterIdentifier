import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DATA_DIR = Path(os.environ.get("HANDWRITING_DATA_DIR", ROOT / "data"))
DATASET_DIR = Path(os.environ.get("HANDWRITING_DATASET_DIR", ROOT / "datasets"))
MODEL_DIR = DATA_DIR / "models" / "indra-ocr"
MAX_UPLOAD_MB = 100
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024
UPLOAD_COMPRESSION_MB = 10
UPLOAD_COMPRESSION_BYTES = UPLOAD_COMPRESSION_MB * 1024 * 1024
MAX_IMAGE_PIXELS = 25_000_000
MAX_IMAGE_SIDE = 10_000
MAX_PAGE_SIDE = 2200
LEGACY_MODEL_VERSION = "style-1+indra-1.2.0"
PREVIOUS_MODEL_VERSIONS = (LEGACY_MODEL_VERSION, "style-2+indra-1.2.0", "style-3+indra-1.2.0", "style-4+indra-1.2.0",
                           "style-5+indra-1.2.0", "style-6+indra-1.2.0")
MODEL_VERSION = "style-7+indra-1.2.0"
STYLE_VECTOR_SIZE = 32
MIN_WRITER_SIMILARITY = 0.80


@dataclass(frozen=True)
class MatchSettings:
    min_score: float = MIN_WRITER_SIMILARITY
    min_margin: float = 0.07
    min_regions: int = 3
    unscripted_penalty: float = 0.06
    style_model: tuple[float, ...] = ()
    min_digit_score: float = 0.82
    min_digit_margin: float = 0.045

    def __post_init__(self):
        for value in (self.min_score, self.min_margin, self.unscripted_penalty, self.min_digit_score, self.min_digit_margin):
            if not 0 <= value <= 1:
                raise ValueError("Matching scores and margins must be between 0 and 1.")
        if not isinstance(self.min_regions, int) or self.min_regions < 2:
            raise ValueError("Matching requires at least two comparable regions.")
        if self.style_model and (
            len(self.style_model) != STYLE_VECTOR_SIZE + 2
            or any(not math.isfinite(value) for value in self.style_model)
            or any(weight > 0 for weight in self.style_model[:-1])
            or abs(self.style_model[-1]) > 100
        ):
            raise ValueError("Invalid fitted writer style model.")
        object.__setattr__(self, "style_model", tuple(self.style_model))


def load_match_settings() -> MatchSettings:
    path = Path(os.environ.get("HANDWRITING_MATCH_CONFIG", ROOT / "matching.json"))
    return MatchSettings(**json.loads(path.read_text(encoding="utf-8")))
