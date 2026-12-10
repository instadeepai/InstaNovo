from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Final

# CLI constants

# The packaged configs, as absolute paths so that the current directory doesn't change which configs they name.
DEFAULT_TRAIN_CONFIG_PATH = str(Path(__file__).resolve().parent / "configs")
DEFAULT_INFERENCE_CONFIG_PATH = str(Path(__file__).resolve().parent / "configs" / "inference")
# The latest released version's inference config (inference/v<version>.yaml).
DEFAULT_INFERENCE_CONFIG_NAME = "v1.3.0"

# Logging

USE_RICH_HANDLER = True
LOGGING_SHOW_PATH = False
LOGGING_SHOW_TIME = True

# Constants

H2O_MASS = 18.0106
CARBON_MASS_DELTA = 1.00335
PROTON_MASS_AMU = 1.007276
MASS_SCALE = 10000
MAX_MASS = 4000.0

MAX_SEQUENCE_LENGTH = 200


class PrecursorDimension(Enum):
    """Names corresponding to indices in the precursor tensor."""

    PRECURSOR_MASS = 0
    PRECURSOR_CHARGE = 1
    PRECURSOR_MZ = 2


class SpecialTokens(Enum):
    """Special tokens used by the ResidueSet and model."""

    PAD_TOKEN = "[PAD]"  # Padding token
    EOS_TOKEN = "[EOS]"  # End of sequence
    SOS_TOKEN = "[SOS]"  # Start of sequence


# InstaNovo+'s refinement schedule, in steps of a 20-step model. `DiffusionDecoder` scales it to the model's
# `time_steps`, so a model with another step count starts refinement at the same share of its noise schedule.
DIFFUSION_SCHEDULE_STEPS = 20
DIFFUSION_START_STEP = 15
DIFFUSION_EVAL_STEPS = (3, 8, 13, 18)


# Data handler constants

ANNOTATED_COLUMN = "sequence"

ANNOTATION_ERROR = "Attempting to load annotated dataset, but some or all sequence annotations are missing."

# Text that tools write for a missing value when they convert it to a string, e.g. pandas
# `astype(str)` turns None into "None", NaN into "nan" and pd.NA into "<NA>".
MISSING_ANNOTATION_PLACEHOLDERS = ("None", "nan", "NaN", "<NA>", "null")

LEGACY_PTM_TO_UNIMOD: dict[str, str] = {
    "M(ox)": "M[UNIMOD:35]",
    "S(p)": "S[UNIMOD:21]",
    "T(p)": "T[UNIMOD:21]",
    "Y(p)": "Y[UNIMOD:21]",
    "Q(+0.98)": "Q[UNIMOD:7]",
    "N(+0.98)": "N[UNIMOD:7]",
    "M(+15.99)": "M[UNIMOD:35]",
    "C(+57.02)": "C[UNIMOD:4]",
    "S(+79.97)": "S[UNIMOD:21]",
    "T(+79.97)": "T[UNIMOD:21]",
    "Y(+79.97)": "Y[UNIMOD:21]",
    "Q(+.98)": "Q[UNIMOD:7]",
    "N(+.98)": "N[UNIMOD:7]",
    "(+42.01)": "[UNIMOD:1]",
    "(+43.01)": "[UNIMOD:5]",
    "(-17.03)": "[UNIMOD:385]",
}

# Model config keys that older checkpoints store under a previous name, mapped to the current names.
# InstaNovo+'s `layers` maps to both of its depths: a checkpoint without `encoder_layers` used it for both.
LEGACY_MODEL_CONFIG_KEYS: dict[str, tuple[str, ...]] = {
    "precursor_mass_tol": ("precursor_tolerance_ppm",),
    "remove_precursor_tol": ("remove_precursor_tol_da",),
    "dim": ("dim_model",),
    "nheads": ("n_head",),
    "layers": ("decoder_layers", "encoder_layers"),
}

# Required output columns
PREDICTION_COLUMNS = [
    "prediction_id",
    "predictions",
    "targets",
    "prediction_log_probability",
    "prediction_token_log_probabilities",
    "group",
]

REFINEMENT_COLUMN: Final = "input_predictions"
REFINEMENT_PROBABILITY_COLUMN: Final = "input_log_probabilities"
