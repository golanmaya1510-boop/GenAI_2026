"""Shared Hebrew Number Normalizer - the project's single numeric "judge".

Used by:
  Member 1  to check generated sentence pairs,
  Member 2  to validate Whisper transcripts of synthetic clips,
  Member 4  to score reference and model transcripts (NumER).

Usage
-----
    from numasr.normalizer import normalize, NORMALIZER_VERSION

    result = normalize("3 אלפים תושבים")
    result.values   # [3000]
    result.text     # "3000 תושבים"
    result.spans    # (NumberSpan(value=3000, surface="3 אלפים", ...),)

See docs/NORMALIZER_API.md for the full contract.
"""

from numasr.normalizer.core import (
    NORMALIZER_VERSION,
    NormalizationResult,
    NumberNormalizer,
    NumberSpan,
    extract_values,
    normalize,
)

__version__ = NORMALIZER_VERSION

__all__ = [
    "NORMALIZER_VERSION",
    "NormalizationResult",
    "NumberNormalizer",
    "NumberSpan",
    "extract_values",
    "normalize",
]
