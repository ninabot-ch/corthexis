"""Cosine thresholds of the review and of ``memory_write``, per embedding model.

A cosine threshold only means something for the model that produced the vectors. The
defaults (0.86 duplicate, 0.72 contradiction floor) were set on EmbeddingGemma / MiniLM,
whose cosines spread over the whole range. The multilingual e5 models pack every pair of
texts between ~0.75 and ~0.99: with the defaults, every note "duplicates" every other.

Measured 2026-12-08 on a real 867-note agent memory (9 313 passages), multilingual-e5-small:
  * note centroids, 375 411 pairs: median 0.90, p99 0.948, p99.9 0.971; 13 pairs >= 0.985
    (EmbeddingGemma on the same corpus: 7 pairs >= 0.86) -> review duplicate 0.985;
  * contradictions: a planted one (a short note contradicting a long hub) sat at 0.92-0.94
    from the notes it contradicts — below the median best neighbour — so the floor is low
    (0.88) and the k nearest neighbours of each note (contradict_k) bound the pairs: 5 628
    pairs, 3 640 candidates on that memory, walked down by the judge budget;
  * memory_write, 60 notes re-submitted with half their body: the note itself scores
    0.956-0.995 (p10 0.971), the best OTHER note 0.894-0.96 (p90 0.952) -> refuse >= 0.955.
multilingual-e5-large: NOT measured; it packs its cosines like e5-small, so it gets the same
values until a bench says otherwise. ``CORTHEXIS_REVIEW_DUP_COSINE``,
``CORTHEXIS_REVIEW_CONTRADICT_LOW`` and ``CORTHEXIS_WRITE_DUP_COSINE`` always win.
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import env


@dataclass(frozen=True)
class Cosines:
    review_dup: float = 0.86
    contradict_low: float = 0.72
    write_dup: float = 0.86


E5 = Cosines(review_dup=0.985, contradict_low=0.88, write_dup=0.955)
# model name fragment (lower case) -> thresholds; first match wins
MODEL_COSINES = (
    ("multilingual-e5-small", E5),
    ("multilingual-e5-large", E5),    # not measured, see above
)


def model_name() -> str:
    """The in-process embedding model this install uses ('' for a model server)."""
    return (env("LOCAL_MODEL") or env("LEGACY_MODEL") or env("EMBED_MODEL") or "").lower()


def cosines(model: str | None = None) -> Cosines:
    m = (model if model is not None else model_name()).lower()
    for key, c in MODEL_COSINES:
        if key in m:
            return c
    return Cosines()
