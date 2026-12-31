from dataclasses import dataclass
from typing import List


@dataclass
class STTOutput:
    text: str
    segments: List[dict] = None
    language: str = None
    prompt_tokens: int = 0
    generation_tokens: int = 0
    total_tokens: int = 0
    prompt_tps: float = 0.0
    generation_tps: float = 0.0
    total_time: float = 0.0
    # word timestamps that could not be timed (cohere v2 alignment); None-safe for
    # every other model
    unaligned_words: list = None
    alignment_error: str = None
