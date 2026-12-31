from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable


@dataclass(frozen=True)
class WERResult:
    substitutions: int
    deletions: int
    insertions: int
    reference_tokens: int
    hypothesis_tokens: int
    wer: float

    @property
    def edits(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    def to_dict(self) -> dict:
        data = asdict(self)
        data["edits"] = self.edits
        return data


def _prefer(candidate: tuple[int, int, int, int], best: tuple[int, int, int, int]):
    """Tie-break edit paths deterministically: fewer edits, then fewer insertions."""
    return (candidate[0], candidate[3], candidate[2], candidate[1]) < (
        best[0],
        best[3],
        best[2],
        best[1],
    )


def _rate(edits: int, reference_tokens: int) -> float:
    """Edits per reference word, or 1.0 for any edits when there are none."""
    if reference_tokens == 0:
        return 0.0 if edits == 0 else 1.0
    return edits / reference_tokens


def compute_wer(
    reference: str | Iterable[str], hypothesis: str | Iterable[str]
) -> WERResult:
    """Compute WER and edit operation counts.

    Args:
        reference: Reference text or pre-tokenized reference words.
        hypothesis: Hypothesis text or pre-tokenized hypothesis words.
    """
    ref_tokens = reference.split() if isinstance(reference, str) else list(reference)
    hyp_tokens = hypothesis.split() if isinstance(hypothesis, str) else list(hypothesis)

    n = len(ref_tokens)
    m = len(hyp_tokens)

    # Matching ends contribute no edits. Skip the quadratic work on those
    # spans, especially when scoring a long transcript character by character.
    shared = min(n, m)
    start = end = 0
    while start < shared and ref_tokens[start] == hyp_tokens[start]:
        start += 1
    while end < shared - start and ref_tokens[n - end - 1] == hyp_tokens[m - end - 1]:
        end += 1
    if start or end:
        ref_tokens = ref_tokens[start : n - end]
        hyp_tokens = hyp_tokens[start : m - end]

    # Each cell carries its edit counts, so the final score needs no traceback.
    previous = [(j, 0, 0, j) for j in range(len(hyp_tokens) + 1)]

    for i, ref_token in enumerate(ref_tokens, start=1):
        current = [(i, 0, i, 0)]
        for j, hyp_token in enumerate(hyp_tokens, start=1):
            if ref_token == hyp_token:
                best = previous[j - 1]
            else:
                cost, subs, dels, ins = previous[j - 1]
                best = (cost + 1, subs + 1, dels, ins)

            cost, subs, dels, ins = previous[j]
            deletion = (cost + 1, subs, dels + 1, ins)
            if _prefer(deletion, best):
                best = deletion

            cost, subs, dels, ins = current[j - 1]
            insertion = (cost + 1, subs, dels, ins + 1)
            if _prefer(insertion, best):
                best = insertion

            current.append(best)
        previous = current

    edits, substitutions, deletions, insertions = previous[-1]
    return WERResult(
        substitutions=substitutions,
        deletions=deletions,
        insertions=insertions,
        reference_tokens=n,
        hypothesis_tokens=m,
        wer=_rate(edits, n),
    )


def aggregate_wer(results: Iterable[WERResult]) -> dict:
    results = list(results)
    total_ref = sum(result.reference_tokens for result in results)
    total_subs = sum(result.substitutions for result in results)
    total_dels = sum(result.deletions for result in results)
    total_ins = sum(result.insertions for result in results)
    total_edits = total_subs + total_dels + total_ins
    wer_macro = sum(result.wer for result in results) / len(results) if results else 0.0

    return {
        "wer_micro": _rate(total_edits, total_ref),
        "wer_macro": wer_macro,
        "substitution_rate": _rate(total_subs, total_ref),
        "deletion_rate": _rate(total_dels, total_ref),
        "insertion_rate": _rate(total_ins, total_ref),
        "total_reference_tokens": total_ref,
        "total_hypothesis_tokens": sum(result.hypothesis_tokens for result in results),
        "total_substitutions": total_subs,
        "total_deletions": total_dels,
        "total_insertions": total_ins,
        "total_edits": total_edits,
    }
