import pytest

from mlx_audio.stt.eval.wer import aggregate_wer, compute_wer


def test_compute_wer_exact_match():
    result = compute_wer("hello world", "hello world")
    assert result.wer == 0.0
    assert result.edits == 0


def test_compute_wer_substitution():
    result = compute_wer("hello world", "hello there")
    assert result.substitutions == 1
    assert result.deletions == 0
    assert result.insertions == 0
    assert result.wer == 0.5


def test_compute_wer_deletion():
    result = compute_wer("hello world", "hello")
    assert result.deletions == 1
    assert result.wer == 0.5


def test_compute_wer_insertion():
    result = compute_wer("hello", "hello world")
    assert result.insertions == 1
    assert result.wer == 1.0


@pytest.mark.parametrize(
    "reference,hypothesis,counts",
    [
        ("", "", (0, 0, 0)),
        ("", "a b", (0, 0, 2)),
        ("a b", "", (0, 2, 0)),
        # Two substitutions tie with a deletion and an insertion.
        ("a b", "b a", (2, 0, 0)),
        ("x a b x", "x b a x", (2, 0, 0)),
        ("x x", "x x x", (0, 0, 1)),
    ],
)
def test_compute_wer_alignment_counts(reference, hypothesis, counts):
    result = compute_wer(reference, hypothesis)
    assert (result.substitutions, result.deletions, result.insertions) == counts
    assert result.reference_tokens == len(reference.split())
    assert result.hypothesis_tokens == len(hypothesis.split())


def test_aggregate_wer_reports_micro_and_macro():
    first = compute_wer("a b", "a")
    second = compute_wer("c", "x")
    aggregate = aggregate_wer([first, second])
    assert aggregate["wer_micro"] == 2 / 3
    assert aggregate["wer_macro"] == 0.75
    assert aggregate["total_reference_tokens"] == 3


@pytest.mark.parametrize(
    "pairs,wer_micro,insertion_rate",
    [
        ([("", "hello world"), ("", "")], 1.0, 1.0),
        ([("", ""), ("", "")], 0.0, 0.0),
        # The words of the other references are the denominator.
        ([("", "hello world"), ("a b c d", "a b c")], 3 / 4, 2 / 4),
    ],
)
def test_aggregate_wer_with_empty_references(pairs, wer_micro, insertion_rate):
    aggregate = aggregate_wer([compute_wer(*pair) for pair in pairs])
    assert aggregate["wer_micro"] == wer_micro
    assert aggregate["insertion_rate"] == insertion_rate
    assert aggregate["substitution_rate"] == 0.0
