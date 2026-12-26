from backend.eval.scoped import summarize


def test_fallback_and_selectivity():
    def row(state, truth, gate="scope"):
        return dict(
            state=state,
            expected=truth,
            passed=state == truth,
            unsafe=False,
            gate=gate,
            calls=0,
            input_bytes=0,
            output_bytes=0,
            trace=[],
            elapsed_us=0,
        )

    cases = [
        row("review", "review"),
        row("review", "review", "pending"),
        row("ambiguous", "ambiguous"),
        row("review", "missing"),
    ]
    a = summarize(cases)
    assert a["selective_accuracy"] is None
    assert (a["non_review_total"], a["non_review_passed"], a["review_by_fallback"]) == (
        2,
        1,
        1,
    )
    assert (
        summarize(
            cases + [row("consistent", "consistent"), row("inconsistent", "review")]
        )["selective_accuracy"]
        == 0.5
    )
