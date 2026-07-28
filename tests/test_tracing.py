from docintel.tracing import Trace


def test_span_records_duration_and_attributes():
    t = Trace()
    with t.span("outer", a=1) as node:
        Trace.set(node, b=2)
    assert len(t.spans) == 1
    span = t.spans[0]
    assert span["name"] == "outer"
    assert span["attributes"] == {"a": 1, "b": 2}
    assert span["duration_ms"] >= 0


def test_spans_nest_under_parent():
    t = Trace()
    with t.span("parent"):
        with t.span("child"):
            pass
    assert len(t.spans) == 1
    assert t.spans[0]["name"] == "parent"
    assert [c["name"] for c in t.spans[0]["children"]] == ["child"]


def test_total_ms_sums_top_level_spans():
    t = Trace()
    with t.span("a"):
        pass
    with t.span("b"):
        pass
    assert t.total_ms() == round(
        sum(s["duration_ms"] for s in t.spans), 2
    )
