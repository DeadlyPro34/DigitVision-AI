"""Mode routing tests for the shared prediction dispatcher."""

from types import SimpleNamespace

import pytest

import utils.dispatcher as dispatcher


@pytest.mark.parametrize(
    ("mode", "pipeline"),
    [
        (dispatcher.MODE_SINGLE, "recognize_single_digit"),
        (dispatcher.MODE_MULTI, "recognize_multi_digit"),
        (dispatcher.MODE_EXPR, "recognize_expression"),
    ],
)
def test_dispatch_calls_only_the_selected_pipeline(monkeypatch, mode, pipeline):
    marker = object()
    calls = []

    def selected(*args):
        calls.append(args)
        return marker

    for name in ("recognize_single_digit", "recognize_multi_digit", "recognize_expression"):
        monkeypatch.setattr(dispatcher, name, selected if name == pipeline else lambda *args: pytest.fail(f"unexpected {name}"))

    result = dispatcher.dispatch_recognition(mode, "image", "digit", "validator", "operator")
    assert result is marker
    expected = ("image", "digit", "validator") if mode != dispatcher.MODE_EXPR else (
        "image", "digit", "operator", "validator"
    )
    assert calls == [expected]


def test_expression_dispatch_reports_missing_operator_model_without_fallback():
    result = dispatcher.dispatch_recognition(dispatcher.MODE_EXPR, "image", object(), operator_model=None)
    assert result.mode == dispatcher.MODE_EXPR
    assert result.error_message and "Operator recognition model" in result.error_message
    assert result.tokens == []
