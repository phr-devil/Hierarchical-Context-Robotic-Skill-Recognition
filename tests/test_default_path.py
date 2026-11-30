""" Guards that keep the published pipeline on the frozen decoder.

These tests were previously kept only in the private audit directory. They are
merged here so a public checkout cannot silently switch the official path to a
background-masked or bridged transition estimator.
"""
import ast
import inspect

from skillseg import decode, pipeline


def _decode_calls_from_pipeline():
    tree = ast.parse(inspect.getsource(pipeline))
    calls = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            base = node.func.value
            if isinstance(base, ast.Name) and base.id == "decode":
                calls.add(node.func.attr)
    return calls


def test_official_entry_uses_frozen_estimator_only():
    src = inspect.getsource(pipeline)
    called = _decode_calls_from_pipeline()
    assert "transition_matrix" in called
    assert "transition_matrix_masked" not in called
    assert "masked" not in src
    assert "bridged" not in src and "trans_from" not in src
    assert not hasattr(pipeline, "transition_matrix_masked")
    lines = [line.strip() for line in src.splitlines() if "transition_matrix(" in line]
    assert lines and all("decode.transition_matrix(" in line for line in lines)


def test_frozen_and_masked_estimators_are_documented_distinctly():
    frozen_doc = decode.transition_matrix.__doc__ or ""
    masked_doc = decode.transition_matrix_masked.__doc__ or ""
    assert "Do not modify" in frozen_doc
    assert "reported results used this exact function" in frozen_doc
    assert "not used by the official-test pipeline" in frozen_doc
    assert "NOT used by" in masked_doc
    assert "never be presented as the preregistered" in masked_doc
