"""Error messages that must hold across the whole package: ``dim=`` is answered with ``axis=``
(D70), and no message cites an internal decision ID (D71)."""

import ast
import importlib
import inspect
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import diffcore as dc
from diffcore import functional as F
from diffcore import nn

SRC = Path(dc.__file__).parent
MODULES = ["diffcore", "diffcore.functional", "diffcore.nn", "diffcore.metrics", "diffcore.data"]


def _takes_axis() -> dict[str, Callable[..., Any]]:
    """Every public function and method with an ``axis`` parameter, found by introspection so a
    new op cannot be forgotten."""
    found = {}
    for module_name in MODULES:
        module = importlib.import_module(module_name)
        for name in module.__all__:
            obj = getattr(module, name)
            members = {name: obj}
            if inspect.isclass(obj):
                members |= {f"{name}.{k}": v for k, v in vars(obj).items() if k[0] != "_"}
            for key, fn in members.items():
                if inspect.isfunction(fn) and "axis" in inspect.signature(fn).parameters:
                    found[f"{module_name}.{key}"] = fn
    return found


AXIS_FUNCTIONS = _takes_axis()


def test_introspection_finds_the_axis_functions() -> None:
    assert {"diffcore.sum", "diffcore.Tensor.sum", "diffcore.functional.softmax"} <= set(
        AXIS_FUNCTIONS
    )
    assert len(AXIS_FUNCTIONS) >= 34  # 17 in diffcore, 14 Tensor methods, 3 in functional


@pytest.mark.parametrize("name", sorted(AXIS_FUNCTIONS))
def test_dim_keyword_is_answered_with_axis(name: str) -> None:
    fn = AXIS_FUNCTIONS[name]
    x = dc.ones(2, 3)
    short = name.rsplit(".", 1)[-1]
    message = f"{short}() takes axis=, not dim= (DiffCore follows NumPy naming)"
    first = [x] if short in ("cat", "concatenate", "stack") else x
    args = (first, 1) if short == "split" else (first,)
    for kwargs in ({"dim": 0}, {"dim": 0, "keepdim": True}, {"dim": None}):
        with pytest.raises(TypeError) as excinfo:
            fn(*args, **kwargs)
        assert str(excinfo.value) == message
    fn(*args, axis=0)  # the advice works


def test_other_wrong_keywords_keep_pythons_message() -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument 'keepdim'"):
        dc.ones(2).sum(keepdim=True)


def test_axis_functions_keep_their_positional_arguments() -> None:
    x = dc.tensor([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(x.sum(0, True).data, [[4.0, 6.0]])
    np.testing.assert_array_equal(dc.max(x, 1).data, [2.0, 4.0])
    np.testing.assert_array_equal(F.softmax(x, 0).data, dc.softmax(x, axis=0).data)
    assert nn.Softmax(dim=1)(x).shape == (2, 2)  # the modules do take dim (D16, D35)


# ------------------------------------------------------------------ decision IDs
DECISION_ID = re.compile(r"\bD\d+\b")


def _strings_outside_docstrings(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
    }
    return [
        (node.lineno, node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and id(node) not in docstrings
    ]


def test_no_runtime_string_cites_a_decision_id() -> None:
    """Users do not know what "(D13)" means. Docstrings and comments may cite decisions; every
    other string in the package (error messages, warnings, printed text) may not."""
    files = sorted(SRC.rglob("*.py"))
    assert len(files) > 20
    offenders = [
        f"{path.relative_to(SRC)}:{line}: {text!r}"
        for path in files
        for line, text in _strings_outside_docstrings(path)
        if DECISION_ID.search(text)
    ]
    assert offenders == []


def test_inplace_message_says_what_to_write_instead() -> None:
    v = dc.ones(2, requires_grad=True)
    with pytest.raises(RuntimeError) as excinfo:
        v += 1
    assert str(excinfo.value) == (
        "in-place '+=' on a tensor that requires grad is not supported; write x = x + y instead"
    )
