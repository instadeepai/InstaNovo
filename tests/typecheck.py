"""The type checker the test suite applies to instanovo (see conftest.py).

beartype, with PEP 484's implicit numeric tower: an int is accepted where a float is annotated, as type checkers do.

Checks are skipped while torch.compile traces a function. Under tracing, beartype can reject a value and then fail to
find the violation when it re-checks to build the error message, raising a desynchronization error instead. The same
functions are checked when they run eagerly.
"""

import functools
import inspect
from collections.abc import Callable
from typing import Any, TypeVar, cast

import torch
from beartype import BeartypeConf, beartype

_beartype = beartype(conf=BeartypeConf(is_pep484_tower=True))

T = TypeVar("T")


def typecheck(obj: T) -> T:
    """Apply beartype to `obj`, skipping the checks while torch.compile is tracing."""
    checked = cast(T, _beartype(cast(Any, obj)))
    if inspect.isclass(obj) or checked is obj:
        return checked

    fn = cast(Callable[..., Any], obj)
    checked_fn = cast(Callable[..., Any], checked)

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        if torch.compiler.is_compiling():
            return fn(*args, **kwargs)
        return checked_fn(*args, **kwargs)

    return cast(T, wrapper)
