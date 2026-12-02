# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2025 FlyDSL Project Contributors

from typing import TYPE_CHECKING

# isort: skip_file
from .numeric import *
from .typing import *
from .enum import *
from .primitive import *
from .gpu import *
from .derived import *
from .struct import *
from .arith import *
from .math import *
from .llvm import *

from . import utils as utils
from . import arith as arith
from . import gpu as gpu
from . import math as math

_BACKEND_MODULES = {
    "rocdl": ".rocdl",
    "tdm_ops": ".rocdl.tdm_ops",  # deprecated, use .rocdl.tdm_ops instead
    "ktrace": ".ktrace",
}

# Target-specific functions re-exported at the top level for convenience. Kept
# lazy so `import flydsl.expr` still succeeds without the FlyROCDL bindings
# (enforced by tests/unit/test_expr_optional_rocdl.py).
_LAZY_ATTRS = {
    "atomic_add": ".rocdl.atomic",
    "atomic_sub": ".rocdl.atomic",
    "atomic_and": ".rocdl.atomic",
    "atomic_or": ".rocdl.atomic",
    "atomic_xor": ".rocdl.atomic",
    "atomic_max": ".rocdl.atomic",
    "atomic_min": ".rocdl.atomic",
    "atomic_umax": ".rocdl.atomic",
    "atomic_umin": ".rocdl.atomic",
    "atomic_xchg": ".rocdl.atomic",
    "atomic_cas": ".rocdl.atomic",
    "atomic_load": ".rocdl.atomic",
    "atomic_store": ".rocdl.atomic",
    "fence": ".rocdl.atomic",
    "wave_broadcast": ".rocdl",
}

_EXTENSION_MODULES = {
    "coop": "..extension.coop",
    "random": "..extension.random",
}

if TYPE_CHECKING:
    from ..extension import coop as coop
    from ..extension import random as random

    from . import ktrace as ktrace


# lazy load backend subpackages and extension libraries
def __getattr__(name: str):
    import importlib

    module_name = _BACKEND_MODULES.get(name) or _EXTENSION_MODULES.get(name)
    if module_name is not None:
        module = importlib.import_module(module_name, __name__)
        globals()[name] = module
        return module

    attr_module = _LAZY_ATTRS.get(name)
    if attr_module is not None:
        value = getattr(importlib.import_module(attr_module, __name__), name)
        globals()[name] = value
        return value

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_BACKEND_MODULES) | set(_EXTENSION_MODULES) | set(_LAZY_ATTRS))
