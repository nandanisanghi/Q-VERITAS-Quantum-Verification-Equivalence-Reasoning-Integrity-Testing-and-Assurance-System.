"""Q-VERITAS: automated multi-level formal verification of quantum algorithms."""
__version__ = "1.0.0"

from .circuit import Circuit, Gate  # noqa: E402,F401
from .spec import Specification  # noqa: E402,F401


def verify(*args, **kwargs):
    """Shortcut for :func:`qveritas.pipeline.verify`."""
    from .pipeline import verify as _verify
    return _verify(*args, **kwargs)


def check_equivalence(*args, **kwargs):
    from .equivalence import check_equivalence as _ce
    return _ce(*args, **kwargs)
