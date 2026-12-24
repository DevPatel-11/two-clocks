"""Judge adapter."""
from twoclocks.baseline import BaselineEngine


def make_engine(context, variant):
    """Return a fresh engine.

    "baseline" is for our own comparison runs. The judge asks for "optimized"
    and "ablation", which do not exist yet.
    """
    if variant == "baseline":
        return BaselineEngine(context)
    raise NotImplementedError(f"variant {variant!r} is not implemented yet")
