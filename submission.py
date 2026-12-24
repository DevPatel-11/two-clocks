"""Judge adapter."""
from twoclocks.baseline import BaselineEngine
from twoclocks.engine import BaselineOrderEngine, Engine

VARIANTS = {"baseline": BaselineEngine, "optimized": Engine, "ablation": BaselineOrderEngine}


def make_engine(context, variant):
    """Return a fresh engine. "baseline" is for our own comparison runs."""
    return VARIANTS[variant](context)
