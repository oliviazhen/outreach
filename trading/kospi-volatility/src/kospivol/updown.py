"""Did 2026's losses come from crashes or rallies?"""

import numpy as np
import pandas as pd

from .data import ANNUAL, HORIZON

def add_updown(d: pd.DataFrame, h: int = HORIZON) -> pd.DataFrame:
    """Future variance from up days and from down days, over t+1 .. t+h.

    The two parts add up to rv_fwd squared, so the up share is a clean split.
    """
    out = d.copy()
    up = out["ret"].clip(lower=0) ** 2      # down days become 0
    down = out["ret"].clip(upper=0) ** 2    # up days become 0

    for name, s in [("up", up), ("down", down)]:
        fut = s.rolling(h).sum().shift(-h)
        out[f"rv_fwd_{name}"] = 100 * np.sqrt(fut * ANNUAL / h)

    total = out["rv_fwd_up"] ** 2 + out["rv_fwd_down"] ** 2
    out["up_share"] = out["rv_fwd_up"] ** 2 / total # what fraction of the total variance came from up days
    return out
