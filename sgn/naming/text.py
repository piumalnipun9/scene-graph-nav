"""Text on an object ("STOP", "AutoZone") is kept in a name only when the model is sure of it; a guess is dropped.

SmolDAM writes text it reads between double quotes. Each quoted piece comes with the lowest probability of its tokens
(smoldam.infer.quote_conf). A piece below the limit is removed and the rest of the phrase is kept.
"""
from __future__ import annotations

import re

QUOTED = re.compile(r'\s*"[^"]*"?')


def clean(caption: str, quote_conf: list[float], min_conf: float) -> str:
    """Remove the quoted pieces whose confidence is under min_conf ('red sign "RutoZone"' -> 'red sign')."""
    pieces = list(QUOTED.finditer(caption))
    if not pieces:
        return caption
    out, last = [], 0
    for k, m in enumerate(pieces):
        out.append(caption[last:m.start()])
        if k < len(quote_conf) and quote_conf[k] >= min_conf:
            out.append(m.group(0))
        last = m.end()
    out.append(caption[last:])
    return re.sub(r"\s+", " ", "".join(out)).strip()
