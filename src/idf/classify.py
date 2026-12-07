"""Syntetos-Boylan demand classification (ADI / CV^2).

* ADI  = average number of periods between non-zero demands
* CV^2 = squared coefficient of variation of the non-zero demand sizes

Cut-offs 1.32 and 0.49 come from Syntetos, Boylan and Croston (2005), where they mark the
regions in which Croston's method, SBA or SES is expected to have lower error.
"""

from __future__ import annotations

import numpy as np

ADI_CUTOFF = 1.32
CV2_CUTOFF = 0.49
CLASSES = ("smooth", "erratic", "intermittent", "lumpy")


def adi_cv2(y: np.ndarray) -> tuple[float, float]:
    nz = y[y > 0]
    if len(nz) == 0:
        return float("inf"), float("nan")
    adi = len(y) / len(nz)
    cv2 = float((nz.std(ddof=0) / nz.mean()) ** 2) if len(nz) > 1 else 0.0
    return float(adi), cv2


def classify(y: np.ndarray) -> str:
    adi, cv2 = adi_cv2(y)
    if not np.isfinite(adi):
        return "no_demand"
    if adi < ADI_CUTOFF:
        return "smooth" if cv2 < CV2_CUTOFF else "erratic"
    return "intermittent" if cv2 < CV2_CUTOFF else "lumpy"
