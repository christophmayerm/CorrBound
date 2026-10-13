"""Hash functions of the CorrBound-s sketches (thin wrappers around kwisehash.KWiseHash).

Third-party notice: SignHash and BinHash are ADAPTED from the classes of the same names in experiment.py of
fast-multi-join-sketch (https://github.com/mikeheddes/fast-multi-join-sketch, commit c66c148), Copyright (c) 2020
The Regents of the University of California, which are distributed under the non-commercial "Software License,
Commercial reservation" reproduced verbatim in LICENSE-fast-multi-join-sketch next to this file. These two classes
are therefore NOT covered by the repository's MIT license: they may be used and redistributed for non-commercial
purposes only, under the terms of that license. Changes (made by the CorrBound authors; first version 2025-07-24,
last change 2026-09-24): a single `size` argument instead of `*size`; SignHash's default k is 4 instead of 2; the
input is cast to int64 (`items.long()`); type annotations; a clear error when kwisehash is not installed.
"""
import torch

try:
    from kwisehash import KWiseHash
    KWISEHASH_AVAILABLE = True
except ImportError:
    KWISEHASH_AVAILABLE = False


def _require_kwisehash() -> None:
    if not KWISEHASH_AVAILABLE:
        raise ImportError(
            "kwisehash (UC Irvine fast-multi-join-sketch, a torch C++ extension) is not installed; "
            "run scripts/setup_sketches.sh (see docs/SKETCHES.md)"
        )


class SignHash:
    """Hash function that maps values to +1/-1"""

    def __init__(self, size: int, k: int = 4):
        _require_kwisehash()
        self.fn: KWiseHash = KWiseHash(size, k=k)

    def __call__(self, items: torch.Tensor) -> torch.Tensor:
        return self.fn.sign(items.long())  # pyright: ignore[reportArgumentType]


class BinHash:
    """Hash function that maps values to bins"""

    def __init__(self, size: int, bins: int, k: int = 2):
        _require_kwisehash()
        self.num_bins: int = bins
        self.fn: KWiseHash = KWiseHash(size, k=k)

    def __call__(self, items: torch.Tensor) -> torch.Tensor:
        return self.fn.bin(items.long(), self.num_bins)  # pyright: ignore[reportArgumentType]
