import torch

try:
    from kwisehash import KWiseHash
    KWISEHASH_AVAILABLE = True
except ImportError:
    KWISEHASH_AVAILABLE = False


class SignHash:
    """Hash function that maps values to +1/-1"""

    def __init__(self, size: int, k: int = 4):
        self.fn: KWiseHash = KWiseHash(size, k=k)

    def __call__(self, items: torch.Tensor) -> torch.Tensor:
        return self.fn.sign(items.long())  # pyright: ignore[reportArgumentType]


class BinHash:
    """Hash function that maps values to bins"""

    def __init__(self, size: int, bins: int, k: int = 2):
        self.num_bins: int = bins
        self.fn: KWiseHash = KWiseHash(size, k=k)

    def __call__(self, items: torch.Tensor) -> torch.Tensor:
        return self.fn.bin(items.long(), self.num_bins)  # pyright: ignore[reportArgumentType]
