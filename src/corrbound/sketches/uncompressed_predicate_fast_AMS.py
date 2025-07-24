# pyright: reportMissingTypeStubs=false

from collections import defaultdict
import torch
import numpy as np

from corrbound.sketches.hash_functions import SignHash, BinHash


class PredicateSketchMatrix:
    """
    A 3D matrix of sketches for a single predicate attribute.
    Dimensions: [buckets, estimates, bins]
    """

    def __init__(self, num_buckets: int, num_estimates: int, bins: int, heavy_hitters: set[int]):
        """
        Initialize a 3D sketch matrix for a predicate attribute.

        Args:
            num_buckets: Number of buckets in the histogram for this attribute
            num_estimates: Number of independent sketches for median trick
            bins: Number of bins in each count sketch
            device: Device to store the sketch on (CPU or GPU)
        """
        self.num_buckets: int = num_buckets
        self.num_estimates: int = num_estimates
        self.bins: int = bins

        self.heavy_hitters: set[int] = heavy_hitters
        self.heavy_hitter_dict: dict[int, int] = {}  # value->frequency

        # Initialize the 3D matrix of sketches
        # Dimensions: [buckets, estimates, bins]
        self.matrix: torch.Tensor = torch.zeros((num_buckets, num_estimates, bins), dtype=torch.int32)

        self.num_rows: list[int] = [-1] * num_buckets

    def set_num_rows(self, bucket_idx: int, num_rows: int):
        self.num_rows[bucket_idx] = num_rows

    def get_num_rows(self, bucket_idx: int) -> int:
        return self.num_rows[bucket_idx]

    def add_values_with_frequencies(
        self,
        bucket_idx: int,
        values: torch.Tensor,
        frequencies: torch.Tensor,
        sign_hashes: list[SignHash],
        bin_hash: BinHash,
    ):
        """
        Add values with frequencies to a specific bucket's sketch.

        Args:
            bucket_idx: Index of the bucket to update
            values: Tensor of join attribute values
            frequencies: Tensor of corresponding frequencies
            sign_hash: Hash function for signs (+1/-1)
            bin_hash: Hash function for binning
        """
        # # Check if values is empty
        if not values.numel():
            return

        # Compute weighted signs
        hashed_values = [sign_hash(values) for sign_hash in sign_hashes]
        # freq_expanded = sign1 * sign2 * ... * signk * freq
        combined_signs = torch.ones_like(hashed_values[0])
        for hashed_value in hashed_values:
            combined_signs = combined_signs * hashed_value

        freq_expanded = frequencies.view(1, -1)
        weighted_signs = combined_signs * freq_expanded

        # Compute bins
        bins = bin_hash(values)
        # bins = bins.unsqueeze(0)

        dtype = torch.int32

        # Update the sketch for the specific bucket
        _ = self.matrix[bucket_idx].scatter_add_(1, bins, weighted_signs.to(dtype))

    def merge_buckets(self, left_bucket: int, right_bucket: int) -> torch.Tensor:
        # bucket_indices: list[int]) -> torch.Tensor:
        """
        Merge sketches from multiple buckets by summing them.

        Args:
            left_bucket: Left bucket index
            right_bucket: Right bucket index

        Returns:
            Merged sketch as a 2D tensor [estimates, bins]
        """
        if left_bucket == -1 or right_bucket == -1:
            raise ValueError("No buckets specified for merging")

        # list(range(left_bucket, right_bucket + 1))
        if left_bucket == right_bucket:
            return self.matrix[left_bucket]

        # sum the sketches
        return self.matrix[left_bucket : right_bucket + 1].sum(dim=0)
