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

    def __init__(self, num_buckets: int, num_estimates: int, bins: int):
        """
        Initialize a 3D sketch matrix for a predicate attribute.

        Args:
            num_buckets: Number of buckets in the histogram for this attribute
            num_estimates: Number of independent sketches for median trick
            bins: Number of bins in each count sketch
        """
        self.num_buckets: int = num_buckets
        self.num_estimates: int = num_estimates
        self.bins: int = bins

        # Initialize the 3D matrix of sketches
        # Dimensions: [buckets, estimates, bins]
        # self.matrix: torch.Tensor = torch.zeros((num_buckets, num_estimates, bins), dtype=torch.long)
        # self.matrix_dict: dict[int, torch.Tensor] = {}  # bucket_id -> 2d matrix
        self.matrix_list: list[torch.Tensor | None] = [None for _ in range(num_buckets)]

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
        verbose: bool = False,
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
        if verbose:
            print(f"bucket_idx: {bucket_idx}")
            print(f"values: {values.shape}")
            print(f"frequencies: {frequencies.shape}")
            print(f"values: {values}")
            print(f"frequencies: {frequencies}")

        hashed_values = [sign_hash(values) for sign_hash in sign_hashes]
        # freq_expanded = sign1 * sign2 * ... * signk * freq
        combined_signs = torch.ones_like(hashed_values[0])
        for hashed_value in hashed_values:
            combined_signs = combined_signs * hashed_value

        if verbose:
            print(f"combined_signs: {combined_signs.shape}")

        freq_expanded = frequencies.view(1, -1)
        weighted_signs = combined_signs * freq_expanded

        if verbose:
            print(f"weighted_signs: {weighted_signs.shape}")

        # Compute bins
        bins = bin_hash(values)

        if verbose:
            print(f"bins: {bins.shape}")

        # data type based on the max value
        # i.e., can use smaller data type if the max value is small
        max_value = weighted_signs.max().item() if weighted_signs.numel() > 0 else 0
        min_value = weighted_signs.min().item() if weighted_signs.numel() > 0 else 0
        if max_value < 2**7 and min_value >= -(2**7):
            dtype = torch.int8
        elif max_value < 2**15 and min_value >= -(2**15):
            dtype = torch.int16
        else:
            dtype = torch.int32

        if verbose:
            print(f"max/min value: {max_value} {min_value} dtype: {dtype}")

        # Update the sketch for the specific bucket
        if self.matrix_list[bucket_idx] is None:
            self.matrix_list[bucket_idx] = torch.zeros((self.num_estimates, self.bins), dtype=dtype)

        self.matrix_list[bucket_idx].scatter_add_(1, bins, weighted_signs.to(dtype))

        if verbose:
            print(f"matrix_list[bucket_idx]: {self.matrix_list[bucket_idx].shape}")
            print(f"matrix_list[bucket_idx]: {self.matrix_list[bucket_idx]}")

        # consider making the matrix sparse
        num_elements = self.matrix_list[bucket_idx].numel()
        num_zeros = (self.matrix_list[bucket_idx] == 0).sum().item()
        sparsity = num_zeros / num_elements
        # print(f"Sparsity for bucket {bucket_idx}: {sparsity}")

        if sparsity <= 0.9:
            return

        # high sparsity, use sparse representation
        self.matrix_list[bucket_idx] = self.matrix_list[bucket_idx].to_sparse()

    def get_matrix(self, bucket_idx: int) -> torch.Tensor | None:
        """
        Get the matrix for a specific bucket.
        """
        if bucket_idx >= len(self.matrix_list) or self.matrix_list[bucket_idx] is None:
            return None
        return self.matrix_list[bucket_idx].to(torch.int32)


#     def merge_buckets(self, left_bucket: int, right_bucket: int) -> torch.Tensor:
#         """
#         Merge sketches from multiple buckets by summing them.
#
#         Args:
#             left_bucket: Left bucket index
#             right_bucket: Right bucket index
#
#         Returns:
#             Merged sketch as a 2D tensor [estimates, bins]
#         """
#         if left_bucket == -1 or right_bucket == -1:
#             raise ValueError("No buckets specified for merging")
#
#         # sum the sketches
#         merged_sketch = torch.zeros((self.num_estimates, self.bins), dtype=torch.int64)
#         for bucket_idx in range(left_bucket, right_bucket + 1):
#             if bucket_idx in self.matrix_dict:
#                 merged_sketch += self.matrix_dict[bucket_idx]
#         return merged_sketch
