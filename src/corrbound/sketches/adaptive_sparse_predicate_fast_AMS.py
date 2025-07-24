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
        # self.matrix: torch.Tensor = torch.zeros((num_buckets, num_estimates, bins), dtype=torch.long)
        self.matrix_dict: dict[int, torch.Tensor] = {}  # bucket_id -> 2d matrix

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

        # print(f"max/min value: {max_value} {min_value} dtype: {dtype}")

        # Update the sketch for the specific bucket
        if bucket_idx not in self.matrix_dict:
            self.matrix_dict[bucket_idx] = torch.zeros((self.num_estimates, self.bins), dtype=dtype)
        self.matrix_dict[bucket_idx].scatter_add_(1, bins, weighted_signs.to(dtype))

        # consider making the matrix sparse
        num_elements = self.matrix_dict[bucket_idx].numel()
        num_zeros = (self.matrix_dict[bucket_idx] == 0).sum().item()
        sparsity = num_zeros / num_elements
        # print(f"Sparsity for bucket {bucket_idx}: {sparsity}")

        if sparsity <= 0.9:
            return

        # high sparsity, use sparse representation
        self.matrix_dict[bucket_idx] = self.matrix_dict[bucket_idx].to_sparse()

    def merge_buckets(self, left_bucket: int, right_bucket: int) -> torch.Tensor:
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

        # sum the sketches
        merged_sketch = torch.zeros((self.num_estimates, self.bins), dtype=torch.int64)
        for bucket_idx in range(left_bucket, right_bucket + 1):
            if bucket_idx in self.matrix_dict:
                merged_sketch += self.matrix_dict[bucket_idx]
        return merged_sketch

    def memory_usage_bytes(self) -> dict[str, int]:
        """Calculate memory usage of the sketch matrix in bytes, including sub-byte optimization
        'current': the memory usage with the natural data type (int8, int16, int32)
        'all_int32': the memory usage if I use int32 for all sketches
        'smallest': the theoretical smallest possible memory usage
        'adaptive': same as 'current'
        'with_sparse': the memory usage when using sparse representation where beneficial
        'with_subbyte': memory usage with sub-byte optimization (int2, int4, int8, int16, int32)
        """
        import numpy as np
        import math
        from collections import defaultdict

        memory_usage: dict[str, int] = defaultdict(int)

        for bucket_idx, matrix in self.matrix_dict.items():
            num_elements = matrix.numel()
            element_size = matrix.element_size()

            # Current memory usage - handle both sparse and dense
            if matrix.is_sparse:
                # For sparse tensors, calculate actual memory used
                indices_memory = matrix.indices().numel() * matrix.indices().element_size()
                values_memory = matrix.values().numel() * matrix.values().element_size()
                memory_usage["current"] += indices_memory + values_memory

                # Convert to dense for further processing
                dense_matrix = matrix.to_dense()
                np_matrix = dense_matrix.detach().cpu().numpy()

                # Calculate sparsity directly from sparse tensor
                num_zeros = num_elements - matrix.values().numel()
                sparsity = num_zeros / num_elements

                element_size = matrix.values().element_size()
            else:
                memory_usage["current"] += num_elements * element_size
                np_matrix = matrix.detach().cpu().numpy()

                # Calculate sparsity
                num_zeros = np.count_nonzero(np_matrix == 0)
                sparsity = num_zeros / num_elements

            # Set adaptive to be the same as current
            memory_usage["adaptive"] += num_elements * element_size

            # All int32 memory usage
            memory_usage["all_int32"] += num_elements * 4

            # Vectorized bit calculation for smallest memory usage
            non_zero_mask = np_matrix != 0
            non_zero_values = np_matrix[non_zero_mask]

            # Avoid empty array issues
            if len(non_zero_values) > 0:
                # Calculate bits needed for each non-zero value
                abs_values = np.abs(non_zero_values)
                bits_needed = np.floor(np.log2(np.maximum(abs_values, 1)) + 1)
                sign_bits = (non_zero_values < 0).astype(int)
                total_bits = bits_needed + sign_bits

                # Calculate smallest memory (minimum 1 bit per value)
                smallest_non_zero = np.sum(np.maximum(total_bits / 8, 1 / 8))
                smallest_zeros = num_zeros / 8  # 1 bit per zero, packed into bytes
                smallest_memory_usage = smallest_non_zero + smallest_zeros

                # Calculate max bits needed for the entire matrix
                max_bits = np.max(total_bits) if len(total_bits) > 0 else 0
            else:
                # All zeros
                smallest_memory_usage = num_elements / 8  # 1 bit per zero
                max_bits = 0

            # Calculate sub-byte optimization memory usage
            # Determine appropriate data type based on max bits needed
            if max_bits <= 2:
                # Can use 2-bit representation (4 values per byte)
                # Add overhead for bit-packing implementation (e.g., shape info, etc.)
                subbyte_memory = math.ceil(num_elements / 4) + 16  # 4 values per byte + overhead
            elif max_bits <= 4:
                # Can use 4-bit representation (2 values per byte)
                subbyte_memory = math.ceil(num_elements / 2) + 16  # 2 values per byte + overhead
            elif max_bits <= 8:
                # Use int8
                subbyte_memory = num_elements * 1
            elif max_bits <= 16:
                # Use int16
                subbyte_memory = num_elements * 2
            else:
                # Use int32
                subbyte_memory = num_elements * 4

            # Sparse representation calculation
            sparse_threshold = 0.9

            if sparsity > sparse_threshold:
                # Calculate COO format memory usage
                non_zero_count = num_elements - num_zeros
                indices_memory = non_zero_count * 2 * 8  # 2 int64 indices per non-zero element

                # For values, use the same datatype as in the original matrix
                values_memory = non_zero_count * element_size
                sparse_memory = indices_memory + values_memory

                # Compare with adaptive and use the smaller one
                with_sparse_memory = min(sparse_memory, num_elements * element_size)

                # For sub-byte with sparse, we need to consider if sparse is better than sub-byte
                with_subbyte_sparse = min(sparse_memory, subbyte_memory)
            else:
                with_sparse_memory = num_elements * element_size
                with_subbyte_sparse = subbyte_memory

            memory_usage["smallest"] += int(smallest_memory_usage)
            memory_usage["with_sparse"] += int(with_sparse_memory)
            memory_usage["with_subbyte"] += int(with_subbyte_sparse)

        return memory_usage
