from typing import Any
from corrbound.acyclic.join_graph.predicate import EqualityPredicate, InequalityPredicate
from corrbound.acyclic.stat_generator.hierarchical_bucket_generator import get_quantiles


class EquiWidthBucketHistogram:
    """
    Generates equi-width buckets from a set of values.

    The buckets are represented as edge points, where each adjacent pair
    (edges[i], edges[i+1]) represents a bucket.

    The generator can efficiently identify which buckets intersect with given predicates.
    """

    def __init__(self, values: list[int | float | str | None], num_bins: int, value_type: str):
        """
        Initialize the bucket generator.

        Args:
            values: List of values to bucketize.
            num_bins: Number of equi-width buckets to create.
        """
        # Remove None values
        cleaned_values: list[int | float | str] = [v for v in values if v is not None]

        # Handle empty input
        if not cleaned_values or num_bins <= 0:
            self.edges: list[int | float | str | None] = []
            self.value_type: str = value_type
            self.num_bins: int = 0
            return

        # Sort values
        values_sorted: list[int | float | str] = sorted(cleaned_values)

        # Determine data type
        self.value_type: str = value_type

        # Get min and max values
        self.min_value: int | float | str = values_sorted[0]
        self.max_value: int | float | str = values_sorted[-1]

        # Clamp num_bins to data size
        self.num_bins: int = min(num_bins, len(values_sorted))

        # Generate bucket edges
        self.edges = get_quantiles(values_sorted, self.num_bins)  # pyright: ignore[reportAttributeAccessIssue]
        # # add the None to the two ends of the edges indicating open-ended buckets
        self.edges.insert(0, None)
        self.edges.append(None)

        self.buckets: list[tuple[int | float | str | None, int | float | str | None, int]] = [
            (self.edges[i], self.edges[i + 1], i) for i in range(len(self.edges) - 1)
        ]

    def get_buckets(self) -> list[tuple[int | float | str | None, int | float | str | None, int]]:
        """
        Get the buckets as tuples of (lower_bound, upper_bound, bucket_id).
        """
        # self.buckets = [(self.edges[i], self.edges[i + 1], i) for i in range(len(self.edges) - 1)]
        return self.buckets

    def _find_bucket_index(self, value: int | float | str) -> tuple[int, bool]:
        """
        Find the index of the bucket that contains the given value.

        Parameters:
            bucket_edges: List of bucket boundaries where None represents infinity
                        [None, edge1, edge2, ..., edgeN, None]
            value: The value to place in a bucket

        Returns:
            The index of the bucket containing the value
            True if the value is equal to the right edge of the bucket
        """
        # Handle edge cases
        if not self.edges or len(self.edges) < 2:
            raise ValueError("Bucket edges must contain at least 2 elements")

        # Check if value is less than or equal to the first non-None edge
        if self.edges[1] is not None and value <= self.edges[1]:
            return 0, value == self.edges[1]

        # Check if value is greater than the last non-None edge
        if self.edges[-2] is not None and value > self.edges[-2]:
            return len(self.edges) - 2, False

        # Search through the middle buckets
        for i in range(1, len(self.edges) - 1):
            left_edge = self.edges[i]
            right_edge = self.edges[i + 1]

            # Handle the case where right_edge is None (infinity)
            if right_edge is None:
                if value > left_edge:
                    return i, False
            # Normal case: check if value is in the current bucket
            elif left_edge < value <= right_edge:
                return i, right_edge == value

        # This should not happen if the bucket edges are properly defined
        raise ValueError("Value does not fit in any bucket")

    def get_coverage_for_equality(self, predicate: EqualityPredicate) -> int:
        """
        Get the bucket that intersects with the predicate.
        Returns a bucket id.
        """
        bucket_id, _ = self._find_bucket_index(predicate.value)
        return bucket_id

    def get_coverage(self, predicate: InequalityPredicate) -> tuple[int, int]:
        """
        Get the list of buckets that intersect with the predicate.
        Returns the left and right bucket ids.

        Note about bucket structure:
        - The edges list includes None at both ends: [None, edge1, edge2, ..., edgeN, None]
        - This creates two open-ended buckets: (-∞, edge1] and (edgeN, +∞)
        - All buckets are half-open intervals (low, high], except the last one
        - Buckets are indexed from 0 to len(edges)-2

        Algorithm:
        1. Find the bucket containing the left bound of the predicate
        2. Find the bucket containing the right bound of the predicate
        3. Return all buckets between and including these two buckets
        """
        # If we have no buckets, return empty list
        if len(self.edges) <= 1:
            return -1, -1

        # If predicate data type doesn't match our bucket data type, return empty list
        if predicate.value_type.lower() != self.value_type:
            return -1, -1

        # Determine the predicate bounds
        left_bound = predicate.left_value
        right_bound = predicate.right_value

        # If no bounds specified, predicate covers everything
        if left_bound is None and right_bound is None:
            return 0, len(self.edges) - 1

        total_buckets = len(self.edges) - 1

        # Find the bucket containing the left bound
        left_bucket = 0  # Default to first bucket if left_bound is None
        if left_bound is not None:
            # left_bucket is the index of the bucket containing the left bound
            left_bucket, right_edge_match = self._find_bucket_index(left_bound)

            # handle inclusive and exclusive cases
            # consider the case
            # the value is 30 and the buckets are (20, 30], (30, 40]
            # the predicate is (30, None)
            # the function will select (20, 30], as 30 is in (20, 30]
            # but we want to select (30, 40]
            # thus, if the value 30 matches the right edge of the bucket, and the predicate is exclusive, we need to move to the next bucket
            if right_edge_match and not predicate.left_inclusive:
                left_bucket += 1

        # Find the bucket containing the right bound
        right_bucket = total_buckets - 1  # Default to last bucket if right_bound is None
        if right_bound is not None:
            right_bucket, _ = self._find_bucket_index(right_bound)

        # Generate list of all buckets between left_bucket and right_bucket, inclusive
        # result = list(range(left_bucket, right_bucket + 1))

        return left_bucket, right_bucket

    def get_sql(
        self, alias: str, attr: str, left: int | float | str | None, right: int | float | str | None
    ) -> str | None:
        """
        Get the SQL command for a bucket [left, right)
        """
        predicate = InequalityPredicate(
            attr, self.value_type, left_value=left, right_value=right, left_inclusive=False, right_inclusive=True
        )
        return predicate.to_sql(alias)

    def to_json(self) -> dict[str, Any]:
        """
        Convert the MCVs to a JSON object.
        """
        return {
            "buckets": self.buckets,
            "value_type": self.value_type,
        }


def test_get_coverage():
    """Test cases for the get_coverage function"""
    print("\n=== TESTING GET_COVERAGE FUNCTION ===")

    # Create a simple numeric histogram
    data = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    generator = EquiWidthBucketHistogram(data, num_bins=5, value_type="int")

    print(f"Numeric bucket edges: {generator.edges}")
    # Should output something like: [None, 20.0, 40.0, 60.0, 80.0, 100.0, None]

    for low, high, bucket_id in generator.get_buckets():
        print(f"Bucket {bucket_id}: ({low}, {high}]")

    # Test case 1: Open-ended predicate on left (x < 30)
    pred1 = InequalityPredicate("column", "int", right_value=30, right_inclusive=False)
    result1 = generator.get_coverage(pred1)
    print(f"\nTest 1 - x < 30: {result1}, expected: [0, 1]")

    # Test case 2: Open-ended predicate on left with inclusivity (x <= 40)
    pred2 = InequalityPredicate("column", "int", right_value=40, right_inclusive=True)
    result2 = generator.get_coverage(pred2)
    print(f"Test 2 - x <= 40: {result2}, expected: [0, 1]")

    # Test case 3: Open-ended predicate on right (x > 60)
    pred3 = InequalityPredicate("column", "int", left_value=60, left_inclusive=False)
    result3 = generator.get_coverage(pred3)
    print(f"Test 3 - x > 60: {result3}, expected: [3, 4, 5]")

    # Test case 4: Open-ended predicate on right with inclusivity (x >= 60)
    pred4 = InequalityPredicate("column", "int", left_value=60, left_inclusive=True)
    result4 = generator.get_coverage(pred4)
    print(f"Test 4 - x >= 60: {result4}, expected: [2, 3, 4, 5]")

    # Test case 5: Bounded range (40 < x <= 80)
    pred5 = InequalityPredicate(
        "column", "int", left_value=40, right_value=80, left_inclusive=False, right_inclusive=True
    )
    result5 = generator.get_coverage(pred5)
    print(f"Test 5 - 40 < x <= 80: {result5}, expected: [2, 3, 4]")

    # Test case 6: Bounded range inclusive on both sides (20 <= x <= 80)
    pred6 = InequalityPredicate(
        "column", "int", left_value=20, right_value=80, left_inclusive=True, right_inclusive=True
    )
    result6 = generator.get_coverage(pred6)
    print(f"Test 6 - 20 <= x <= 80: {result6}, expected: [0, 1, 2, 3, 4]")

    # Test case 7: Exact value match (x = 60) - converted to range
    pred7 = InequalityPredicate(
        "column", "int", left_value=60, right_value=60, left_inclusive=True, right_inclusive=True
    )
    result7 = generator.get_coverage(pred7)
    print(f"Test 7 - x = 60: {result7}, expected: [2]")

    # Test case 8: Value in between buckets (x = 50) - converted to range
    pred8 = InequalityPredicate(
        "column", "int", left_value=50, right_value=50, left_inclusive=True, right_inclusive=True
    )
    result8 = generator.get_coverage(pred8)
    print(f"Test 8 - x = 50: {result8}, expected: [2]")

    # Test case 9: Predicate covering all values (-inf < x < +inf)
    pred9 = InequalityPredicate("column", "int")
    result9 = generator.get_coverage(pred9)
    print(f"Test 9 - all values: {result9}, expected: [0, 1, 2, 3, 4, 5]")

    # Test case 10: Predicate with no overlap (x > 200)
    pred10 = InequalityPredicate("column", "int", left_value=200, left_inclusive=False)
    result10 = generator.get_coverage(pred10)
    print(f"Test 10 - x > 200: {result10}, expected: [5]")

    # Test case 11: Predicate with no overlap (x < 0)
    pred11 = InequalityPredicate("column", "int", right_value=0, right_inclusive=False)
    result11 = generator.get_coverage(pred11)
    print(f"Test 11 - x < 0: {result11}, expected: [0]")

    # Test case 12: Predicate with mismatched type
    pred12 = InequalityPredicate("column", "str", left_value="apple")
    result12 = generator.get_coverage(pred12)
    print(f"Test 12 - mismatched type: {result12}, expected: []")

    # String bucket tests
    str_data = ["apple", "banana", "cherry", "date", "elderberry", "fig", "grape", "honeydew", "kiwi", "lemon"]
    str_generator = EquiWidthBucketHistogram(str_data, num_bins=3, value_type="str")

    print("\n=== STRING BUCKET TESTS ===")
    print(f"String bucket edges: {str_generator.edges}")

    for low, high, bucket_id in str_generator.get_buckets():
        print(f"Bucket {bucket_id}: ({low}, {high}]")

    # Test case 13: String range predicate
    pred13 = InequalityPredicate("column", "str", left_value="banana", right_value="grape")
    result13 = str_generator.get_coverage(pred13)
    print(f"\nTest 13 - 'banana' <= x <= 'grape': {result13}")

    # Test case 14: Open-ended string predicate
    pred14 = InequalityPredicate("column", "str", left_value="honeydew")
    result14 = str_generator.get_coverage(pred14)
    print(f"Test 14 - x >= 'honeydew': {result14}")

    # Test edge cases
    empty_generator = EquiWidthBucketHistogram([], num_bins=5, value_type="int")
    pred15 = InequalityPredicate("column", "int")
    result15 = empty_generator.get_coverage(pred15)
    print(f"\nTest 15 - empty bucket list: {result15}")
    print(f"Expected: [] (no buckets)")


# Example usage
if __name__ == "__main__":
    # Numeric example
    data: list[int] = [10, 15, 20, 25, 30, 35, 40, 45, 50, 55]
    generator = EquiWidthBucketHistogram(data, num_bins=5, value_type="int")

    print("=== NUMERIC BUCKETS ===")
    print(f"Data type: {generator.value_type}")
    print(f"Bucket edges: {generator.edges}")

    for low, high, bucket_id in generator.get_buckets():
        print(f"Bucket {bucket_id}: [{low}, {high})")

    # String example
    str_data: list[str] = [
        "apple",
        "banana",
        "cherry",
        "date",
        "elderberry",
        "fig",
        "grape",
        "honeydew",
        "kiwi",
        "lemon",
    ]
    str_generator = EquiWidthBucketHistogram(str_data, num_bins=3, value_type="str")

    print("\n=== STRING BUCKETS ===")
    print(f"Data type: {str_generator.value_type}")
    print(f"Bucket edges: {str_generator.edges}")

    for low, high, bucket_id in str_generator.get_buckets():
        print(f"Bucket {bucket_id}: [{low}, {high})")

    # Add this line to run the tests:
    test_get_coverage()
