from typing import Any
from corrbound.acyclic.join_graph.predicate import EqualityPredicate


class MCVs:
    """
    Generates equi-width buckets from a set of values.

    The buckets are represented as edge points, where each adjacent pair
    (edges[i], edges[i+1]) represents a bucket.

    The generator can efficiently identify which buckets intersect with given predicates.
    """

    def __init__(self, values: list[int | float | str], value_type: str):
        """
        Initialize the bucket generator.

        Args:
            values: List of values to bucketize.
        """
        # store the values as value to bucket_id, i.e., the idx of where the sketch is stored
        self.mcv_to_bucket_id: dict[int | float | str, int] = {}
        for idx, value in enumerate(values):
            self.mcv_to_bucket_id[value] = idx

        self.size: int = len(values)
        self.value_type: str = value_type

    def get_bucket_id(self, predicate: EqualityPredicate) -> int | None:
        """
        Get the bucket id for the given value.
        """
        if predicate.value not in self.mcv_to_bucket_id:
            return None
        return self.mcv_to_bucket_id[predicate.value]

    def get_sql(self, alias: str, attr: str, value: int | float | str) -> str:
        """
        Get the SQL command for the given value.
        """
        predicate = EqualityPredicate(attr, value, self.value_type)
        return predicate.to_sql(alias)

    def to_json(self) -> dict[str, Any]:
        """
        Convert the MCVs to a JSON object.
        """
        return {
            "mcvs": [[bucket_id, value] for value, bucket_id in self.mcv_to_bucket_id.items()],
            "size": self.size,
            "value_type": self.value_type,
        }
