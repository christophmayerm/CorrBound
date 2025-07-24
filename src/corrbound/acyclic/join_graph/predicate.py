# pyright: reportImplicitOverride=false


class EqualityPredicate:
    """
    Represents an equality predicate on a single column,
    e.g., col_id = value.
    """

    def __init__(self, col_id: str, value: int | float | str, value_type: str):
        self.col_id: str = col_id.upper()
        self.value: int | float | str = value
        self.value_type: str = value_type  # e.g. "int", "str", "date"
        self.mcv_id: int | None = None

    def set_mcv_id(self, mcv_id: int):
        self.mcv_id = mcv_id

    def to_sql(self, alias: str) -> str:
        if self.value_type == "int":
            return f"{alias}.{self.col_id} = {self.value}"
        elif self.value_type == "date":
            return f"{alias}.{self.col_id} = to_timestamp({self.value})"
        else:
            return f"{alias}.{self.col_id} = '{self.value}'"

    def __repr__(self):
        return (
            f"EqualityPredicate(col_id={self.col_id}, value={self.value}, type={self.value_type}, mcv_id={self.mcv_id})"
        )


class InequalityPredicate:
    """
    Represents an inequality or range predicate on a single column,
    e.g., left_value <= col_id <= right_value (with inclusive flags).
    """

    def __init__(
        self,
        col_id: str,
        value_type: str,
        left_value: int | float | str | None = None,
        right_value: int | float | str | None = None,
        left_inclusive: bool = True,
        right_inclusive: bool = True,
    ):
        self.col_id: str = col_id.upper()
        self.value_type: str = value_type
        self.left_value: int | float | str | None = left_value
        self.right_value: int | float | str | None = right_value
        self.left_inclusive: bool = left_inclusive
        self.right_inclusive: bool = right_inclusive
        self.range_id: int | None = None

    def set_range_id(self, range_id: int):
        self.range_id = range_id

    def to_sql(self, alias: str) -> str | None:
        left_value_sql = ""
        right_value_sql = ""

        sqls: list[str] = []
        if self.left_value is not None:
            if self.value_type == "int":
                left_value_sql = f"{self.left_value}"
            elif self.value_type == "date":
                left_value_sql = f"'{self.left_value}'::TIMESTAMP"
            else:
                left_value_sql = f"'{self.left_value}'"
            if self.left_inclusive:
                sqls.append(f"{alias}.{self.col_id} >= {left_value_sql}")
            else:
                sqls.append(f"{alias}.{self.col_id} > {left_value_sql}")

        if self.right_value is not None:
            if self.value_type == "int":
                right_value_sql = f"{self.right_value}"
            elif self.value_type == "date":
                right_value_sql = f"'{self.right_value}'::TIMESTAMP"
            else:
                right_value_sql = f"'{self.right_value}'"

            if self.right_inclusive:
                sqls.append(f"{alias}.{self.col_id} <= {right_value_sql}")
            else:
                sqls.append(f"{alias}.{self.col_id} < {right_value_sql}")

        if len(sqls) == 0:
            return None
        return " AND ".join(sqls)

    def __repr__(self):
        return (
            f"InequalityPredicate(col_id={self.col_id}, type={self.value_type}, "
            f"left_value={self.left_value}, right_value={self.right_value}, "
            f"left_incl={self.left_inclusive}, right_incl={self.right_inclusive}, "
            f"range_id={self.range_id})"
        )
