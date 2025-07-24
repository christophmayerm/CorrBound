from corrbound.acyclic.join_graph.join_graph import JoinGraph
from corrbound.utils.types import AliasColPair


def create_from_clause(join_graph: JoinGraph, alias_col_pairs: list[AliasColPair]) -> list[str]:
    from_clause: list[str] = []
    for i, (alias, _) in enumerate(alias_col_pairs):
        table = join_graph.vertices[alias].relation_name
        from_clause.append(f"{table} as {alias}{i}")  # add i to allow for self-joins
    return from_clause


def create_join_conditions(join_graph: JoinGraph, alias_col_pairs: list[AliasColPair]) -> list[str]:
    join_conditions: list[str] = []
    for i in range(len(alias_col_pairs) - 1):
        alias1, col1 = alias_col_pairs[i]
        alias2, col2 = alias_col_pairs[i + 1]
        join_conditions.append(f"{alias1}{i}.{col1} = {alias2}{i+1}.{col2}")
    return join_conditions


def create_join_conditions_filtered(alias_col_pairs: list[AliasColPair], suffix: str = "") -> list[str]:
    join_conditions: list[str] = []
    for i in range(len(alias_col_pairs) - 1):
        alias1, col1 = alias_col_pairs[i]
        alias2, col2 = alias_col_pairs[i + 1]
        join_conditions.append(f"{alias1}{suffix}.{col1} = {alias2}{suffix}.{col2}")
    return join_conditions


def create_sql(from_clause: list[str], join_conditions: list[str], where_clause: list[str]) -> str:
    from_clause_str = ", ".join([f"{table}" for table in from_clause])
    where_clause_str = " AND ".join(join_conditions + where_clause)

    sql = f"""
    SELECT COUNT(*) as dot_product
    FROM {from_clause_str}
    WHERE {where_clause_str}
    """
    return sql
