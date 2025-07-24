from corrbound.acyclic.join_graph.predicate import EqualityPredicate, InequalityPredicate


AliasColPair = tuple[str, str]  # (alias, column)
Stats = dict[AliasColPair, list[float]]  # [(alias, join_column)] -> [lp_norm]

CorrStats = dict[
    tuple[str, int, int], list[tuple[int, int, float]]
]  # [(alias, pool_id1, pool_id2)] -> [(p, q, corr_norm)]
DotProdStats = list[tuple[int, list[str], int]]  # [pool_id, [alias1, alias2, ...], dot_product]


# define the unique identifier for a two-way join
JoinSketchId = tuple[str, str]  # (relation_name, join_attribute)
TwoWayJoin = tuple[
    JoinSketchId,
    list[EqualityPredicate],
    list[InequalityPredicate],
    JoinSketchId,
    list[EqualityPredicate],
    list[InequalityPredicate],
]  # ((relation_name_1, join_attribute_1), [equality_predicates_1], [inequality_predicates_1], (relation_name_2, join_attribute_2), [equality_predicates_2], [inequality_predicates_2])

# ((relation_name_1, join_attribute_1), [equality_predicates_1], [inequality_predicates_1], (relation_name_2, join_attribute_2), [equality_predicates_2], [inequality_predicates_2], (relation_name_3, join_attribute_3), [equality_predicates_3], [inequality_predicates_3])
ThreeWayJoin = tuple[
    JoinSketchId,
    list[EqualityPredicate],
    list[InequalityPredicate],
    JoinSketchId,
    list[EqualityPredicate],
    list[InequalityPredicate],
    JoinSketchId,
    list[EqualityPredicate],
    list[InequalityPredicate],
]
