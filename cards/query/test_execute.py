"""Tests de l'exécuteur et du schéma sur des scènes écrites à la main. Sans LLM, sans réseau.

Usage :
    python -m cards.query.test_execute      # ou : pytest cards/query/test_execute.py
"""

from pydantic import ValidationError

from ..deck import Card
from .execute import execute
from .schema import Query, RankCondition, RefCard, Relative


def scene(*cards):
    """cards : (rang, enseigne, [x1, y1, x2, y2]) ; la boîte peut être None."""
    return {"cards": [{"name": Card(r, s).name, "class_id": Card(r, s).class_id, "box": box} for r, s, box in cards]}


def box(x, y, size=40):
    return [x, y, x + size, y + size]


THREE = scene(("king", "hearts", box(0, 0)), ("8", "clubs", box(100, 100)), ("ace", "spades", box(200, 200)))


def test_unsupported_is_not_an_answer():
    result = execute(Query(unsupported=True), THREE)
    assert result.status == "unsupported" and result.indices == []


def test_empty_query_keeps_everything():
    assert execute(Query(), THREE).indices == [0, 1, 2]


def test_empty_answer_is_still_ok():
    result = execute(Query(ranks=["2"]), THREE)
    assert result.ok and result.indices == []


def test_filters_are_anded_and_lists_are_ored():
    assert execute(Query(suits=["hearts", "clubs"]), THREE).indices == [0, 1]
    assert execute(Query(suits=["hearts", "clubs"], colors=["black"]), THREE).indices == [1]
    assert execute(Query(not_suits=["hearts"], not_ranks=["ace"]), THREE).indices == [1]
    assert execute(Query(is_face=True), THREE).indices == [0]
    assert execute(Query(is_face=False), THREE).indices == [1, 2]


def test_rank_conditions_and_ace_convention():
    gt_king = Query(rank_conditions=[RankCondition(op="gt", rank="king")])
    assert execute(gt_king, THREE).indices == [2]
    assert execute(gt_king, THREE, ace_high=False).indices == []
    between = Query(rank_conditions=[RankCondition(op="gte", rank="8"), RankCondition(op="lte", rank="king")])
    assert execute(between, THREE).indices == [0, 1]


def test_extreme_keeps_ties_and_applies_after_filters():
    pair = scene(("king", "hearts", box(0, 0)), ("king", "spades", box(100, 0)), ("5", "clubs", box(200, 0)))
    assert execute(Query(extreme="max_rank"), pair).indices == [0, 1]
    assert execute(Query(extreme="min_rank"), pair).indices == [2]
    assert execute(Query(colors=["black"], extreme="max_rank"), pair).indices == [1]


def test_spatial_extremes():
    assert execute(Query(spatial="leftmost"), THREE).indices == [0]
    assert execute(Query(spatial="rightmost"), THREE).indices == [2]
    assert execute(Query(spatial="topmost"), THREE).indices == [0]
    assert execute(Query(spatial="bottommost"), THREE).indices == [2]
    assert execute(Query(colors=["black"], spatial="leftmost"), THREE).indices == [1]


def test_relative_reference_cases():
    left_of_8 = Query(relative=Relative(relation="left_of", ref=RefCard(rank="8", suit="clubs")))
    assert execute(left_of_8, THREE).indices == [0]
    assert execute(Query(relative=Relative(relation="left_of", ref=RefCard(rank="2", suit="clubs"))), THREE).status == "reference_not_found"
    two_kings = scene(("king", "hearts", box(0, 0)), ("king", "spades", box(100, 0)), ("5", "clubs", box(200, 0)))
    ambiguous = Query(relative=Relative(relation="right_of", ref=RefCard(rank="king")))
    assert execute(ambiguous, two_kings).status == "reference_ambiguous"
    assert execute(Query(relative=Relative(relation="right_of", ref=RefCard(rank="5"))), two_kings).indices == []
    assert execute(Query(relative=Relative(relation="left_of", ref=RefCard(rank="5"))), two_kings).indices == [0, 1]


def test_relative_then_extreme():
    query = Query(extreme="max_rank", relative=Relative(relation="right_of", ref=RefCard(rank="king", suit="hearts")))
    assert execute(query, THREE).indices == [2]  # parmi l'as et le 8 à droite du roi : l'as


def test_almost_aligned_cards_have_no_relation():
    aligned = scene(("king", "hearts", box(100, 0)), ("8", "clubs", box(105, 200)))  # 5 px d'écart pour des cartes de 40 px
    query = Query(relative=Relative(relation="left_of", ref=RefCard(rank="king", suit="hearts")))
    assert execute(query, aligned).indices == []


def test_positions_required_for_spatial_questions():
    no_boxes = scene(("king", "hearts", None), ("8", "clubs", None))
    assert execute(Query(spatial="leftmost"), no_boxes).status == "no_positions"
    assert execute(Query(suits=["hearts"]), no_boxes).indices == [0]  # sans question spatiale, les positions sont inutiles


def test_answer_types():
    assert execute(Query(answer="count", colors=["black"]), THREE).value == 2
    assert execute(Query(answer="exists", ranks=["2"]), THREE).value is False
    assert execute(Query(answer="exists", ranks=["ace"]), THREE).value is True


def test_schema_rejects_invalid_values():
    for bad in ('{"ranks": ["valet"]}', '{"suits": ["coeur"]}', '{"colors": ["rouge"]}', '{"unknown_field": 1}', '{"relative": {"relation": "left_of", "ref": {}}}', "pas du json"):
        try:
            Query.model_validate_json(bad)
        except ValidationError:
            continue
        raise AssertionError(f"accepté à tort : {bad}")


def test_schema_normalizes_equivalent_queries():
    assert Query.model_validate_json('{"suits": ["clubs", "hearts", "hearts"], "ranks": null}') == Query(suits=["hearts", "clubs"])
    query = Query(suits=["spades"], rank_conditions=[RankCondition(op="gt", rank="5")], extreme="max_rank")
    assert Query.model_validate_json(query.model_dump_json()) == query


def main():
    tests = [(name, fn) for name, fn in globals().items() if name.startswith("test_") and callable(fn)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"\n{len(tests)} tests passés")


if __name__ == "__main__":
    main()
