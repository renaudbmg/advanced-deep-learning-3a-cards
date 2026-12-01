"""Jeu de test : question, requête de référence écrite à la main, et réponse attendue calculée à part.

Chaque cas a trois éléments :
- la question, telle qu'un utilisateur la poserait ;
- la requête de référence (Query), ce que le LLM devrait produire ;
- un « oracle » : une fonction écrite directement en Python, sans passer par execute.py, qui donne les
  positions des cartes attendues dans une liste de cartes (None si la carte repère est absente ou ambiguë).

L'oracle valide l'exécuteur (evaluate.py --no-llm) ; l'exécuteur validé sert ensuite de référence pour le LLM.
Aucune de ces questions n'est dans translate.EXAMPLES.
"""

from dataclasses import dataclass
from typing import Callable, Optional

from ..deck import DECK, RANKS
from .execute import RELATION_MARGIN, center
from .schema import Query, RankCondition, RefCard, Relative


@dataclass(frozen=True)
class Case:
    question: str
    query: Query
    oracle: Optional[Callable] = None  # None pour les questions hors périmètre


# --- Oracles : du Python direct, volontairement différent de execute.py --------------------------


def value(card):
    return 14 if card.rank == "ace" else RANKS.index(card.rank) + 2


def attrs(card):
    return DECK[card["class_id"]]


def pick(predicate):
    return lambda cards: [i for i, c in enumerate(cards) if predicate(attrs(c))]


def best(predicate, choose):
    """Les cartes qui passent `predicate` et ont le rang le plus haut (choose=max) ou le plus bas (choose=min)."""

    def oracle(cards):
        pool = [i for i, c in enumerate(cards) if predicate(attrs(c))]
        if not pool:
            return []
        target = choose(value(attrs(cards[i])) for i in pool)
        return [i for i in pool if value(attrs(cards[i])) == target]

    return oracle


def farthest(predicate, axis, choose):
    """Les cartes qui passent `predicate` et sont les plus à gauche / droite / haut / bas (axis 0 = x, 1 = y)."""

    def oracle(cards):
        pool = [i for i, c in enumerate(cards) if predicate(attrs(c))]
        if not pool:
            return []
        target = choose(center(cards[i]["box"])[axis] for i in pool)
        return [i for i in pool if center(cards[i]["box"])[axis] == target]

    return oracle


def beside(predicate, ref_predicate, relation, choose=None):
    """Les cartes qui passent `predicate` et sont dans la relation voulue avec l'unique carte repère ;
    avec `choose`, seulement celles de plus haut (max) ou plus bas (min) rang."""

    def oracle(cards):
        refs = [c for c in cards if ref_predicate(attrs(c))]
        if len(refs) != 1:
            return None
        ref = refs[0]
        pool = []
        for i, c in enumerate(cards):
            if c is ref or not predicate(attrs(c)):
                continue
            (x, y), (rx, ry) = center(c["box"]), center(ref["box"])
            width = ((c["box"][2] - c["box"][0]) + (ref["box"][2] - ref["box"][0])) / 2
            height = ((c["box"][3] - c["box"][1]) + (ref["box"][3] - ref["box"][1])) / 2
            holds = {
                "left_of": x < rx - RELATION_MARGIN * width,
                "right_of": x > rx + RELATION_MARGIN * width,
                "above": y < ry - RELATION_MARGIN * height,
                "below": y > ry + RELATION_MARGIN * height,
            }[relation]
            if holds:
                pool.append(i)
        if choose and pool:
            target = choose(value(attrs(cards[i])) for i in pool)
            pool = [i for i in pool if value(attrs(cards[i])) == target]
        return pool

    return oracle


def cond(op, rank):
    return RankCondition(op=op, rank=rank)


def is_card(rank, suit):
    return lambda card: card.rank == rank and card.suit == suit


def anything(card):
    return True


# --- Les cas ---------------------------------------------------------------------------------------

CASES = [
    # Un seul critère
    Case("montre-moi les cartes de carreau", Query(suits=["diamonds"]), pick(lambda c: c.suit == "diamonds")),
    Case("je veux voir les piques", Query(suits=["spades"]), pick(lambda c: c.suit == "spades")),
    Case("quelles sont les cartes rouges ?", Query(colors=["red"]), pick(lambda c: c.color == "red")),
    Case("cartes noires uniquement", Query(colors=["black"]), pick(lambda c: c.color == "black")),
    Case("les cœurs et les trèfles", Query(suits=["hearts", "clubs"]), pick(lambda c: c.suit in ("hearts", "clubs"))),
    Case("toutes les figures", Query(is_face=True), pick(lambda c: c.is_face)),
    Case("les cartes qui ne sont pas des figures", Query(is_face=False), pick(lambda c: not c.is_face)),
    Case("où sont les as ?", Query(ranks=["ace"]), pick(lambda c: c.rank == "ace")),
    Case("les rois et les dames", Query(ranks=["queen", "king"]), pick(lambda c: c.rank in ("queen", "king"))),
    Case("les 8", Query(ranks=["8"]), pick(lambda c: c.rank == "8")),
    Case("pas de cœur", Query(not_suits=["hearts"]), pick(lambda c: c.suit != "hearts")),
    Case("tout sauf les rois", Query(not_ranks=["king"]), pick(lambda c: c.rank != "king")),
    # Comparaisons de rang
    Case("cartes supérieures à 5", Query(rank_conditions=[cond("gt", "5")]), pick(lambda c: value(c) > 5)),
    Case("quelles cartes sont plus faibles qu'un 8 ?", Query(rank_conditions=[cond("lt", "8")]), pick(lambda c: value(c) < 8)),
    Case("cartes de valeur au moins égale au valet", Query(rank_conditions=[cond("gte", "jack")]), pick(lambda c: value(c) >= 11)),
    Case("cartes entre 5 et 9 inclus", Query(rank_conditions=[cond("gte", "5"), cond("lte", "9")]), pick(lambda c: 5 <= value(c) <= 9)),
    # Combinaisons de filtres
    Case("les figures rouges", Query(is_face=True, colors=["red"]), pick(lambda c: c.is_face and c.color == "red")),
    Case("cartes rouges au-dessus de 7", Query(colors=["red"], rank_conditions=[cond("gt", "7")]), pick(lambda c: c.color == "red" and value(c) > 7)),
    Case("show me the black aces", Query(ranks=["ace"], colors=["black"]), pick(lambda c: c.rank == "ace" and c.color == "black")),
    # Extrêmes de rang
    Case("quelle est la meilleure carte ?", Query(extreme="max_rank"), best(anything, max)),
    Case("la carte la plus faible", Query(extreme="min_rank"), best(anything, min)),
    Case("what is the highest card?", Query(extreme="max_rank"), best(anything, max)),
    Case("la meilleure carte noire", Query(colors=["black"], extreme="max_rank"), best(lambda c: c.color == "black", max)),
    Case("la plus forte des figures", Query(is_face=True, extreme="max_rank"), best(lambda c: c.is_face, max)),
    # Extrêmes de position
    Case("quelle carte est la plus à gauche ?", Query(spatial="leftmost"), farthest(anything, 0, min)),
    Case("la plus à droite", Query(spatial="rightmost"), farthest(anything, 0, max)),
    Case("la carte du haut", Query(spatial="topmost"), farthest(anything, 1, min)),
    Case("la carte tout en bas", Query(spatial="bottommost"), farthest(anything, 1, max)),
    Case("le roi le plus à droite", Query(ranks=["king"], spatial="rightmost"), farthest(lambda c: c.rank == "king", 0, max)),
    # Compter, tester l'existence
    Case("combien de cœurs ?", Query(answer="count", suits=["hearts"]), pick(lambda c: c.suit == "hearts")),
    Case("combien de cartes en tout ?", Query(answer="count"), pick(anything)),
    Case("combien de figures noires y a-t-il ?", Query(answer="count", is_face=True, colors=["black"]), pick(lambda c: c.is_face and c.color == "black")),
    Case("how many spades are there?", Query(answer="count", suits=["spades"]), pick(lambda c: c.suit == "spades")),
    Case("y a-t-il un as ?", Query(answer="exists", ranks=["ace"]), pick(lambda c: c.rank == "ace")),
    Case("est-ce qu'il y a la dame de pique ?", Query(answer="exists", ranks=["queen"], suits=["spades"]), pick(is_card("queen", "spades"))),
    # Relations à une carte repère
    Case(
        "les cartes à gauche de la dame de cœur",
        Query(relative=Relative(relation="left_of", ref=RefCard(rank="queen", suit="hearts"))),
        beside(anything, is_card("queen", "hearts"), "left_of"),
    ),
    Case(
        "ce qui est au-dessus du roi de pique",
        Query(relative=Relative(relation="above", ref=RefCard(rank="king", suit="spades"))),
        beside(anything, is_card("king", "spades"), "above"),
    ),
    Case(
        "les cartes rouges à droite du 7 de trèfle",
        Query(colors=["red"], relative=Relative(relation="right_of", ref=RefCard(rank="7", suit="clubs"))),
        beside(lambda c: c.color == "red", is_card("7", "clubs"), "right_of"),
    ),
    Case(
        "la meilleure carte sous l'as de cœur",
        Query(extreme="max_rank", relative=Relative(relation="below", ref=RefCard(rank="ace", suit="hearts"))),
        beside(anything, is_card("ace", "hearts"), "below", max),
    ),
    # Hors périmètre : le système doit le dire plutôt qu'inventer une réponse
    Case("quelle est la somme des cartes ?", Query(unsupported=True)),
    Case("les rois ou les cœurs", Query(unsupported=True)),
    Case("quel temps fera-t-il demain ?", Query(unsupported=True)),
    Case("de quelle couleur est le fond de l'image ?", Query(unsupported=True)),
]
