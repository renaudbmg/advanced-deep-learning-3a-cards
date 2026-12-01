"""Exécute une requête (schema.py) sur une scène (predict.py) : Python pur, aucun LLM.

Ordre d'application : filtres d'attributs, puis relation spatiale à une carte repère, puis extrême
de rang, puis extrême de position. « La meilleure carte à gauche de la dame » se lit donc :
parmi les cartes à gauche de la dame, la meilleure.

Le résultat distingue une réponse vide (aucune carte ne correspond : statut « ok ») d'une question
qu'on n'a pas pu traiter (statut « unsupported », « reference_not_found », « reference_ambiguous »,
« no_positions ») : l'interface doit dire autre chose dans ces cas.
"""

import operator
from dataclasses import dataclass, field

from ..deck import DECK, RANKS
from .schema import Query

# Une relation « à gauche de » n'est comptée que si l'écart dépasse cette part de la taille moyenne
# des deux cartes : même convention que evaluate_real.py (cartes presque alignées = ambigu).
RELATION_MARGIN = 0.25

COMPARE = {"eq": operator.eq, "gt": operator.gt, "gte": operator.ge, "lt": operator.lt, "lte": operator.le}


def rank_value(rank, ace_high=True):
    """2 -> 2, ..., king -> 13, ace -> 14 (ou 1 si ace_high est faux)."""
    if rank == "ace":
        return 14 if ace_high else 1
    return RANKS.index(rank) + 2


def center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def answer_value(answer, indices):
    """La réponse sous une forme comparable : cartes, nombre, ou booléen."""
    if answer == "count":
        return len(indices)
    if answer == "exists":
        return bool(indices)
    return tuple(indices)


@dataclass
class Result:
    status: str  # ok | unsupported | reference_not_found | reference_ambiguous | no_positions
    indices: list = field(default_factory=list)  # positions des cartes retenues dans scene["cards"]
    answer: str = "select"
    message: str = ""

    @property
    def ok(self):
        return self.status == "ok"

    @property
    def value(self):
        return answer_value(self.answer, self.indices)

    def cards(self, scene):
        return [scene["cards"][i] for i in self.indices]


def matches(card, query, ace_high):
    """La carte (un élément de DECK) passe-t-elle les filtres d'attributs ?"""
    value = rank_value(card.rank, ace_high)
    if query.suits and card.suit not in query.suits:
        return False
    if query.not_suits and card.suit in query.not_suits:
        return False
    if query.colors and card.color not in query.colors:
        return False
    if query.ranks and card.rank not in query.ranks:
        return False
    if query.not_ranks and card.rank in query.not_ranks:
        return False
    if query.is_face is not None and card.is_face != query.is_face:
        return False
    return all(COMPARE[c.op](value, rank_value(c.rank, ace_high)) for c in query.rank_conditions)


def relation_holds(relation, box, ref_box):
    (x, y), (rx, ry) = center(box), center(ref_box)
    width = ((box[2] - box[0]) + (ref_box[2] - ref_box[0])) / 2
    height = ((box[3] - box[1]) + (ref_box[3] - ref_box[1])) / 2
    return {
        "left_of": x < rx - RELATION_MARGIN * width,
        "right_of": x > rx + RELATION_MARGIN * width,
        "above": y < ry - RELATION_MARGIN * height,
        "below": y > ry + RELATION_MARGIN * height,
    }[relation]


def describe_ref(ref):
    return " ".join(part for part in (ref.rank, "of " + ref.suit if ref.suit else None) if part) or "carte"


def execute(query: Query, scene, ace_high=True):
    cards = scene["cards"]
    if query.unsupported:
        return Result("unsupported", answer=query.answer, message="Question hors du périmètre du système.")
    if (query.relative or query.spatial) and any(c.get("box") is None for c in cards):
        return Result("no_positions", answer=query.answer, message="Les cartes n'ont pas de position.")

    keep = [i for i, c in enumerate(cards) if matches(DECK[c["class_id"]], query, ace_high)]

    if query.relative:
        ref = query.relative.ref
        refs = [
            i
            for i, c in enumerate(cards)
            if (ref.rank is None or DECK[c["class_id"]].rank == ref.rank) and (ref.suit is None or DECK[c["class_id"]].suit == ref.suit)
        ]
        if not refs:
            return Result("reference_not_found", answer=query.answer, message=f"Carte repère absente de la scène : {describe_ref(ref)}.")
        if len(refs) > 1:
            return Result("reference_ambiguous", answer=query.answer, message=f"Plusieurs cartes repères possibles : {describe_ref(ref)}.")
        ref_box = cards[refs[0]]["box"]
        keep = [i for i in keep if i != refs[0] and relation_holds(query.relative.relation, cards[i]["box"], ref_box)]

    if keep and query.extreme:
        values = {i: rank_value(DECK[cards[i]["class_id"]].rank, ace_high) for i in keep}
        target = (max if query.extreme == "max_rank" else min)(values.values())
        keep = [i for i in keep if values[i] == target]  # égalités : toutes les cartes à égalité

    if keep and query.spatial:
        axis, pick = {"leftmost": (0, min), "rightmost": (0, max), "topmost": (1, min), "bottommost": (1, max)}[query.spatial]
        target = pick(center(cards[i]["box"])[axis] for i in keep)
        keep = [i for i in keep if center(cards[i]["box"])[axis] == target]

    return Result("ok", keep, query.answer)
