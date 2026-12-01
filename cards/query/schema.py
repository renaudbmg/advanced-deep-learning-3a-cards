"""Le langage de requête : ce que le LLM doit produire à partir d'une question.

Une requête est un objet plat : des filtres combinés en ET, puis (dans cet ordre) une relation
spatiale à une carte repère, un extrême de rang, un extrême de position. Les listes d'un même champ
sont combinées en OU (« cœur ou trèfle »). Le OU entre critères de nature différente
(« les rois ou les cœurs ») n'est pas exprimable : le LLM doit répondre `unsupported`.

La convention de l'as (14 ou 1) n'est pas dans la requête : la question ne la contient pas,
c'est un paramètre de l'exécuteur.
"""

from typing import Literal, Optional, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..deck import RANKS, SUITS

Suit = Literal["hearts", "diamonds", "clubs", "spades"]
Color = Literal["red", "black"]
Rank = Literal["2", "3", "4", "5", "6", "7", "8", "9", "10", "jack", "queen", "king", "ace"]

# Le schéma ne doit jamais diverger du paquet de cartes
assert list(get_args(Rank)) == RANKS and list(get_args(Suit)) == SUITS

# Ordre canonique des valeurs : deux requêtes équivalentes s'écrivent de la même façon
CANONICAL_ORDER = [*SUITS, "red", "black", *RANKS]


class RankCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    op: Literal["eq", "gt", "gte", "lt", "lte"]
    rank: Rank


class RefCard(BaseModel):
    """Carte repère d'une relation spatiale, identifiée par son rang et/ou son enseigne."""

    model_config = ConfigDict(extra="forbid")
    rank: Optional[Rank] = None
    suit: Optional[Suit] = None

    @model_validator(mode="after")
    def needs_rank_or_suit(self):
        if self.rank is None and self.suit is None:
            raise ValueError("la carte repère doit avoir un rang ou une enseigne")
        return self


class Relative(BaseModel):
    model_config = ConfigDict(extra="forbid")
    relation: Literal["left_of", "right_of", "above", "below"]
    ref: RefCard


class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: Literal["select", "count", "exists"] = "select"  # montrer les cartes, les compter, ou dire s'il y en a
    suits: list[Suit] = Field(default_factory=list)  # « cœur ou trèfle »
    not_suits: list[Suit] = Field(default_factory=list)  # « pas de carreau »
    colors: list[Color] = Field(default_factory=list)  # « les rouges »
    ranks: list[Rank] = Field(default_factory=list)  # « les rois », « les 8 »
    not_ranks: list[Rank] = Field(default_factory=list)  # « sauf les as »
    rank_conditions: list[RankCondition] = Field(default_factory=list)  # toutes vraies : « entre 5 et 9 »
    is_face: Optional[bool] = None  # « les figures » (True), « pas des figures » (False)
    relative: Optional[Relative] = None  # « à gauche de la dame de cœur »
    extreme: Optional[Literal["max_rank", "min_rank"]] = None  # « la meilleure », « la plus faible »
    spatial: Optional[Literal["leftmost", "rightmost", "topmost", "bottommost"]] = None  # « la plus à gauche »
    unsupported: bool = False  # question hors périmètre : aucun autre champ n'est utilisé

    @field_validator("suits", "not_suits", "colors", "ranks", "not_ranks", mode="before")
    @classmethod
    def none_is_empty(cls, value):
        return [] if value is None else value

    @field_validator("rank_conditions", mode="before")
    @classmethod
    def none_is_empty_conditions(cls, value):
        return [] if value is None else value

    @field_validator("suits", "not_suits", "colors", "ranks", "not_ranks", mode="after")
    @classmethod
    def canonical(cls, values):
        return sorted(set(values), key=CANONICAL_ORDER.index)
