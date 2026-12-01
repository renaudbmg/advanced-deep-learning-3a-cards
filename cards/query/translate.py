"""Question en langage naturel -> Query, avec un LLM local (Ollama).

Le LLM ne voit pas la scène : seulement la question et la description du langage. Sa sortie est
contrainte par le schéma JSON de Query (les valeurs ne peuvent être que des enseignes, des rangs...
existants), puis validée par Pydantic ; en cas d'erreur, on lui renvoie le message une fois.

Usage :
    from cards.query.translate import parse_question
    translation = parse_question("quelles sont les figures rouges ?")
    translation.query   # Query(is_face=True, colors=["red"])
"""

import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from pydantic import ValidationError

from .schema import Query, RankCondition, RefCard, Relative

OLLAMA_URL = "http://localhost:11434"
DEFAULT_MODEL = "qwen2.5:3b"

SYSTEM_PROMPT = """Tu traduis une question sur des cartes à jouer (jeu de 52 cartes) en une requête JSON. Tu ne vois pas les cartes : tu ne réponds jamais à la question, tu la formalises. Réponds uniquement par le JSON, sans rien d'autre.

Champs, tous facultatifs (omets ceux qui ne servent pas) :
- "answer" : "select" pour montrer les cartes (par défaut), "count" pour « combien », "exists" pour « y a-t-il ».
- "suits" : enseignes demandées, parmi hearts (cœur), diamonds (carreau), clubs (trèfle), spades (pique). Plusieurs enseignes = l'une ou l'autre.
- "not_suits" : enseignes exclues (« pas de cœur », « sans les piques »).
- "colors" : "red" (cœur et carreau) ou "black" (trèfle et pique).
- "ranks" : rangs demandés, parmi 2 à 10, jack (valet), queen (dame), king (roi), ace (as). Les rangs sont des chaînes : "8", "king".
- "not_ranks" : rangs exclus (« sauf les rois »).
- "rank_conditions" : liste de comparaisons {"op", "rank"}, toutes doivent être vraies. op : eq, gt (meilleure que, supérieure à), gte (au moins), lt (plus faible que, inférieure à), lte (au plus). Ordre des rangs : 2 < 3 < ... < 10 < jack < queen < king < ace.
- "is_face" : true pour les figures (jack, queen, king), false pour « pas des figures ».
- "relative" : {"relation": left_of | right_of | above | below, "ref": {"rank": ..., "suit": ...}} pour les cartes situées à gauche, à droite, au-dessus, en dessous d'une carte repère, identifiée par son rang et/ou son enseigne.
- "extreme" : "max_rank" (la meilleure, la plus forte) ou "min_rank" (la plus faible, la plus petite). S'applique après les autres filtres.
- "spatial" : la carte extrême dans l'image : leftmost (la plus à gauche), rightmost, topmost (la plus haute), bottommost (la plus basse). S'applique après les autres filtres.
- "unsupported" : true si la question ne porte pas sur le rang, l'enseigne, la couleur ou la position des cartes (calcul, pronostic, description de l'image...), ou si elle demande un OU entre critères de nature différente (« les rois ou les cœurs »). Dans ce cas, n'indique aucun autre champ."""


def example(question, **fields):
    return question, Query(**fields)


def condition(op, rank):
    return RankCondition(op=op, rank=rank)


def relative(relation, rank=None, suit=None):
    return Relative(relation=relation, ref=RefCard(rank=rank, suit=suit))


# Exemples donnés au LLM (question -> requête). Aucune de ces questions n'est dans cases.py :
# evaluate.py vérifie qu'il n'y a pas de recouvrement, sinon la mesure serait biaisée.
EXAMPLES = [
    example("quelles sont les cartes de cœur ?", suits=["hearts"]),
    example("montre les trèfles", suits=["clubs"]),
    example("les cartes noires", colors=["black"]),
    example("which cards are red?", colors=["red"]),
    example("cartes de carreau ou de pique", suits=["diamonds", "spades"]),
    example("montre les dames", ranks=["queen"]),
    example("les 10", ranks=["10"]),
    example("les figures", is_face=True),
    example("celles qui ne sont pas des figures", is_face=False),
    example("cartes meilleures qu'un 4", rank_conditions=[condition("gt", "4")]),
    example("cartes plus faibles qu'un dix", rank_conditions=[condition("lt", "10")]),
    example("cartes qui valent au moins un roi", rank_conditions=[condition("gte", "king")]),
    example("cartes comprises entre 3 et 6", rank_conditions=[condition("gte", "3"), condition("lte", "6")]),
    example("les cartes rouges plus fortes qu'un 9", colors=["red"], rank_conditions=[condition("gt", "9")]),
    example("les valets noirs", ranks=["jack"], colors=["black"]),
    example("la carte la plus forte", extreme="max_rank"),
    example("la plus petite carte", extreme="min_rank"),
    example("la meilleure figure", is_face=True, extreme="max_rank"),
    example("la carte tout à gauche", spatial="leftmost"),
    example("la carte la plus haute dans l'image", spatial="topmost"),
    example("combien de piques ?", answer="count", suits=["spades"]),
    example("combien y a-t-il de cartes ?", answer="count"),
    example("y a-t-il un roi ?", answer="exists", ranks=["king"]),
    example("sans les carreaux", not_suits=["diamonds"]),
    example("toutes sauf les as", not_ranks=["ace"]),
    example("les cartes à gauche du roi de cœur", relative=relative("left_of", "king", "hearts")),
    example("les cartes sous la dame de trèfle", relative=relative("below", "queen", "clubs")),
    example("la meilleure carte à droite du 5 de pique", extreme="max_rank", relative=relative("right_of", "5", "spades")),
    example("additionne la valeur des cartes", unsupported=True),
    example("les as ou les piques", unsupported=True),
    example("qui va gagner la partie ?", unsupported=True),
    example("décris l'image", unsupported=True),
]


class OllamaError(RuntimeError):
    pass


def chat(model, messages, schema, host=OLLAMA_URL, timeout=600):
    """Une réponse du LLM, dont la forme est imposée par `schema` (JSON Schema)."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "format": schema,
        "options": {"temperature": 0, "num_ctx": 4096},  # déterministe ; le prompt avec exemples tient dans 4096
    }
    request = urllib.request.Request(f"{host}/api/chat", json.dumps(payload).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read())["message"]["content"]
    except urllib.error.HTTPError as error:
        if error.code == 404:
            raise OllamaError(f"Modèle introuvable dans Ollama. Télécharge-le avec : ollama pull {model}")
        raise OllamaError(f"Erreur Ollama {error.code} : {error.read().decode(errors='replace')}")
    except urllib.error.URLError:
        raise OllamaError(f"Impossible de joindre Ollama sur {host}. Installe-le (https://ollama.com) et lance l'application ou `ollama serve`.")


def build_messages(question):
    """Prompt système, puis les exemples comme échanges question/réponse, puis la vraie question."""
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for text, query in EXAMPLES:
        messages.append({"role": "user", "content": text})
        messages.append({"role": "assistant", "content": query.model_dump_json(exclude_defaults=True)})
    messages.append({"role": "user", "content": question})
    return messages


@dataclass
class Translation:
    query: Query  # Query(unsupported=True) si la traduction a échoué
    raw: str  # dernière sortie brute du LLM
    attempts: int
    valid: bool  # False : aucune sortie valide, la requête est un repli « unsupported »
    error: str = ""


def parse_question(question, model=DEFAULT_MODEL, retries=1, host=OLLAMA_URL, chat_fn=chat):
    """Traduit la question en Query. En cas de sortie invalide, renvoie l'erreur au LLM, `retries` fois."""
    messages = build_messages(question)
    schema = Query.model_json_schema()
    raw, error = "", ""
    for attempt in range(1, retries + 2):
        raw = chat_fn(model, messages, schema, host)
        try:
            return Translation(Query.model_validate_json(raw), raw, attempt, True)
        except ValidationError as exc:
            error = str(exc)[:500]
            messages += [{"role": "assistant", "content": raw}, {"role": "user", "content": f"Sortie invalide : {error}\nRéponds à nouveau par un JSON valide."}]
    return Translation(Query(unsupported=True), raw, retries + 1, False, error)
