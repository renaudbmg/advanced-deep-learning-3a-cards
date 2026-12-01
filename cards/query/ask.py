"""Pose une question sur une scène : question -> requête (LLM) -> cartes retenues (Python).

Usage :
    python -m cards.query.ask -q "les figures rouges" --scene scene.json
    python -m cards.query.ask -q "la meilleure carte à gauche de la dame de cœur" --random 5 --seed 1
    python -m cards.query.ask --query-json '{"colors": ["red"]}' --random 4     # sans LLM : exécute la requête telle quelle
    python -m cards.query.ask -q "les rois" --scene scene.json --image photo.jpg # écrit photo annotée dans runs/ask/

La scène est le JSON produit par `python -m cards.detection.predict` ({"cards": [...]}).
Affiche la requête produite par le LLM : c'est ce qui permet de voir tout de suite ce qu'il a compris.
"""

import argparse
import json
import random
from pathlib import Path

from .execute import execute
from .scenes import random_scene
from .schema import Query
from .translate import DEFAULT_MODEL, OLLAMA_URL, OllamaError, parse_question


def main():
    parser = argparse.ArgumentParser(description="Pose une question sur les cartes d'une scène.")
    parser.add_argument("-q", "--question")
    parser.add_argument("--query-json", help="requête JSON à exécuter directement, sans LLM")
    parser.add_argument("--scene", help="JSON produit par predict.py")
    parser.add_argument("--random", type=int, metavar="N", help="scène aléatoire de N cartes, avec positions")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image", help="image de la scène : écrit une copie annotée avec les cartes retenues")
    parser.add_argument("--out", default=None, help="image annotée (défaut : runs/ask/<nom>.jpg)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--host", default=OLLAMA_URL)
    parser.add_argument("--no-ace-high", action="store_true", help="l'as vaut 1 au lieu de 14")
    args = parser.parse_args()

    if not (args.question or args.query_json):
        parser.error("donne une question (-q) ou une requête (--query-json)")
    if args.scene:
        scene = json.loads(Path(args.scene).read_text())
    elif args.random:
        scene = random_scene(random.Random(args.seed), args.random)
    else:
        parser.error("donne une scène (--scene) ou --random N")

    print("Scène    : " + ", ".join(f"{c['name']} (x={(c['box'][0] + c['box'][2]) // 2})" if c.get("box") else c["name"] for c in scene["cards"]))
    try:
        if args.query_json:
            query = Query.model_validate_json(args.query_json)
        else:
            translation = parse_question(args.question, args.model, host=args.host)
            query = translation.query
            if not translation.valid:
                print(f"Traduction invalide après {translation.attempts} essais : {translation.error}")
    except OllamaError as error:
        raise SystemExit(error)

    print(f"Requête  : {query.model_dump_json(exclude_defaults=True)}")
    result = execute(query, scene, ace_high=not args.no_ace_high)
    if not result.ok:
        print(f"Réponse  : impossible ({result.status}) — {result.message}")
        return
    kept = result.cards(scene)
    names = ", ".join(c["name"] for c in kept) or "aucune carte"
    if query.answer == "count":
        print(f"Réponse  : {result.value} ({names})")
    elif query.answer == "exists":
        print(f"Réponse  : {'oui' if result.value else 'non'} ({names})")
    else:
        print(f"Réponse  : {names}")

    if args.image:
        from PIL import Image

        from ..detection.predict import draw_scene

        out = Path(args.out or f"runs/ask/{Path(args.image).stem}.jpg")
        out.parent.mkdir(parents=True, exist_ok=True)
        draw_scene(Image.open(args.image), {"cards": kept}).save(out)
        print(f"Image annotée : {out}")


if __name__ == "__main__":
    main()
