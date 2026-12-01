"""Des scènes au format de predict.py, pour tester l'exécuteur et le traducteur sans passer par YOLO.

Deux sources : des scènes aléatoires (positions tirées au hasard), ou celles du dataset synthétique
(positions réalistes, vérité terrain sans erreur de détection).
"""

import json
from pathlib import Path

from ..deck import DECK


def random_scene(rng, n_cards=None, size=384):
    """Des cartes distinctes à des positions aléatoires (elles peuvent se recouvrir). rng : random.Random."""
    n_cards = n_cards or rng.randint(3, 5)
    cards = []
    for class_id in rng.sample(range(len(DECK)), n_cards):
        width = rng.randint(50, 110)
        height = int(width * 1.4)
        x, y = rng.randint(0, size - width), rng.randint(0, size - height)
        cards.append({"name": DECK[class_id].name, "class_id": class_id, "box": [x, y, x + width, y + height], "corners": [], "confidence": 1.0})
    return {"image_size": [size, size], "cards": cards}


def scene_from_annotation(item, size=384):
    """Scène de vérité terrain d'une image du dataset : la boîte d'une carte est l'union de ses deux coins."""
    cards = []
    for card in item["cards"]:
        boxes = [corner["box"] for corner in card["corners"]]
        box = [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
        cards.append({"name": card["name"], "class_id": card["class_id"], "box": box, "corners": boxes, "confidence": 1.0})
    return {"image_size": [size, size], "cards": cards}


def load_scene_pool(split_dir):
    """Les scènes d'au moins 2 cartes d'un split du dataset (data/synthetic/test par exemple)."""
    items = json.loads((Path(split_dir) / "annotations.json").read_text())["items"]
    return [scene_from_annotation(item) for item in items if len(item["cards"]) >= 2]
