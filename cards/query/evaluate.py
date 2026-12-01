"""Évalue le système question -> requête -> cartes sur le jeu de test de cases.py.

Usage :
    python -m cards.query.evaluate --no-llm                  # valide l'exécuteur seul, sans LLM : doit donner 100 %
    python -m cards.query.evaluate                           # avec le LLM (Ollama, qwen2.5:7b par défaut)
    python -m cards.query.evaluate --model qwen2.5:3b --verbose
    python -m cards.query.evaluate --split-dir data/synthetic/test   # scènes réalistes du dataset

Deux niveaux, pour savoir d'où vient une erreur :
- sans LLM : execute(requête de référence) contre l'oracle écrit à part dans cases.py ;
- avec LLM : execute(requête du LLM) contre execute(requête de référence), sur les mêmes scènes.
  On compare les RÉSULTATS, pas les requêtes : deux formulations équivalentes comptent comme justes.
  L'égalité stricte des requêtes est donnée en plus, comme mesure secondaire.

Les scènes de chaque cas sont tirées pour que la moitié au moins aient une réponse non vide : sur des
scènes de 3 à 5 cartes tirées au hasard, « les as » donnerait presque toujours une liste vide,
et une réponse vide juste ne prouve rien.
"""

import argparse
import json
import random
import time
from pathlib import Path

from .cases import CASES
from .execute import answer_value, execute
from .scenes import load_scene_pool, random_scene
from .translate import DEFAULT_MODEL, EXAMPLES, OLLAMA_URL, OllamaError, parse_question


def scenes_for(case, draw, n, tries=3000):
    """n scènes, dont au moins la moitié où la réponse attendue est non vide."""
    wanted = 0 if case.oracle is None else (n + 1) // 2
    scenes = []
    for _ in range(tries):
        if len(scenes) >= wanted:
            break
        scene = draw()
        if case.oracle(scene["cards"]):
            scenes.append(scene)
    while len(scenes) < n:
        scenes.append(draw())
    return scenes


def reference_is_correct(case, scene):
    """execute(requête de référence) est-il d'accord avec l'oracle ?"""
    result = execute(case.query, scene)
    if case.query.unsupported:
        return result.status == "unsupported"
    expected = case.oracle(scene["cards"])
    if expected is None:
        return not result.ok  # carte repère absente ou ambiguë
    return result.ok and result.value == answer_value(case.query.answer, expected)


def same_result(a, b):
    return a.status == b.status and (not a.ok or a.value == b.value)


def dump(query):
    return query.model_dump_json(exclude_defaults=True)


def check_examples_not_in_cases():
    examples = {question.strip().lower() for question, _ in EXAMPLES}
    leaked = [case.question for case in CASES if case.question.strip().lower() in examples]
    if leaked:
        print(f"ATTENTION : questions de test présentes dans les exemples du prompt : {leaked}")


def run_reference(args, draw, rng):
    failures = 0
    for case in CASES:
        scenes = scenes_for(case, draw, args.n_scenes)
        wrong = sum(not reference_is_correct(case, scene) for scene in scenes)
        failures += wrong
        non_empty = sum(bool(case.oracle and case.oracle(s["cards"])) for s in scenes)
        if wrong or args.verbose:
            print(f"{len(scenes) - wrong}/{len(scenes)}  {case.question}  ({non_empty} scènes non vides)")
    total = len(CASES) * args.n_scenes
    print(f"\nExécuteur sans LLM : {total - failures}/{total} justes sur {len(CASES)} cas, {args.n_scenes} scènes par cas")
    return failures == 0


def run_llm(args, draw, rng):
    check_examples_not_in_cases()
    rows, latencies = [], []
    for case in CASES:
        scenes = scenes_for(case, draw, args.n_scenes)
        start = time.time()
        translation = parse_question(case.question, args.model, args.retries, args.host)
        latencies.append(time.time() - start)
        same = [same_result(execute(case.query, s), execute(translation.query, s)) for s in scenes]
        exact = translation.query == case.query
        rows.append({"question": case.question, "reference": dump(case.query), "got": dump(translation.query), "valid": translation.valid, "attempts": translation.attempts, "exact_query": exact, "same_results": sum(same), "n_scenes": len(same)})
        if args.verbose or not all(same):
            mark = "ok " if all(same) else "ÉCHEC"
            print(f"{mark}  {case.question}")
            if not all(same) or not exact:
                print(f"       attendu : {dump(case.query)}\n       obtenu  : {dump(translation.query)}" + ("" if translation.valid else f"\n       sortie invalide : {translation.error}"))
        else:
            print(f"ok     {case.question}")

    n = len(rows)
    scenes_ok = sum(r["same_results"] for r in rows)
    scenes_total = sum(r["n_scenes"] for r in rows)
    unsupported_ref = {r["question"] for r, c in zip(rows, CASES) if c.query.unsupported}
    got_unsupported = {r["question"] for r in rows if '"unsupported":true' in r["got"]}
    tp = len(unsupported_ref & got_unsupported)
    print(f"\nModèle {args.model} : {n} questions, {args.n_scenes} scènes chacune (seed {args.seed})")
    print(f"Questions entièrement justes : {sum(r['same_results'] == r['n_scenes'] for r in rows)}/{n}")
    print(f"Résultats justes (question × scène) : {scenes_ok / scenes_total:.3f}")
    print(f"Requête identique à la référence : {sum(r['exact_query'] for r in rows)}/{n}")
    print(f"Sorties invalides après réessai : {sum(not r['valid'] for r in rows)}, avec réessai utilisé : {sum(r['attempts'] > 1 for r in rows)}")
    print(f"Hors périmètre : {tp}/{len(unsupported_ref)} détectées, {len(got_unsupported - unsupported_ref)} fausses alertes")
    print(f"Temps moyen de traduction : {sum(latencies) / n:.1f} s")

    out = Path(args.out or f"runs/query_eval/{args.model.replace(':', '_')}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"model": args.model, "seed": args.seed, "rows": rows}, ensure_ascii=False, indent=1))
    print(f"Détail : {out}")


def main():
    parser = argparse.ArgumentParser(description="Évalue la traduction question -> requête et son exécution.")
    parser.add_argument("--no-llm", action="store_true", help="valide seulement l'exécuteur (requêtes de référence contre oracles)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--host", default=OLLAMA_URL)
    parser.add_argument("--retries", type=int, default=1, help="réessais si la sortie du LLM est invalide")
    parser.add_argument("--n-scenes", type=int, default=6, help="scènes par question")
    parser.add_argument("--split-dir", default=None, help="scènes d'un split du dataset (ex. data/synthetic/test) ; défaut : scènes aléatoires")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="détail JSON (défaut : runs/query_eval/<modèle>.json)")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    if args.split_dir:
        pool = load_scene_pool(args.split_dir)
        draw = lambda: rng.choice(pool)
    else:
        draw = lambda: random_scene(rng)

    try:
        if args.no_llm:
            raise SystemExit(0 if run_reference(args, draw, rng) else 1)
        run_llm(args, draw, rng)
    except OllamaError as error:
        raise SystemExit(error)


if __name__ == "__main__":
    main()
