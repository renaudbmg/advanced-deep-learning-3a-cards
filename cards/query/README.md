# Questions en langage naturel

Une question comme « les figures rouges à gauche de la dame de cœur » est traduite par un LLM en une **requête structurée** (JSON), puis exécutée en **Python** sur la scène détectée ([../detection/](../detection/)). Le LLM ne voit pas les cartes : il ne fait que comprendre la langue ; la logique (comparer des rangs, trouver la plus à gauche) est du code, donc exacte.

```
question ──► LLM ──► Query (JSON) ──► validation ──► execute() ──► cartes retenues
                                                          ▲
                                       scène (YOLO + group_corners)
```

## Utilisation

Depuis la racine du repo, avec [Ollama](https://ollama.com) lancé et `ollama pull qwen2.5:3b` :

```bash
python -m cards.query.test_execute                       # tests de l'exécuteur, sans LLM
python -m cards.query.evaluate --no-llm                  # exécuteur contre oracles : doit donner 100 %
python -m cards.query.evaluate --verbose                 # avec le LLM, sur le jeu de test de cases.py
python -m cards.query.ask -q "les figures rouges" --random 5
python -m cards.query.ask -q "les rois" --scene scene.json --image photo.jpg   # scene.json : sortie de predict.py
```

`ask` affiche la requête produite par le LLM avant la réponse : en cas d'erreur, c'est la première chose à regarder.

## Les fichiers

| Fichier | Rôle |
|---|---|
| [schema.py](schema.py) | Le langage : `Query`, en Pydantic. Sert aussi de schéma JSON imposé à la sortie du LLM. |
| [execute.py](execute.py) | `execute(query, scene)` → `Result` (statut, positions des cartes retenues). Python pur. |
| [translate.py](translate.py) | Prompt, exemples, appel d'Ollama, validation avec un réessai : `parse_question(question)`. |
| [cases.py](cases.py) | 43 questions avec leur requête de référence et un oracle écrit à part. |
| [scenes.py](scenes.py) | Scènes aléatoires, ou scènes de vérité terrain du dataset synthétique. |
| [evaluate.py](evaluate.py) | Mesure l'exécuteur seul, puis le système complet. |
| [ask.py](ask.py) | Point d'entrée : une question, une scène, une réponse. |
| [test_execute.py](test_execute.py) | Tests unitaires de l'exécuteur et du schéma. |

## Le langage de requête

Les filtres sont combinés en **ET** ; à l'intérieur d'une liste, c'est un **OU**. Puis, dans cet ordre : relation spatiale, extrême de rang, extrême de position (« la meilleure carte à gauche de la dame » = la meilleure parmi celles à gauche de la dame).

| Champ | Exemple |
|---|---|
| `answer` : `select` (défaut), `count`, `exists` | « combien de cœurs ? », « y a-t-il un as ? » |
| `suits`, `not_suits`, `colors`, `ranks`, `not_ranks` | « cœur ou trèfle », « pas de pique », « sauf les rois » |
| `rank_conditions` : liste de `{op, rank}` (`eq gt gte lt lte`), toutes vraies | « entre 5 et 9 » |
| `is_face` | « les figures » / « pas des figures » |
| `relative` : `{relation, ref}` (`left_of right_of above below`), `ref` = rang et/ou enseigne | « à gauche de la dame de cœur » |
| `extreme` : `max_rank`, `min_rank` | « la meilleure », « la plus faible » |
| `spatial` : `leftmost rightmost topmost bottommost` | « la carte la plus à gauche » |
| `unsupported` | « additionne les cartes », « les rois ou les cœurs » |

## Décisions

| Décision | Pourquoi |
|---|---|
| Un **DSL JSON** plutôt que du Python généré | Pas d'`exec` de code du LLM ; sortie contrainte par un schéma, donc fiable même avec un petit modèle ; le périmètre est documenté et testable. |
| Le LLM **ne voit pas la scène** | Prompt court, donc rapide. Les erreurs du traducteur et celles de YOLO ne se mélangent pas : on mesure chacune séparément. |
| Schéma **plat** | Un petit modèle remplit mieux une liste de champs qu'un arbre récursif. Prix : pas de OU entre critères de nature différente (« les rois ou les cœurs »), qui doit être signalé `unsupported`. |
| `Literal` sur enseignes, couleurs et rangs | Le LLM ne peut produire que des valeurs existantes ; les 13 rangs sont vérifiés à l'import contre `deck.RANKS`. |
| Valeurs normalisées (ordre canonique, `null` = liste vide, doublons retirés) | Deux requêtes équivalentes sont égales : la comparaison stricte des requêtes reste honnête. |
| `unsupported` et les erreurs de repère sont des **statuts**, pas des listes vides | Une réponse vide (« aucune carte rouge ») est une vraie réponse ; « question non comprise » ou « la dame n'est pas dans la scène » n'en sont pas, et l'interface doit le dire. |
| Convention de l'as hors de la requête (`ace_high`, 14 par défaut) | La question ne la contient jamais : ce n'est pas au LLM de la choisir. |
| Relations spatiales avec la **marge de `evaluate_real.py`** (1/4 de la taille moyenne des deux cartes) | Mêmes cas ambigus qu'à l'évaluation de la détection : deux cartes presque alignées ne sont ni à gauche ni à droite l'une de l'autre. |
| Égalités d'extrême : toutes les cartes à égalité sont gardées | Deux rois sont tous deux « la meilleure carte ». |

## L'évaluation ([evaluate.py](evaluate.py))

| Niveau | Mesure |
|---|---|
| `--no-llm` | `execute(requête de référence)` contre un oracle écrit à part dans `cases.py`. Valide l'exécuteur seul. |
| Avec LLM | `execute(requête du LLM)` contre `execute(requête de référence)` sur les mêmes scènes. On compare les **résultats** : `colors=["red"]` et `suits=["hearts","diamonds"]` comptent comme équivalents. L'égalité stricte des requêtes est donnée en plus. |
| Hors périmètre | Détection des questions `unsupported`, et fausses alertes. |

Sur des scènes de 3 à 5 cartes tirées au hasard, « les as » donne presque toujours une liste vide : une réponse vide juste ne prouve rien. `evaluate.py` tire donc les scènes de chaque question pour qu'**au moins la moitié aient une réponse non vide**.

Aucune question de `cases.py` n'est dans les exemples du prompt (`translate.EXAMPLES`) ; `evaluate.py` le vérifie. Les paraphrases proches restent possibles : pour une mesure finale, écrire des questions de test avant de toucher aux exemples, et ne plus modifier le prompt après.

## Limites connues

- **Pas de OU entre critères de nature différente**, ni de condition sur plusieurs cartes repères.
- **Position d'une carte à un seul coin détecté** : sa boîte est celle du coin, décalée par rapport au centre de la carte. Suffisant pour gauche/droite (voir les mesures de la détection), moins pour des relations fines.
- **Erreurs de détection** : avec un rappel réel de 0,87, « la meilleure carte » peut être fausse parce qu'une carte manque. À mesurer de bout en bout sur les vraies photos, avec les scènes produites par `predict.py`.
- Le jeu de test (43 questions) est écrit par une seule personne : il mesure la couverture du langage, pas la diversité des formulations d'utilisateurs réels.
