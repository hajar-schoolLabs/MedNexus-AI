# MedNexus-AI : partie recherche (retrieval), tâches S-M1 à S-M4

Responsable : Sanaa · Relectrice : Chaima

> **This system does not replace medical advice.** Exercice académique : ce système ne remplace
> pas un avis médical.

Ce document explique la première étape du pipeline MedNexus-AI : trouver, pour une question de
santé, les passages des fiches (OMS, ministère de la Santé) qui y répondent. Ces passages sont
ensuite réordonnés par le reranker DistilBERT (partie de Hajar et Chaima).

```
question ──► BM25 (top 20) ───────┐
         └─► embeddings (top 20) ─┴─► pool de candidats ──► reranker DistilBERT ──► passage affiché
             S-M1 / S-M2               S-M3                  (Hajar, Chaima)
                         S-M4 : Recall@k et MRR de BM25 et des embeddings
```

## 1. Les quatre tâches

| Tâche | Ce qu'elle fait | Code |
|---|---|---|
| **S-M1** BM25 | Classe les passages selon les mots qu'ils partagent avec la question, en donnant plus de poids aux mots rares | `BM25Retriever` dans `src/retrieval.py` |
| **S-M2** Embeddings | Transforme la question et les passages en vecteurs avec un modèle multilingue, et classe par similarité cosinus : trouve les passages qui ont le même sens avec d'autres mots | `EmbeddingRetriever` dans `src/retrieval.py` |
| **S-M3** Pool de candidats | Pour chaque question de test : le top 20 BM25 et le top 20 embeddings, dans un seul fichier, la même profondeur pour les deux méthodes | `build_candidate_pool`, commande `pool` |
| **S-M4** Évaluation | Recall@1, 5, 10, 20 et MRR de chaque méthode sur le jeu de test | `src/retrieval_evaluation.py` |

## 2. Les concepts

- **BM25 (Okapi)** : score = somme, sur les mots de la question présents dans le passage, de
  « rareté du mot × fréquence dans le passage », avec une correction pour la longueur du passage.
  Réglages : `k1 = 1.5`, `b = 0.75` (bibliothèque `rank-bm25`). Avant le calcul, le texte est mis en
  minuscules, les accents sont enlevés et les mots vides français et anglais sont retirés.
- **Embeddings** : modèle `intfloat/multilingual-e5-small` (le corpus est en français). Préfixes
  `query: ` pour la question et `passage: ` pour les passages (convention E5), vecteurs normalisés :
  le produit scalaire est la similarité cosinus. Les 2 193 passages sont encodés une seule fois et
  gardés en cache dans `data/cache/` (ignoré par git).
- **Pool de candidats** : le reranker ne cherche pas dans tout le corpus, il réordonne seulement ces
  candidats. Si le bon passage n'est pas dans le pool, le reranker ne peut pas le trouver.
- **Recall@k** : le passage gold de la question est-il dans les k premiers ? Avec un seul passage
  gold par question, **Recall@1 = Precision@1**, la métrique demandée par le sujet.
  **Recall@20** dit si le bon passage est dans le pool donné au reranker.
- **MRR** : moyenne de 1 / rang du premier bon passage (1er → 1 ; 2e → 0.5 ; absent → 0).
  Il récompense un bon passage placé haut, même s'il n'est pas 1er.

## 3. Entrées et sorties

| | Fichier | Contenu |
|---|---|---|
| Entrée (Rim, Hajar) | `data/splits/passages_split.jsonl` | 2 193 passages, 44 documents, 5 thèmes, avec un champ `split` (train / val / test) |
| Entrée (Hajar) | `data/evaluation/test_questions.csv` | Les 50 questions de test figées, 10 par thème, avec leur passage gold. **Version gardée par l'équipe : l'ancienne**, celle du pool et des annotations |
| Sortie (S-M3) | `data/candidates/test_candidates.csv` | 2 000 lignes = 50 questions × 2 méthodes × top 20, recherche dans les **365 passages du split test** seulement |
| Sortie (S-M4) | `results/retrieval_metrics.csv` | Le tableau Recall@k et MRR |
| Utilisé par l'équipe | `data/evaluation/mednexus_merged_test_candidate_pool.csv` | Le pool fusionné par Hajar à partir de mes candidats : 1 580 paires question–passage uniques, annotées à la main dans `MedNexus_final_annotations_1580_v0.csv` |

Colonnes de `test_candidates.csv` : `question_id, question, topic, retrieval_method` (`BM25` ou
`embedding`), `retrieval_rank, retrieval_score, passage_id, document_id, passage_topic,
gold_passage_id, is_gold, n_gold, passage_text`. Le fichier est en UTF-8 avec BOM pour qu'Excel
affiche bien les accents.

## 4. Résultats sur le jeu de test (50 questions)

Avec le passage gold (1 bon passage par question) :

| Méthode | Recall@1 (= P@1) | Recall@5 | Recall@10 | Recall@20 | MRR |
|---|---|---|---|---|---|
| BM25 | **0.62** | 0.82 | 0.90 | 0.94 | 0.707 |
| Embeddings | 0.48 | 0.80 | 0.88 | 0.94 | 0.629 |

Avec les annotations manuelles de l'équipe (un passage peut être pertinent même s'il n'est pas le gold) :

| Méthode | P@1 | Hit@5 | Hit@10 | Hit@20 | MRR | nDCG@10 |
|---|---|---|---|---|---|---|
| BM25 | **0.74** | 0.90 | 0.94 | 0.96 | 0.806 | 0.775 |
| Embeddings | **0.74** | 0.94 | 0.94 | 0.98 | **0.826** | 0.778 |

Ce qu'il faut retenir :
- BM25 est plus fort que les embeddings sur le passage gold : les questions de test ont été générées
  à partir d'un passage et reprennent souvent ses mots.
- Avec les annotations manuelles, les deux méthodes sont à égalité en P@1 (0.74) : c'est **la valeur
  que le reranker doit dépasser**.
- L'union des deux pools contient le passage gold pour **49 questions sur 50**. La question q039 est
  ratée par les deux : elle dit « isoniazide », le passage dit « INH » (rang 21 avec BM25, rang 57
  avec les embeddings). Le reranker ne peut donc pas réussir q039.

## 5. Les commandes

```bash
pip install -r requirements.txt
python -m pytest -q                       # tous les tests du projet

# chercher une question
python -m src.retrieval search data/splits/passages_split.jsonl "Quels sont les symptômes de la tuberculose ?" --method bm25 --k 3
python -m src.retrieval search data/splits/passages_split.jsonl "Quels sont les symptômes de la tuberculose ?" --method embeddings --k 3

# S-M3 : le pool de candidats (split test seulement)
python -m src.retrieval pool data/splits/passages_split.jsonl data/evaluation/test_questions.csv --split test --k 20 --out data/candidates/test_candidates.csv

# S-M4 : le tableau Recall@k / MRR
python -m src.retrieval_evaluation data/candidates/test_candidates.csv --out results/retrieval_metrics.csv
```

La commande `pool` s'arrête si un passage gold n'est pas dans le split choisi, et affiche toute
question qui n'a pas ses 20 candidats pour chaque méthode.

En Python :

```python
from src.retrieval import BM25Retriever, EmbeddingRetriever, load_passages

passages = load_passages("data/splits/passages_split.jsonl")
for retriever in (BM25Retriever(passages), EmbeddingRetriever(passages)):
    for p in retriever.search("Comment prévenir la grippe saisonnière ?", k=3):
        print(retriever.name, p["rank"], round(p["score"], 3), p["passage_id"], p["document_id"], p["page"])
```

Chaque résultat garde tous les champs du passage (`passage_id`, `document_id`, `topic`, `page`,
`url`, `text`…) et ajoute `rank` (1 = meilleur) et `score`.

## 6. Fichiers

| Fichier | Rôle |
|---|---|
| `src/retrieval.py` | `tokenize`, `load_passages`, `BM25Retriever`, `EmbeddingRetriever`, `filter_split`, `load_queries`, `build_candidate_pool`, `check_coverage`, `save_candidates`, ligne de commande |
| `src/retrieval_evaluation.py` | Recall@k et MRR à partir du pool (séparé de `src/evaluation.py`, qui est la partie de Chaima) |
| `tests/test_retrieval.py`, `tests/test_retrieval_evaluation.py` | 45 tests ; un faux encodeur remplace le modèle d'embeddings, donc aucun téléchargement |
| `tests/fixtures/passages_sample.jsonl` | 10 petits passages de test |
| `notebooks/3_baselines.ipynb` | Le notebook Kaggle qui lance S-M1 à S-M4 et montre les résultats (en français) |

## 7. Sur Kaggle

Le notebook `notebooks/3_baselines.ipynb` clone le dépôt (secret Kaggle `GITHUB_TOKEN`, car le dépôt
est privé), installe les bibliothèques, lance les tests, puis une recherche par méthode, le pool et
l'évaluation. Aucun GPU n'est nécessaire.

## 8. Limites

- 50 questions seulement : une question vaut 2 points de P@1.
- Les questions de test ont été générées par un LLM à partir d'un passage, ce qui favorise BM25.
- BM25 ne trouve un passage que s'il partage des mots avec la question (cas de q039 : « isoniazide »
  contre « INH »).
- Seules les paires du pool (top 20 de chaque méthode) ont été annotées à la main.
