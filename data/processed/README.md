# data/processed — passages prêts pour le RAG

Générés par `src/data_processing.py` à partir des PDF français listés dans `data/inventory.csv` (44 documents, 5 sujets).

| Fichier | Contenu | Passages | Usage |
|---|---|---|---|
| `passages.jsonl` | Corpus complet nettoyé | 2193 | Recherche (BM25, embeddings/FAISS) |
| `passages_v0.jsonl` | SOPK/SMOP + Diabète de type 2 seulement | environ 700 | Première version (v0) du pipeline |
| `passages_balanced.jsonl` | 100 passages par sujet, 30 maximum par document | 500 | Entraînement du reranker et jeu de test |

## Champs (un passage JSON par ligne)
`passage_id`, `document_id`, `topic`, `language`, `page`, `url`, `text`

## Traitement
Extraction PyMuPDF → nettoyage (en-têtes, pieds de page, références, sommaires, remerciements, abréviations, textes en autre langue) → découpage en passages d'environ 250 mots (chevauchement de 40 mots).

## Régénérer
python -m src.data_processing --pdf-dir data/raw_pdfs --inventory data/inventory.csv --out data/processed/passages.jsonl --balanced-out data/processed/passages_balanced.jsonl --per-doc 30

Les PDF ne sont pas dans le dépôt (`data/raw_pdfs/` est ignoré).