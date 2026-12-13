"""MedNexus-AI demo (task C-M2): BM25 + embedding retrieval, then the DistilBERT reranker."""
import csv
import html
import os

import gradio as gr

from src.retrieval import BM25Retriever, EmbeddingRetriever, load_passages

ALL_TOPICS = "Tous les thèmes"
SNIPPET_CHARS = 450
MINI_CHARS = 220
RESULTS_DIR = os.environ.get("RESULTS_DIR", "results")

PASSAGES = load_passages(os.environ.get("PASSAGES_PATH", "data/splits/passages_split.jsonl"))
RETRIEVERS = [BM25Retriever(PASSAGES)]
if os.environ.get("USE_EMBEDDINGS", "1") == "1":
    RETRIEVERS.append(EmbeddingRetriever(PASSAGES))
TOPICS = [ALL_TOPICS] + sorted({p["topic"] for p in PASSAGES})

MODEL_DIR = os.environ.get("RERANKER_DIR", "models/best_model_v0")   # Run01, Hajar's checkpoint
RERANKER = None
try:
    from src.reranker import Reranker
    if os.path.isfile(os.path.join(MODEL_DIR, "model.safetensors")):
        RERANKER = Reranker(MODEL_DIR)
except ImportError as error:
    print(f"Reranker indisponible : {error}")

EXAMPLES = ["Quels sont les symptômes de la tuberculose ?",
            "Comment prévenir la grippe saisonnière ?",
            "Quelle valeur de tension artérielle définit l'hypertension ?"]

CSS = """
.mn-header {padding: 22px 26px; border-radius: 14px; color: #fff; margin-bottom: 12px;
            background: linear-gradient(135deg, #0f766e 0%, #2563eb 100%);}
.mn-header h1 {margin: 0; font-size: 1.9rem; color: #fff;}
.mn-header p {margin: 6px 0 0; opacity: .92;}
.mn-warning {padding: 12px 16px; border-radius: 10px; border: 1px solid #f59e0b;
             background: rgba(245, 158, 11, .13); margin-bottom: 14px; font-size: .93rem;}
.mn-summary {font-size: .88rem; opacity: .75; margin: 8px 0 2px;}
.mn-note {padding: 12px 16px; border-radius: 10px; border: 1px dashed rgba(127,127,127,.6);
          margin: 12px 0;}
.mn-card {border: 1px solid rgba(127,127,127,.35); border-radius: 12px; padding: 16px 18px;
          margin: 12px 0; background: rgba(127,127,127,.07);}
.mn-top {display: flex; justify-content: space-between; align-items: center; gap: 10px;
         flex-wrap: wrap; margin-bottom: 8px;}
.mn-rank {font-weight: 700; font-size: 1.15rem;}
.mn-chip {display: inline-block; padding: 2px 12px; border-radius: 999px; font-size: .78rem;
          background: rgba(37, 99, 235, .18); border: 1px solid rgba(37, 99, 235, .45);}
.mn-score {font-size: .88rem; margin-bottom: 10px;}
.mn-bar {height: 8px; border-radius: 999px; background: rgba(127,127,127,.3);
         margin-top: 4px; overflow: hidden;}
.mn-fill {height: 100%; border-radius: 999px;
          background: linear-gradient(90deg, #14b8a6, #2563eb);}
.mn-text {line-height: 1.6; margin: 8px 0;}
.mn-card details {margin: 6px 0;}
.mn-card summary {cursor: pointer; color: #2563eb; font-size: .9rem;}
.mn-meta {font-size: .82rem; opacity: .75; margin-top: 10px;}
.mn-cols {display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-top: 10px;}
@media (max-width: 900px) {.mn-cols {grid-template-columns: 1fr;}}
.mn-col h3 {margin: 0 0 4px; font-size: 1.05rem;}
.mn-col .mn-sub {font-size: .8rem; opacity: .7; margin-bottom: 4px;}
.mn-mini {border: 1px solid rgba(127,127,127,.35); border-radius: 10px; padding: 10px 12px;
          margin: 8px 0; background: rgba(127,127,127,.07); font-size: .9rem;}
.mn-mini .mn-text {margin: 6px 0; line-height: 1.5;}
.mn-moved {display: inline-block; font-size: .78rem; padding: 1px 8px; border-radius: 999px;
           background: rgba(20, 184, 166, .2); border: 1px solid rgba(20, 184, 166, .5);}
.mn-table {border-collapse: collapse; width: 100%; margin: 8px 0 14px; font-size: .92rem;}
.mn-table th, .mn-table td {padding: 7px 12px; text-align: left;
                            border-bottom: 1px solid rgba(127,127,127,.3);}
.mn-table th {background: rgba(127,127,127,.15);}
.mn-section h3 {margin: 18px 0 4px;}
.mn-footer {text-align: center; font-size: .8rem; opacity: .6; margin-top: 18px;}
"""

HEADER = """
<style>""" + CSS + """</style>
<div class="mn-header">
  <h1>🩺 MedNexus-AI</h1>
  <p>Posez une question de santé en français : le système retrouve les passages des fiches
     OMS et du ministère de la Santé qui y répondent.</p>
</div>
<div class="mn-warning">
  ⚠️ <b>This system does not replace medical advice.</b>
  Ce système ne remplace pas un avis médical : exercice académique sur des fiches
  de santé publique (OMS, ministère de la Santé).
</div>
"""


# ---------- retrieval and reranking ----------

def search_all(question, topic):
    """Full ranked list of each retriever, restricted to the chosen topic: [(name, passages)]."""
    out = []
    for retriever in RETRIEVERS:
        results = retriever.search(question, k=len(PASSAGES))
        if topic != ALL_TOPICS:
            results = [p for p in results if p["topic"] == topic]
        out.append((retriever.name, results))
    return out


def build_pool(lists, k):
    """Union of the top-k of each retriever, best retrieval rank first: [(passage, rank, method)]."""
    best = {}
    for name, results in lists:
        for rank, p in enumerate(results[:k], start=1):
            if p["passage_id"] not in best or rank < best[p["passage_id"]][1]:
                best[p["passage_id"]] = (p, rank, name)
    return sorted(best.values(), key=lambda item: item[1])


def candidates_for(question, topic, k):
    return build_pool(search_all(question, topic), k)


def rerank_pool(question, pool):
    """[(item, score)] sorted by reranker score, best first."""
    scores = RERANKER.score(question, [p["text"] for p, _, _ in pool])
    return sorted(zip(pool, scores), key=lambda item: -item[1])


# ---------- small HTML helpers ----------

def note(message):
    return f'<div class="mn-note">{html.escape(message)}</div>'


def source_link(p):
    source = f"{p['document_id']}, page {p.get('page', '?')}"
    url = str(p.get("url", ""))
    if url.startswith(("http://", "https://")):
        link = html.escape(url, quote=True)
        return f'<a href="{link}" target="_blank" rel="noopener">{html.escape(source)}</a>'
    return html.escape(source)


def shorten(text, limit):
    return html.escape(text[:limit]) + ("…" if len(text) > limit else "")


def card(i, p, rank, method, score, label):
    text = p["text"]
    topic = html.escape(str(p.get("topic", "")))
    pct = max(0.0, min(1.0, score)) * 100
    more = ""
    if len(text) > SNIPPET_CHARS:
        more = ("<details><summary>Lire le passage complet</summary>"
                f"<p class='mn-text'>{html.escape(text)}</p></details>")
    return (
        f'<div class="mn-card">'
        f'<div class="mn-top"><span class="mn-rank">#{i}</span><span class="mn-chip">{topic}</span></div>'
        f'<div class="mn-score">{html.escape(label)} : <b>{score:.3f}</b>'
        f'<div class="mn-bar"><div class="mn-fill" style="width:{pct:.1f}%"></div></div></div>'
        f'<p class="mn-text">{shorten(text, SNIPPET_CHARS)}</p>{more}'
        f'<div class="mn-meta">Source : {source_link(p)} · trouvé par {html.escape(str(method))} au rang {rank}</div>'
        f'</div>'
    )


def mini_card(i, p, detail):
    topic = html.escape(str(p.get("topic", "")))
    return (
        f'<div class="mn-mini"><div class="mn-top"><span class="mn-rank">#{i}</span>'
        f'<span class="mn-chip">{topic}</span></div>'
        f'<div class="mn-meta" style="margin:0">{detail}</div>'
        f'<p class="mn-text">{shorten(p["text"], MINI_CHARS)}</p>'
        f'<div class="mn-meta">Source : {source_link(p)}</div></div>'
    )


# ---------- tab 1: search ----------

def answer(question, topic=ALL_TOPICS, use_reranker=True, pool_size=20, shown=3):
    if not question or not question.strip():
        return note("Veuillez écrire une question.")
    found = candidates_for(question, topic, int(pool_size))
    if not found:
        return note("Aucun passage trouvé pour cette question dans ce thème.")
    if use_reranker and RERANKER is not None:
        ranked = rerank_pool(question, found)
        label, mode = "Score du reranker", "Reranker DistilBERT activé"
    else:
        ranked = [(item, 1.0 / item[1]) for item in found]
        label, mode = "Recherche (1 / rang)", "Ordre de la recherche"
    cards = "".join(card(i, p, rank, method, s, label)
                    for i, ((p, rank, method), s) in enumerate(ranked[:int(shown)], start=1))
    summary = (f'<div class="mn-summary">{html.escape(mode)} · {len(found)} candidats · '
               f'thème : {html.escape(topic)}</div>')
    warning = "" if RERANKER is not None else note(
        "Modèle du reranker introuvable : ordre de la recherche seulement.")
    return summary + cards + warning


# ---------- tab 2: compare the three systems ----------

def compare_systems(question, topic=ALL_TOPICS, pool_size=20, shown=3):
    if not question or not question.strip():
        return note("Veuillez écrire une question.")
    shown = int(shown)
    lists = search_all(question, topic)
    pool = build_pool(lists, int(pool_size))
    if not pool:
        return note("Aucun passage trouvé pour cette question dans ce thème.")

    def column(title, sub, body):
        return (f'<div class="mn-col"><h3>{html.escape(title)}</h3>'
                f'<div class="mn-sub">{html.escape(sub)}</div>{body}</div>')

    bm = lists[0][1]
    bm_col = column("BM25", "recherche par mots-clés",
                    "".join(mini_card(i, p, f"rang {i}") for i, p in enumerate(bm[:shown], 1)))
    if len(lists) > 1:
        em = lists[1][1]
        em_col = column("Embeddings", "recherche par le sens",
                        "".join(mini_card(i, p, f"rang {i}") for i, p in enumerate(em[:shown], 1)))
    else:
        em = []
        em_col = column("Embeddings", "recherche par le sens", note("Embeddings désactivés."))

    if RERANKER is None:
        rr_col = column("Reranker", "DistilBERT", note("Modèle du reranker introuvable."))
        verdict = ""
    else:
        ranked = rerank_pool(question, pool)
        body = ""
        for i, ((p, start_rank, _), score) in enumerate(ranked[:shown], 1):
            moved = f'<span class="mn-moved">départ : rang {start_rank}</span>'
            body += mini_card(i, p, f"score {score:.3f} · {moved}")
        rr_col = column("Reranker", f"relit les {len(pool)} candidats de l'union", body)
        top = ranked[0][0][0]["passage_id"]
        same = [name for name, lst in (("BM25", bm), ("les embeddings", em))
                if lst and lst[0]["passage_id"] == top]
        if len(same) == 2:
            text = "Le reranker garde le même premier passage que BM25 et que les embeddings."
        elif same:
            text = f"Le reranker garde le même premier passage que {same[0]}."
        else:
            text = "Le reranker choisit un premier passage différent de BM25 et des embeddings."
        verdict = f'<div class="mn-summary"><b>{html.escape(text)}</b></div>'

    return (f'<div class="mn-summary">Pool : {int(pool_size)} candidats par méthode · '
            f'thème : {html.escape(topic)}</div>{verdict}'
            f'<div class="mn-cols">{bm_col}{em_col}{rr_col}</div>')


# ---------- tab 3: project results (read from results/*.csv) ----------

def read_csv(name):
    path = os.path.join(RESULTS_DIR, name)
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def table_html(rows, columns, labels=None, best=()):
    """HTML table; the highest value of each column listed in `best` is in bold."""
    labels = labels or {}
    top = {c: max(float(r[c]) for r in rows) for c in best}
    head = "".join(f"<th>{html.escape(labels.get(c, c))}</th>" for c in columns)
    body = ""
    for r in rows:
        cells = ""
        for c in columns:
            value = html.escape(str(r[c]))
            if c in top and float(r[c]) == top[c]:
                value = f"<b>{value}</b>"
            cells += f"<td>{value}</td>"
        body += f"<tr>{cells}</tr>"
    return f'<table class="mn-table"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def win_loss(rows):
    """Questions won / lost / unchanged in P@1: reranker systems against the baselines."""
    by = {}
    for r in rows:
        by.setdefault(r["system"], {})[r["question_id"]] = float(r["P@1"])
    out = []
    for a, b in [("BM25", "BM25 + reranker"), ("Embedding", "Embedding + reranker"),
                 ("BM25", "Union + reranker"), ("Embedding", "Union + reranker")]:
        if a in by and b in by:
            qs = by[a].keys() & by[b].keys()
            better = sum(by[b][q] > by[a][q] for q in qs)
            worse = sum(by[b][q] < by[a][q] for q in qs)
            out.append({"a": a, "b": b, "better": better, "worse": worse,
                        "same": len(qs) - better - worse})
    return out


def results_html():
    final = read_csv("final_metrics.csv")
    if not final:
        return note("Résultats introuvables : le dossier results/ n'est pas disponible.")
    out = ['<div class="mn-section"><h3>Comparaison des systèmes (50 questions de test, annotation manuelle)</h3>',
           table_html(final, ["system", "P@1", "Hit@20", "MRR", "nDCG@10"],
                      {"system": "Système", "Hit@20": "Hit@20"}, best=("P@1", "Hit@20", "MRR", "nDCG@10"))]
    wl = win_loss(read_csv("final_metrics_per_question.csv"))
    if wl:
        out.append("<h3>Questions gagnées et perdues en P@1</h3>")
        out.append(table_html(
            [{"c": f"{r['a']} → {r['b']}", "g": r["better"], "p": r["worse"], "i": r["same"]} for r in wl],
            ["c", "g", "p", "i"], {"c": "Comparaison", "g": "Gagnées", "p": "Perdues", "i": "Inchangées"}))
    ablation = [r for r in read_csv("ablation_pool_size.csv") if r["system"] == "Union + reranker"]
    if ablation:
        out.append("<h3>Ablation : taille du pool (Union + reranker)</h3>")
        out.append(table_html(ablation, ["pool_size", "P@1", "MRR", "nDCG@10"],
                              {"pool_size": "Candidats par méthode"}, best=("P@1", "MRR", "nDCG@10")))
    out.append("</div>")
    return "".join(out)


RESULTS_TEXT = """
**Lecture.** Le reranker n'améliore pas la Précision@1 sur ces 50 questions : l'écart avec BM25 et avec les
embeddings se joue sur une ou deux questions (une question vaut 2 points). On conclut qu'il n'apporte pas de
gain mesurable ici, et non qu'il est moins bon. Le reranker ne fait que réordonner les mêmes candidats :
son résultat ne peut pas dépasser le Hit@20 du pool.

Dans l'ablation, le MRR du reranker baisse quand le pool grandit : plus de candidats, c'est plus de passages
proches de la question mais qui n'y répondent pas. C'est une tendance, pas une preuve.
"""


# ---------- tab 4: about ----------

def about_html():
    documents = len({p["document_id"] for p in PASSAGES})
    topics = sorted({p["topic"] for p in PASSAGES})
    items = "".join(f"<li>{html.escape(t)}</li>" for t in topics)
    return f"""
<div class="mn-section">
<h3>Comment ça marche</h3>
<ol>
<li><b>Recherche rapide</b> : BM25 (mots-clés) et un modèle d'embeddings (sens) proposent chacun les meilleurs
passages ; on garde l'union.</li>
<li><b>Reranker</b> : un DistilBERT multilingue fine-tuné relit chaque couple (question, passage) et donne un
score de pertinence ; les passages sont réordonnés.</li>
</ol>
<h3>Les données</h3>
<p>{len(PASSAGES)} passages issus de {documents} documents publics (OMS, ministère de la Santé), sur {len(topics)} thèmes :</p>
<ul>{items}</ul>
<p>Une question hors de ces thèmes donnera des passages sans rapport.</p>
<h3>Le score affiché</h3>
<p>Le score mesure la pertinence d'un passage pour la question posée. Ce n'est pas une garantie
que l'information soit exacte ou adaptée à votre situation.</p>
<h3>Limites</h3>
<ul>
<li>Évaluation sur 50 questions seulement : de petits écarts ne sont pas significatifs.</li>
<li>L'ablation porte sur 5, 10 et 20 candidats par méthode.</li>
<li>Le système retrouve des passages, il ne rédige aucune réponse.</li>
</ul>
<div class="mn-warning">⚠️ <b>This system does not replace medical advice.</b> Exercice académique.</div>
</div>
"""


# ---------- interface ----------

with gr.Blocks(title="MedNexus-AI") as demo:
    gr.HTML(HEADER)
    with gr.Tabs():
        with gr.Tab("🔎 Recherche"):
            with gr.Row():
                question = gr.Textbox(label="Votre question", scale=5, lines=1,
                                      placeholder="Quels sont les symptômes de la tuberculose ?")
                search = gr.Button("Rechercher", variant="primary", scale=1)
            with gr.Row():
                topic = gr.Dropdown(TOPICS, value=ALL_TOPICS, label="Thème")
                use_reranker = gr.Checkbox(value=True, label="Utiliser le reranker DistilBERT")
            with gr.Accordion("Réglages avancés", open=False):
                pool_size = gr.Slider(5, 50, value=20, step=5, label="Candidats par méthode")
                shown = gr.Slider(1, 5, value=3, step=1, label="Passages affichés")
            output = gr.HTML()
            inputs = [question, topic, use_reranker, pool_size, shown]
            search.click(answer, inputs, output)
            question.submit(answer, inputs, output)
            gr.Examples(EXAMPLES, question)
        with gr.Tab("⚖️ Comparer les 3 systèmes"):
            gr.Markdown("Même question, trois systèmes : BM25 seul, embeddings seuls, et le reranker "
                        "qui relit l'union des candidats (pool de 20 par méthode, comme dans l'évaluation).")
            with gr.Row():
                cmp_question = gr.Textbox(label="Votre question", scale=5, lines=1,
                                          placeholder="Comment prévenir la grippe saisonnière ?")
                cmp_button = gr.Button("Comparer", variant="primary", scale=1)
            cmp_topic = gr.Dropdown(TOPICS, value=ALL_TOPICS, label="Thème")
            cmp_output = gr.HTML()
            cmp_inputs = [cmp_question, cmp_topic]
            cmp_button.click(compare_systems, cmp_inputs, cmp_output)
            cmp_question.submit(compare_systems, cmp_inputs, cmp_output)
            gr.Examples(EXAMPLES, cmp_question)
        with gr.Tab("📊 Résultats du projet"):
            gr.HTML(results_html())
            gr.Markdown(RESULTS_TEXT)
        with gr.Tab("ℹ️ À propos"):
            gr.HTML(about_html())
    gr.HTML('<div class="mn-footer">MedNexus-AI · exercice académique · BM25 + embeddings + '
            'reranker DistilBERT</div>')

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)