"""MedNexus-AI demo (task C-M2): BM25 + embedding retrieval, then the DistilBERT reranker."""
import csv
import html
import os
from urllib.parse import quote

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

ICONS = {
    "medical": '<path d="M12 3.5 19 6v5.3c0 4.6-2.9 7.7-7 9.2-4.1-1.5-7-4.6-7-9.2V6l7-2.5Z"/><path d="M12 8v7m-3.5-3.5h7"/>',
    "search": '<circle cx="10.8" cy="10.8" r="6.3"/><path d="m16 16 4 4"/>',
    "compare": '<path d="M4 8h14m-4-4 4 4-4 4M20 16H6m4-4-4 4 4 4"/>',
    "chart": '<path d="M4 19.5h16M6.5 16v-4m5 4V6m5 10V9"/>',
    "info": '<circle cx="12" cy="12" r="8.5"/><path d="M12 11v5m0-8h.01"/>',
    "shield": '<path d="M12 3.5 19 6v5.3c0 4.6-2.9 7.7-7 9.2-4.1-1.5-7-4.6-7-9.2V6l7-2.5Z"/><path d="m9 12 2 2 4-4"/>',
    "spark": '<path d="m12 3 1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8L12 3Z"/>',
}


def icon(name):
    return ('<span class="mn-icon" aria-hidden="true"><svg viewBox="0 0 24 24" fill="none" '
            'stroke="currentColor" stroke-width="1.7" stroke-linecap="round" '
            f'stroke-linejoin="round">{ICONS[name]}</svg></span>')


def section_heading(name, title, description):
    return (f'<div class="mn-view-heading">{icon(name)}<div><h2>{html.escape(title)}</h2>'
            f'<p>{html.escape(description)}</p></div></div>')


CSS = """
:root {--ink:#17323c; --muted:#657d84; --line:#dce8e5; --main:#14766d; --soft:#e8f4f1;}
body, .gradio-container {background:#f3f7f6 !important; color:var(--ink) !important;}
.gradio-container {max-width:1180px !important; margin:0 auto !important;}
#mn-app {gap:0;}
#mn-app .html-container {padding:0 !important;}
#mn-app .mn-icon {display:inline-flex; flex:0 0 auto; align-items:center; justify-content:center;
  color:var(--main);}
#mn-app .mn-icon svg {width:22px; height:22px;}
#mn-app .mn-icon svg, #mn-app .mn-icon svg * {color:inherit !important; stroke:currentColor !important;}
#mn-app .mn-hero {display:flex; align-items:center; gap:22px; padding:34px 38px; margin-bottom:22px;
  border-radius:20px; background:linear-gradient(115deg,#153d46,#1a5d5c);}
#mn-app .mn-hero * {color:#f4fbfa !important;}
#mn-app .mn-hero h1 {margin:0; font-size:2.2rem;}
#mn-app .mn-hero p {margin:8px 0 0;}
#mn-app .mn-brand-icon .mn-icon {width:62px; height:62px; border-radius:16px; background:#ffffff1a;}
#mn-app .mn-brand-icon svg {width:34px; height:34px;}
#mn-app .mn-warning {display:flex; gap:12px; padding:14px 18px; border:1px solid #efd8a7;
  border-radius:13px; background:#fff7e8; color:#654d20;}
#mn-app .mn-warning * {color:#654d20 !important;}

/* tabs: automatic height so they never overlap the warning */
#mn-app .tab-wrapper, #mn-app .tab-container {height:auto !important; overflow:visible;}
#mn-app .tab-wrapper {margin:20px 0 22px; padding-bottom:12px !important;
  border-bottom:1px solid var(--line);}
#mn-app .tab-container::after, #mn-app .tab-container button::after {display:none !important;}
#mn-app button[role="tab"] {min-height:43px; padding:10px 17px; border:1px solid transparent !important;
  border-radius:11px !important; color:var(--muted) !important; font-weight:600;}
#mn-app button[role="tab"][aria-selected="true"] {background:#fff !important;
  border-color:var(--line) !important; color:var(--main) !important;}
#mn-app button[role="tab"]::before {content:""; display:inline-block; width:17px; height:17px;
  margin-right:8px; vertical-align:-3px; background:currentColor; mask-size:contain;}
#mn-app .tabitem {padding:0 !important; gap:14px;}

/* form controls */
#mn-app .form {background:transparent !important; border:0 !important; box-shadow:none !important;
  gap:14px !important;}
#mn-app .block {border-color:var(--line) !important; border-radius:13px !important;}
#mn-app .form > .block {border:1px solid var(--line) !important; background:#fff !important;}
#mn-app textarea, #mn-app input[type="text"] {background:#fff !important; color:var(--ink) !important;}
#mn-app input[type="checkbox"]:checked {background-color:var(--main) !important;
  border-color:var(--main) !important;}
#mn-app button.primary {min-height:45px; border:0 !important; border-radius:11px !important;
  background:var(--main) !important; color:#fff !important;}

/* headings, results, tables */
#mn-app .mn-view-heading {display:flex; gap:14px; margin:4px 0 8px;}
#mn-app .mn-view-heading > .mn-icon {width:46px; height:46px; border-radius:14px; background:var(--soft);}
#mn-app .mn-view-heading h2 {margin:0; font-size:1.38rem;}
#mn-app .mn-view-heading p, #mn-app .mn-sub, #mn-app .mn-meta, #mn-app .mn-score
  {margin:5px 0; color:var(--muted); font-size:.83rem;}
#mn-app .mn-card, #mn-app .mn-col, #mn-app .mn-mini, #mn-app .mn-note {padding:16px 18px;
  margin:10px 0; border:1px solid var(--line); border-radius:14px; background:#fff;}
#mn-app .mn-result-summary {display:flex; flex-wrap:wrap; gap:8px; margin:16px 0 10px;}
#mn-app .mn-stat, #mn-app .mn-chip, #mn-app .mn-moved {display:inline-block; padding:4px 11px;
  border-radius:99px; background:var(--soft); font-size:.8rem;}
#mn-app .mn-top {display:flex; flex-wrap:wrap; justify-content:space-between; gap:12px;}
#mn-app .mn-rank {color:var(--main); font-weight:700;}
#mn-app .mn-score b {float:right; color:var(--ink);}
#mn-app .mn-bar {height:6px; margin-top:8px; border-radius:99px; background:#e8efed; overflow:hidden;}
#mn-app .mn-fill {height:100%; background:var(--main);}
#mn-app .mn-text {line-height:1.65;}
#mn-app summary {cursor:pointer; color:var(--main);}
#mn-app .mn-cols {display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px;}
#mn-app .mn-col h3 {margin:0;}
#mn-app .mn-col-heading {display:flex; gap:11px;}
#mn-app .mn-table-wrap {overflow-x:auto; margin:10px 0 20px;}
#mn-app .mn-table {width:100%; border-collapse:collapse; background:#fff;}
#mn-app .mn-table th, #mn-app .mn-table td {padding:10px 14px; text-align:left;
  border-bottom:1px solid var(--line); white-space:nowrap;}
#mn-app .mn-footer {margin-top:30px; padding-top:20px; border-top:1px solid var(--line);
  color:var(--muted); text-align:center; font-size:.8rem;}
footer {display:none !important;}
@media (max-width:760px) {
  #mn-app .mn-cols {grid-template-columns:1fr;}
  #mn-app .mn-hero {padding:24px 20px; align-items:flex-start;}
  #mn-app .tab-container {overflow-x:auto;}
}
"""

# one small icon in front of each tab, built from ICONS
for position, name in enumerate(["search", "compare", "chart", "info"], 1):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
           f'stroke="black" stroke-width="2">{ICONS[name]}</svg>')
    CSS += (f'#mn-app button[role="tab"]:nth-child({position})::before '
            f'{{mask-image:url("data:image/svg+xml,{quote(svg)}");}}\n')

HEADER = f"""
<header class="mn-hero">
  <div class="mn-brand-icon">{icon("medical")}</div>
  <div>
    <div>Recherche d'information en santé</div>
    <h1>MedNexus-AI</h1>
    <p>Posez une question en français et retrouvez les passages pertinents des fiches
       de l'OMS et du ministère de la Santé.</p>
  </div>
</header>
<div class="mn-warning" role="note">
  {icon("shield")}
  <div><strong>Information importante</strong><br>
  Outil pédagogique de recherche documentaire : il ne remplace pas un avis médical
  ni une consultation avec un professionnel de santé.</div>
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
        f'<div class="mn-top"><span class="mn-rank">Passage {i}</span>'
        f'<span class="mn-chip">{topic}</span></div>'
        f'<div class="mn-score">{html.escape(label)}<b>{score:.3f}</b>'
        f'<div class="mn-bar"><div class="mn-fill" style="width:{pct:.1f}%"></div></div></div>'
        f'<p class="mn-text">{shorten(text, SNIPPET_CHARS)}</p>{more}'
        f'<div class="mn-meta">Source : {source_link(p)} · {html.escape(str(method))}, rang {rank}</div>'
        f'</div>'
    )


def mini_card(i, p, detail):
    topic = html.escape(str(p.get("topic", "")))
    return (
        f'<div class="mn-mini"><div class="mn-top"><span class="mn-rank">#{i}</span>'
        f'<span class="mn-chip">{topic}</span></div>'
        f'<div class="mn-meta">{detail}</div>'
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
    summary = (
        f'<div class="mn-result-summary"><span class="mn-stat"><strong>{len(found)}</strong> passages</span>'
        f'<span class="mn-stat">{html.escape(mode)}</span>'
        f'<span class="mn-stat">Thème : <strong>{html.escape(topic)}</strong></span></div>'
    )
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

    def column(title, sub, body, icon_name):
        return (f'<div class="mn-col"><div class="mn-col-heading">{icon(icon_name)}'
                f'<div><h3>{html.escape(title)}</h3>'
                f'<div class="mn-sub">{html.escape(sub)}</div></div></div>{body}</div>')

    bm = lists[0][1]
    bm_col = column("BM25", "Recherche par mots-clés",
                    "".join(mini_card(i, p, f"rang {i}") for i, p in enumerate(bm[:shown], 1)),
                    "search")
    if len(lists) > 1:
        em = lists[1][1]
        em_col = column("Embeddings", "Recherche par le sens",
                        "".join(mini_card(i, p, f"rang {i}") for i, p in enumerate(em[:shown], 1)),
                        "spark")
    else:
        em = []
        em_col = column("Embeddings", "Recherche par le sens", note("Embeddings désactivés."),
                        "spark")

    if RERANKER is None:
        rr_col = column("Reranker", "DistilBERT", note("Modèle du reranker introuvable."),
                        "compare")
        verdict = ""
    else:
        ranked = rerank_pool(question, pool)
        body = ""
        for i, ((p, start_rank, _), score) in enumerate(ranked[:shown], 1):
            moved = f'<span class="mn-moved">départ : rang {start_rank}</span>'
            body += mini_card(i, p, f"score {score:.3f} · {moved}")
        rr_col = column("Reranker", f"Relit les {len(pool)} candidats de l'union", body,
                        "compare")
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

    return (f'<div class="mn-result-summary"><span class="mn-stat">Pool : '
            f'<strong>{int(pool_size)}</strong> par méthode</span>'
            f'<span class="mn-stat">Thème : <strong>{html.escape(topic)}</strong></span></div>{verdict}'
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
    return (f'<div class="mn-table-wrap"><table class="mn-table"><thead><tr>{head}</tr></thead>'
            f'<tbody>{body}</tbody></table></div>')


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
<div class="mn-warning">{icon("shield")}<div><strong>Information importante</strong><br>
Outil pédagogique : il ne remplace pas un avis médical.</div></div>
</div>
"""


# ---------- interface ----------

with gr.Blocks(title="MedNexus-AI") as demo:
    with gr.Column(elem_id="mn-app"):
        gr.HTML(HEADER)
        with gr.Tabs():
            with gr.Tab("Recherche"):
                gr.HTML(section_heading(
                    "search", "Recherche documentaire",
                    "Retrouvez les passages de santé publique les plus pertinents pour votre question."
                ))
                with gr.Row(equal_height=True):
                    question = gr.Textbox(label="Votre question", scale=5, lines=1,
                                          placeholder="Quels sont les symptômes de la tuberculose ?")
                    search = gr.Button("Rechercher", variant="primary", scale=1)
                with gr.Row(equal_height=True):
                    topic = gr.Dropdown(TOPICS, value=ALL_TOPICS, label="Thème")
                    use_reranker = gr.Checkbox(value=True, label="Utiliser le reranker DistilBERT")
                with gr.Accordion("Réglages avancés", open=False):
                    pool_size = gr.Slider(5, 50, value=20, step=5, label="Candidats par méthode")
                    shown = gr.Slider(1, 5, value=3, step=1, label="Passages affichés")
                output = gr.HTML()
                inputs = [question, topic, use_reranker, pool_size, shown]
                search.click(answer, inputs, output)
                question.submit(answer, inputs, output)
                gr.Examples(EXAMPLES, question, label="Questions suggérées")
            with gr.Tab("Comparer"):
                gr.HTML(section_heading(
                    "compare", "Comparer les méthodes",
                    "Une même question, trois classements : BM25, embeddings et reranking de leur union."
                ))
                gr.Markdown("Le reranker relit les candidats proposés par les deux méthodes de recherche "
                            "(pool de 20 par méthode, comme dans l'évaluation).")
                with gr.Row(equal_height=True):
                    cmp_question = gr.Textbox(label="Votre question", scale=5, lines=1,
                                              placeholder="Comment prévenir la grippe saisonnière ?")
                    cmp_button = gr.Button("Comparer", variant="primary", scale=1)
                cmp_topic = gr.Dropdown(TOPICS, value=ALL_TOPICS, label="Thème")
                cmp_output = gr.HTML()
                cmp_inputs = [cmp_question, cmp_topic]
                cmp_button.click(compare_systems, cmp_inputs, cmp_output)
                cmp_question.submit(compare_systems, cmp_inputs, cmp_output)
                gr.Examples(EXAMPLES, cmp_question, label="Questions suggérées")
            with gr.Tab("Résultats"):
                gr.HTML(section_heading(
                    "chart", "Résultats du projet",
                    "Mesures de performance et comparaison sur le jeu de test annoté."
                ))
                gr.HTML(results_html())
                gr.Markdown(RESULTS_TEXT)
            with gr.Tab("À propos"):
                gr.HTML(section_heading(
                    "info", "À propos de MedNexus-AI",
                    "Sources, fonctionnement et limites du système."
                ))
                gr.HTML(about_html())
        gr.HTML('<div class="mn-footer">MedNexus-AI · outil pédagogique de recherche documentaire · '
                'BM25, embeddings et reranker DistilBERT</div>')

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, css=CSS)