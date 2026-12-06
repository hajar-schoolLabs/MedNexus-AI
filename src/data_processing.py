"""MedNexus AI - préparation des documents (R-M2 à R-M5).

PDF -> texte par page -> texte nettoyé -> passages (JSONL) -> contrôle qualité.

Convention : chaque PDF commence par son document_id, ex. FR009_OMS_diabete_fr.pdf.
L'inventaire CSV (colonnes : document_id, found_by, document_title, topic,
language, document_type, url, publication_year) fournit les métadonnées.

Usage :
    python -m src.data_processing --pdf-dir data/raw_pdfs \
        --inventory data/inventory.csv --out data/processed/passages.jsonl
"""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

CHUNK_WORDS = 250     # taille cible d'un passage (mots)
OVERLAP_WORDS = 40    # chevauchement entre deux passages
MIN_WORDS = 40        # on ignore les passages trop courts
REF_HEADINGS = r"^\s*(références?|bibliographie|references|bibliography)\s*:?\s*$"


# ---------- R-M2 : extraction ----------
def extract_pdf(path):
    """Retourne [(numéro_de_page, texte), ...] (pages numérotées à partir de 1)."""
    try:
        import pymupdf  # nom actuel du paquet PyMuPDF
    except ImportError:
        import fitz as pymupdf  # anciennes versions
    pages = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            pages.append((i, page.get_text("text")))
    return pages


def is_scanned(pages, min_chars=50):
    """Vrai si presque aucune page ne contient de texte (PDF scanné -> à signaler)."""
    with_text = sum(1 for _, t in pages if len(t.strip()) >= min_chars)
    return with_text < max(1, len(pages) // 4)


# ---------- filtre : passages inutiles (sommaires, listes de tableaux/figures, références,
#            remerciements, abréviations, pages de titre / copyright / auteurs) ----------
_TOC = re.compile(r"(?<!\d)\d{1,2}(?:\.\d{1,2}){1,3}\.?(?=\s)")
_REF = re.compile(r"\b[A-Z][\w'\-]+ [A-Z]{1,3}[,.]|\b(?:19|20)\d{2}\s?;\s?\d|\bet al\b|\bdoi\b|\b(?:consulté|accessed)\b", re.I)
_ACK = re.compile(r"\b(?:remerciements?|acknowledg(?:e)?ments?)\b", re.I)
_THANKS = re.compile(r"\b(?:remerci\w*|gratitude|tient à remercier|ont contribué|a contribué|thank\w*|grateful)\b", re.I)
_LISTOF = re.compile(r"\b(?:table des matières|sommaire|liste des (?:figures|tableaux|encadrés|abréviations|sigles)|list of (?:figures|tables|boxes)|table of contents)\b", re.I)
_ITEM = re.compile(r"\b(?:Encadré|Tableau|Figure|Table|Annexe|Box)\s+[A-Z]?\d+(?:[.\-]\d+)?", re.I)
_ABBR_HEAD = re.compile(r"\b(?:abréviations?|sigles?(?: et acronymes)?|acronymes?|glossaire|abbreviations?)\b", re.I)
_FRONT = re.compile(r"©|\bISBN\b|tous droits réservés|all rights reserved|catalogage à la source|dépôt légal|licen[cs]e cc|creative commons|citation proposée|suggested citation|conception graphique|mise en page|[\w.-]+@[\w-]+\.\w+", re.I)
_AFFIL = re.compile(r"\b(?:université|university|hôpital|hospital|CHU|faculté|département|department|institut|service de|centre hospitalier|inserm|cnrs)\b", re.I)
_ACRO = re.compile(r"^[A-ZÉÈ]{2,8}$")
_DOMAIN = re.compile(r"\b[\w-]+\.(?:org|edu|com|net|gov|fr|ca|ma)\b|↗", re.I)
_AUTHOR = re.compile(r"\b[A-ZÉ][a-zéèëïç'’\-]+ [A-Z]\.\s?\d?")
_FR_WORDS = frozenset("le les des du et pour avec par une est sont dans qui au aux ce cette sur ou ne pas plus".split())
_ES_WORDS = frozenset("el los las del y para con por una se más está como su sus al lo es son".split())
_EN_WORDS = frozenset("the and of to is are with for that this by was were from which".split())


def noise_reason(text, page=None, n_pages=None, toc_max=6, ref_max=6):
    """Retourne la raison pour laquelle un passage est inutile (ou None s'il est à garder)."""
    words = text.split()
    head = " ".join(words[:30])
    n_toc = len(_TOC.findall(text))
    if n_toc >= toc_max or (n_toc >= 3 and _LISTOF.search(head)):
        return "sommaire"
    if len(_REF.findall(text)) >= ref_max:
        return "références"
    if len(words) < 30:
        return None
    low = [w.strip(".,;:()[]«»\"'").lower() for w in words]
    fr = sum(w in _FR_WORDS for w in low)
    es = sum(w in _ES_WORDS for w in low)
    en = sum(w in _EN_WORDS for w in low)
    if (es >= 5 and es > 2 * fr) or (en >= 5 and en > 2 * fr):
        return "autre langue"
    if len(_DOMAIN.findall(text)) >= 4:
        return "références"
    num = sum(1 for w in words if any(c.isdigit() for c in w) or w == "%")
    if num / len(words) >= 0.5:
        return "chiffres (tableau/figure)"
    n_items = len(_ITEM.findall(text))
    if n_items >= 6 or (n_items >= 3 and _LISTOF.search(text)):
        return "liste tableaux/figures"
    if _LISTOF.search(head) and n_items >= 1:
        return "liste tableaux/figures"
    if _ACK.search(head) or (_ACK.search(text) and len(_THANKS.findall(text)) >= 2):
        return "remerciements"
    acro = sum(1 for w in words if _ACRO.match(w.strip(".,;:()")))
    if _ABBR_HEAD.search(head) and acro >= 5:
        return "abréviations"
    if acro / len(words) >= 0.30:
        return "abréviations"
    early = page is not None and page <= max(1, min(5, int(0.15 * (n_pages or 1))))  # début du document
    if early and (len(_FRONT.findall(text)) >= 2 or len(_AFFIL.findall(text)) >= 4 or len(_AUTHOR.findall(text)) >= 3):
        return "page de titre / auteurs"
    return None


def is_noise(text, page=None, n_pages=None, toc_max=6, ref_max=6):
    """Vrai si le passage est inutile pour le RAG (voir noise_reason)."""
    return noise_reason(text, page, n_pages, toc_max, ref_max) is not None


# ---------- réparation des polices cassées (caractères privés \ue0xx à la place de t, fi, ffi...) ----------
_PUA = re.compile(r"[\ue000-\uf8ff]")
_TOKEN = re.compile(r"[\w\ue000-\uf8ff'’]+")
_CANDIDATES = ["t", "f", "fi", "fl", "ff", "ffi", "ffl", "ti", "tt", "ft", "tf", "ï", "œ", "é", "è", "ê", "à", "ç", "ô", "î", "û", "-", "’"]


def repair_pua(pages, manual=None):
    """Devine, pour chaque caractère privé, la lettre/ligature qu'il remplace (d'après le vocabulaire du document).
    Retourne (pages_réparées, mapping, nb_caractères_non_résolus)."""
    text = "\n".join(t for _, t in pages)
    if not _PUA.search(text):
        return pages, {}, 0
    tokens = _TOKEN.findall(text)
    pua_tokens = [t for t in tokens if _PUA.search(t)]
    vocab = Counter(t.lower() for t in tokens if len(t) >= 3 and not _PUA.search(t))
    mapping = dict(manual or {})  # remplacements imposés à la main (prioritaires)
    for _ in range(5):  # plusieurs passes : un mot avec 2 inconnus devient exploitable ensuite
        progress = False
        for c in sorted(set(_PUA.findall(text)) - set(mapping)):
            known = lambda tok: _PUA.sub(lambda m: mapping.get(m.group(), m.group()), tok)
            sample = [known(t) for t in pua_tokens if c in t]
            sample = [t for t in sample if set(_PUA.findall(t)) <= {c}][:3000]
            best, best_score = None, 0
            for r in _CANDIDATES:
                score = sum(1 for t in sample if vocab.get(t.replace(c, r).lower(), 0))
                if score > best_score:
                    best, best_score = r, score
            if best and best_score >= 3:
                mapping[c] = best
                progress = True
        if not progress:
            break
    def _fallback(ch):  # police où le code = 0xE000 + lettre ASCII (ex. \ue052 = R)
        o = ord(ch) - 0xE000
        return chr(o) if (0x41 <= o <= 0x5A or 0x61 <= o <= 0x7A) else ""

    fixed = []
    for num, t in pages:
        t = _PUA.sub(lambda m: mapping.get(m.group(), _fallback(m.group())), t)
        fixed.append((num, t))
    left = sum(1 for ch in _PUA.findall(text) if ch not in mapping and not _fallback(ch))
    return fixed, mapping, left


# ---------- R-M3 : nettoyage ----------
def find_repeated_lines(pages, ratio=0.4):
    """Lignes présentes sur beaucoup de pages = en-têtes / pieds de page."""
    if len(pages) < 4:
        return set()
    counts = Counter()
    for _, text in pages:
        counts.update({ln.strip() for ln in text.splitlines() if 3 < len(ln.strip()) < 100})
    return {ln for ln, c in counts.items() if c >= ratio * len(pages)}


def clean_page(text, repeated=frozenset()):
    lines = []
    for ln in text.splitlines():
        s = ln.strip()
        if s in repeated:
            continue
        if re.fullmatch(r"(page\s*)?\d{1,3}(\s*/\s*\d{1,3})?", s, flags=re.I):
            continue  # numéro de page seul
        lines.append(s)
    text = "\n".join(lines)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)      # mots coupés par un tiret
    text = re.sub(r"(?<![.!?:;\n])\n(?!\n)", " ", text)  # lignes cassées au milieu d'une phrase
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_document(pages):
    """Nettoie toutes les pages et coupe à partir de la section « Références »."""
    repeated = find_repeated_lines(pages)
    cleaned, stop = [], False
    for num, text in pages:
        if stop:
            break
        m = re.search(REF_HEADINGS, text, flags=re.I | re.M)
        if m and num > len(pages) // 2:  # références = fin du document
            text, stop = text[:m.start()], True
        txt = clean_page(text, repeated)
        if txt:
            cleaned.append((num, txt))
    return cleaned


# ---------- R-M4 : découpage en passages ----------
def chunk_document(cleaned_pages, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Passages de ~size mots avec chevauchement ; page = page du premier mot."""
    words = [(w, num) for num, txt in cleaned_pages for w in txt.split()]
    step = max(1, size - overlap)
    for start in range(0, len(words), step):
        part = words[start:start + size]
        if len(part) < MIN_WORDS and start > 0:
            break  # reste trop court : déjà couvert par le chevauchement
        yield part[0][1], " ".join(w for w, _ in part)
        if start + size >= len(words):
            break


def doc_id_from_filename(path):
    m = re.match(r"([A-Za-z]+\d+)", Path(path).stem)
    return m.group(1).upper() if m else Path(path).stem


def read_inventory(path):
    """Lit inventory.csv quel que soit l'export Excel (UTF-8 ou ANSI, virgule ou point-virgule)."""
    for enc in ("utf-8-sig", "cp1252"):
        try:
            df = pd.read_csv(path, sep=None, engine="python", encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    df.columns = [c.strip() for c in df.columns]
    missing = {"document_id", "topic", "language", "url"} - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans l'inventaire : {missing}")
    df["document_id"] = df["document_id"].astype(str).str.strip().str.upper()
    return df


def build_passages(pdf_dir, inventory_csv, out_jsonl, id_map=None, pua_map=None):
    """id_map : corrige les noms de fichiers, ex. {"F0004": "FR004", "mon_fichier.pdf": "FR010"}."""
    id_map = id_map or {}
    pua_map = pua_map or {}  # ex. {"FR021": {"\ue01f": "fi"}}
    inv = read_inventory(inventory_csv).set_index("document_id")
    passages, scanned, unknown, reasons = [], [], [], Counter()
    for pdf in sorted(Path(pdf_dir).glob("*.pdf")):
        doc_id = id_map.get(pdf.name) or id_map.get(doc_id_from_filename(pdf)) or doc_id_from_filename(pdf)
        if doc_id not in inv.index:
            unknown.append(pdf.name)
            continue
        pages = extract_pdf(pdf)
        pages, mapping, left = repair_pua(pages, pua_map.get(doc_id))
        if mapping or left:
            print(f"{pdf.name} : police réparée {({hex(ord(k)): v for k, v in mapping.items()})}, non résolus : {left}")
        if is_scanned(pages):
            scanned.append(pdf.name)
            continue
        meta = inv.loc[doc_id]
        counter = defaultdict(int)
        for page, text in chunk_document(clean_document(pages)):
            why = noise_reason(text, page, len(pages))
            if why:
                reasons[why] += 1
                continue
            counter[page] += 1
            passages.append({
                "passage_id": f"{doc_id}_p{page:03d}_c{counter[page]:02d}",
                "document_id": doc_id,
                "topic": meta["topic"],
                "language": meta["language"],
                "page": page,
                "url": meta["url"],
                "text": text,
            })
    before = len(passages)
    seen, unique = set(), []
    for p in passages:  # supprime les doublons exacts (textes répétés)
        if p["text"] not in seen:
            seen.add(p["text"]); unique.append(p)
    passages = unique
    print(f"Ignorés : {sum(reasons.values())} passages de bruit {dict(reasons)}, {before - len(passages)} doublons")
    Path(out_jsonl).parent.mkdir(parents=True, exist_ok=True)
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    return passages, scanned, unknown


def describe_pdfs(pdf_dir, inventory_csv, n_chars=130):
    """Pour chaque PDF : début du texte + document le plus proche dans l'inventaire (à vérifier à la main)."""
    inv = read_inventory(inventory_csv)
    words = lambda t: {w for w in re.findall(r"[a-zà-ÿ]{4,}", t.lower())}
    for pdf in sorted(Path(pdf_dir).glob("*.pdf")):
        pages = extract_pdf(pdf)
        head = " ".join(t for _, t in pages[:2]).replace("\n", " ")
        hw = words(head + " " + pdf.stem)
        best = max(inv.itertuples(), key=lambda r: len(words(str(r.document_title)) & hw) / max(1, len(words(str(r.document_title)))))
        print(f"{pdf.name} | {len(pages)} p. | devine {best.document_id} ({str(best.document_title)[:45]})")
        print("    ", re.sub(r"\s+", " ", head)[:n_chars])


# ---------- R-M5 : contrôle qualité ----------
def quality_report(passages, scanned=(), unknown=(), sample=20, seed=0):
    df = pd.DataFrame(passages)
    print(f"Passages : {len(df)} | documents : {df.document_id.nunique() if len(df) else 0}")
    if len(df):
        print("\nPassages par sujet :\n", df.groupby("topic").size().to_string())
        words = df.text.str.split().str.len()
        print(f"\nMots/passage : min={words.min()} médiane={int(words.median())} max={words.max()}")
        print(f"Doublons exacts : {df.text.duplicated().sum()}")
        print(f"\n--- {min(sample, len(df))} passages à relire à la main ---")
        for _, r in df.sample(min(sample, len(df)), random_state=seed).iterrows():
            print(f"\n[{r.passage_id}] {r.text[:300]}...")
    if scanned:
        print("\nPDF scannés (à traiter à part / OCR) :", *scanned, sep="\n  - ")
    if unknown:
        print("\nPDF absents de l'inventaire :", *unknown, sep="\n  - ")


# ---------- nettoyage final, export et version équilibrée ----------
_MENU = re.compile(r"Temps de lecture\s+\d+\s+min\s*\(\d+\s+mots\)\s*\|\s*English.*?Español")
DROP_IDS = {  # passages de début de document (remerciements, sigles, sommaire, droits d'auteur) repérés à la main
    "FR008_p001_c01", "FR010_p004_c02", "FR013_p002_c01", "FR027_p004_c01", "FR029_p008_c01",
    "FR033_p004_c02", "FR033_p007_c01", "FR033_p008_c01", "FR043_p002_c01", "FR043_p004_c01",
    "FR005_p001_c01", "FR036_p032_c03", "FR014_p001_c01",
}
EXCLUDE_FROM_PAGE = {"FR027": 24}  # annexes de communication (affiches, tweets, communiqués)


def postprocess(passages, exclude_from_page=None):
    """Retire le menu de langues des pages web OMS et les traits d'union invisibles,
    et supprime les pages d'annexes listées (ex. {"FR027": 24} = FR027 à partir de la page 24)."""
    exclude_from_page = EXCLUDE_FROM_PAGE if exclude_from_page is None else exclude_from_page
    for p in passages:
        p["text"] = _MENU.sub("", p["text"])
        p["text"] = re.sub("\u00ad\\s*", "", p["text"]).strip()
    return [p for p in passages
            if p["page"] < exclude_from_page.get(p["document_id"], 10**9) and p["passage_id"] not in DROP_IDS]


def save_jsonl(passages, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in passages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")


def balance(passages, per_doc=40, per_topic=100, seed=42):
    """Plafonne le nombre de passages par document, puis par sujet (pour l'entraînement / le jeu de test)."""
    import random
    rnd = random.Random(seed)
    by_doc = defaultdict(list)
    for p in passages:
        by_doc[p["document_id"]].append(p)
    out = []
    for lst in by_doc.values():
        out += rnd.sample(lst, min(per_doc, len(lst)))
    by_topic = defaultdict(list)
    for p in out:
        by_topic[p["topic"]].append(p)
    return [q for lst in by_topic.values() for q in rnd.sample(lst, min(per_topic, len(lst)))]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf-dir", default="data/raw_pdfs")
    ap.add_argument("--inventory", default="data/inventory.csv")
    ap.add_argument("--out", default="data/processed/passages.jsonl")
    ap.add_argument("--balanced-out", default=None, help="si fourni, écrit aussi une version équilibrée")
    ap.add_argument("--per-doc", type=int, default=40)
    ap.add_argument("--per-topic", type=int, default=100)
    a = ap.parse_args()
    PUA = {"FR021": {"\ue01f": "fi", "\ue01c": "fl", "\ue0c8": "É"}, "FR018": {"\ue01d": "fi"}}
    passages, scanned, unknown = build_passages(a.pdf_dir, a.inventory, a.out, pua_map=PUA)
    passages = postprocess(passages)
    save_jsonl(passages, a.out)
    save_jsonl([p for p in passages if p["topic"] in ("SOPK / SMOP", "Diabète de type 2")],
               str(Path(a.out).with_name("passages_v0.jsonl")))
    if a.balanced_out:
        save_jsonl(balance(passages, a.per_doc, a.per_topic), a.balanced_out)
    quality_report(passages, scanned, unknown)
