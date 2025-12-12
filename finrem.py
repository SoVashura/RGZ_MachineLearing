import re
import time
import json
import hashlib
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Optional
from urllib.parse import urljoin

import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, confusion_matrix

import xml.etree.ElementTree as ET


HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; LLMRegTrends/3.0; +https://example.com/bot)"
}

FEEDS = [
    {"jurisdiction": "US", "source": "NIST-News", "url": "https://www.nist.gov/news-events/news/rss.xml"},
    # US
    {"jurisdiction": "US", "source": "FTC-PressReleases", "url": "https://www.ftc.gov/feeds/press-release.xml"},
    # EU
    {"jurisdiction": "EU", "source": "EDPB-News", "url": "https://edpb.europa.eu/feed/news_en"},
    {"jurisdiction": "EU", "source": "EDPB-Publications", "url": "https://edpb.europa.eu/feed/publications_en"},
    {"jurisdiction": "US", "source": "WhiteHouse-Tech", "url": "https://www.whitehouse.gov/ostp/feed/"},
    {"jurisdiction": "EU", "source": "EU-Commission-Digital", "url": "https://digital-strategy.ec.europa.eu/en/rss.xml"},
    {"jurisdiction": "EU", "source": "EU-AI-Act-News", "url": "https://artificialintelligenceact.eu/feed/"},
]

HTML_FALLBACK = [
    {"jurisdiction": "US", "source": "FTC-PressReleases-HTML", "url": "https://www.ftc.gov/news-events/news/press-releases"},
    {"jurisdiction": "EU", "source": "EDPB-News-HTML", "url": "https://www.edpb.europa.eu/news/news_en"},
]

TOPIC_REGEX = re.compile(
    r"(llm|large language model|generative ai|foundation model|gpt|chatgpt|artificial intelligence|\bai\b|ai act|gdpr|privacy|data protection|copyright|intellectual property|ip|liabilit|responsib|accountab)",
    re.IGNORECASE
)

KEY_TERMS = [
    "llm", "large language model", "generative ai", "foundation model", "gpt", "chatgpt",
    "gdpr", "privacy", "data protection",
    "copyright", "intellectual property", "ip",
    "liability", "responsibility", "accountability",
    "transparency", "audit", "enforcement", "risk"
]

ASPECT_LEXICON = {
    "privacy": [
        "privacy", "gdpr", "data protection", "personal data", "controller", "processor",
        "lawful basis", "consent", "anonymisation", "pseudonymisation", "data minimisation"
    ],
    "copyright": [
        "copyright", "intellectual property", "ip", "text and data mining", "tdm",
        "licence", "license", "derivative work", "fair use", "infringement"
    ],
    "liability": [
        "liability", "responsibility", "accountability", "damages", "negligence",
        "enforcement", "consumer harm", "unfair", "deceptive"
    ],
}

OUT_PREFIX = "llm_regulation"


@dataclass
class Entry:
    jurisdiction: str
    source: str
    title: str
    url: str
    published: str
    summary: str
    text: str


SESSION = requests.Session()
SESSION.headers.update(HEADERS)

def http_get(url: str, timeout_s: int = 12, retries: int = 2, max_bytes: int = 2_000_000) -> str:
    last = None
    for i in range(retries + 1):
        try:
            r = SESSION.get(url, timeout=(5, timeout_s), allow_redirects=True)
            r.raise_for_status()
            raw = r.content[:max_bytes]
            return raw.decode(r.encoding or "utf-8", errors="ignore")
        except Exception as e:
            last = e
            time.sleep(0.7 * (i + 1))
    raise last


def _strip_ns(tag: str) -> str:
    # {namespace}tag -> tag
    return tag.split("}", 1)[-1] if "}" in tag else tag

def parse_feed_etree(xml_text: str) -> List[Dict[str, str]]:
    xml_text = xml_text.strip()
    root = ET.fromstring(xml_text)

    items: List[Dict[str, str]] = []

    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        pub = (item.findtext("pubDate") or "").strip()
        desc = (item.findtext("description") or "").strip()
        if title and link:
            items.append({"title": title, "link": link, "published": pub, "summary": desc})

    for entry in root.findall(".//"):
        if _strip_ns(entry.tag) != "entry":
            continue

        title = ""
        link = ""
        pub = ""
        summ = ""

        for child in list(entry):
            name = _strip_ns(child.tag)
            if name == "title":
                title = (child.text or "").strip()
            elif name == "link":
                href = child.attrib.get("href", "").strip()
                if href:
                    link = href
            elif name in ("updated", "published"):
                if not pub:
                    pub = (child.text or "").strip()
            elif name in ("summary", "content"):
                if not summ:
                    summ = (child.text or "").strip()

        if title and link:
            items.append({"title": title, "link": link, "published": pub, "summary": summ})

    uniq = {}
    for it in items:
        uniq[it["link"]] = it
    return list(uniq.values())


def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def html_to_text(html: str) -> str:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    for t in soup(["script", "style", "noscript"]):
        t.decompose()

    candidates = []
    for sel in ["main", "article", "div.article", "div.node__content", "div.field--name-body", "div.content"]:
        el = soup.select_one(sel)
        if el:
            candidates.append(el.get_text(" ", strip=True))

    if candidates:
        return normalize_ws(max(candidates, key=len))

    return normalize_ws(soup.get_text(" ", strip=True))



def is_relevant(title: str, summary: str, url: str) -> bool:
    return bool(TOPIC_REGEX.search(f"{title} {summary} {url}"))

def stable_id(j: str, s: str, u: str) -> str:
    return hashlib.sha1(f"{j}|{s}|{u}".encode("utf-8")).hexdigest()[:16]

def collect(max_per_feed: int = 20, max_total: int = 60, fetch_full_text: bool = True) -> List[Entry]:
    out: List[Entry] = []
    seen = set()

    print("[COLLECT] RSS/Atom phase")
    for f in FEEDS:
        print(f"  [FEED] {f['jurisdiction']} | {f['source']} | {f['url']}", flush=True)
        try:
            xml = http_get(f["url"], timeout_s=12, retries=2)
            items = parse_feed_etree(xml)
        except Exception as e:
            print(f"    [WARN] feed failed: {e}")
            continue

        kept = 0
        for it in items:
            if kept >= max_per_feed or len(out) >= max_total:
                break

            title = normalize_ws(re.sub(r"<[^>]+>", " ", it.get("title", "")))
            link = it.get("link", "").strip()
            pub = it.get("published", "").strip()
            summ = normalize_ws(re.sub(r"<[^>]+>", " ", it.get("summary", "")))

            if not title or not link:
                continue
            if not is_relevant(title, summ, link):
                continue

            uid = stable_id(f["jurisdiction"], f["source"], link)
            if uid in seen:
                continue
            seen.add(uid)

            text = ""
            if fetch_full_text and not link.lower().endswith(".pdf"):
                try:
                    html = http_get(link, timeout_s=10, retries=1)
                    text = html_to_text(html)
                except Exception:
                    text = ""

            out.append(Entry(
                jurisdiction=f["jurisdiction"],
                source=f["source"],
                title=title,
                url=link,
                published=pub,
                summary=summ,
                text=text
            ))
            kept += 1

        print(f"    kept={kept} relevant items", flush=True)

    if len(out) < 12:
        print("[COLLECT] Fallback HTML discovery phase (corpus too small)")
        from bs4 import BeautifulSoup

        for page in HTML_FALLBACK:
            if len(out) >= max_total:
                break

            print(f"  [HTML] {page['jurisdiction']} | {page['source']} | {page['url']}", flush=True)
            try:
                html = http_get(page["url"], timeout_s=10, retries=1)
            except Exception as e:
                print(f"    [WARN] html fallback failed: {e}")
                continue

            soup = BeautifulSoup(html, "html.parser")
            found_links: List[Tuple[str, str]] = []

            for a in soup.find_all("a", href=True):
                href = a["href"].strip()
                title = normalize_ws(a.get_text(" ", strip=True))
                if not title or len(title) < 8:
                    continue

                full = urljoin(page["url"], href)
                if not full.startswith("http"):
                    continue

                if not is_relevant(title, "", full):
                    continue

                found_links.append((title, full))
                if len(found_links) >= 20:
                    break

            for title, full in found_links:
                if len(out) >= max_total:
                    break
                uid = stable_id(page["jurisdiction"], page["source"], full)
                if uid in seen:
                    continue
                seen.add(uid)

                txt = ""
                if fetch_full_text and not full.lower().endswith(".pdf"):
                    try:
                        h = http_get(full, timeout_s=10, retries=1)
                        txt = html_to_text(h)
                    except Exception:
                        txt = ""

                out.append(Entry(
                    jurisdiction=page["jurisdiction"],
                    source=page["source"],
                    title=title,
                    url=full,
                    published="",
                    summary="",
                    text=txt
                ))

    print(f"[COLLECT] total entries={len(out)}")
    return out


def ensure_nltk():
    required = [
        ("tokenizers/punkt", "punkt"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("corpora/omw-1.4", "omw-1.4"),
    ]
    missing = []
    for path, name in required:
        try:
            nltk.data.find(path)
        except LookupError:
            missing.append(name)

    if missing:
        raise RuntimeError(
            "NLTK resources are missing (downloads are disabled): "
            + ", ".join(missing)
            + ".\n\n"
            "Install them once manually (one-time) and rerun.\n"
            "Example (interactive Python):\n"
            "  import nltk\n"
            "  nltk.download('punkt')\n"
            "  nltk.download('stopwords')\n"
            "  nltk.download('wordnet')\n"
            "  nltk.download('omw-1.4')\n"
        )

def preprocess(text: str, sw: set, lem: WordNetLemmatizer) -> str:
    text = (text or "").lower()
    text = re.sub(r"http\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = nltk.word_tokenize(text)
    tokens = [t for t in tokens if len(t) >= 3 and t not in sw]
    tokens = [lem.lemmatize(t) for t in tokens]
    return " ".join(tokens)

def add_processed(df: pd.DataFrame) -> pd.DataFrame:
    ensure_nltk()
    sw = set(stopwords.words("english"))
    lem = WordNetLemmatizer()

    df["raw_for_nlp"] = (df["text"].fillna("") + " " + df["summary"].fillna("")).str.strip()
    df["processed"] = df["raw_for_nlp"].apply(lambda x: preprocess(x, sw, lem))
    return df


def count_term(text: str, term: str) -> int:
    t = (text or "").lower()
    if " " in term:
        return len(re.findall(re.escape(term.lower()), t))
    return len(re.findall(rf"\b{re.escape(term.lower())}\b", t))

def score_aspects(text: str) -> Dict[str, int]:
    return {asp: sum(count_term(text, k) for k in keys) for asp, keys in ASPECT_LEXICON.items()}

def dominant_aspect(scores: Dict[str, int]) -> str:
    k, v = max(scores.items(), key=lambda x: x[1])
    return k if v > 0 else "other"

def plot_key_terms(df: pd.DataFrame, out_png: str):
    rows = []
    for _, r in df.iterrows():
        txt = r["raw_for_nlp"]
        for term in KEY_TERMS:
            rows.append({"jurisdiction": r["jurisdiction"], "term": term, "count": count_term(txt, term)})

    fdf = pd.DataFrame(rows)
    agg = fdf.groupby(["jurisdiction", "term"], as_index=False)["count"].sum()

    plt.figure(figsize=(12, 6))
    sns.barplot(data=agg, x="term", y="count", hue="jurisdiction")
    plt.xticks(rotation=45, ha="right")
    plt.title("Key term frequency in LLM regulation discussion (EU vs US)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    print(f"[OK] saved: {out_png}")

def plot_aspects(df: pd.DataFrame, out_png: str):
    tmp = []
    for _, r in df.iterrows():
        dom = dominant_aspect(score_aspects(r["raw_for_nlp"]))
        tmp.append({"jurisdiction": r["jurisdiction"], "aspect": dom})

    adf = pd.DataFrame(tmp)
    agg = adf.groupby(["jurisdiction", "aspect"], as_index=False).size()

    plt.figure(figsize=(8, 5))
    sns.barplot(data=agg, x="aspect", y="size", hue="jurisdiction")
    plt.title("Dominant legal aspects in LLM regulation discussion (EU vs US)")
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    print(f"[OK] saved: {out_png}")

def top_tfidf(df: pd.DataFrame, top_n: int = 25):
    df2 = df[df["processed"].str.len() > 30].copy()
    if df2.empty:
        return []

    vec = TfidfVectorizer(max_features=6000, ngram_range=(1, 2), min_df=2)
    X = vec.fit_transform(df2["processed"])
    terms = vec.get_feature_names_out()
    scores = X.mean(axis=0).A1

    pairs = sorted(zip(terms, scores), key=lambda x: x[1], reverse=True)[:top_n]

    print("\n[TF-IDF] Top terms:")
    for t, s in pairs:
        print(f"  {t:30s} {s:.4f}")

    return pairs


def nb_classify_jurisdiction(df: pd.DataFrame):
    df2 = df[df["processed"].str.len() > 80].copy()
    if df2["jurisdiction"].nunique() < 2 or len(df2) < 6:
        return {}, [[0, 0], [0, 0]]

    X = df2["processed"]
    y = df2["jurisdiction"]

    strat = y if y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=strat
    )

    vec = TfidfVectorizer(max_features=7000, ngram_range=(1, 2))
    Xtr = vec.fit_transform(X_train)
    Xte = vec.transform(X_test)

    clf = MultinomialNB()
    clf.fit(Xtr, y_train)
    pred = clf.predict(Xte)

    report = classification_report(y_test, pred, output_dict=True)
    matrix = confusion_matrix(y_test, pred).tolist()

    return report, matrix


def save_all(df: pd.DataFrame):
    ts = time.strftime("%Y%m%d_%H%M%S")
    base = f"{OUT_PREFIX}_{ts}"

    csv_path = f"{base}.csv"
    json_path = f"{base}.json"
    key_png = f"{base}_key_terms.png"
    asp_png = f"{base}_aspects.png"

    df.to_csv(csv_path, index=False)
    df.to_json(json_path, orient="records", force_ascii=False, indent=2)

    print(f"[OK] saved: {csv_path}")
    print(f"[OK] saved: {json_path}")

    plot_key_terms(df, key_png)
    plot_aspects(df, asp_png)

    return base

def main():
    entries = collect(max_per_feed=40, max_total=120, fetch_full_text=True)
    df = pd.DataFrame([asdict(e) for e in entries])

    if df.empty:
        print("[ERROR] No data collected. Check network access and FEEDS URLs.")
        return

    df = add_processed(df)
    save_all(df)

    top_tfidf(df, top_n=25)
    nb_classify_jurisdiction(df)

    print("\n[DONE]")

def collect_and_run_gui(max_total=100, max_per_feed=30, fetch_full_text=True):
    entries = collect(
        max_per_feed=max_per_feed,
        max_total=max_total,
        fetch_full_text=fetch_full_text
    )

    df = pd.DataFrame([asdict(e) for e in entries])

    if df.empty:
        print("[ERROR] No data collected.")
        return

    df = add_processed(df)
    save_all(df)

    top_tfidf(df, top_n=25)
    nb_classify_jurisdiction(df)

    print("\n[DONE]")


if __name__ == "__main__":
    main()