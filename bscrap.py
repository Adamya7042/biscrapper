import re
import requests
import spacy
import streamlit as st
import sqlite3
import pandas as pd
from bs4 import BeautifulSoup
from collections import Counter
import networkx as nx
from pyvis.network import Network
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import nltk
from nltk.corpus import stopwords
from readability import Document
from playwright.sync_api import sync_playwright
import streamlit.components.v1 as components
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io
import json
from urllib.parse import urlparse

# app config / layout
st.set_page_config(page_title="BI Scraper", layout="wide", page_icon="🔎")

DARK_BG = "#0f1117"; CARD_BG = "#1a1d27"; BORDER = "#2a2d3a"
ACCENT1 = "#00d4aa"; ACCENT2 = "#7c6af7"; ACCENT3 = "#f7776a"
ACCENT4 = "#f7c36a"; TEXT = "#e8eaf0"; SUBTEXT = "#8b8fa8"
FONT = "'IBM Plex Mono', monospace"

# inject dark theme css
def inject_theme():
    # dark theme — tweaked until it looked right
    st.markdown(f"""<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@300;400;500;600&display=swap');

    html, body, [class*="st-"] {{
        font-family: 'IBM Plex Mono', monospace !important;
        background: {DARK_BG} !important;
        color: {TEXT} !important;
    }}
    .main, .main .block-container {{
        background: {DARK_BG} !important;
        max-width: 1400px;
        padding-top: 1.5rem !important;
    }}
    section[data-testid="stSidebar"] > div {{
        background: {CARD_BG} !important;
        border-right: 1px solid {BORDER} !important;
    }}
    .stButton > button {{
        background: transparent !important;
        border: 1px solid {ACCENT1} !important;
        color: {ACCENT1} !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.1em !important;
        text-transform: uppercase !important;
        border-radius: 3px !important;
        transition: background 0.2s !important;
    }}
    .stButton > button:hover {{
        background: {ACCENT1} !important;
        color: {DARK_BG} !important;
    }}
    [data-testid="metric-container"] {{
        background: {CARD_BG} !important;
        border: 1px solid {BORDER} !important;
        border-left: 3px solid {ACCENT1} !important;
        border-radius: 4px !important;
        padding: 1rem 1.2rem !important;
    }}
    [data-testid="stMetricValue"] {{
        color: {ACCENT1} !important;
        font-size: 1.8rem !important;
        font-weight: 600 !important;
    }}
    .stTextInput > div > div > input {{
        background: {CARD_BG} !important;
        border: 1px solid {BORDER} !important;
        color: {TEXT} !important;
        font-family: 'IBM Plex Mono', monospace !important;
    }}
    [data-baseweb="select"] > div {{
        background: {CARD_BG} !important;
        border: 1px solid {BORDER} !important;
    }}
    .stTabs [data-baseweb="tab"] {{
        color: {SUBTEXT} !important;
        font-family: 'IBM Plex Mono', monospace !important;
        font-size: 0.75rem !important;
        text-transform: uppercase !important;
    }}
    .stTabs [aria-selected="true"] {{
        color: {ACCENT1} !important;
        border-bottom: 2px solid {ACCENT1} !important;
    }}
    hr {{ border-top: 1px solid {BORDER} !important; }}
    </style>""", unsafe_allow_html=True)


def section_label(text, color=None):
    c = color or ACCENT1
    st.markdown(
        f'<p style="font-family:IBM Plex Mono,Courier New,monospace;font-size:0.7rem;'
        f'color:{c};font-weight:500;letter-spacing:0.16em;text-transform:uppercase;'
        f'border-bottom:1px solid {BORDER};padding-bottom:0.35rem;margin:1.4rem 0 0.9rem 0;">'
        f'{text}</p>', unsafe_allow_html=True)

def card(value, context, accent=ACCENT1):
    st.markdown(
        f'<div style="background:{CARD_BG};border:1px solid {BORDER};border-left:3px solid {accent};'
        f'border-radius:4px;padding:0.65rem 1rem;margin-bottom:0.45rem;">'
        f'<span style="color:{accent};font-weight:600;font-family:IBM Plex Mono,monospace;font-size:0.88rem;">{value}</span>'
        f'<p style="color:{SUBTEXT};font-size:0.76rem;margin:0.25rem 0 0;font-family:IBM Plex Mono,monospace;line-height:1.5;">{context}</p>'
        f'</div>', unsafe_allow_html=True)

# spacy + nltk bootstrap (cached)
@st.cache_resource
def setup():
    nltk.download("punkt", quiet=True)
    nltk.download("stopwords", quiet=True)
    return spacy.load("en_core_web_sm")

inject_theme()
nlp = setup()
DB  = "local_intel.db"

# filter out spacy false-positive person names
PERSON_BLOCKLIST = {
    "monday","tuesday","wednesday","thursday","friday","saturday","sunday",
    "january","february","march","april","may","june","july","august",
    "september","october","november","december",
    "cookie","cookies","privacy","policy","terms","conditions","all rights",
    "read more","learn more","click here","sign up","log in","sign in",
    "home","about","contact","blog","news","press","careers","jobs",
    "subscribe","newsletter","follow us","get started","free trial",
    "new","featured","related","popular","recent","latest","top","best",
    "united states","united kingdom","new york","los angeles","san francisco",
    "copyright","reserved","inc","llc","ltd","corp","co",
    "ceo","cto","coo","vp","md","dr","mr","mrs","ms","prof",
}

def is_valid_person(name):
    name = name.strip()
    if len(name) < 5: return False
    if any(ch.isdigit() for ch in name): return False
    if name.lower() in PERSON_BLOCKLIST: return False
    if any(b in name.lower() for b in ["http","www.",".com","@","©","™","®"]): return False
    words = name.split()
    if not (2 <= len(words) <= 5): return False
    for w in words:
        clean = w.rstrip(".,")
        if not clean or not clean[0].isupper(): return False
    return True

# sqlite helpers
@st.cache_resource
def _get_shared_conn():
    conn = sqlite3.connect(DB, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL")   # WAL mode allows concurrent reads
    conn.execute("PRAGMA synchronous=NORMAL")
    return conn

def get_conn():
    return _get_shared_conn()

def init_db():
    with get_conn() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS documents(id INTEGER PRIMARY KEY,url TEXT UNIQUE,title TEXT,text TEXT);
            CREATE TABLE IF NOT EXISTS entities(id INTEGER PRIMARY KEY,doc_id INTEGER,entity TEXT,label TEXT);
            CREATE TABLE IF NOT EXISTS relations(id INTEGER PRIMARY KEY,doc_id INTEGER,person TEXT,org TEXT);
            CREATE TABLE IF NOT EXISTS contacts(id INTEGER PRIMARY KEY,doc_id INTEGER,contact TEXT,type TEXT);
            CREATE TABLE IF NOT EXISTS biz_intel(id INTEGER PRIMARY KEY,doc_id INTEGER,category TEXT,value TEXT,context TEXT);
        """)

def save_doc(url, title, text):
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("INSERT OR IGNORE INTO documents(url,title,text) VALUES(?,?,?)", (url,title,text))
        conn.commit()
        cur.execute("SELECT id FROM documents WHERE url=?", (url,))
        row = cur.fetchone()
        return row[0] if row else None

def save_entities(doc_id, entities):
    with get_conn() as conn:
        conn.executemany("INSERT INTO entities(doc_id,entity,label) VALUES(?,?,?)",
                         [(doc_id,e.text,e.label_) for e in entities])

def save_relations(doc_id, relations):
    with get_conn() as conn:
        conn.executemany("INSERT INTO relations(doc_id,person,org) VALUES(?,?,?)",
                         [(doc_id,p,o) for p,o in relations])

def save_contacts(doc_id, contacts):
    with get_conn() as conn:
        conn.executemany("INSERT INTO contacts(doc_id,contact,type) VALUES(?,?,?)",
                         [(doc_id,c,t) for c,t in contacts])

def save_biz_intel(doc_id, items):
    with get_conn() as conn:
        conn.executemany("INSERT INTO biz_intel(doc_id,category,value,context) VALUES(?,?,?,?)",
                         [(doc_id,cat,val,ctx) for cat,val,ctx in items])

def get_entities(doc_ids=None):
    with get_conn() as conn:
        if doc_ids:
            ph = ",".join("?" * len(doc_ids))
            return pd.read_sql_query(f"SELECT * FROM entities WHERE doc_id IN ({ph})", conn, params=doc_ids)
        return pd.read_sql_query("SELECT * FROM entities", conn)

def get_relations(doc_ids=None):
    with get_conn() as conn:
        if doc_ids:
            ph = ",".join("?" * len(doc_ids))
            return pd.read_sql_query(f"SELECT * FROM relations WHERE doc_id IN ({ph})", conn, params=doc_ids)
        return pd.read_sql_query("SELECT * FROM relations", conn)

def get_contacts(doc_ids=None):
    with get_conn() as conn:
        if doc_ids:
            ph = ",".join("?" * len(doc_ids))
            return pd.read_sql_query(f"SELECT * FROM contacts WHERE doc_id IN ({ph})", conn, params=doc_ids)
        return pd.read_sql_query("SELECT * FROM contacts", conn)

def get_biz_intel(doc_ids=None):
    with get_conn() as conn:
        if doc_ids:
            ph = ",".join("?" * len(doc_ids))
            return pd.read_sql_query(f"SELECT * FROM biz_intel WHERE doc_id IN ({ph})", conn, params=doc_ids)
        return pd.read_sql_query("SELECT * FROM biz_intel", conn)

def get_all_text(doc_ids=None):
    with get_conn() as conn:
        if doc_ids:
            ph = ",".join("?" * len(doc_ids))
            df = pd.read_sql_query(f"SELECT text FROM documents WHERE id IN ({ph})", conn, params=doc_ids)
        else:
            df = pd.read_sql_query("SELECT text FROM documents", conn)
    combined = " ".join(df["text"].tolist())
    # guard against huge DBs eating all memory
    MAX_CHARS = 2_000_000
    if len(combined) > MAX_CHARS:
        st.warning(f"⚠ Text corpus is large ({len(combined):,} chars) — truncating to {MAX_CHARS:,} for analysis.")
        combined = combined[:MAX_CHARS]
    return combined

def get_doc_ids_for_domain(base_domain):
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("SELECT id FROM documents WHERE url LIKE ?", (base_domain + "%",))
        return [r[0] for r in cur.fetchall()]

def clear_db():
    with get_conn() as conn:
        conn.executescript("""
            DELETE FROM biz_intel;
            DELETE FROM contacts;
            DELETE FROM relations;
            DELETE FROM entities;
            DELETE FROM documents;
        """)

# regex-based extractors
PRICE_RE = re.compile(
    r'((?:USD|EUR|GBP|INR|₹|\$|€|£)\s?[\d,]+(?:\.\d{1,2})?'
    r'|[\d,]+(?:\.\d{1,2})?\s?(?:USD|EUR|GBP|INR)'
    r'|(?:free|freemium|free\s?trial|no\scredit\scard|open.?source)'
    r'|(?:per\s(?:month|year|user|seat|license|mo|yr))'
    r'|(?:\d+[%％]\s?(?:off|discount|saving)))', re.IGNORECASE)

TECH_KEYWORDS = [
    "React","Vue","Angular","Next.js","Nuxt","Svelte","Django","Flask","FastAPI",
    "Laravel","Rails","Spring","Node.js","Express","GraphQL","REST API",
    "PostgreSQL","MySQL","MongoDB","Redis","Elasticsearch","Supabase","Firebase",
    "AWS","Azure","GCP","Vercel","Netlify","Heroku","Docker","Kubernetes","Terraform",
    "Stripe","Twilio","SendGrid","Salesforce","HubSpot","Zendesk","Intercom",
    "Shopify","WooCommerce","WordPress","Webflow","Python","JavaScript","TypeScript",
    "Rust","Go","Java","Swift","Kotlin","PHP","TensorFlow","PyTorch","OpenAI",
    "LangChain","Segment","Mixpanel","Amplitude","Google Analytics","Hotjar",
    "Slack","Notion","Jira","Linear","Asana",
]
TECH_RE = re.compile(r'\b('+"|".join(re.escape(t) for t in TECH_KEYWORDS)+r')\b', re.IGNORECASE)

SOCIAL_RE = re.compile(
    r'https?://(?:www\.)?(twitter\.com|x\.com|linkedin\.com|facebook\.com|instagram\.com'
    r'|youtube\.com|tiktok\.com|github\.com|crunchbase\.com|angel\.co'
    r'|producthunt\.com|medium\.com)/[^\s"\'<>]+', re.IGNORECASE)

TITLE_RE = re.compile(
    r'\b(?:Chief\s\w+\sOfficer|CEO|CTO|COO|CFO|CMO|CPO|CRO|CISO'
    r'|VP\s(?:of\s)?[\w\s]{2,30}|Head\s(?:of\s)?[\w\s]{2,25}'
    r'|Director\s(?:of\s)?[\w\s]{2,25}|(?:Senior|Lead|Principal|Staff)\s[\w\s]{2,20}'
    r'|Co-?[Ff]ounder|Founder|President|Managing\sDirector'
    r'|Partner|Investor|Advisor|Board\sMember'
    r'|Product\sManager|Engineering\sManager|Account\sExecutive'
    r'|Sales\sRepresentative|Marketing\sManager)\b', re.IGNORECASE)

CTA_RE = re.compile(
    r'\b(book\s(?:a\s)?(?:demo|call|meeting|consultation)'
    r'|schedule\s(?:a\s)?(?:demo|call|meeting)'
    r'|request\s(?:a\s)?(?:demo|quote|proposal|callback)'
    r'|(?:start|begin)\s(?:your\s)?free\s?trial'
    r'|get\s(?:started|a\squote|in\stouch|access)'
    r'|contact\s(?:us|sales|support|our\steam)'
    r'|talk\sto\s(?:us|sales|an\sexpert)'
    r'|sign\sup|register\snow|download\snow'
    r'|apply\snow|join\s(?:us|now|the\swaitlist)'
    r'|limited\s(?:time|offer)|early\saccess|beta\saccess)\b', re.IGNORECASE)

BIZ_SIGNAL_RE = re.compile(
    r'\b(Series\s[A-E]|Seed\s[Rr]ound|raised\s(?:USD|EUR|\$|€)?[\d.,]+[MBK]?'
    r'|funding\sround|venture\scapital|backed\sby|acquired\sby|acquisition'
    r'|merger|IPO|going\spublic|unicorn|valuation'
    r'|we\'?re\shiring|now\shiring|join\sour\steam|open\spositions'
    r'|partner(?:ship)?\swith|strategic\spartner|official\spartner'
    r'|(?:officially|proudly|just|today|recently)\s(?:announced|launched|expanded)'
    r'|[\d]+%\s(?:growth|increase|revenue|customers|users))\b', re.IGNORECASE)

def _ctx(text, m, pre=60, post=100):
    s = max(0, m.start()-pre); e = min(len(text), m.end()+post)
    return text[s:e].strip().replace("\n"," ")

def extract_pricing(text):
    seen, out = set(), []
    for m in PRICE_RE.finditer(text):
        v = m.group().strip()
        if v.lower() not in seen: seen.add(v.lower()); out.append(("Pricing", v, _ctx(text,m)))
    return out

def extract_tech_stack(text):
    seen, out = set(), []
    for m in TECH_RE.finditer(text):
        v = m.group().strip()
        if v.lower() not in seen: seen.add(v.lower()); out.append(("Tech Stack", v, _ctx(text,m)))
    return out

def extract_socials(html):
    seen, out = set(), []
    for m in SOCIAL_RE.finditer(html):
        url = m.group().rstrip(".,;)")
        if url not in seen:
            seen.add(url)
            platform = m.group(1).replace("x.com","twitter.com").split(".")[0].capitalize()
            out.append(("Social", url, platform))
    return out

def extract_job_titles(text):
    seen, out = set(), []
    for sent in text.split("."):
        for m in TITLE_RE.finditer(sent):
            v = m.group().strip()
            if v.lower() not in seen and len(v)>3:
                seen.add(v.lower()); out.append(("Job Title", v, sent.strip()[:120]))
    return out

def extract_ctas(text):
    seen, out = set(), []
    for m in CTA_RE.finditer(text):
        v = m.group().strip()
        if v.lower() not in seen: seen.add(v.lower()); out.append(("CTA / Lead Signal", v, _ctx(text,m)))
    return out

def extract_biz_signals(text):
    seen, out = set(), []
    for m in BIZ_SIGNAL_RE.finditer(text):
        v = m.group().strip()
        if v.lower() not in seen: seen.add(v.lower()); out.append(("Biz Signal", v, _ctx(text,m)))
    return out

def extract_contacts(text):
    # TODO: add more contact types (twitter handles etc)
    emails   = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    phones   = re.findall(r"\+?(?:\d[\d -]{8,}\d)(?!\d)", text)
    phones = [p for p in phones if len(re.sub(r"[^0-9]", "", p)) >= 7]  # kills year ranges etc
    linkedin = re.findall(r"(https?://(?:www\.)?linkedin\.com/[^\s]+)", text)
    return ([(e,"Email") for e in set(emails)] +
            [(p,"Phone") for p in set(phones)] +
            [(l,"LinkedIn") for l in set(linkedin)])

def extract_text(html):
    doc = Document(html); title = doc.short_title()
    soup = BeautifulSoup(doc.summary(), "html.parser")
    text = soup.get_text(separator=" ")
    return title, " ".join(text.split())

# fetching + scraping
# Rotating user-agent pool — harder to fingerprint than a single static string
_USER_AGENTS = [
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15",
    "Mozilla/5.0 (X11; Linux x86_64; rv:125.0) Gecko/20100101 Firefox/125.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:124.0) Gecko/20100101 Firefox/124.0",
]
_ua_index = 0

def _next_ua():
    global _ua_index
    ua = _USER_AGENTS[_ua_index % len(_USER_AGENTS)]
    _ua_index += 1
    return ua

def _validate_url(url):
    return isinstance(url, str) and re.match(r"^https?://", url.strip()) is not None

def fetch_page(url, proxy=None, use_playwright=False):
    if not _validate_url(url):
        st.warning(f"⚠ Blocked unsafe URL scheme: {url[:80]}")
        return ""
    headers = {"User-Agent": _next_ua()}
    proxies = {"http": proxy, "https": proxy} if proxy else None
    try:
        res = requests.get(url, headers=headers, timeout=10, proxies=proxies)
        if res.status_code == 200:
            return res.text
        else:
            st.warning(f"⚠ HTTP {res.status_code} for {url[:80]}")
            return ""
    except requests.exceptions.SSLError as e:
        st.warning(f"⚠ SSL error for {url[:80]}: {e}")
    except requests.exceptions.ConnectionError as e:
        st.warning(f"⚠ Connection error for {url[:80]}: {e}")
    except requests.exceptions.Timeout:
        st.warning(f"⚠ Timeout fetching {url[:80]}")
    except requests.exceptions.RequestException as e:
        st.warning(f"⚠ Request failed for {url[:80]}: {e}")
    if use_playwright:
        try:
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                page.set_extra_http_headers({"User-Agent": _next_ua()})
                page.goto(url, wait_until="networkidle", timeout=20000)
                html = page.content()
                browser.close()
                return html
        except Exception as e:
            st.warning(f"⚠ Playwright failed for {url[:80]}: {e}")
    return ""

def scrape_page(url, proxy=None, use_playwright=False):
    html = fetch_page(url, proxy=proxy, use_playwright=use_playwright)
    if not html: return None, None, 0, 0, 0, ""
    title, text = extract_text(html)
    # Check if already scraped — avoid duplicate insertions
    with get_conn() as conn:
        cur = conn.cursor()
        cur.execute("SELECT id FROM documents WHERE url=?", (url,))
        existing = cur.fetchone()
    if existing:
        doc_id = existing[0]
        # Return real stored counts so crawl display is accurate
        with get_conn() as conn:
            ec = conn.execute("SELECT COUNT(*) FROM entities WHERE doc_id=?", (doc_id,)).fetchone()[0]
            rc = conn.execute("SELECT COUNT(*) FROM relations WHERE doc_id=?", (doc_id,)).fetchone()[0]
            cc = conn.execute("SELECT COUNT(*) FROM contacts WHERE doc_id=?", (doc_id,)).fetchone()[0]
        return doc_id, title, ec, rc, cc, text
    doc_id = save_doc(url, title, text)
    if doc_id is None: return None, title, 0, 0, 0, text
    # spacy silently truncates so warn the user
    if len(text) > nlp.max_length:
        st.info(f"ℹ Page text ({len(text):,} chars) exceeds spaCy limit — analysing first {nlp.max_length:,} chars. Entities on longer pages may be missed.")
    safe = text[:nlp.max_length]  # en_core_web_sm default is 1M chars
    doc  = nlp(safe)
    raw  = [e for e in doc.ents if e.label_ in ("PERSON","ORG","GPE","NORP")]
    filt = [e for e in raw if e.label_!="PERSON" or is_valid_person(e.text)]
    save_entities(doc_id, filt)
    rels = []
    for sent in doc.sents:
        persons = [e.text for e in sent.ents if e.label_=="PERSON" and is_valid_person(e.text)]
        orgs    = [e.text for e in sent.ents if e.label_=="ORG"]
        for per in persons:
            for org in orgs: rels.append((per, org))
    save_relations(doc_id, rels)
    contacts = extract_contacts(text)
    save_contacts(doc_id, contacts)
    biz = (extract_pricing(text) + extract_tech_stack(text) + extract_socials(html) +
           extract_job_titles(text) + extract_ctas(text) + extract_biz_signals(text))
    save_biz_intel(doc_id, biz)
    return doc_id, title, len(filt), len(rels), len(contacts), text

# analysis utils
def get_base_domain(url):
    # just want protocol + host, nothing else
    m = re.match(r"(https?://[^/]+)", url)
    return m.group(1) if m else ""

def get_topics(n=20, doc_ids=None):
    all_text = get_all_text(doc_ids)
    if not all_text.strip(): return []
    doc   = nlp(all_text[:nlp.max_length])
    words = [t.lemma_.lower() for t in doc if t.is_alpha and not t.is_stop and len(t.text)>3]
    return Counter(words).most_common(n)

def topic_clusters(doc_ids=None):
    with get_conn() as conn:
        if doc_ids:
            ph = ",".join("?" * len(doc_ids))
            df = pd.read_sql_query(f"SELECT title,text FROM documents WHERE id IN ({ph})", conn, params=doc_ids)
        else:
            df = pd.read_sql_query("SELECT title,text FROM documents", conn)
    if df.empty or df["text"].str.strip().eq("").all(): return "No documents yet."
    n = min(5, max(1, len(df)))
    tfidf = TfidfVectorizer(stop_words=stopwords.words("english"), max_features=5000)
    try: X = tfidf.fit_transform(df["text"])
    except ValueError: return "TF-IDF failed."
    df["cluster"] = 0 if n==1 else KMeans(n_clusters=n, random_state=0).fit_predict(X)
    return df[["title","cluster"]]

def page_similarity(url1, url2):
    h1, h2 = fetch_page(url1), fetch_page(url2)
    _, t1 = extract_text(h1) if h1 else ("","")
    _, t2 = extract_text(h2) if h2 else ("","")
    if not t1 or not t2: return 0.0
    X = TfidfVectorizer(stop_words="english").fit_transform([t1, t2])
    return round(float(cosine_similarity(X)[0][1]), 4)

def domain_scrape(domain, limit=5):
    urls, base = [domain], get_base_domain(domain)
    html = fetch_page(domain)
    if html:
        soup = BeautifulSoup(html, "html.parser")
        for a in soup.find_all("a", href=True):
            link = a["href"]
            if link.startswith("/"): link = base + link
            if link.startswith("http") and base in link: urls.append(link)
            if len(urls) >= limit: break
    return [scrape_page(u) for u in urls[:limit]]

def _normalise_url(url):
    url = url.split("#")[0].rstrip("/").strip()
    return url.lower()

def crawl(seed_url, depth=1, proxy=None, use_playwright=False):
    import time
    base = get_base_domain(seed_url)
    visited, queue, results = set(), [(seed_url, 0)], []
    while queue:
        url, d = queue.pop(0)
        norm = _normalise_url(url)
        if norm in visited or d > depth: continue
        visited.add(norm)
        try:
            doc_id, title, ec, rc, cc, _ = scrape_page(url, proxy=proxy, use_playwright=use_playwright)
            results.append((url, title or "—", ec or 0, rc or 0, cc or 0))
            time.sleep(1.0)  # polite delay — prevents IP blocks
        except Exception as e: st.warning(f"Scrape failed {url}: {e}"); continue
        try:
            soup = BeautifulSoup(fetch_page(url, proxy=proxy, use_playwright=use_playwright), "html.parser")
            for a in soup.find_all("a", href=True):
                link = a["href"]
                if link.startswith("/"): link = base + link
                if link.startswith("http") and base in link:
                    if _normalise_url(link) not in visited:
                        queue.append((link, d+1))
        except Exception: continue
    return results

def build_graph(doc_ids=None):
    df_rel = get_relations(doc_ids)
    G = nx.DiGraph()
    for _, row in df_rel.iterrows():
        G.add_node(row["person"], type="person")
        G.add_node(row["org"], type="org")
        G.add_edge(row["person"], row["org"])
    net = Network(height="600px", width="100%", notebook=True, bgcolor=DARK_BG, font_color=TEXT)
    def _sanitise_label(s: str) -> str:
        s = re.sub(r"<[^>]+>", "", s)
        return s.replace("&","&amp;").replace('"',"&quot;").replace("'","&#39;")[:60]

    for node, data in G.nodes(data=True):
        c = ACCENT3 if data.get("type")=="person" else ACCENT2
        safe_label = _sanitise_label(str(node))
        net.add_node(node, label=safe_label, color=c, font={"color":TEXT,"face":"IBM Plex Mono"})
    for u, v in G.edges(): net.add_edge(u, v, color=ACCENT1+"88")
    return net

def df_to_csv_bytes(df):
    buf = io.StringIO()
    df.to_csv(buf, index=False)
    return buf.getvalue().encode()

# research tools
def email_hunter(html):
    # Strip script/style blocks and HTML tags before scanning to avoid JS false positives
    clean = re.sub(r'<(script|style)[^>]*>.*?</(script|style)>', ' ', html, flags=re.DOTALL|re.IGNORECASE)
    clean = re.sub(r'<[^>]+>', ' ', clean)
    emails = re.finditer(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", clean)
    results = []
    for m in emails:
        email = m.group()
        ctx   = clean[max(0,m.start()-80):m.end()+80].replace("\n"," ").strip()
        # Guess role from nearby text
        role  = "unknown"
        ctx_l = ctx.lower()
        for kw in ["ceo","founder","sales","support","press","media","hr","legal","info","hello","admin","contact","partner"]:
            if kw in ctx_l: role = kw; break
        results.append({"email": email, "likely_role": role, "context": ctx[:120]})
    return pd.DataFrame(results).drop_duplicates("email")

def sitemap_extractor(url):
    base   = get_base_domain(url)
    urls   = []
    for path in ["/sitemap.xml", "/sitemap_index.xml", "/sitemap.html"]:
        html = fetch_page(base + path)
        if html:
            found = re.findall(r"<loc>(.*?)</loc>", html)
            urls += found
    robots = fetch_page(base + "/robots.txt")
    if robots:
        sms = re.findall(r"Sitemap:\s*(https?://[^\s]+)", robots, re.IGNORECASE)
        for sm in sms:
            html = fetch_page(sm)
            if html: urls += re.findall(r"<loc>(.*?)</loc>", html)
    # Deduplicate and return as DataFrame
    urls = list(dict.fromkeys(urls))
    if not urls: return pd.DataFrame({"url": [], "path": []})
    df = pd.DataFrame({"url": urls})
    df["path"] = df["url"].apply(lambda u: urlparse(u).path)
    return df

def whois_lookup(domain):
    try:
        domain_clean = re.sub(r"https?://", "", domain).split("/")[0]
        res = requests.get(f"https://rdap.org/domain/{domain_clean}", timeout=8)
        if res.status_code == 200:
            data = res.json()
            info = {
                "domain":     data.get("ldhName",""),
                "status":     ", ".join(data.get("status",[])),
                "registered": "",
                "expires":    "",
                "registrar":  "",
            }
            for ev in data.get("events",[]):
                if ev.get("eventAction")=="registration": info["registered"] = ev.get("eventDate","")[:10]
                if ev.get("eventAction")=="expiration":   info["expires"]    = ev.get("eventDate","")[:10]
            for ent in data.get("entities",[]):
                roles = ent.get("roles",[])
                if "registrar" in roles:
                    vcard = ent.get("vcardArray",[[],[]])[1]
                    for field in vcard:
                        if field[0]=="fn": info["registrar"] = field[3]; break
            return info
        return {"error": f"RDAP returned {res.status_code}"}
    except Exception as e:
        return {"error": str(e)}

def meta_extractor(url):
    html = fetch_page(url)
    if not html: return {}, {}, []
    soup = BeautifulSoup(html, "html.parser")
    meta = {}
    for tag in soup.find_all("meta"):
        name = tag.get("name") or tag.get("property") or tag.get("http-equiv","")
        cont = tag.get("content","")
        if name and cont: meta[name] = cont
    og = {k:v for k,v in meta.items() if k.startswith("og:") or k.startswith("twitter:")}
    schema = []
    for tag in soup.find_all("script", type="application/ld+json"):
        try: schema.append(json.loads(tag.string or "{}"))
        except Exception: pass
    return meta, og, schema

def broken_link_checker(url):
    html = fetch_page(url)
    if not html: return pd.DataFrame()
    base = get_base_domain(url)
    soup = BeautifulSoup(html, "html.parser")
    results = []
    links = set()
    for a in soup.find_all("a", href=True):
        link = a["href"]
        if link.startswith("/"): link = base + link
        if link.startswith("http") and base in link: links.add(link)
    capped = list(links)[:40]  # 40 is plenty, dont want to hammer the server
    for link in capped:
        if not _validate_url(link):
            continue
        try:
            r = requests.head(link, timeout=5, allow_redirects=True)
            status = r.status_code
        except requests.exceptions.Timeout:
            status = 0
        except requests.exceptions.ConnectionError:
            status = 0
        except Exception:
            status = 0
        results.append({"url": link, "status": status, "ok": status < 400 and status != 0})
    df = pd.DataFrame(results)
    return df.sort_values("ok")

def keyword_gap(url1, url2):
    h1, h2 = fetch_page(url1), fetch_page(url2)
    _, t1 = extract_text(h1) if h1 else ("","")
    _, t2 = extract_text(h2) if h2 else ("","")
    if not t1 or not t2: return pd.DataFrame()
    sw = set(stopwords.words("english"))
    def words(t):
        doc = nlp(t[:nlp.max_length])
        return Counter([tok.lemma_.lower() for tok in doc if tok.is_alpha and not tok.is_stop and tok.lemma_.lower() not in sw and len(tok.text)>3])
    w1, w2 = words(t1), words(t2)
    gap = {k: v for k,v in w2.items() if k not in w1}
    common = {k: (w1[k], w2[k]) for k in w1 if k in w2}
    df_gap = pd.DataFrame(sorted(gap.items(), key=lambda x:-x[1]), columns=["keyword","freq_in_competitor"])
    df_com = pd.DataFrame([(k,v[0],v[1]) for k,v in sorted(common.items(),key=lambda x:-x[1][1])],
                           columns=["keyword","your_freq","competitor_freq"])
    return df_gap.head(30), df_com.head(30)

# goal mode → render function registry (populated after render functions are defined)
_GOAL_RENDERERS: dict = {}

def register_goal(mode):
    """Decorator to register a render function for a goal mode."""
    def decorator(fn):
        _GOAL_RENDERERS[mode] = fn
        return fn
    return decorator

# ui label → mode string. render functions registered below via @register_goal
GOALS = {
    # people
    " Find CEO / Founder names":           "people_leadership",
    " Find full leadership team":          "people_leadership",
    " Find board members":                 "people_leadership",
    " Find investors / VCs":               "people_investors",
    " Find speakers & influencers":        "people_public",
    " Find authors & editors":             "people_public",
    " Find HR & recruiting contacts":      "people_hr",
    " Find sales contacts":               "people_sales",
    # company
    " Find company overview":             "company_overview",
    " Find partners & subsidiaries":      "company_network",
    " Find competitors":                  "company_competitors",
    " Find funding & acquisition info":   "company_funding",
    " Find products & services":          "company_products",
    " Find pricing & business model":     "pricing",
    # contacts
    " Extract all emails":                "contacts_email",
    " Extract phone numbers":             "contacts_phone",
    " Extract LinkedIn profiles":         "contacts_linkedin",
    " Extract sales / PR / media emails": "contacts_targeted",
    " Extract events & meetups":          "contacts_events",
    # intel
    " Find tech stack":                   "intel_tech",
    " Find biz signals (hiring/funding)": "intel_bizSignals",
    " Find CTAs & lead magnets":          "intel_cta",
    " Find keywords & topics":            "intel_topics",
    " Find social media presence":        "intel_social",
    " Find site structure & pages":       "intel_structure",
    " Find job openings":                 "intel_jobs",
    " Find privacy & legal details":      "intel_legal",
    " Find brand messaging":              "intel_brand",
}

def plotly_bar(x, y, color=ACCENT1, height=380, h=True):
    fig = go.Figure(go.Bar(
        x=x, y=y, orientation="h" if h else "v",
        marker=dict(color=color, line=dict(color=DARK_BG, width=1)),
        text=x if h else y, textposition="outside", textfont=dict(color=TEXT, size=11),
    ))
    fig.update_layout(
        height=height, paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG,
        font=dict(family=FONT, color=TEXT), margin=dict(t=20,b=20,l=10,r=40),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, tickfont=dict(color=SUBTEXT,size=10)),
        yaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER, tickfont=dict(color=TEXT,size=11)),
        showlegend=False,
    )
    return fig

def render_goal(mode, df_e, df_c, df_b, doc_ids=None):
    fn = _GOAL_RENDERERS.get(mode)
    if fn:
        fn(df_e, df_c, df_b, doc_ids)
    else:
        st.info(f"No renderer found for mode: {mode}")

@register_goal("people_leadership")
def _render_people_leadership(df_e, df_c, df_b, doc_ids=None):
    section_label("LEADERSHIP & KEY PEOPLE", ACCENT1)
    df = df_e[df_e["label"]=="PERSON"].drop_duplicates("entity")
    mentions = df_e[df_e["label"]=="PERSON"]["entity"].value_counts().rename_axis("entity").reset_index(name="mentions")
    df = df.merge(mentions, on="entity", how="left").sort_values("mentions", ascending=False)
    # Cross-reference with job titles found
    titles_df = df_b[df_b["category"]=="Job Title"][["value","context"]].rename(columns={"value":"title","context":"mentioned_with"})
    col1, col2 = st.columns([1,1])
    with col1:
        section_label("VERIFIED PEOPLE", ACCENT1)
        _inline_entity_filter(df, "entity", "mentions", key="ldr")
    with col2:
        section_label("JOB TITLES FOUND", ACCENT2)
        if titles_df.empty: st.info("No job titles extracted.")
        else:
            for _, r in titles_df.iterrows(): card(r["title"], r["mentioned_with"][:100], ACCENT2)
    st.download_button("⬇ People CSV", df_to_csv_bytes(df[["entity","mentions"]]), "people_leadership.csv","text/csv")


@register_goal("people_investors")
def _render_people_investors(df_e, df_c, df_b, doc_ids=None):
    section_label("INVESTORS & FUNDING SIGNALS", ACCENT4)
    df = df_e[df_e["label"]=="PERSON"].drop_duplicates("entity")
    mentions = df_e[df_e["label"]=="PERSON"]["entity"].value_counts().rename_axis("entity").reset_index(name="mentions")
    df = df.merge(mentions, on="entity", how="left").sort_values("mentions", ascending=False)
    funding = df_b[df_b["category"]=="Biz Signal"]
    funding = funding[funding["value"].str.contains("fund|Series|Seed|raised|backed|unicorn|valuation", case=False, na=False)]
    col1, col2 = st.columns([1,1])
    with col1:
        section_label("PEOPLE MENTIONED", ACCENT1)
        _inline_entity_filter(df, "entity", "mentions", key="inv")
    with col2:
        section_label("FUNDING SIGNALS", ACCENT4)
        if funding.empty: st.info("No funding signals found.")
        else:
            for _, r in funding.iterrows(): card(r["value"], r["context"][:120], ACCENT4)
    st.download_button("⬇ Investor CSV", df_to_csv_bytes(df[["entity","mentions"]]), "investors.csv","text/csv")


@register_goal("people_public")
def _render_people_public(df_e, df_c, df_b, doc_ids=None):
    section_label("PUBLIC FIGURES — SPEAKERS / AUTHORS", ACCENT2)
    df = df_e[df_e["label"]=="PERSON"].drop_duplicates("entity")
    mentions = df_e[df_e["label"]=="PERSON"]["entity"].value_counts().rename_axis("entity").reset_index(name="mentions")
    df = df.merge(mentions, on="entity", how="left").sort_values("mentions", ascending=False)
    socials = df_b[df_b["category"]=="Social"]
    col1, col2 = st.columns([1,1])
    with col1:
        section_label("PEOPLE FOUND", ACCENT1)
        _inline_entity_filter(df, "entity", "mentions", key="pub")
    with col2:
        section_label("SOCIAL PROFILES", ACCENT2)
        for _, r in socials.iterrows():
            color_map = {"Twitter":ACCENT1,"Linkedin":ACCENT2,"Github":TEXT,"Instagram":ACCENT3,"Youtube":ACCENT3}
            c = color_map.get(r["context"], SUBTEXT)
            st.markdown(f'<div style="background:{CARD_BG};border:1px solid {BORDER};border-left:3px solid {c};border-radius:4px;padding:0.5rem 1rem;margin-bottom:0.4rem;"><span style="color:{c};font-size:0.68rem;font-weight:600;font-family:IBM Plex Mono,monospace;letter-spacing:0.1em;">{r["context"].upper()}</span><br><a href="{r["value"]}" target="_blank" style="color:{TEXT};font-family:IBM Plex Mono,monospace;font-size:0.8rem;">{r["value"]}</a></div>', unsafe_allow_html=True)


@register_goal("people_hr")
def _render_people_hr(df_e, df_c, df_b, doc_ids=None):
    section_label("HR & RECRUITING INTELLIGENCE", ACCENT3)
    jobs_signals = df_b[df_b["category"]=="Biz Signal"]
    jobs_signals = jobs_signals[jobs_signals["value"].str.contains("hiring|team|position|join", case=False, na=False)]
    hr_emails = df_c[df_c["contact"].str.contains("hr|recruit|career|people|talent", case=False, na=False)]
    col1, col2 = st.columns([1,1])
    with col1:
        section_label("HIRING SIGNALS", ACCENT3)
        if jobs_signals.empty: st.info("No hiring signals found.")
        else:
            for _, r in jobs_signals.iterrows(): card(r["value"], r["context"][:120], ACCENT3)
    with col2:
        section_label("HR EMAILS", ACCENT4)
        if hr_emails.empty: st.info("No HR emails detected.")
        else: st.dataframe(hr_emails[["contact","type"]], use_container_width=True)
    st.download_button("⬇ HR Contacts CSV", df_to_csv_bytes(df_c), "hr_contacts.csv","text/csv")


@register_goal("people_sales")
def _render_people_sales(df_e, df_c, df_b, doc_ids=None):
    section_label("SALES CONTACT INTELLIGENCE", ACCENT1)
    sales_emails = df_c[df_c["contact"].str.contains("sales|biz|business|partner|account|revenue", case=False, na=False)]
    ctas = df_b[df_b["category"]=="CTA / Lead Signal"]
    pricing = df_b[df_b["category"]=="Pricing"]
    col1, col2 = st.columns([1,1])
    with col1:
        section_label("SALES EMAILS", ACCENT1)
        if sales_emails.empty: st.info("No sales emails found.")
        else: st.dataframe(sales_emails[["contact","type"]], use_container_width=True)
        section_label("PRICING SIGNALS", ACCENT4)
        for _, r in pricing.iterrows(): card(r["value"], r["context"][:100], ACCENT4)
    with col2:
        section_label("CTAS & ENTRY POINTS", ACCENT3)
        for _, r in ctas.iterrows(): card(r["value"], r["context"][:100], ACCENT3)
    st.download_button("⬇ Sales Contacts CSV", df_to_csv_bytes(sales_emails), "sales_contacts.csv","text/csv")


@register_goal("company_overview")
def _render_company_overview(df_e, df_c, df_b, doc_ids=None):
    section_label("COMPANY OVERVIEW", ACCENT1)
    orgs = df_e[df_e["label"]=="ORG"].drop_duplicates("entity")
    mentions = df_e[df_e["label"]=="ORG"]["entity"].value_counts().rename_axis("entity").reset_index(name="mentions")
    orgs = orgs.merge(mentions, on="entity", how="left").sort_values("mentions", ascending=False)
    locations = df_e[df_e["label"]=="GPE"].drop_duplicates("entity")
    topics = get_topics(10, doc_ids)
    col1, col2, col3 = st.columns(3)
    with col1:
        section_label("ORGANISATIONS", ACCENT2)
        _inline_entity_filter(orgs, "entity", "mentions", key="ov_org")
    with col2:
        section_label("LOCATIONS", ACCENT3)
        st.dataframe(locations[["entity"]], use_container_width=True)
    with col3:
        section_label("TOP KEYWORDS", ACCENT4)
        if topics:
            for word, freq in topics[:8]:
                st.markdown(f'<div style="display:flex;justify-content:space-between;padding:0.2rem 0;border-bottom:1px solid {BORDER};"><span style="color:{TEXT};font-family:IBM Plex Mono,monospace;font-size:0.82rem;">{word}</span><span style="color:{ACCENT4};font-family:IBM Plex Mono,monospace;font-size:0.82rem;">{freq}</span></div>', unsafe_allow_html=True)


@register_goal("company_network")
def _render_company_network(df_e, df_c, df_b, doc_ids=None):
    section_label("COMPANY NETWORK — PARTNERS & SUBSIDIARIES", ACCENT2)
    orgs = df_e[df_e["label"]=="ORG"].drop_duplicates("entity")
    mentions = df_e[df_e["label"]=="ORG"]["entity"].value_counts().rename_axis("entity").reset_index(name="mentions")
    orgs = orgs.merge(mentions, on="entity", how="left").sort_values("mentions", ascending=False)
    rels = get_relations(doc_ids)
    col1, col2 = st.columns([1,1])
    with col1:
        section_label("ALL ORGANISATIONS", ACCENT2)
        _inline_entity_filter(orgs, "entity", "mentions", key="net_org")
    with col2:
        section_label("PERSON → ORG RELATIONS", ACCENT1)
        if rels.empty: st.info("No relations extracted.")
        else:
            for _, r in rels.head(20).iterrows():
                st.markdown(f'<div style="background:{CARD_BG};border:1px solid {BORDER};border-radius:4px;padding:0.4rem 0.8rem;margin-bottom:0.3rem;font-family:IBM Plex Mono,monospace;font-size:0.8rem;"><span style="color:{ACCENT3};">{r["person"]}</span><span style="color:{SUBTEXT};"> → </span><span style="color:{ACCENT2};">{r["org"]}</span></div>', unsafe_allow_html=True)
    st.download_button("⬇ Orgs CSV", df_to_csv_bytes(orgs[["entity","mentions"]]), "orgs.csv","text/csv")


@register_goal("company_competitors")
def _render_company_competitors(df_e, df_c, df_b, doc_ids=None):
    section_label("COMPETITOR INTELLIGENCE", ACCENT3)
    orgs = df_e[df_e["label"]=="ORG"].drop_duplicates("entity")
    mentions = df_e[df_e["label"]=="ORG"]["entity"].value_counts().rename_axis("entity").reset_index(name="mentions")
    orgs = orgs.merge(mentions, on="entity", how="left").sort_values("mentions", ascending=False)
    comp_signals = df_b[df_b["category"]=="Biz Signal"]
    comp_signals = comp_signals[comp_signals["value"].str.contains(r"competitor|vs[.]", case=False, na=False)]
    tech = df_b[df_b["category"]=="Tech Stack"]
    col1, col2 = st.columns([1,1])
    with col1:
        section_label("COMPANIES MENTIONED", ACCENT2)
        _inline_entity_filter(orgs, "entity", "mentions", key="comp_org")
    with col2:
        section_label("TECH STACK (DIFFERENTIATORS)", ACCENT1)
        if tech.empty: st.info("No tech stack detected.")
        else:
            fig = plotly_bar(
                [1]*len(tech.head(15)), tech["value"].head(15).tolist(),
                color=ACCENT1, height=max(250, len(tech)*22)
            )
            st.plotly_chart(fig, use_container_width=True)
    st.download_button("⬇ Competitors CSV", df_to_csv_bytes(orgs[["entity","mentions"]]), "competitors.csv","text/csv")


@register_goal("company_funding")
def _render_company_funding(df_e, df_c, df_b, doc_ids=None):
    section_label("FUNDING & ACQUISITION SIGNALS", ACCENT4)
    funding = df_b[df_b["category"]=="Biz Signal"]
    orgs = df_e[df_e["label"]=="ORG"].drop_duplicates("entity")
    mentions = df_e[df_e["label"]=="ORG"]["entity"].value_counts().rename_axis("entity").reset_index(name="mentions")
    orgs = orgs.merge(mentions, on="entity", how="left").sort_values("mentions", ascending=False)
    if funding.empty: st.info("No funding signals found on this page.")
    else:
        for _, r in funding.iterrows(): card(r["value"], r["context"][:140], ACCENT4)
    section_label("COMPANIES INVOLVED", ACCENT2)
    _inline_entity_filter(orgs, "entity", "mentions", key="fund_org")
    if not funding.empty:
        st.download_button("⬇ Funding Signals CSV", df_to_csv_bytes(funding[["value","context"]]), "funding.csv","text/csv")


@register_goal("company_products")
def _render_company_products(df_e, df_c, df_b, doc_ids=None):
    section_label("PRODUCTS & SERVICES INTELLIGENCE", ACCENT1)
    topics = get_topics(20, doc_ids)
    tech = df_b[df_b["category"]=="Tech Stack"]
    pricing = df_b[df_b["category"]=="Pricing"]
    ctas = df_b[df_b["category"]=="CTA / Lead Signal"]
    col1, col2 = st.columns([1,1])
    with col1:
        section_label("PRODUCT KEYWORDS", ACCENT1)
        if topics:
            kw_df = pd.DataFrame(topics, columns=["Keyword","Frequency"])
            st.plotly_chart(plotly_bar(kw_df["Frequency"].tolist(), kw_df["Keyword"].tolist(), ACCENT1, 380), use_container_width=True)
        section_label("PRICING", ACCENT4)
        for _, r in pricing.iterrows(): card(r["value"], r["context"][:100], ACCENT4)
    with col2:
        section_label("TECH USED", ACCENT2)
        for _, r in tech.iterrows(): card(r["value"], r["context"][:80], ACCENT2)
        section_label("CALLS TO ACTION", ACCENT3)
        for _, r in ctas.iterrows(): card(r["value"], r["context"][:80], ACCENT3)


@register_goal("pricing")
def _render_pricing(df_e, df_c, df_b, doc_ids=None):
    section_label("PRICING & BUSINESS MODEL", ACCENT4)
    pricing = df_b[df_b["category"]=="Pricing"]
    ctas    = df_b[df_b["category"]=="CTA / Lead Signal"]
    col1, col2 = st.columns([1,1])
    with col1:
        section_label("PRICE SIGNALS DETECTED", ACCENT4)
        if pricing.empty: st.info("No pricing signals found.")
        else:
            for _, r in pricing.iterrows(): card(r["value"], r["context"][:120], ACCENT4)
        st.download_button("⬇ Pricing CSV", df_to_csv_bytes(pricing[["value","context"]]), "pricing.csv","text/csv")
    with col2:
        section_label("CONVERSION ENTRY POINTS", ACCENT3)
        for _, r in ctas.iterrows(): card(r["value"], r["context"][:120], ACCENT3)


@register_goal("contacts_email")
def _render_contacts_email(df_e, df_c, df_b, doc_ids=None):
    section_label("ALL EMAILS — WITH ROLE INFERENCE", ACCENT1)
    emails = df_c[df_c["type"]=="Email"].drop_duplicates("contact")
    if emails.empty: st.info("No emails found."); return
    _inline_contact_filter(emails, key="em")
    st.download_button("⬇ Emails CSV", df_to_csv_bytes(emails), "emails.csv","text/csv")


@register_goal("contacts_phone")
def _render_contacts_phone(df_e, df_c, df_b, doc_ids=None):
    section_label("PHONE NUMBERS", ACCENT2)
    phones = df_c[df_c["type"]=="Phone"].drop_duplicates("contact")
    if phones.empty: st.info("No phone numbers found."); return
    st.dataframe(phones[["contact"]], use_container_width=True)
    st.download_button("⬇ Phones CSV", df_to_csv_bytes(phones), "phones.csv","text/csv")


@register_goal("contacts_linkedin")
def _render_contacts_linkedin(df_e, df_c, df_b, doc_ids=None):
    section_label("LINKEDIN PROFILES", ACCENT2)
    li = df_b[df_b["category"]=="Social"]
    li = li[li["context"].str.lower()=="linkedin"]
    li_contacts = df_c[df_c["type"]=="LinkedIn"].drop_duplicates("contact")
    for _, r in li.iterrows(): card(r["value"], "LinkedIn Profile", ACCENT2)
    if not li_contacts.empty:
        st.dataframe(li_contacts[["contact"]], use_container_width=True)
    st.download_button("⬇ LinkedIn CSV", df_to_csv_bytes(li[["value"]]), "linkedin.csv","text/csv")


@register_goal("contacts_targeted")
def _render_contacts_targeted(df_e, df_c, df_b, doc_ids=None):
    section_label("TARGETED CONTACTS — SALES / PR / MEDIA", ACCENT3)
    all_emails = df_c[df_c["type"]=="Email"].drop_duplicates("contact")
    categories = {
        "Sales":   ["sales","biz","business","account","revenue","growth","partner"],
        "PR":      ["pr","press","media","comms","communication","publicist"],
        "Support": ["support","help","care","service","success"],
        "Legal":   ["legal","compliance","privacy","gdpr","data"],
        "HR":      ["hr","recruit","career","talent","people","hiring"],
        "General": ["info","hello","contact","admin","team"],
    }
    tabs = st.tabs(list(categories.keys()))
    for tab, (cat_name, keywords) in zip(tabs, categories.items()):
        with tab:
            pattern = "|".join(keywords)
            df_cat = all_emails[all_emails["contact"].str.contains(pattern, case=False, na=False)]
            if df_cat.empty: st.info(f"No {cat_name} emails found.")
            else: st.dataframe(df_cat[["contact"]], use_container_width=True)
    st.download_button("⬇ All Emails CSV", df_to_csv_bytes(all_emails), "targeted_emails.csv","text/csv")


@register_goal("contacts_events")
def _render_contacts_events(df_e, df_c, df_b, doc_ids=None):
    section_label("EVENTS & MEETUP SIGNALS", ACCENT3)
    all_text = get_all_text(doc_ids)
    event_re = re.compile(r'\b(?:webinar|conference|summit|meetup|workshop|event|hackathon|demo\sday|roadshow|launch\sevent|live\ssession)\b', re.IGNORECASE)
    events = []
    for m in event_re.finditer(all_text):
        ctx = all_text[max(0,m.start()-60):m.end()+120].strip().replace("\n"," ")
        events.append({"signal": m.group(), "context": ctx})
    if not events: st.info("No event signals found.")
    else:
        for ev in events: card(ev["signal"], ev["context"][:150], ACCENT3)
    if events:
        st.download_button("⬇ Events CSV", df_to_csv_bytes(pd.DataFrame(events)), "events.csv","text/csv")


@register_goal("intel_tech")
def _render_intel_tech(df_e, df_c, df_b, doc_ids=None):
    section_label("TECH STACK ANALYSIS", ACCENT1)
    tech = df_b[df_b["category"]=="Tech Stack"].drop_duplicates("value")
    if tech.empty: st.info("No technologies detected."); return
    cats = {
        "Frontend":  ["React","Vue","Angular","Next.js","Nuxt","Svelte","Webflow"],
        "Backend":   ["Django","Flask","FastAPI","Laravel","Rails","Spring","Node.js","Express","FastAPI"],
        "Database":  ["PostgreSQL","MySQL","MongoDB","Redis","Elasticsearch","Supabase","Firebase"],
        "Cloud/Infra":["AWS","Azure","GCP","Vercel","Netlify","Heroku","Docker","Kubernetes","Terraform"],
        "Analytics": ["Google Analytics","Mixpanel","Amplitude","Segment","Hotjar","Heap"],
        "CRM/Sales": ["Salesforce","HubSpot","Zendesk","Intercom","Stripe","Twilio","SendGrid"],
        "Other":     [],
    }
    found_techs = set(tech["value"].str.lower().tolist())
    col1, col2 = st.columns([1,1])
    with col1:
        for cat_name, kws in list(cats.items())[:4]:
            matched = [t for t in tech["value"].tolist() if t.lower() in [k.lower() for k in kws] or cat_name=="Other"]
            if cat_name == "Other":
                assigned = set(t.lower() for kws_ in list(cats.values())[:-1] for t in kws_)
                matched  = [t for t in tech["value"].tolist() if t.lower() not in assigned]
            if matched:
                section_label(cat_name, ACCENT2)
                for t in matched: card(t, "", ACCENT1)
    with col2:
        for cat_name, kws in list(cats.items())[4:]:
            matched = [t for t in tech["value"].tolist() if t.lower() in [k.lower() for k in kws]]
            if matched:
                section_label(cat_name, ACCENT2)
                for t in matched: card(t, "", ACCENT1)
        section_label("FREQUENCY CHART", ACCENT4)
        fig = plotly_bar(
            [1]*len(tech.head(20)), tech["value"].head(20).tolist(),
            color=ACCENT1, height=max(250, len(tech)*24)
        )
        st.plotly_chart(fig, use_container_width=True)
    st.download_button("⬇ Tech Stack CSV", df_to_csv_bytes(tech[["value","context"]]), "tech.csv","text/csv")


@register_goal("intel_bizSignals")
def _render_intel_bizSignals(df_e, df_c, df_b, doc_ids=None):
    section_label("BUSINESS SIGNALS", ACCENT4)
    biz = df_b[df_b["category"]=="Biz Signal"].drop_duplicates("value")
    if biz.empty: st.info("No business signals detected."); return
    signal_types = {
        " Funding":   ["Series","Seed","raised","fund","venture","backed","valuation","unicorn"],
        " Partners":  ["partner","strategic","official"],
        " Hiring":    ["hiring","team","join","position","opening"],
        " Launches":  ["launched","announced","expanded","released"],
        " Growth":    ["grew","growth","revenue","increase","customers","users"],
        " M&A":       ["acquired","acquisition","merger","IPO"],
    }
    tabs = st.tabs(list(signal_types.keys()))
    for tab, (sig_name, kws) in zip(tabs, signal_types.items()):
        with tab:
            pattern = "|".join(kws)
            df_sig = biz[biz["value"].str.contains(pattern, case=False, na=False)]
            if df_sig.empty: st.info(f"No {sig_name} signals.")
            else:
                for _, r in df_sig.iterrows(): card(r["value"], r["context"][:140], ACCENT4)
    st.download_button("⬇ Biz Signals CSV", df_to_csv_bytes(biz[["value","context"]]), "biz_signals.csv","text/csv")


@register_goal("intel_cta")
def _render_intel_cta(df_e, df_c, df_b, doc_ids=None):
    section_label("CTAS & LEAD MAGNETS", ACCENT3)
    ctas = df_b[df_b["category"]=="CTA / Lead Signal"].drop_duplicates("value")
    pricing = df_b[df_b["category"]=="Pricing"]
    col1, col2 = st.columns([1,1])
    with col1:
        section_label("CALLS TO ACTION", ACCENT3)
        if ctas.empty: st.info("No CTAs found.")
        else:
            for _, r in ctas.iterrows(): card(r["value"], r["context"][:120], ACCENT3)
    with col2:
        section_label("PRICING HOOKS", ACCENT4)
        if pricing.empty: st.info("No pricing hooks found.")
        else:
            for _, r in pricing.iterrows(): card(r["value"], r["context"][:120], ACCENT4)
    st.download_button("⬇ CTAs CSV", df_to_csv_bytes(ctas[["value","context"]]), "ctas.csv","text/csv")


@register_goal("intel_topics")
def _render_intel_topics(df_e, df_c, df_b, doc_ids=None):
    section_label("KEYWORD & TOPIC ANALYSIS", ACCENT1)
    topics = get_topics(25, doc_ids)
    clusters = topic_clusters(doc_ids)
    col1, col2 = st.columns([1,1])
    with col1:
        section_label("TOP KEYWORDS BY FREQUENCY", ACCENT1)
        if topics:
            kw_df = pd.DataFrame(topics, columns=["Keyword","Frequency"])
            st.plotly_chart(plotly_bar(kw_df["Frequency"].tolist(), kw_df["Keyword"].tolist(), ACCENT1, 500), use_container_width=True)
    with col2:
        section_label("TOPIC CLUSTERS", ACCENT2)
        if isinstance(clusters, str): st.info(clusters)
        else: st.dataframe(clusters, use_container_width=True)


@register_goal("intel_social")
def _render_intel_social(df_e, df_c, df_b, doc_ids=None):
    section_label("SOCIAL MEDIA PRESENCE", ACCENT2)
    socials = df_b[df_b["category"]=="Social"].drop_duplicates("value")
    color_map = {"Twitter":ACCENT1,"Linkedin":ACCENT2,"Github":TEXT,"Facebook":ACCENT2,
                 "Instagram":ACCENT3,"Youtube":ACCENT3,"Producthunt":ACCENT4,"Medium":SUBTEXT}
    if socials.empty: st.info("No social links found.")
    else:
        for _, r in socials.iterrows():
            c = color_map.get(r["context"], SUBTEXT)
            st.markdown(f'<div style="background:{CARD_BG};border:1px solid {BORDER};border-left:3px solid {c};border-radius:4px;padding:0.5rem 1rem;margin-bottom:0.4rem;"><span style="color:{c};font-size:0.68rem;font-weight:600;font-family:IBM Plex Mono,monospace;letter-spacing:0.1em;">{r["context"].upper()}</span><br><a href="{r["value"]}" target="_blank" style="color:{TEXT};font-family:IBM Plex Mono,monospace;font-size:0.82rem;">{r["value"]}</a></div>', unsafe_allow_html=True)
    st.download_button("⬇ Socials CSV", df_to_csv_bytes(socials[["value","context"]]), "socials.csv","text/csv")


@register_goal("intel_structure")
def _render_intel_structure(df_e, df_c, df_b, doc_ids=None):
    section_label("SITE STRUCTURE — USE SITEMAP TOOL IN RESEARCH TOOLS FOR FULL MAP", ACCENT2)
    st.info("For full sitemap extraction, select 'Sitemap Extractor' in the Research Tools panel.")
    with get_conn() as conn:
        if doc_ids:
            ph = ",".join("?" * len(doc_ids))
            df_docs = pd.read_sql_query(f"SELECT url, title FROM documents WHERE id IN ({ph})", conn, params=doc_ids)
        else:
            df_docs = pd.read_sql_query("SELECT url, title FROM documents", conn)
    section_label("PAGES SCRAPED SO FAR", ACCENT1)
    st.dataframe(df_docs, use_container_width=True)


@register_goal("intel_jobs")
def _render_intel_jobs(df_e, df_c, df_b, doc_ids=None):
    section_label("JOB OPENINGS & HIRING SIGNALS", ACCENT3)
    hiring = df_b[df_b["category"]=="Biz Signal"]
    hiring = hiring[hiring["value"].str.contains("hiring|join|position|opening|role|vacancy", case=False, na=False)]
    titles = df_b[df_b["category"]=="Job Title"].drop_duplicates("value")
    col1, col2 = st.columns([1,1])
    with col1:
        section_label("HIRING SIGNALS", ACCENT3)
        if hiring.empty: st.info("No hiring signals found.")
        else:
            for _, r in hiring.iterrows(): card(r["value"], r["context"][:140], ACCENT3)
    with col2:
        section_label("JOB TITLES DETECTED", ACCENT2)
        if titles.empty: st.info("No job titles found.")
        else:
            for _, r in titles.iterrows(): card(r["value"], r["context"][:100], ACCENT2)
    st.download_button("⬇ Jobs CSV", df_to_csv_bytes(titles[["value","context"]]), "jobs.csv","text/csv")


@register_goal("intel_legal")
def _render_intel_legal(df_e, df_c, df_b, doc_ids=None):
    section_label("LEGAL & PRIVACY SIGNALS", SUBTEXT)
    all_text = get_all_text(doc_ids)
    legal_re = re.compile(r'\b(?:GDPR|CCPA|HIPAA|SOC\s?2|ISO\s?\d+|privacy\spolicy|cookie\spolicy|terms\sof\s(?:service|use)|data\sprocessing|DPA|NDA|indemnif|intellectual\sproperty|copyright|trademark|patent)\b', re.IGNORECASE)
    found = []
    for m in legal_re.finditer(all_text):
        ctx = all_text[max(0,m.start()-60):m.end()+120].strip().replace("\n"," ")
        found.append({"term": m.group(), "context": ctx[:160]})
    if not found: st.info("No legal/compliance signals found.")
    else:
        df_legal = pd.DataFrame(found).drop_duplicates("term")
        for _, r in df_legal.iterrows(): card(r["term"], r["context"], SUBTEXT)
        st.download_button("⬇ Legal CSV", df_to_csv_bytes(df_legal), "legal.csv","text/csv")


@register_goal("intel_brand")
def _render_intel_brand(df_e, df_c, df_b, doc_ids=None):
    section_label("BRAND MESSAGING ANALYSIS", ACCENT2)
    all_text = get_all_text(doc_ids)
    topics = get_topics(15, doc_ids)
    ctas   = df_b[df_b["category"]=="CTA / Lead Signal"].drop_duplicates("value")
    # Extract superlatives / claims
    claim_re = re.compile(r'\b(?:best|fastest|easiest|most\s\w+|#1|number\sone|leading|world.class|enterprise.grade|trusted\sby|used\sby|loved\sby|award.winning|industry.leading)\b', re.IGNORECASE)
    claims = []
    for m in claim_re.finditer(all_text):
        ctx = all_text[max(0,m.start()-40):m.end()+100].strip().replace("\n"," ")
        claims.append({"claim": m.group(), "context": ctx[:140]})
    col1, col2 = st.columns([1,1])
    with col1:
        section_label("BRAND CLAIMS & SUPERLATIVES", ACCENT2)
        if not claims: st.info("No brand claims found.")
        else:
            df_claims = pd.DataFrame(claims).drop_duplicates("claim")
            for _, r in df_claims.iterrows(): card(r["claim"], r["context"], ACCENT2)
    with col2:
        section_label("TOP BRAND KEYWORDS", ACCENT1)
        if topics:
            kw_df = pd.DataFrame(topics, columns=["Keyword","Frequency"])
            st.plotly_chart(plotly_bar(kw_df["Frequency"].tolist(), kw_df["Keyword"].tolist(), ACCENT2, 380), use_container_width=True)
    section_label("CONVERSION MESSAGING", ACCENT3)
    for _, r in ctas.iterrows(): card(r["value"], r["context"][:100], ACCENT3)



# ui helpers
def _inline_entity_filter(df, name_col, count_col, key="ent"):
    """Inline filter bar: search, sort, min-mentions for an entity dataframe."""
    f1, f2, f3 = st.columns([2,1,1])
    with f1:
        q = st.text_input("🔍 Search", "", key=f"search_{key}",
                          label_visibility="collapsed",
                          placeholder="Search names…")
    with f2:
        sort_dir = st.selectbox("Sort", ["Most mentions","Least mentions","A → Z","Z → A"],
                                key=f"sort_{key}", label_visibility="collapsed")
    with f3:
        min_m = st.number_input("Min mentions", min_value=1, value=1,
                                key=f"min_{key}", label_visibility="collapsed")
    df2 = df.copy()
    if q: df2 = df2[df2[name_col].str.contains(q, case=False, na=False)]
    if count_col in df2.columns:
        df2 = df2[df2[count_col].fillna(0) >= min_m]
        if sort_dir == "Most mentions":   df2 = df2.sort_values(count_col, ascending=False)
        elif sort_dir == "Least mentions": df2 = df2.sort_values(count_col, ascending=True)
    if sort_dir == "A → Z": df2 = df2.sort_values(name_col, ascending=True)
    elif sort_dir == "Z → A": df2 = df2.sort_values(name_col, ascending=False)
    cols = [name_col, count_col] if count_col in df2.columns else [name_col]
    st.dataframe(df2[cols].reset_index(drop=True), use_container_width=True)
    st.caption(f"{len(df2)} results")

def _inline_contact_filter(df, key="con"):
    """Inline filter bar for contacts: search, type filter."""
    f1, f2 = st.columns([3,1])
    with f1:
        q = st.text_input("🔍 Search contacts", "", key=f"csearch_{key}",
                          label_visibility="collapsed", placeholder="Search…")
    with f2:
        types = ["All"] + sorted(df["type"].dropna().unique().tolist())
        ct    = st.selectbox("Type", types, key=f"ctype_{key}", label_visibility="collapsed")
    df2 = df.copy()
    if q:  df2 = df2[df2["contact"].str.contains(q, case=False, na=False)]
    if ct != "All": df2 = df2[df2["type"]==ct]
    st.dataframe(df2[["contact","type"]].reset_index(drop=True), use_container_width=True)
    st.caption(f"{len(df2)} results")

# main dashboard panel
def render_intelligence_dashboard(df_e, df_c, doc_ids=None):
    # recompute keywords fresh — dont use cached/combined corpus
    scope_key = str(sorted(doc_ids)) if doc_ids else "all"
    raw_text  = get_all_text(doc_ids)
    keywords, scores = [], []
    if raw_text.strip():
        # Truncate to spaCy limit but use ONLY the scoped text
        nlp_doc = nlp(raw_text[:nlp.max_length])
        sw      = set(stopwords.words("english"))
        words   = [
            t.lemma_.lower() for t in nlp_doc
            if t.is_alpha
            and not t.is_stop
            and t.lemma_.lower() not in sw
            and len(t.text) > 3
            and not t.text[0].isupper()   # skip proper nouns — already in entities panel
        ]
        freq     = Counter(words).most_common(15)
        keywords = [w for w, _ in freq][::-1]
        scores   = [c for _, c in freq][::-1]

    # entity breakdown from the already-filtered dataframe
    lc = df_e["label"].value_counts().reset_index()
    lc.columns = ["label", "count"]
    lm = {"PERSON": "People", "ORG": "Organisations", "GPE": "Locations", "NORP": "Groups"}
    lc["label"] = lc["label"].map(lm).fillna(lc["label"])

    tp = (df_e[df_e["label"] == "PERSON"]["entity"]
          .value_counts().head(10).reset_index())
    tp.columns = ["name", "mentions"]

    to = (df_e[df_e["label"] == "ORG"]["entity"]
          .value_counts().head(10).reset_index())
    to.columns = ["name", "mentions"]

    # assemble the 4-panel plotly figure
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(" Top Keywords", " Entity Breakdown",
                        "👤 Most Mentioned People", "🏢 Most Mentioned Orgs"),
        specs=[[{"type": "bar"}, {"type": "pie"}],
               [{"type": "bar"}, {"type": "bar"}]],
        vertical_spacing=0.18, horizontal_spacing=0.10,
    )

    if keywords:
        fig.add_trace(go.Bar(
            x=scores, y=keywords, orientation="h",
            marker=dict(color=scores,
                        colorscale=[[0, ACCENT2], [0.5, ACCENT1], [1, ACCENT4]],
                        showscale=False),
            text=scores, textposition="outside",
            textfont=dict(color=TEXT, size=11),
        ), row=1, col=1)
    else:
        fig.add_trace(go.Bar(x=[], y=[]), row=1, col=1)

    if not lc.empty:
        fig.add_trace(go.Pie(
            labels=lc["label"], values=lc["count"], hole=0.55,
            marker=dict(colors=[ACCENT1, ACCENT2, ACCENT3, ACCENT4][:len(lc)],
                        line=dict(color=DARK_BG, width=3)),
            textinfo="label+percent", textfont=dict(color=TEXT, size=12),
        ), row=1, col=2)

    if not tp.empty:
        fig.add_trace(go.Bar(
            x=tp["mentions"], y=tp["name"], orientation="h",
            marker=dict(color=ACCENT3, line=dict(color=DARK_BG, width=1)),
            text=tp["mentions"], textposition="outside",
            textfont=dict(color=TEXT, size=11),
        ), row=2, col=1)
    else:
        fig.add_trace(go.Bar(x=[], y=[]), row=2, col=1)

    if not to.empty:
        fig.add_trace(go.Bar(
            x=to["mentions"], y=to["name"], orientation="h",
            marker=dict(color=ACCENT2, line=dict(color=DARK_BG, width=1)),
            text=to["mentions"], textposition="outside",
            textfont=dict(color=TEXT, size=11),
        ), row=2, col=2)
    else:
        fig.add_trace(go.Bar(x=[], y=[]), row=2, col=2)

    fig.update_layout(
        height=780, paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG,
        font=dict(family=FONT, color=TEXT), showlegend=False,
        margin=dict(t=70, b=40, l=20, r=20),
        title=dict(text="<b>INTELLIGENCE OVERVIEW</b>",
                   font=dict(size=16, color=ACCENT1), x=0.5, xanchor="center"),
    )
    for r, c in [(1, 1), (2, 1), (2, 2)]:
        fig.update_xaxes(gridcolor=BORDER, zerolinecolor=BORDER,
                         tickfont=dict(color=SUBTEXT, size=10), row=r, col=c)
        fig.update_yaxes(gridcolor=BORDER, zerolinecolor=BORDER,
                         tickfont=dict(color=TEXT, size=11), row=r, col=c)
    # Correct way to update subplot title colours in Plotly
    fig.update_annotations(font=dict(color=ACCENT1, size=13))

    if not df_c.empty:
        ct = df_c["type"].value_counts().reset_index()
        ct.columns = ["type", "count"]
        fig2 = go.Figure(go.Bar(
            x=ct["type"], y=ct["count"],
            marker=dict(color=[ACCENT1, ACCENT3, ACCENT4][:len(ct)],
                        line=dict(color=DARK_BG, width=2)),
            text=ct["count"], textposition="outside",
            textfont=dict(color=TEXT, size=13),
        ))
        fig2.update_layout(
            height=200, paper_bgcolor=DARK_BG, plot_bgcolor=CARD_BG,
            font=dict(family=FONT, color=TEXT),
            title=dict(text="<b>📬 CONTACT BREAKDOWN</b>",
                       font=dict(size=13, color=ACCENT1), x=0.5, xanchor="center"),
            margin=dict(t=45, b=25, l=20, r=20), showlegend=False,
            xaxis=dict(tickfont=dict(color=TEXT, size=12), gridcolor=BORDER),
            yaxis=dict(tickfont=dict(color=SUBTEXT, size=10), gridcolor=BORDER),
        )
        st.plotly_chart(fig2, use_container_width=True, key=f"contact_chart_{scope_key}")

    st.plotly_chart(fig, use_container_width=True, key=f"intel_overview_{scope_key}")

# --- startup ---
init_db()

# session state init
if "current_doc_ids" not in st.session_state:
    st.session_state.current_doc_ids = []
if "current_url" not in st.session_state:
    st.session_state.current_url = ""
if "last_title" not in st.session_state:
    st.session_state.last_title = ""


# sidebar controls
def sb_label(text):
    st.sidebar.markdown(
        f'<p style="font-family:IBM Plex Mono,Courier New,monospace;font-size:0.7rem;'
        f'color:{ACCENT1};font-weight:500;letter-spacing:0.14em;text-transform:uppercase;'
        f'border-bottom:1px solid {BORDER};padding-bottom:0.3rem;'
        f'margin-top:1.4rem;margin-bottom:0.7rem;">{text}</p>', unsafe_allow_html=True)

st.sidebar.markdown(
    f'<p style="font-family:IBM Plex Mono,Courier New,monospace;font-size:1.05rem;'
    f'font-weight:600;color:{ACCENT1};letter-spacing:0.08em;'
    f'border-bottom:1px solid {BORDER};padding-bottom:0.4rem;margin-bottom:1rem;">'
    f'📌 GOAL LIBRARY</p>', unsafe_allow_html=True)
goal = st.sidebar.selectbox("Select Your Goal:", list(GOALS.keys()))

sb_label("🔍 Research Tools")
research_option = st.sidebar.selectbox("Select Research Tool:", [
    "None",
    "Crawl Website",
    "Domain Wide Scrape",
    "Compare 2 Pages",
    "Keyword Gap Analysis",
    "Sitemap Extractor",
    "Email Hunter",
    "WHOIS / Domain Info",
    "Meta & OG Tags",
    "Broken Link Checker",
    "Relationship Graph",
    "Topic Clusters",
    "Export All Data",
])

sb_label(" Smart Filters")
entity_filter  = st.sidebar.multiselect("Entity Types:", ["PERSON","ORG","GPE","NORP"], default=["PERSON","ORG"])
min_mentions   = st.sidebar.slider("Min Entity Mentions:", 1, 10, 1)
search_ent     = st.sidebar.text_input("Search Entities:", "")
contact_filter = st.sidebar.multiselect("Contact Types:", ["Email","Phone","LinkedIn"], default=["Email","Phone","LinkedIn"])
search_contact = st.sidebar.text_input("Search Contacts:", "")

sb_label("📡 Data Scope")
scope_mode = st.sidebar.radio(
    "Show results for:",
    ["Current scrape only", "All scraped pages"],
    index=0,
    help="Current scrape only = only the URL you just ran. All scraped pages = everything in the session DB."
)

sb_label("🗑️ Session")
if st.session_state.current_url:
    st.sidebar.markdown(
        f'<p style="font-family:IBM Plex Mono,monospace;font-size:0.72rem;color:{SUBTEXT};">'
        f'Active: <span style="color:{ACCENT1};">{st.session_state.current_url[:35]}{"…" if len(st.session_state.current_url)>35 else ""}</span></p>',
        unsafe_allow_html=True)
if st.sidebar.button("🗑️ Clear All Data"):
    clear_db()
    st.session_state.current_doc_ids = []
    st.session_state.current_url = ""
    st.session_state.last_title = ""
    st.sidebar.success("✓ Cleared")
    st.rerun()

# main page
st.markdown(
    f'<h1 style="font-family:IBM Plex Mono,Courier New,monospace;color:{ACCENT1};'
    f'font-size:1.7rem;font-weight:600;letter-spacing:0.06em;'
    f'border-bottom:2px solid {ACCENT2};padding-bottom:0.5rem;">'
    f'🔎 BI INTELLIGENCE SCRAPER</h1>', unsafe_allow_html=True)

col_url, col_proxy = st.columns([3,1])
with col_url: url   = st.text_input("Target URL", "https://example.com")
with col_proxy: proxy = st.text_input("Proxy (optional)", "")
use_playwright = st.checkbox("Use Playwright for JS-heavy sites")

if st.button("⚡ RUN GOAL"):
    with st.spinner("Scraping intelligence..."):
        doc_id, title, ent_count, rel_count, contact_count, _ = scrape_page(
            url, proxy=proxy or None, use_playwright=use_playwright)
    if not title:
        st.error("⚠ Could not scrape that URL.")
    else:
        # save to session so results persist on rerun
        base = get_base_domain(url)
        st.session_state.current_doc_ids = get_doc_ids_for_domain(base)
        st.session_state.current_url     = url
        st.session_state.last_title      = title

if st.session_state.last_title:
    # scope: current page only or everything in DB
    if scope_mode == "Current scrape only":
        active_ids = st.session_state.current_doc_ids or None
    else:
        active_ids = None  # all DB

    st.success(f"✓ Showing: {st.session_state.last_title}")
    if active_ids:
        st.caption(f" Scope: {len(active_ids)} page(s) from {st.session_state.current_url}")
    else:
        st.caption(" Scope: all scraped pages in session")
    st.markdown("<hr>", unsafe_allow_html=True)

    section_label("SUMMARY")
    df_e = get_entities(active_ids)
    df_c = get_contacts(active_ids)
    df_b = get_biz_intel(active_ids)
    rel_count = len(get_relations(active_ids))
    m1,m2,m3,m4,m5 = st.columns(5)
    m1.metric("People",      len(df_e[df_e["label"]=="PERSON"].drop_duplicates("entity")))
    m2.metric("Companies",   len(df_e[df_e["label"]=="ORG"].drop_duplicates("entity")))
    m3.metric("Contacts",    len(df_c.drop_duplicates("contact")))
    m4.metric("Relations",   rel_count)
    m5.metric("Biz Signals", len(df_b))

    st.markdown("<hr>", unsafe_allow_html=True)
    section_label("INTELLIGENCE DASHBOARD")
    render_intelligence_dashboard(df_e, df_c, active_ids)

    st.markdown("<hr>", unsafe_allow_html=True)
    mode = GOALS.get(goal, "company_overview")
    render_goal(mode, df_e, df_c, df_b, active_ids)

# research tool panels
if research_option != "None":
    st.markdown("<hr>", unsafe_allow_html=True)

if research_option == "Crawl Website":
    section_label("CRAWL WEBSITE")
    seed  = st.text_input("Seed URL:", "https://example.com", key="crawl_seed")
    depth = st.slider("Crawl Depth:", 1, 3, 1)
    if st.button(" START CRAWL"):
        with st.spinner("Crawling…"):
            results = crawl(seed, depth=depth, proxy=proxy or None, use_playwright=use_playwright)
        df_crawl = pd.DataFrame(results, columns=["URL","Title","Entities","Relations","Contacts"])
        st.dataframe(df_crawl, use_container_width=True)
        st.download_button("⬇ Crawl CSV", df_to_csv_bytes(df_crawl), "crawl.csv","text/csv")

elif research_option == "Domain Wide Scrape":
    section_label("DOMAIN WIDE SCRAPE")
    domain = st.text_input("Domain:", "https://example.com", key="dom_url")
    limit  = st.slider("Max pages:", 1, 20, 5)
    if st.button(" SCRAPE DOMAIN"):
        with st.spinner("Scraping domain…"):
            results = domain_scrape(domain, limit=limit)
        st.success(f"✓ Scraped {len(results)} pages.")

elif research_option == "Compare 2 Pages":
    section_label("CONTENT SIMILARITY")
    url2 = st.text_input("Second URL:", "https://example2.com")
    if st.button(" COMPARE"):
        with st.spinner("Comparing…"):
            sim = page_similarity(url, url2)
        st.metric("Cosine Similarity (0–1)", sim)
        if sim > 0.7:   st.success("Very similar content — likely same topic.")
        elif sim > 0.4: st.info("Moderate overlap.")
        else:           st.warning("Very different content.")

elif research_option == "Keyword Gap Analysis":
    section_label("KEYWORD GAP — WHAT YOUR COMPETITOR HAS THAT YOU DON'T")
    st.markdown(f'<p style="font-family:IBM Plex Mono,monospace;font-size:0.82rem;color:{SUBTEXT};">Enter your URL in the main input above, then a competitor URL below.</p>', unsafe_allow_html=True)
    comp_url = st.text_input("Competitor URL:", "https://competitor.com")
    if st.button("⚡ ANALYSE GAP"):
        with st.spinner("Analysing keyword gap…"):
            result = keyword_gap(url, comp_url)
        if isinstance(result, pd.DataFrame):
            st.info("Could not fetch one or both pages.")
        else:
            gap_df, common_df = result
            col1, col2 = st.columns(2)
            with col1:
                section_label("KEYWORDS COMPETITOR HAS — YOU DON'T", ACCENT3)
                st.dataframe(gap_df, use_container_width=True)
                st.download_button("⬇ Gap Keywords CSV", df_to_csv_bytes(gap_df), "gap.csv","text/csv")
            with col2:
                section_label("SHARED KEYWORDS (YOUR FREQ vs THEIRS)", ACCENT2)
                st.dataframe(common_df, use_container_width=True)

elif research_option == "Sitemap Extractor":
    section_label("SITEMAP EXTRACTOR")
    sm_url = st.text_input("Website:", url, key="sm_url")
    if st.button(" EXTRACT SITEMAP"):
        with st.spinner("Fetching sitemap…"):
            df_sm = sitemap_extractor(sm_url)
        if df_sm.empty:
            st.warning("No sitemap found at /sitemap.xml or /robots.txt. Try crawling instead.")
        else:
            st.success(f"✓ Found {len(df_sm)} URLs in sitemap.")
            # Group by top-level path
            df_sm["section"] = df_sm["path"].str.split("/").str[1].fillna("root")
            col1, col2 = st.columns([2,1])
            with col1: st.dataframe(df_sm, use_container_width=True)
            with col2:
                sec_counts = df_sm["section"].value_counts().reset_index(); sec_counts.columns=["section","count"]
                st.plotly_chart(plotly_bar(sec_counts["count"].tolist(), sec_counts["section"].tolist(), ACCENT2, 350), use_container_width=True)
            st.download_button("⬇ Sitemap CSV", df_to_csv_bytes(df_sm), "sitemap.csv","text/csv")

elif research_option == "Email Hunter":
    section_label("EMAIL HUNTER — ROLE-INFERRED")
    eh_url = st.text_input("Page to hunt emails on:", url, key="eh_url")
    if st.button("⚡ HUNT EMAILS"):
        with st.spinner("Hunting emails…"):
            html = fetch_page(eh_url)
            df_emails = email_hunter(html) if html else pd.DataFrame()
        if df_emails.empty:
            st.warning("No emails found on that page.")
        else:
            st.success(f"✓ Found {len(df_emails)} emails.")
            # Inline filter
            role_filter = st.multiselect("Filter by likely role:", ["All"]+sorted(df_emails["likely_role"].unique().tolist()), default=["All"])
            df_show = df_emails if "All" in role_filter else df_emails[df_emails["likely_role"].isin(role_filter)]
            st.dataframe(df_show, use_container_width=True)
            st.download_button("⬇ Emails CSV", df_to_csv_bytes(df_show), "emails_hunted.csv","text/csv")

elif research_option == "WHOIS / Domain Info":
    section_label("WHOIS / DOMAIN INFO")
    whois_url = st.text_input("Domain:", url, key="whois_url")
    if st.button("⚡ LOOKUP"):
        with st.spinner("Looking up domain…"):
            info = whois_lookup(whois_url)
        if "error" in info:
            st.error(f"Lookup failed: {info['error']}")
        else:
            c1,c2,c3 = st.columns(3)
            c1.metric("Domain",     info.get("domain","—"))
            c2.metric("Registered", info.get("registered","—"))
            c3.metric("Expires",    info.get("expires","—"))
            card("Registrar", info.get("registrar","unknown"), ACCENT2)
            card("Status",    info.get("status","unknown"),    ACCENT1)

elif research_option == "Meta & OG Tags":
    section_label("META TAGS & OPEN GRAPH")
    meta_url = st.text_input("Page URL:", url, key="meta_url")
    if st.button("⚡ EXTRACT META"):
        with st.spinner("Extracting meta…"):
            meta, og, schema = meta_extractor(meta_url)
        tabs = st.tabs(["All Meta", "OG / Twitter Tags", "Schema.org JSON-LD"])
        with tabs[0]:
            df_meta = pd.DataFrame(list(meta.items()), columns=["property","content"])
            st.dataframe(df_meta, use_container_width=True) if len(df_meta)>0 else st.info("None found.")
            st.download_button("⬇ Meta CSV", df_to_csv_bytes(df_meta), "meta.csv","text/csv")
        with tabs[1]:
            df_og = pd.DataFrame(list(og.items()), columns=["property","content"])
            st.dataframe(df_og, use_container_width=True) if not df_og.empty else st.info("None found.")
        with tabs[2]:
            if schema:
                for i, s in enumerate(schema): st.json(s)
            else: st.info("No JSON-LD found.")

elif research_option == "Broken Link Checker":
    section_label("BROKEN LINK CHECKER")
    bl_url = st.text_input("Page to check:", url, key="bl_url")
    st.caption("Checks up to 40 internal links for 4xx/5xx errors.")
    if st.button("⚡ CHECK LINKS"):
        with st.spinner("Checking links… (this may take a minute)"):
            df_links = broken_link_checker(bl_url)
        if df_links.empty:
            st.warning("No internal links found.")
        else:
            broken = df_links[~df_links["ok"]]
            ok     = df_links[df_links["ok"]]
            c1,c2,c3 = st.columns(3)
            c1.metric("Total Checked", len(df_links))
            c2.metric("✓ Working",    len(ok),    delta=None)
            c3.metric("✗ Broken",     len(broken), delta=f"-{len(broken)}" if len(broken) else None)
            if not broken.empty:
                section_label("BROKEN LINKS", ACCENT3)
                st.dataframe(broken[["url","status"]], use_container_width=True)
            section_label("ALL RESULTS", SUBTEXT)
            st.dataframe(df_links[["url","status","ok"]], use_container_width=True)
            st.download_button("⬇ Links CSV", df_to_csv_bytes(df_links), "links.csv","text/csv")

elif research_option == "Relationship Graph":
    section_label("PERSON → ORG RELATIONSHIP GRAPH")
    _graph_ids = st.session_state.current_doc_ids or None
    net = build_graph(_graph_ids)
    components.html(net.generate_html(), height=650)

elif research_option == "Topic Clusters":
    section_label("TOPIC CLUSTERS")
    active_ids = st.session_state.current_doc_ids or None
    topics = get_topics(25, active_ids)
    clusters = topic_clusters(active_ids)
    col1, col2 = st.columns([1,1])
    with col1:
        section_label("TOP KEYWORDS", ACCENT1)
        if topics:
            kw_df = pd.DataFrame(topics, columns=["Keyword","Frequency"])
            st.plotly_chart(plotly_bar(kw_df["Frequency"].tolist(), kw_df["Keyword"].tolist(), ACCENT1, 480), use_container_width=True)
        else: st.info("No data yet.")
    with col2:
        section_label("CLUSTERS", ACCENT2)
        if isinstance(clusters, str): st.info(clusters)
        else: st.dataframe(clusters, use_container_width=True)

elif research_option == "Export All Data":
    section_label("EXPORT ALL DATA")
    df_e  = get_entities(); df_r = get_relations()
    df_c  = get_contacts(); df_bi = get_biz_intel()
    col1,col2,col3,col4 = st.columns(4)
    col1.download_button(" Entities CSV",  df_to_csv_bytes(df_e),  "entities.csv","text/csv")
    col2.download_button(" Relations CSV", df_to_csv_bytes(df_r),  "relations.csv","text/csv")
    col3.download_button(" Contacts CSV",  df_to_csv_bytes(df_c),  "contacts.csv","text/csv")
    col4.download_button(" Biz Intel CSV", df_to_csv_bytes(df_bi), "biz_intel.csv","text/csv")
