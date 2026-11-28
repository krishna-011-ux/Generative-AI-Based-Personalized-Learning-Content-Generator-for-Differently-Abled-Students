import re, json, random, sqlite3, urllib.parse, urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Accessible Learning Generator", page_icon="📘", layout="wide")

PREFIX = "simplify: "                      # must match train.py
LOCAL_MODEL_DIR = Path("model_dump")
HF_MODEL_ID = "Ankit99716/simplifier-t5"
DB_FILE = "learning.db"
STOP = set("the a an of to in and or is are was were be by for with as on at from that this it its which who "
           "their they his her has have had not but also can may such these those into than then more most other used use".split())
K = {"Short": 3, "Medium": 6, "Long": 10}

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Student profile")
    student = st.text_input("Student name", value="Guest")
    level = st.selectbox("Explanation level", ["Simple English", "Very simple English", "Standard English"])
    ctype = st.selectbox("Content type", ["Short notes", "Simplified explanation", "Topic summary"])
    length = st.select_slider("Output length", options=["Short", "Medium", "Long"], value="Medium")
    use_model = st.checkbox("Use trained T5 model", value=True)
    show_img = st.checkbox("Show topic image", value=True)
    st.header("Accessibility")
    font = st.slider("Font size", 14, 28, 18)
    contrast = st.checkbox("High contrast mode")

css = f"html, p, li, label, .stMarkdown {{ font-size:{font}px !important; line-height:1.7; }}"
if contrast:
    css += ".stApp{background:#000;color:#ffeb3b} .stApp *{color:#ffeb3b !important} [data-testid=stSidebar]{background:#111}"
st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)

st.title("📘 Accessible Learning Content Generator")
st.caption("Generative AI-based personalized learning for hearing-impaired students")

# ---------------- database ----------------
def db():
    c = sqlite3.connect(DB_FILE)
    c.execute("""create table if not exists history(ts text, student text, topic text, level text, ctype text,
                 fre_before real, fre_after real, score int, total int)""")
    c.execute("""create table if not exists feedback(ts text, student text, topic text, hearing_impaired text,
                 readability int, clarity int, usefulness int, comment text)""")
    return c

def save_history(topic, fb, fa):
    with db() as c:
        cur = c.execute("insert into history values(?,?,?,?,?,?,?,?,?)",
                        (datetime.now().strftime("%Y-%m-%d %H:%M"), student, topic, level, ctype, fb, fa, None, None))
        return cur.lastrowid

def save_score(rowid, score, total):
    with db() as c:
        c.execute("update history set score=?, total=? where rowid=?", (score, total, rowid))

# ---------------- text utilities ----------------
def syl(w):
    w = w.lower()
    n = len(re.findall(r"[aeiouy]+", w))
    if w.endswith("e") and n > 1:
        n -= 1
    return max(n, 1)

def flesch(t):
    ws = re.findall(r"[A-Za-z']+", t)
    if not ws:
        return 0.0
    ss = max(len(re.findall(r"[.!?]+", t)), 1)
    return round(206.835 - 1.015 * len(ws) / ss - 84.6 * sum(map(syl, ws)) / len(ws), 1)

def split_sents(t):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", t.strip()) if len(s.split()) >= 4]

def pick(ss, k, ranked):
    if len(ss) <= k:
        return ss
    if not ranked:
        return ss[:k]
    tokens = lambda s: [w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP]
    f = Counter(w for s in ss for w in tokens(s))
    sc = [sum(f[w] for w in tokens(s)) / (len(s.split()) ** 0.8) for s in ss]
    top = set(sorted(range(len(ss)), key=lambda i: -sc[i])[:k - 1]) | {0}   # always keep the definition
    return [ss[i] for i in sorted(top)]

def split_long(s, limit=14):
    if len(s.split()) <= limit:
        return [s]
    parts = [p.strip(" ,.") for p in re.split(r";\s+|,\s+(?:and|but|which|while)\s+|\s+and\s+", s)]
    if len(parts) < 2 or any(len(p.split()) < 3 for p in parts):
        return [s]
    return [p[0].upper() + p[1:] + "." for p in parts]

def hard_words(src, out, n=5):
    seen = set(re.findall(r"[a-z]+", out.lower()))
    c = Counter(w for w in re.findall(r"[a-z]+", src.lower()) if len(w) >= 9 and syl(w) >= 4 and w not in seen)
    return [w for w, _ in c.most_common(n)]

def make_quiz(sents, n=4):
    pool = list({w for s in sents for w in re.findall(r"[A-Za-z]{6,}", s)})
    qs = []
    for s in sents:
        c = re.findall(r"[A-Za-z]{6,}", s)
        if not c or len(pool) < 4:
            continue
        ans = max(c, key=len)
        opts = random.sample([w for w in pool if w.lower() != ans.lower()], 3) + [ans]
        random.shuffle(opts)
        qs.append((s.replace(ans, "_____", 1), ans, opts))
        if len(qs) == n:
            break
    return qs

# ---------------- web helpers ----------------
def _get(url):
    req = urllib.request.Request(url, headers={"User-Agent": "AccessibleLearningApp/2.0"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))

@st.cache_data(show_spinner=False, ttl=3600)
def wiki(topic):
    try:
        q = urllib.parse.quote(topic.strip())
        f = _get(f"https://en.wikipedia.org/w/api.php?action=opensearch&search={q}&limit=1&format=json")
        title = f[1][0] if f[1] else topic.strip()
        d = _get("https://en.wikipedia.org/w/api.php?action=query&prop=extracts%7Cpageimages&explaintext=1"
                 "&exchars=3000&piprop=thumbnail&pithumbsize=500&redirects=1&format=json&titles="
                 + urllib.parse.quote(title))
        p = next(iter(d["query"]["pages"].values()))
        t = re.sub(r"\s+", " ", re.sub(r"==.*?==", " ", p.get("extract", ""))).strip()
        return t, p.get("title", title), p.get("thumbnail", {}).get("source")
    except Exception:
        return "", topic, None

@st.cache_data(show_spinner=False, ttl=86400)
def define(word):
    try:
        d = _get("https://en.wikipedia.org/api/rest_v1/page/summary/" + urllib.parse.quote(word))
        first = re.split(r"(?<=[.!?])\s+", d.get("extract", ""))[0]
        return " ".join(first.split()[:30])
    except Exception:
        return ""

# ---------------- model ----------------
@st.cache_resource(show_spinner="Loading trained model...")
def load_model():
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    path = str(LOCAL_MODEL_DIR) if LOCAL_MODEL_DIR.exists() else HF_MODEL_ID
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSeq2SeqLM.from_pretrained(path)
    model.eval()
    return tok, model

def simplify(sents, passes, short):
    import torch
    tok, model = load_model()
    out = sents
    for _ in range(passes):
        enc = tok([PREFIX + s for s in out], return_tensors="pt", padding=True, truncation=True, max_length=256)
        with torch.no_grad():
            ids = model.generate(**enc, max_new_tokens=60 if short else 100, num_beams=4,
                                 no_repeat_ngram_size=3, early_stopping=True)
        out = tok.batch_decode(ids, skip_special_tokens=True)
    return out

# ---------------- generation ----------------
source = None
tab_learn, tab_quiz, tab_prog, tab_fb = st.tabs(["📖 Learn", "📝 Quiz", "📊 Progress", "💬 Feedback"])

with tab_learn:
    topic = st.text_input("Topic", placeholder="e.g., Photosynthesis, Operating System, Neural Networks")
    pasted = st.text_area("Or paste learning material", height=160)
    pdf = st.file_uploader("Or upload a PDF (first 10 pages are used)", type="pdf")
    if st.button("Generate learning content", type="primary", width="stretch"):
        text, title, img = pasted.strip(), topic.strip() or (pdf.name if pdf else "Learning Topic"), None
        if not text and pdf:
            try:
                from pypdf import PdfReader
                text = re.sub(r"\s+", " ", " ".join((p.extract_text() or "") for p in PdfReader(pdf).pages[:10]))
            except Exception as e:
                st.error(f"Could not read the PDF ({type(e).__name__}). It may be a scanned image.")
        text = text[:6000]
        if not text and not topic.strip():
            st.warning("Please enter a topic or paste learning material first.")
        else:
            if not text:
                with st.spinner("Fetching topic information..."):
                    text, title, img = wiki(topic)
            if not text:
                st.error("Could not find this topic. Please paste some text instead.")
            else:
                with st.spinner("Preparing learning content..."):
                    chosen = pick(split_sents(text), K[length], ranked=(ctype != "Simplified explanation"))
                    mode, err = "Selected key sentences (no simplification)", ""
                    out = chosen
                    if level != "Standard English" and use_model:
                        try:
                            out = simplify(chosen, 2 if level == "Very simple English" else 1,
                                           level == "Very simple English")
                            mode = "Generated by fine-tuned T5 model"
                        except Exception as e:
                            err, mode = f"{type(e).__name__}: {e}", "Fallback: model failed, showing selected original sentences"
                    elif level != "Standard English":
                        mode = "Rule-based fallback (model switched off)"
                    if level == "Very simple English":
                        out = [p for s in out for p in split_long(s)]
                    body = ("\n".join(f"- {o}" for o in out) if ctype == "Short notes" else " ".join(out))
                    head = {"Short notes": "Key Notes", "Topic summary": "Summary"}.get(ctype, "Simplified Explanation")
                    md = f"### {head}: {title}\n{body}"
                    fb, fa = flesch(" ".join(chosen)), flesch(" ".join(out))
                    rid = save_history(title, fb, fa)
                    words = hard_words(text, " ".join(out))
                    st.session_state["res"] = dict(md=md, mode=mode, err=err, img=img, title=title, fb=fb, fa=fa,
                                                   rid=rid, gloss=[(w, define(w)) for w in words],
                                                   quiz=make_quiz(out), orig=" ".join(chosen), done=False)
    res = st.session_state.get("res")
    if res:
        (st.success if "T5" in res["mode"] else st.info)(res["mode"])
        if res["err"]:
            st.caption(res["err"])
        c1, c2 = st.columns([3, 1])
        with c1:
            st.markdown(res["md"])
        with c2:
            if res["img"] and show_img:
                st.image(res["img"], caption=res["title"])
        m1, m2, m3 = st.columns(3)
        m1.metric("Readability before", res["fb"])
        m2.metric("Readability after", res["fa"], delta=round(res["fa"] - res["fb"], 1))
        m3.caption("Flesch Reading Ease: higher score = easier to read.")
        with st.expander("🔍 Compare with original text"):
            a, b = st.columns(2)
            a.markdown("**Original**")
            a.write(res["orig"])
            b.markdown("**Simplified**")
            b.write(res["md"].split("\n", 1)[1])
        gl = [(w, d) for w, d in res["gloss"] if d]
        if gl:
            with st.expander("📚 Difficult words"):
                for w, d in gl:
                    st.markdown(f"**{w}**: {d}")
        st.caption("AI-generated text can contain mistakes. Check it with your teacher or textbook.")
        st.download_button("Download content as TXT", data=res["md"], file_name="accessible_learning_content.txt",
                           mime="text/plain", width="stretch")

with tab_quiz:
    res = st.session_state.get("res")
    if not res or not res["quiz"]:
        st.info("Generate some content first. A quiz is made from it.")
    else:
        with st.form("quiz"):
            answers = [st.radio(f"Q{i+1}. {q}", opts, index=None, key=f"q{i}") for i, (q, a, opts) in enumerate(res["quiz"])]
            sub = st.form_submit_button("Check answers")
        if sub:
            score = sum(1 for (q, a, o), ans in zip(res["quiz"], answers) if ans == a)
            save_score(res["rid"], score, len(res["quiz"]))
            st.success(f"Your score: {score} / {len(res['quiz'])}")
            for (q, a, o), ans in zip(res["quiz"], answers):
                st.write(("✅ " if ans == a else "❌ ") + q.replace("_____", f"**{a}**"))

with tab_prog:
    with db() as c:
        df = pd.read_sql("select * from history where student=? order by ts", c, params=(student,))
    if df.empty:
        st.info("No history yet for this student.")
    else:
        st.dataframe(df.drop(columns=["student"]), width="stretch")
        st.line_chart(df.set_index("ts")[["fre_before", "fre_after"]])
        q = df.dropna(subset=["score"])
        if not q.empty:
            st.metric("Average quiz score", f"{(q.score.sum() / q.total.sum()) * 100:.0f}%")

with tab_fb:
    st.subheader("Rate this tool")
    st.caption("Your answers are stored locally and used for the project's user-study results.")
    with st.form("fb"):
        hi = st.radio("Are you a hearing-impaired student or a teacher of such students?",
                      ["Hearing-impaired student", "Teacher", "Other"], index=2, horizontal=True)
        r1 = st.slider("The text is easy to read", 1, 5, 4)
        r2 = st.slider("The explanation is clear and correct", 1, 5, 4)
        r3 = st.slider("This tool is useful for revision", 1, 5, 4)
        cm = st.text_area("Comments (optional)")
        ok = st.form_submit_button("Submit feedback")
    if ok:
        t = (st.session_state.get("res") or {}).get("title", "")
        with db() as c:
            c.execute("insert into feedback values(?,?,?,?,?,?,?,?)",
                      (datetime.now().strftime("%Y-%m-%d %H:%M"), student, t, hi, r1, r2, r3, cm))
        st.success("Thank you for your feedback!")
    with db() as c:
        fdf = pd.read_sql("select * from feedback", c)
    if not fdf.empty:
        st.metric("Responses", len(fdf))
        st.bar_chart(fdf[["readability", "clarity", "usefulness"]].mean())
        st.download_button("Download feedback CSV", fdf.to_csv(index=False), "feedback.csv", "text/csv")
