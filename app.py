"""
ExamOracle - web app

Run:  streamlit run app.py
Then open the link it prints (usually http://localhost:8501).

Everything runs locally: answers are assembled from your notes by local models,
with no API key and no internet connection needed after the first model download.
"""

import os
import runpy
import tempfile
import time
from pathlib import Path

import pandas as pd
import streamlit as st

import community as cm
from pdf_text import PAGE_BREAK, SUPPORTED_TYPES, list_files, page_texts
from step1 import DB_DIR, DOCS_DIR, NoTextError, fingerprint, get_notes_index, load_embedder, load_reranker
from step2 import answer_question, clean_question
from step3 import (PAPERS_DIR, _fingerprint as papers_fingerprint, extract_questions,
                   get_question_index, paper_year, past_frequency, ranked_topics)

FILE_TYPES = [t.lstrip(".") for t in SUPPORTED_TYPES]  # pdf, png, jpg, jpeg
VIEWS = ["✍️ Ask", "👥 Community", "🔥 Most-asked topics", "🏆 Leaderboard"]
ASK, COMMUNITY, TOPICS, LEADERS = VIEWS
SAMPLES_MARKER = DB_DIR / ".samples_created"

st.set_page_config(page_title="ExamOracle", page_icon="📚", layout="wide")


# ---------- cached resources ----------
@st.cache_resource(show_spinner="Loading the language models (first run downloads ~170 MB)...")
def models():
    return load_embedder(), load_reranker()


@st.cache_resource(show_spinner=False)
def setup():
    """Create the database, and on the very first launch the sample notes and papers.
    The marker file stops the samples coming back after someone removes them."""
    cm.init_db()
    if not SAMPLES_MARKER.exists():
        here = Path(__file__).parent
        if not list_files(DOCS_DIR):
            runpy.run_path(str(here / "make_sample_pdf.py"))
        if not list_files(PAPERS_DIR):
            runpy.run_path(str(here / "make_sample_papers.py"))
        DB_DIR.mkdir(exist_ok=True)
        SAMPLES_MARKER.touch()
    return True


@st.cache_resource(max_entries=2, show_spinner="Reading and indexing the notes...")
def _notes_index(fp):
    return get_notes_index(models()[0], log=lambda *_: None)


@st.cache_resource(max_entries=2, show_spinner="Reading the past papers...")
def _question_index(fp):
    return get_question_index(models()[0], log=lambda *_: None)


def notes_index():
    """The index for whatever is in docs/ right now. Every visitor sees changes at once,
    because the cache key is a fingerprint of the files."""
    if not list_files(DOCS_DIR):
        return None
    try:
        return _notes_index(fingerprint(DOCS_DIR))
    except NoTextError as e:
        st.warning(str(e))
        return None


def question_index():
    return _question_index(papers_fingerprint()) if list_files(PAPERS_DIR) else None


setup()
embedder, reranker = models()

ss = st.session_state
ss.setdefault("user", None)
ss.setdefault("current_view", ASK)   # kept outside the widget: widget state is dropped on early reruns
ss.setdefault("open_q", None)
ss.setdefault("flash", [])
ss.setdefault("feed_limit", 20)

# a shared link like ...?q=12 opens that question
if "q" in st.query_params and ss.get("_consumed_q") != st.query_params["q"]:
    ss._consumed_q = st.query_params["q"]
    if st.query_params["q"].isdigit():
        ss.pending_open = int(st.query_params["q"])
if ss.get("pending_open") is not None:
    ss.open_q, ss.current_view = ss.pending_open, COMMUNITY
    ss._consumed_q = st.query_params["q"] = str(ss.pending_open)
    ss.pending_open = None

for kind, msg in ss.flash:
    st.toast(msg, icon="⚠️" if kind == "error" else "✅")
ss.flash = []


def flash(msg, kind="ok"):
    ss.flash.append((kind, msg))


def user_id():
    return ss.user["id"] if ss.user else None


def ago(ts):
    s = time.time() - ts
    for unit, n in (("day", 86400), ("hour", 3600), ("minute", 60)):
        if s >= n:
            k = int(s // n)
            return f"{k} {unit}{'s' if k > 1 else ''} ago"
    return "just now"


# ---------- actions (run as button callbacks, before the page redraws) ----------
def open_question(qid):
    # applied at the top of the next run, before the view switcher exists
    # (a widget's state can't be changed after it is drawn)
    ss.pending_open = qid


def close_question():
    ss.open_q = None
    st.query_params.pop("q", None)


def guarded(fn, *args, ok=None):
    if not ss.user:
        flash("Log in first (sidebar).", "error")
        return
    try:
        fn(*args)
        if ok:
            flash(ok)
    except cm.CommunityError as e:
        flash(str(e), "error")


def do_vote(kind, target, value):
    guarded(cm.vote, user_id(), kind, target, value)


def do_accept(aid):
    guarded(cm.accept_answer, aid, user_id())


def do_delete_answer(aid):
    guarded(cm.delete_answer, aid, user_id(), ok="Answer deleted")


def do_delete_comment(cid):
    guarded(cm.delete_comment, cid, user_id())


def do_delete_question(qid):
    guarded(cm.delete_question, qid, user_id(), ok="Question deleted")
    if not cm.get_question(qid):
        close_question()


def logout():
    ss.user = None


def clear_uploads():
    """Go back to the sample data. Files are moved to a _cleared folder, not deleted,
    so nothing is lost when this runs on your own computer. The indexes rebuild by themselves
    because they are cached by a fingerprint of the files."""
    here = Path(__file__).parent
    for folder in (DOCS_DIR, PAPERS_DIR):
        cleared = folder / "_cleared"
        cleared.mkdir(parents=True, exist_ok=True)
        for f in list_files(folder):
            f.replace(cleared / f.name)
            cm.forget_material(folder.name, f.name)
    runpy.run_path(str(here / "make_sample_pdf.py"))
    runpy.run_path(str(here / "make_sample_papers.py"))


def auto_answer_text(question, marks=None):
    """ExamOracle's answer from the shared notes, as markdown for the community thread (None if not covered)."""
    index = notes_index()
    if index is None:
        return None
    ans = answer_question(question, index, embedder, reranker, marks=marks)
    if ans.status != "ok":
        return None
    note = f"\n\n---\n*Assembled from the shared notes ({ans.confidence} confidence). Every line is quoted from the page it cites."
    if ans.missing_terms:
        note += f" The notes don't mention: {', '.join(ans.missing_terms)}."
    return ans.markdown + note + "*"


# ---------- sidebar: account + shared material ----------
with st.sidebar:
    st.header("👤 Account")
    if ss.user:
        st.write(f"Signed in as **{ss.user['username']}** · ⭐ {cm.reputation_of(user_id())} reputation")
        st.button("Log out", on_click=logout)
    else:
        login_tab, signup_tab = st.tabs(["Log in", "Sign up"])
        with login_tab, st.form("login"):
            u = st.text_input("Username")
            p = st.text_input("Password", type="password")
            if st.form_submit_button("Log in", type="primary"):
                user = cm.login(u, p)
                if user:
                    ss.user = user
                    st.rerun()
                st.error("Wrong username or password.")
        with signup_tab, st.form("signup"):
            u = st.text_input("Choose a username")
            p = st.text_input("Password (8+ characters)", type="password")
            p2 = st.text_input("Repeat password", type="password")
            if st.form_submit_button("Create account", type="primary"):
                if p != p2:
                    st.error("The passwords don't match.")
                else:
                    try:
                        ss.user = cm.register(u, p)
                        st.rerun()
                    except cm.CommunityError as e:
                        st.error(str(e))
        st.caption("Log in to post questions and answers, vote, comment and add material.")

    st.divider()
    st.header("📂 Shared material")
    st.caption("Notes and past papers here are shared by everyone using this ExamOracle.")
    if ss.user:
        with st.form("material", clear_on_submit=True):
            notes = st.file_uploader("Notes / textbook (PDF, scans or photos)", type=FILE_TYPES,
                                     accept_multiple_files=True)
            papers = st.file_uploader("Past question papers", type=FILE_TYPES, accept_multiple_files=True)
            fallback_year = st.number_input("Year, for papers without one in the file name",
                                            min_value=1990, max_value=2100, value=None, step=1)
            st.caption("Scanned pages and photos are read with OCR, a few seconds per page.")
            if st.form_submit_button("Add & rebuild", type="primary", width="stretch"):
                for files, folder in ((notes, DOCS_DIR), (papers, PAPERS_DIR)):
                    folder.mkdir(exist_ok=True)
                    for f in files or []:
                        name = os.path.basename(f.name)
                        if folder == PAPERS_DIR and paper_year(Path(name)) is None:
                            if not fallback_year:
                                flash(f"{name}: no year in the file name, so it was skipped. "
                                      "Rename it (e.g. dbms_2021.pdf) or fill in the year.", "error")
                                continue
                            name = f"{Path(name).stem}_{int(fallback_year)}{Path(name).suffix}"
                        (folder / name).write_bytes(f.getbuffer())
                        cm.record_material(folder.name, name, user_id())
                with st.spinner("Reading (OCR for scanned pages) and indexing..."):
                    notes_index()
                    question_index()
                flash("Material added and indexed")
                st.rerun()

    for folder, label in ((DOCS_DIR, "Notes"), (PAPERS_DIR, "Papers")):
        files = list_files(folder) if folder.exists() else []
        with st.expander(f"{label} ({len(files)})"):
            if not files:
                st.caption("none yet")
            for p in files:
                owner = cm.material_owner(folder.name, p.name)
                c1, c2 = st.columns([5, 1])
                c1.caption(p.name + (" · sample" if owner is None else ""))
                # your own uploads, or the bundled samples (owner None), can be removed
                if ss.user and owner in (None, user_id()):
                    if c2.button("✕", key=f"rm_{folder.name}_{p.name}", help=f"Remove {p.name}"):
                        p.unlink(missing_ok=True)
                        cm.forget_material(folder.name, p.name)
                        st.rerun()

    if ss.user:
        with st.popover("🗑️ Clear uploaded files"):
            st.write("Removes every uploaded note and paper and goes back to the sample data. "
                     "This affects everyone using this ExamOracle. Files are moved to a `_cleared` "
                     "folder on the server, not deleted.")
            if st.button("Yes, clear everything", type="primary"):
                with st.spinner("Clearing and rebuilding with the sample data..."):
                    clear_uploads()
                    notes_index()
                    question_index()
                st.rerun()


# ---------- main ----------
st.title("📚 ExamOracle")
st.caption("Exam answers from **your** notes with page citations, how often each topic appears in past papers, "
           "and a community to ask, answer and discuss questions. Runs fully offline: no API key.")

ss._view = ss.current_view
st.segmented_control("View", VIEWS, key="_view", label_visibility="collapsed", required=True,
                     on_change=lambda: ss.__setitem__("current_view", ss._view))
view = ss.current_view


def render_answer(ans):
    if ans.status == "no_notes":
        st.warning("No notes yet. Add notes in the sidebar (log in first).")
        return
    if ans.status == "not_in_notes":
        st.warning("**Not in your notes.** Nothing in the notes answers this, so ExamOracle won't guess.")
        if ans.missing_terms:
            st.caption("The notes never mention: " + ", ".join(f"`{w}`" for w in ans.missing_terms))
        with st.expander("Closest passages found (not good enough to answer)"):
            for s in ans.sources[:3]:
                st.caption(f"{s['file']} p.{s['page']} · score {s['score']:.1f}")
                st.write(s["text"])
        return
    badge = {"high": "🟢 High", "medium": "🟡 Medium", "low": "🟠 Low"}[ans.confidence]
    st.subheader(f"Answer ({ans.marks} marks)")
    st.caption(f"{badge} confidence · every line is quoted from your notes, with the page it came from")
    st.markdown(ans.markdown)
    if ans.missing_terms:
        st.info("Your notes don't cover: " + ", ".join(f"**{w}**" for w in ans.missing_terms)
                + ". Add notes on that, or ask the community.")
    with st.expander("📖 Sources used"):
        for s in ans.sources:
            st.markdown(f"**{s['file']} · page {s['page']}**" + (f" · _{s['heading']}_" if s["heading"] else "")
                        + f" · relevance {s['score']:.1f}")
            st.write(s["text"])


def show_priority(question):
    qi = question_index()
    if not qi:
        return
    f = past_frequency(qi, embedder, clean_question(question))
    {"HIGH": st.error, "MEDIUM": st.warning, "LOW": st.info}[f.level](f"**Past papers:** {f.line}")
    if f.matches:
        with st.expander("Matching past questions"):
            for year, q, how in f.matches:
                st.write(f"**{year}** · {q} _({how})_")


# ---------- view: ask ----------
def ask_view():
    with st.form("ask"):
        question = st.text_input("Exam question", placeholder="e.g. Explain denoising autoencoder with architecture - 10 marks")
        c1, c2 = st.columns([1, 3])
        marks = c1.selectbox("Marks", [2, 5, 10, 15], index=1,
                             help="Detected automatically if your question says '10 marks'.")
        if c2.form_submit_button("Get answer", type="primary") and question.strip():
            index = notes_index()
            with st.spinner("Finding the answer in your notes..."):
                ss.last = {"question": question.strip(),
                           "ans": answer_question(question, index, embedder, reranker, marks=marks)}

    last = ss.get("last")
    if not last:
        st.caption("Tip: try *What is dropout?*, *Explain denoising autoencoder - 5 marks* or "
                   "*What is reinforcement learning?* (not in the sample notes, so it is refused).")
        return
    st.markdown(f"#### {last['question']}")
    show_priority(last["question"])
    render_answer(last["ans"])

    st.divider()
    st.markdown("**Want other students' take?** Post this question to the community.")
    if not ss.user:
        st.caption("Log in (sidebar) to post.")
        return
    with st.form("share"):
        subject = st.text_input("Subject", placeholder="e.g. DBMS")
        tags = st.text_input("Tags (comma separated)", placeholder="normalization, 3nf")
        if st.form_submit_button("Post to community"):
            try:
                qid = cm.post_question(user_id(), last["question"], "", subject, last["ans"].marks, None, tags)
                text = auto_answer_text(last["question"], last["ans"].marks)
                if text:
                    cm.set_auto_answer(qid, text)
                open_question(qid)
                st.rerun()
            except cm.CommunityError as e:
                st.error(str(e))


# ---------- view: community ----------
def vote_buttons(kind, target_id, score, owner_id, current, key):
    # stacked like a Q&A site: ▲ / score / ▼ (score is an int, so the HTML is safe)
    disabled = not ss.user or owner_id == user_id()
    st.button("▲", key=f"up_{key}", on_click=do_vote, args=(kind, target_id, 1), disabled=disabled,
              type="primary" if current == 1 else "secondary", help="Useful")
    st.markdown(f"<div style='text-align:center;font-weight:600;margin:-0.6rem 0'>{int(score)}</div>",
                unsafe_allow_html=True)
    st.button("▼", key=f"down_{key}", on_click=do_vote, args=(kind, target_id, -1), disabled=disabled,
              type="primary" if current == -1 else "secondary", help="Not useful")


def comments_block(kind, target_id, key):
    comments = cm.list_comments(kind, target_id)
    with st.expander(f"💬 Comments ({len(comments)})", expanded=False):
        for c in comments:
            a, b = st.columns([12, 1])
            a.markdown(f"**{c['username']}** · {ago(c['created_at'])}  \n{c['body']}")
            if c["user_id"] == user_id():
                b.button("✕", key=f"delc_{c['id']}", on_click=do_delete_comment, args=(c["id"],),
                         help="Delete comment")
        if ss.user:
            with st.form(f"comment_{key}", clear_on_submit=True):
                body = st.text_input("Add a comment", label_visibility="collapsed", placeholder="Add a comment")
                if st.form_submit_button("Comment"):
                    try:
                        cm.add_comment(user_id(), kind, target_id, body)
                        st.rerun()
                    except cm.CommunityError as e:
                        st.error(str(e))


def question_detail(qid):
    q = cm.get_question(qid)
    st.button("← All questions", on_click=close_question)
    if not q:
        st.warning("That question was deleted.")
        return

    st.markdown(f"## {q['title']}")
    meta = [f"asked by **{q['username']}** {ago(q['created_at'])}"]
    meta += [x for x in (q["subject"], f"{q['marks']} marks" if q["marks"] else "",
                         f"exam {q['year']}" if q["year"] else "") if x]
    st.caption(" · ".join(meta) + ("  \n" + " ".join(f"`{t}`" for t in q["tags"].split(",")) if q["tags"] else ""))

    left, right = st.columns([1, 11])
    with left:
        vote_buttons("question", qid, q["score"], q["user_id"],
                     cm.my_votes(user_id(), "question", [qid]).get(qid), f"q{qid}")
    with right:
        if q["body"]:
            st.markdown(q["body"])
        path = cm.attachment_path(q["attachment"])
        if path and path.suffix.lower() != ".pdf":
            st.image(str(path), width=600)
        elif path:
            st.download_button("📎 Attached PDF", path.read_bytes(), file_name=f"question_{qid}.pdf")
        show_priority(q["title"])
        comments_block("question", qid, f"q{qid}")
        if q["user_id"] == user_id():
            with st.popover("🗑 Delete question"):
                st.write("Delete this question with all its answers and comments?")
                st.button("Yes, delete", type="primary", on_click=do_delete_question, args=(qid,))

    answers = cm.list_answers(qid)
    st.markdown(f"### {len(answers)} answer{'s' if len(answers) != 1 else ''}")
    votes = cm.my_votes(user_id(), "answer", [a["id"] for a in answers])
    for a in answers:
        with st.container(border=True):
            left, right = st.columns([1, 11])
            with left:
                vote_buttons("answer", a["id"], a["score"], a["user_id"], votes.get(a["id"]), f"a{a['id']}")
            with right:
                who = "🤖 **ExamOracle** (from the shared notes)" if a["is_auto"] else f"**{a['username']}**"
                st.caption(("✅ **Accepted answer** · " if a["accepted"] else "") + f"{who} · {ago(a['created_at'])}")
                st.markdown(a["body"])
                buttons = st.columns([2, 2, 8])
                if q["user_id"] == user_id():
                    buttons[0].button("Unaccept" if a["accepted"] else "✅ Accept", key=f"acc_{a['id']}",
                                      on_click=do_accept, args=(a["id"],),
                                      help="Mark the answer that solved your question")
                if a["user_id"] is not None and a["user_id"] == user_id():
                    buttons[1].button("🗑 Delete", key=f"dela_{a['id']}", on_click=do_delete_answer,
                                      args=(a["id"],))
                comments_block("answer", a["id"], f"a{a['id']}")

    if not any(a["is_auto"] for a in answers) and notes_index() is not None:
        if st.button("🤖 Ask ExamOracle to answer from the shared notes"):
            text = auto_answer_text(q["title"] + (". " + q["body"] if len(q["body"]) < 300 else ""), q["marks"])
            if text:
                cm.set_auto_answer(qid, text)
                st.rerun()
            st.info("The shared notes don't cover this question, so ExamOracle won't guess.")

    st.markdown("### Your answer")
    if not ss.user:
        st.caption("Log in (sidebar) to answer.")
        return
    with st.form(f"answer_{qid}", clear_on_submit=True):
        body = st.text_area("Your answer", height=200, label_visibility="collapsed",
                            placeholder="Write your solution. Markdown works: **bold**, lists, tables, `code`.")
        if st.form_submit_button("Post answer", type="primary"):
            try:
                cm.post_answer(qid, user_id(), body)
                flash("Answer posted")
                st.rerun()
            except cm.CommunityError as e:
                st.error(str(e))


def ocr_upload(name, data, page_sep="\n"):
    """Text of an uploaded PDF or photo (OCR when needed). Use page_sep="\\f" for question
    extraction, which treats it (and a two-page scan split by OCR) as a new page."""
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / os.path.basename(name)
        path.write_bytes(data)
        text = page_sep.join(page_texts(path, log=lambda *_: None))
    return text if page_sep == "\f" else text.replace("\f", "\n\n")


def post_forms():
    if not ss.user:
        st.info("Log in (sidebar) to ask questions, answer, vote and comment. You can browse without an account.")
        return
    with st.expander("➕ Ask the community a question"):
        with st.form("new_question", clear_on_submit=True):
            title = st.text_input("Question", placeholder="e.g. Normalize this table up to 3NF")
            body = st.text_area("Details (optional, Markdown)", height=120)
            c1, c2, c3 = st.columns(3)
            subject = c1.text_input("Subject", placeholder="DBMS")
            marks = c2.selectbox("Marks", [None, 2, 5, 10, 15], format_func=lambda m: "—" if m is None else str(m))
            year = c3.number_input("Exam year (if from a paper)", 1990, 2100, value=None, step=1)
            tags = st.text_input("Tags (comma separated)", placeholder="normalization, 3nf")
            photo = st.file_uploader("Photo or PDF of the question (optional)", type=FILE_TYPES)
            read_it = st.checkbox("Read the text from the photo/PDF into the details (OCR)", value=True)
            if st.form_submit_button("Post question", type="primary"):
                try:
                    stored = None
                    if photo:
                        data = bytes(photo.getbuffer())
                        stored = cm.save_attachment(photo.name, data)
                        if read_it:
                            with st.spinner("Reading the text..."):
                                text = ocr_upload(photo.name, data).strip()
                            if text:
                                body = (body + "\n\n" if body else "") + "**From the attachment:**\n\n" + text
                    if not title.strip() and body.strip():
                        title = body.strip().splitlines()[-1][:200]
                    qid = cm.post_question(user_id(), title, body, subject, marks, year, tags, stored)
                    text = auto_answer_text(title, marks)
                    if text:
                        cm.set_auto_answer(qid, text)
                    open_question(qid)
                    st.rerun()
                except cm.CommunityError as e:
                    st.error(str(e))

    with st.expander("📄 Upload a question paper: post its questions for discussion"):
        paper = st.file_uploader("Question paper (PDF or photo)", type=FILE_TYPES, key="paper_import")
        if paper:
            key = f"{paper.name}:{paper.size}"
            if ss.get("import_key") != key:
                with st.spinner("Reading the paper (OCR for scans)..."):
                    found = extract_questions(ocr_upload(paper.name, bytes(paper.getbuffer()), PAGE_BREAK))
                ss.import_key, ss.import_rows = key, found
            found = ss.import_rows
            if not found:
                st.warning("No numbered questions found (ExamOracle looks for Q1., 1., 1) and (a)/(b) parts).")
                return
            st.caption(f"Found {len(found)} questions. Untick any you don't want, fix any OCR mistakes, then post.")
            edited = st.data_editor(pd.DataFrame({"Post": True, "Question": found}), hide_index=True,
                                    width="stretch", key=f"editor_{key}",
                                    column_config={"Question": st.column_config.TextColumn(width="large")})
            c1, c2, c3 = st.columns(3)
            subject = c1.text_input("Subject", key="imp_subject", placeholder="DBMS")
            year = c2.number_input("Year", 1990, 2100, value=paper_year(Path(paper.name)), step=1, key="imp_year")
            tags = c3.text_input("Tags", key="imp_tags", placeholder="dbms, sem4")
            add_to_library = st.checkbox("Also add this paper to the past-paper library (for topic priority)",
                                         value=True, disabled=not year)
            if st.button(f"Post {int(edited['Post'].sum())} questions", type="primary"):
                n = 0
                with st.spinner("Posting and answering from the notes..."):
                    for _, row in edited[edited["Post"]].iterrows():
                        try:
                            qid = cm.post_question(user_id(), row["Question"], "", subject, None, year, tags)
                            text = auto_answer_text(row["Question"])
                            if text:
                                cm.set_auto_answer(qid, text)
                            n += 1
                        except cm.CommunityError as e:
                            st.error(f"{row['Question'][:60]}: {e}")
                if add_to_library and year:
                    name = Path(paper.name)
                    name = name.name if paper_year(name) else f"{name.stem}_{int(year)}{name.suffix}"
                    PAPERS_DIR.mkdir(exist_ok=True)
                    (PAPERS_DIR / name).write_bytes(paper.getbuffer())
                    cm.record_material(PAPERS_DIR.name, name, user_id())
                ss.import_key = None
                flash(f"Posted {n} questions")
                st.rerun()


def community_view():
    if ss.open_q is not None:
        question_detail(ss.open_q)
        return
    post_forms()

    c1, c2, c3, c4 = st.columns([3, 2, 2, 2], vertical_alignment="bottom")
    search = c1.text_input("Search", placeholder="Search questions", label_visibility="collapsed")
    subject = c2.selectbox("Subject", [""] + cm.subjects(), format_func=lambda s: s or "All subjects",
                           label_visibility="collapsed")
    sort = c3.selectbox("Sort", ["newest", "top", "active"], label_visibility="collapsed",
                        format_func={"newest": "Newest", "top": "Most votes", "active": "Recent activity"}.get)
    unanswered = c4.toggle("Unanswered only")
    tags = cm.popular_tags()
    tag = st.pills("Tags", tags, label_visibility="collapsed") if tags else None

    rows = cm.list_questions(search, subject, tag or "", sort, unanswered, limit=ss.feed_limit)
    if not rows:
        st.info("No questions yet. Be the first to ask!" if not (search or subject or tag or unanswered)
                else "No questions match.")
        return
    for q in rows:
        with st.container(border=True):
            stats, body = st.columns([2, 10], vertical_alignment="center")
            # ▲ votes · 💬 student answers · ✅ solved · 🤖 ExamOracle answered from the notes
            stats.markdown(f"▲ **{q['score']}**  \n💬 **{q['human_answers']}**"
                           + (" ✅" if q["solved"] else "")
                           + (" 🤖" if q["answer_count"] > q["human_answers"] else ""),
                           help="votes · student answers · ✅ solved · 🤖 answered from the notes")
            body.button(q["title"], key=f"open_{q['id']}", on_click=open_question, args=(q["id"],), type="tertiary")
            meta = [x for x in (q["subject"], f"{q['marks']} marks" if q["marks"] else "",
                                f"exam {q['year']}" if q["year"] else "") if x]
            meta.append(f"by {q['username']} · {ago(q['created_at'])}")
            body.caption(" · ".join(meta) + ("  \n" + " ".join(f"`{t}`" for t in q["tags"].split(",")) if q["tags"] else ""))
    if len(rows) == ss.feed_limit:
        if st.button("Load more"):
            ss.feed_limit += 20
            st.rerun()


# ---------- view: most-asked topics ----------
def topics_view():
    qi = question_index()
    if not qi:
        st.info("Add past question papers in the sidebar to see which topics repeat.")
        return
    if qi.skipped:
        st.warning("Skipped (no year in the file name): " + ", ".join(qi.skipped))
    table = []
    for t in ranked_topics(qi):
        row = {"Topic": t["topic"], "Years asked": len(t["years"])}
        row.update({str(y): "✓" if y in t["years"] else "" for y in qi.years})
        table.append(row)
    st.caption(f"{len(qi.rows)} questions from {len(qi.years)} exam years ({qi.years[0]}–{qi.years[-1]}). "
               "Similar questions are grouped into one topic.")
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch",
                 column_config={"Topic": st.column_config.TextColumn(width="large"),
                                "Years asked": st.column_config.ProgressColumn(
                                    format="%d", min_value=0, max_value=len(qi.years))})


# ---------- view: leaderboard ----------
def leaders_view():
    rows = cm.leaderboard()
    st.caption("Reputation: +10 per upvote on an answer, +5 per upvote on a question, "
               "+15 per accepted answer, −2 per downvote.")
    if not rows:
        st.info("No activity yet.")
        return
    df = pd.DataFrame(rows).rename(columns={"username": "Student", "reputation": "Reputation",
                                            "answers": "Answers", "accepted": "Accepted", "questions": "Questions"})
    df.insert(0, "Rank", range(1, len(df) + 1))
    st.dataframe(df.drop(columns=["id"]), hide_index=True, width="stretch")


{ASK: ask_view, COMMUNITY: community_view, TOPICS: topics_view, LEADERS: leaders_view}[view]()
