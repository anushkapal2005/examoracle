"""
ExamOracle - Step 3: Past-paper intelligence

What this script does:
  1. EXTRACT  every question (and sub-part like (a), (b)) from the papers in papers/
  2. EMBED    each question, keeping its year
  3. MATCH    a new question against past questions BY MEANING
              ("Explain 3NF and BCNF" ~ "Normalize a table up to 3NF")
  4. RANK     topics by how many years they appeared in -> exam priority

Name paper files with the year in them, e.g. dbms_2021.pdf.
Scanned PDFs and photos (dbms_2021.jpg) are read with OCR.

Run:
  python step3.py                              -> topic report: most-asked topics first
  python step3.py "Explain ACID properties"    -> how often was this asked?
"""

import hashlib
import pickle
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from pdf_text import list_files, page_texts
from step1 import DB_DIR, INDEX_VERSION, load_embedder

PAPERS_DIR = Path(__file__).parent / "papers"
QUESTIONS_INDEX = DB_DIR / "questions.pkl"

SAME_QUESTION_DISTANCE = 0.40   # cosine distance below this = "the same question, reworded"
TOPIC_SIMILARITY = 0.55         # cosine similarity needed to join a topic group in the report

ROMAN = r"(?:i{1,3}|iv|vi{0,3}|ix|x)"
# A new question starts a line:  Q1.  Q.2)  3:  27.  28.a.i.  Question 4.  Q5 Explain  Q1.(a)
# (OCR often drops the space)  but not 2.5
QUESTION_START = re.compile(
    r"^(?:Q(?:uestion)?\s*\.?\s*(?:No\.?\s*)?\d{1,2}(?:\s*[\.\):](?!\d)\s*|\s+)|\d{1,2}\s*[\.\):](?!\d)\s*)", re.I)
# A sub-part starts a line:  a.i.  b.  b)  ii.  ii)   (also after the question number: "27. a.i. ...")
SUB_LINE = re.compile(rf"^(?:[a-h]\s*[\.\)]\s*(?:{ROMAN}\s*[\.\)]\s*)?|{ROMAN}\s*[\.\)])\s+")
# A sub-part inside a line:  (a) (b) (ii) ii)
SUB_PART = re.compile(rf"(?:\((?:[a-h]|{ROMAN})\)|\b{ROMAN}\))\s")
# Lines that are layout, not question text
NOISE_LINE = re.compile(
    r"^(?:part\s*[-–−]|answer\s+(?:all|any)|marks\s+bl|\(?or\)?$|[*\s]+$|page\s+\d+\s+of"
    r"|reg\.?\s*no|[\dε\s]+$|\w*\d\w*$)", re.I)
MCQ_OPTIONS = re.compile(r"\(A\).*\(B\)", re.S)   # objective questions: skipped, they are not written answers
TRAILING_OR = re.compile(r"\s+OR\s*$")
MARKS_TAIL = re.compile(r"[\[(]\s*\d{1,2}\s*(?:marks?|m)?\s*[\])]\s*$", re.IGNORECASE)  # trailing [5] or (10 marks)
YEAR = re.compile(r"(?<!\d)(19|20)\d{2}(?!\d)")


def _clean_part(text: str) -> str:
    text = TRAILING_OR.sub("", " ".join(text.split()))
    return MARKS_TAIL.sub("", text).strip(" .;")


def extract_questions(text: str):
    """Split an exam paper's text into individual written questions and their sub-parts.

    Works line by line. Text before the first question on a page (headers, instructions)
    is ignored; PAGE_BREAK ("\\f") starts a new page. A lead-in like "Write short notes on:"
    is joined to each short sub-part: "Write short notes on: indexing".
    """
    blocks = []                    # each: {"head": [lines], "subs": [[lines], ...]}
    for page in text.split("\f"):
        current = None                                   # header text on a new page is skipped
        for line in page.splitlines():
            line = line.strip()
            if not line or NOISE_LINE.match(line):
                continue
            if QUESTION_START.match(line):
                rest = QUESTION_START.sub("", line)
                blocks.append({"head": [], "subs": []})
                if SUB_LINE.match(rest):
                    current = [SUB_LINE.sub("", rest)]
                    blocks[-1]["subs"].append(current)
                else:
                    current = blocks[-1]["head"]
                    current.append(rest)
            elif current is not None and SUB_LINE.match(line):
                current = [SUB_LINE.sub("", line)]
                blocks[-1]["subs"].append(current)
            elif current is not None:
                current.append(line)

    questions = []
    for block in blocks:
        pieces = []                                      # (text, is_head)
        for k, part in enumerate([block["head"]] + block["subs"]):
            joined = " ".join(" ".join(part).split())
            if not joined or MCQ_OPTIONS.search(joined):
                continue
            for j, piece in enumerate(SUB_PART.split(joined)):
                pieces.append((_clean_part(piece), k == 0 and j == 0))
        stem = None
        if len(pieces) > 1 and pieces[0][1] and pieces[0][0].endswith(":"):
            stem = pieces.pop(0)[0].rstrip(":")          # "Write short notes on:" is only a lead-in
        for piece, _ in pieces:
            if stem and len(piece.split()) < 3:
                piece = f"{stem}: {piece}"
            if len(piece.split()) >= 2 and piece.upper() != "OR":
                questions.append(piece)
    return questions


def paper_year(path: Path):
    m = YEAR.search(path.stem)
    return int(m.group()) if m else None


def load_papers(log=print):
    """Returns (rows, skipped file names)."""
    rows, skipped = [], []
    for pdf in list_files(PAPERS_DIR):
        year = paper_year(pdf)
        if not year:
            skipped.append(pdf.name)
            log(f"Skipping {pdf.name}: put the year in the file name, e.g. dbms_2021.pdf")
            continue
        text = "\f".join(page_texts(pdf, log=log))      # "\f" marks a new page
        for q in extract_questions(text):
            rows.append({"question": q, "year": year, "file": pdf.name})
    return rows, skipped


@dataclass
class QuestionIndex:
    rows: list
    embeddings: np.ndarray        # unit vectors
    years: list
    skipped: list
    fingerprint: str


@dataclass
class Frequency:
    line: str
    level: str                    # "HIGH" | "MEDIUM" | "LOW"
    matches: list                 # (year, question, "direct" | "same topic")


def _fingerprint():
    h = hashlib.sha256(f"q{INDEX_VERSION}".encode())
    for p in list_files(PAPERS_DIR):
        st = p.stat()
        h.update(f"{p.name}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()


def build_question_index(embedder, log=print):
    rows, skipped = load_papers(log)
    if not rows:
        return None
    years = sorted({r["year"] for r in rows})
    log(f"Extracted {len(rows)} questions from {len({r['file'] for r in rows})} papers, "
        f"{len(years)} exam years ({years[0]}-{years[-1]})")
    emb = embedder.encode([r["question"] for r in rows], normalize_embeddings=True,
                          show_progress_bar=False)
    qi = QuestionIndex(rows, np.asarray(emb, dtype=np.float32), years, skipped, _fingerprint())
    DB_DIR.mkdir(exist_ok=True)
    with open(QUESTIONS_INDEX, "wb") as f:
        pickle.dump(qi.__dict__, f)
    return qi


def get_question_index(embedder, log=print):
    """Reuse the saved index if papers/ hasn't changed; otherwise rebuild. None without papers."""
    if not list_files(PAPERS_DIR):
        return None
    if QUESTIONS_INDEX.exists():
        try:
            with open(QUESTIONS_INDEX, "rb") as f:
                qi = QuestionIndex(**pickle.load(f))
            if qi.fingerprint == _fingerprint():
                return qi
        except Exception:
            pass
    return build_question_index(embedder, log)


def past_frequency(qi: QuestionIndex, embedder, question: str) -> Frequency:
    """How often was this question asked?

    Two stages, because embeddings alone miss some rewordings
    (the model doesn't know "atomicity, consistency..." = "ACID"):
      1. DIRECT: past questions whose meaning is very close to this one
      2. EXPAND: everything in the same topic group as those direct matches
    """
    q = embedder.encode([question], normalize_embeddings=True)[0]
    dist = 1 - qi.embeddings @ q
    direct = {int(i) for i in np.where(dist <= SAME_QUESTION_DISTANCE)[0]}
    if not direct:
        return Frequency("Not asked in the past papers you added - LOW priority", "LOW", [])

    matched = set(direct)
    for group in group_topics(qi.embeddings):
        if direct & set(group["members"]):
            matched |= set(group["members"])

    matches = sorted((qi.rows[i]["year"], qi.rows[i]["question"], "direct" if i in direct else "same topic")
                     for i in matched)
    asked = sorted({y for y, _, _ in matches})
    share = len(asked) / len(qi.years)
    level = "HIGH" if share >= 0.6 else "MEDIUM" if share >= 0.3 else "LOW"
    line = f"Asked in {', '.join(map(str, asked))} ({len(asked)} of {len(qi.years)} years) - {level} priority"
    return Frequency(line, level, matches)


def group_topics(embeddings):
    """Greedy clustering: each question joins the most similar existing topic
    (if similar enough), otherwise starts a new topic."""
    vecs = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
    groups = []   # each group: {"members": [row indexes], "centroid": vector}
    for i, v in enumerate(vecs):
        best, best_sim = None, TOPIC_SIMILARITY
        for g in groups:
            sim = float(v @ g["centroid"])
            if sim >= best_sim:
                best, best_sim = g, sim
        if best is None:
            groups.append({"members": [i], "centroid": v})
        else:
            best["members"].append(i)
            c = vecs[best["members"]].mean(axis=0)
            best["centroid"] = c / np.linalg.norm(c)
    return groups


def ranked_topics(qi: QuestionIndex):
    """Topic groups, most-asked first. Each: representative question, years, member rows."""
    vecs = qi.embeddings / np.linalg.norm(qi.embeddings, axis=1, keepdims=True)
    out = []
    for g in group_topics(qi.embeddings):
        years = sorted({qi.rows[i]["year"] for i in g["members"]})
        # the question closest to the group's centre is the best "name" for the topic
        rep = max(g["members"], key=lambda i: float(vecs[i] @ g["centroid"]))
        out.append({"topic": qi.rows[rep]["question"], "years": years, "members": g["members"], "rep": rep})
    return sorted(out, key=lambda t: (-len(t["years"]), -len(t["members"])))


def topic_report(qi: QuestionIndex):
    print(f"\nMOST-ASKED TOPICS ({len(qi.years)} papers: {qi.years[0]}-{qi.years[-1]})\n" + "=" * 70)
    for rank, t in enumerate(ranked_topics(qi), start=1):
        bar = "#" * len(t["years"]) + "." * (len(qi.years) - len(t["years"]))
        print(f"\n{rank:>2}. [{bar}] {len(t['years'])}/{len(qi.years)} years  ({', '.join(map(str, t['years']))})")
        print(f"    Topic: {t['topic']}")
        for i in t["members"]:
            if i != t["rep"]:
                print(f"      - {qi.rows[i]['year']}: {qi.rows[i]['question']}")


def main():
    print("Loading embedding model...")
    embedder = load_embedder()
    qi = build_question_index(embedder)
    if qi is None:
        sys.exit(f"No questions found. Put past papers (year in the file name) in: {PAPERS_DIR}")

    if len(sys.argv) > 1:
        question = " ".join(sys.argv[1:])
        f = past_frequency(qi, embedder, question)
        print(f"\nQ: {question}\n{f.line}")
        for year, q, how in f.matches:
            print(f"   {year}: {q}   ({how})")
        return
    topic_report(qi)


if __name__ == "__main__":
    main()
