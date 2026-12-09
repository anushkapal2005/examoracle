"""
ExamOracle - Step 1: Notes index and hybrid retrieval

What this script does:
  1. LOAD     every PDF / photo in docs/ page by page (OCR for scanned pages)
  2. SPLIT    each page into headings and sentences (the unit an answer is built from)
  3. INDEX    every sentence twice:
                - keyword index (BM25), good at exact terms like "BCNF" or "2PL"
                - meaning index (MiniLM sentence embeddings), good at rewordings
  4. RETRIEVE candidates from both indexes and fuse them (reciprocal rank fusion)

Everything runs locally; no API key or internet connection is needed after the
models are downloaded once. The index is saved in vectordb/ and rebuilt
automatically when files in docs/ change.

Run:
  python step1.py                       -> build the index, then search interactively
  python step1.py "What is 3NF?"        -> build the index and show the best sentences
"""

import hashlib
import math
import os
import pickle
import re
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

from pdf_text import list_files, page_texts

ROOT = Path(__file__).parent
DOCS_DIR = ROOT / "docs"
DB_DIR = ROOT / "vectordb"
NOTES_INDEX = DB_DIR / "notes.pkl"

EMBED_MODEL = "all-MiniLM-L6-v2"
RERANK_MODEL = os.environ.get("EXAMORACLE_RERANKER", "cross-encoder/ms-marco-MiniLM-L6-v2")
INDEX_VERSION = 4          # bump when the saved format changes

CANDIDATES = 40            # sentences passed on to the reranker
RRF_K = 60                 # standard constant for reciprocal rank fusion


class NoTextError(Exception):
    """Raised instead of sys.exit() so the web app can show the problem."""


# ---------- loading models (once per process) ----------
@lru_cache(maxsize=1)
def load_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


@lru_cache(maxsize=1)
def load_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL)


# ---------- text processing ----------
STOPWORDS = set("""
a an the and or but if then than of to in on at by for with from into onto over under about as is are was
were be been being am do does did doing have has had it its this that these those there here which
who whom whose what when where why how all any both each few more most other some such no nor not only own
same so too very can will just should would could may might must shall also i me my we our you your he him
his she her they them their one two using used use via etc eg ie
""".split())

# Words that say *how* to answer, not *what* the question is about.
INSTRUCTION_WORDS = set("""
explain describe define definition discuss write short note notes give state list mention elaborate
illustrate example examples suitable differentiate distinguish difference between compare contrast brief
briefly detail detailed details justify answer question marks mark what why how significance meaning
importance various different types type kind kinds draw diagram neat sketch
""".split())

TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def stem(word: str) -> str:
    """A very small suffix stripper: 'dependencies' -> 'dependency', 'joins' -> 'join'."""
    if len(word) <= 3 or word.isdigit():
        return word
    # British and American spellings meet: normalisation -> normalization, organises -> organizes
    if len(word) > 6:
        word = re.sub(r"is(ations?|es?|ed|ing)$", r"iz\1", word)
    for suffix, repl in (("ies", "y"), ("sses", "ss"), ("ing", ""), ("ed", ""), ("es", "e"), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "s" and word.endswith(("ss", "us", "is")):
                return word
            return word[: len(word) - len(suffix)] + repl
    return word


def tokenize(text: str, drop_instructions: bool = False):
    words = TOKEN.findall(text.lower())
    skip = STOPWORDS | (INSTRUCTION_WORDS if drop_instructions else set())
    return [stem(w) for w in words if w not in skip]


ABBREVIATIONS = re.compile(r"\b(e\.g|i\.e|etc|vs|fig|eq|no|dr|mr|mrs|prof|approx)\.$", re.IGNORECASE)
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[]?[A-Z0-9])")
BULLET = re.compile(r"^\s*(?:[•●▪◦\-*]|\d{1,2}[.)]|[a-z][.)]|\([a-z0-9]{1,3}\))\s+")


def split_sentences(paragraph: str):
    parts = SENTENCE_END.split(paragraph)
    sentences, buf = [], ""
    for p in parts:
        buf = f"{buf} {p}".strip() if buf else p.strip()
        if ABBREVIATIONS.search(buf):          # "e.g." is not the end of a sentence
            continue
        sentences.append(buf)
        buf = ""
    if buf:
        sentences.append(buf)
    return [s for s in sentences if len(s.split()) >= 3]


def is_heading(line: str, next_line: str) -> bool:
    words = line.split()
    if not (1 <= len(words) <= 10) or len(line) > 80:
        return False
    if line.rstrip()[-1] in ".,;!?" or not (line[0].isupper() or line[0].isdigit()):
        return False
    if BULLET.match(line) and not re.match(r"^\s*\d", line):
        return False
    # a short line that ends a wrapped paragraph is followed by a lowercase continuation
    return not next_line or next_line[:1].isupper() or next_line[:1].isdigit()


def split_page(text: str, current_heading: str = ""):
    """Split one page into (heading, sentence) pairs. Headings carry over across pages."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    out, paragraph = [], []

    def flush():
        if paragraph:
            for s in split_sentences(" ".join(paragraph)):
                out.append((current_heading, s))
            paragraph.clear()

    for i, line in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if is_heading(line, nxt) and not (paragraph and not paragraph[-1].rstrip().endswith((".", ":", "!", "?"))):
            flush()
            current_heading = line.rstrip(":")
        elif BULLET.match(line):
            flush()
            paragraph.append(BULLET.sub("", line))
        else:
            paragraph.append(line)
    flush()
    return out, current_heading


ACRONYM_AFTER = re.compile(r"((?:[A-Za-z][\w-]*[ \t]+){0,6}[A-Za-z][\w-]*)[ \t]*\(([A-Z0-9][A-Za-z0-9+]{1,7})\)")
ACRONYM_BEFORE = re.compile(r"\b([A-Z][A-Z0-9+]{1,7})[ \t]*\(((?:[A-Za-z][\w-]*[ \t]+){1,6}[A-Za-z][\w-]*)\)")


NUMBER_WORDS = {"one", "two", "three", "four", "five", "first", "second", "third", "fourth", "fifth", "sixth"}


def _expansion(short: str, long: str):
    """The shortest tail of `long` whose initials spell most of `short`, or None.
    ('A Database Management System', 'DBMS') -> 'Database Management System'."""
    letters = [c for c in short.lower() if c.isalpha()]
    words = long.replace("-", " ").split()
    if not letters:
        return None
    for start in range(len(words) - 1, -1, -1):
        initials = [w[0].lower() for w in words[start:]]
        if initials[0] != letters[0]:
            continue
        j = hits = 0
        for c in letters:                       # letters matched in order; unmatched ones are skipped
            if j < len(initials) and initials[j] == c:
                j, hits = j + 1, hits + 1
        if hits >= max(2, (len(letters) + 1) // 2) or (hits == len(letters) == 1 and len(initials) == 1):
            if short[0].isdigit() and start > 0 and words[start - 1].lower() in NUMBER_WORDS:
                start -= 1                     # "First Normal Form (1NF)", "two-phase locking (2PL)"
            return " ".join(words[start:])
    return None


def find_acronyms(text: str):
    """'First Normal Form (1NF)' -> {'1nf': 'First Normal Form'} so a search for 1NF also finds the words."""
    found = {}
    for long, short in ACRONYM_AFTER.findall(text):
        exp = _expansion(short, long)
        if exp:
            found[short.lower()] = exp
    for short, long in ACRONYM_BEFORE.findall(text):
        exp = _expansion(short, long)
        if exp:
            found[short.lower()] = exp
    return found


# ---------- keyword index ----------
class BM25:
    def __init__(self, docs_tokens, k1=1.4, b=0.75):
        self.k1, self.b = k1, b
        self.tfs = [Counter(t) for t in docs_tokens]
        self.lens = np.array([len(t) for t in docs_tokens], dtype=float)
        self.avg = float(self.lens.mean()) if len(self.lens) else 1.0
        df = Counter(w for tf in self.tfs for w in tf)
        n = len(docs_tokens)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}
        self.postings = {}
        for i, tf in enumerate(self.tfs):
            for w in tf:
                self.postings.setdefault(w, []).append(i)

    def scores(self, q_tokens):
        out = np.zeros(len(self.tfs))
        for w in set(q_tokens):
            idf = self.idf.get(w)
            if idf is None:
                continue
            for i in self.postings[w]:
                tf = self.tfs[i][w]
                norm = tf + self.k1 * (1 - self.b + self.b * self.lens[i] / self.avg)
                out[i] += idf * tf * (self.k1 + 1) / norm
        return out


# ---------- the index ----------
def fingerprint(folder: Path) -> str:
    h = hashlib.sha256(str(INDEX_VERSION).encode())
    for p in list_files(folder):
        st = p.stat()
        h.update(f"{p.name}|{st.st_size}|{int(st.st_mtime)}".encode())
    return h.hexdigest()


class NotesIndex:
    """All sentences of the notes, with a keyword index and a meaning index."""

    def __init__(self, sentences, embeddings, acronyms, fp):
        self.sentences = sentences            # dicts: text, heading, file, page, pos
        self.embeddings = embeddings          # (n, d) unit vectors
        self.acronyms = acronyms
        self.fingerprint = fp
        self.bm25 = BM25([self._tokens(s) for s in sentences])
        self.vocab = set(self.bm25.idf)

    @staticmethod
    def _tokens(s):
        # the heading is included so "It works by decomposing..." still counts as being about Normalization
        return tokenize(s["text"]) + tokenize(s["heading"])

    def __len__(self):
        return len(self.sentences)

    # --- build / save / load ---
    @classmethod
    def build(cls, embedder, docs_dir: Path = DOCS_DIR, log=print):
        sentences, full_text = [], []
        for path in list_files(docs_dir):
            heading = ""
            for page_no, text in enumerate(page_texts(path, log=log), start=1):
                full_text.append(text)
                pairs, heading = split_page(text, heading)
                for pos, (head, sent) in enumerate(pairs):
                    sentences.append({"text": sent, "heading": head, "file": path.name,
                                      "page": page_no, "pos": pos})
        if not sentences:
            raise NoTextError(f"No readable text found in {docs_dir.name}/. Add at least one notes PDF or photo.")
        log(f"Loaded {len({s['file'] for s in sentences})} file(s) -> {len(sentences)} sentences")
        texts = [f"{s['heading']}: {s['text']}" if s["heading"] else s["text"] for s in sentences]
        emb = embedder.encode(texts, normalize_embeddings=True, show_progress_bar=False)
        index = cls(sentences, np.asarray(emb, dtype=np.float32),
                    find_acronyms("\n".join(full_text)), fingerprint(docs_dir))
        index.save()
        return index

    def save(self, path: Path = NOTES_INDEX):
        path.parent.mkdir(exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"sentences": self.sentences, "embeddings": self.embeddings,
                         "acronyms": self.acronyms, "fingerprint": self.fingerprint}, f)

    @classmethod
    def load(cls, path: Path = NOTES_INDEX):
        with open(path, "rb") as f:
            d = pickle.load(f)
        return cls(d["sentences"], d["embeddings"], d["acronyms"], d["fingerprint"])

    # --- search ---
    def query_tokens(self, query: str):
        toks = tokenize(query, drop_instructions=True)
        extra = []
        for w in TOKEN.findall(query.lower()):
            if w in self.acronyms:
                extra += tokenize(self.acronyms[w])
        return toks + extra

    def candidates(self, embedder, query: str, k: int = CANDIDATES):
        """Indexes of the k most promising sentences (keyword and meaning search, fused)."""
        if not self.sentences:
            return []
        q = embedder.encode([query], normalize_embeddings=True)[0]
        dense = self.embeddings @ q
        sparse = self.bm25.scores(self.query_tokens(query))
        fused = np.zeros(len(self.sentences))
        for ranking in (np.argsort(-dense), np.argsort(-sparse)):
            for rank, i in enumerate(ranking[: k * 2]):
                fused[i] += 1.0 / (RRF_K + rank)
        if sparse.max() <= 0:          # no keyword overlap at all: fall back to meaning only
            fused = dense
        return list(np.argsort(-fused)[:k])

    def neighbours(self, i: int):
        """The sentence before and after i on the same page and under the same heading."""
        s = self.sentences[i]
        out = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(self.sentences):
                t = self.sentences[j]
                if t["file"] == s["file"] and t["heading"] == s["heading"]:
                    out.append(j)
        return out


def get_notes_index(embedder, docs_dir: Path = DOCS_DIR, log=print):
    """Load the saved index, rebuilding it if the files in docs/ changed. None if docs/ is empty."""
    if not list_files(docs_dir):
        return None
    fp = fingerprint(docs_dir)
    if NOTES_INDEX.exists():
        try:
            index = NotesIndex.load()
            if index.fingerprint == fp:
                return index
        except Exception:
            pass                       # old or damaged file: rebuild it
    return NotesIndex.build(embedder, docs_dir, log=log)


def main():
    print("Loading embedding model (the first run downloads ~90 MB)...")
    embedder = load_embedder()
    try:
        index = NotesIndex.build(embedder)
    except NoTextError as e:
        sys.exit(str(e))

    def show(q):
        print(f"\nQuestion: {q}")
        for rank, i in enumerate(index.candidates(embedder, q, k=5), start=1):
            s = index.sentences[i]
            print(f"#{rank}  {s['file']} p.{s['page']}  [{s['heading']}]\n    {s['text']}")

    if len(sys.argv) > 1:
        show(" ".join(sys.argv[1:]))
        return
    while True:
        q = input("\nSearch your notes (or 'quit'): ").strip()
        if q.lower() in {"quit", "exit", "q"}:
            break
        if q:
            show(q)


if __name__ == "__main__":
    main()
