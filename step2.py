"""
ExamOracle - Step 2: Writing the answer, locally (no API, no internet)

The answer is *extractive*: every sentence in it is copied from your notes and
cited, so it can only be as right as your notes are. Nothing is invented.

Flow for every question:
  1. CLEAN     strip "- 10 marks" (it sets the length, it isn't part of the topic)
  2. RETRIEVE  ~40 candidate sentences with keyword + meaning search (Step 1)
  3. RERANK    score each candidate against the question with a cross-encoder,
               a small model trained to judge "does this passage answer this question?"
  4. GUARD     if even the best sentence scores low (and no sentence contains the question's
               key words), or most of the question's words never appear in the notes,
               say "Not in your notes" instead of guessing
  5. SELECT    the best sentences for the marks (2 / 5 / 10), skipping near-duplicates,
               making sure every item of a list question ("1NF, 2NF and 3NF") is covered,
               and pulling in the sentence before any "It ..." / "This ..." so it still reads correctly
  6. FORMAT    definition first, then points grouped by the notes' own headings, then examples,
               each with a [file p.N] citation

Run:
  python step2.py                                   -> ask questions interactively
  python step2.py "Explain normalization 10 marks"  -> answer one question
"""

import math
import re
import sys
from dataclasses import dataclass, field

import numpy as np

from step1 import (DOCS_DIR, INSTRUCTION_WORDS, STOPWORDS, TOKEN, NotesIndex, get_notes_index,
                   load_embedder, load_reranker, tokenize)

DEFAULT_MARKS = 5

# Cross-encoder scores are logits: > 0 means "this passage answers the question".
# These values were tuned with evaluate.py on the sample notes (see README).
GUARD_SCORE = -3.0          # best sentence below this -> "Not in your notes" ...
LEXICAL_GUARD = -7.0        # ... unless one sentence contains every topic word of the question
HIGH_CONFIDENCE = 3.0
MOSTLY_UNKNOWN = 0.5        # more than this share of topic words absent from the notes -> refuse
ITEM_PENALTY = 1.5          # a sentence matching one listed item ("2NF") ranks a bit below a full match
CLAUSE_WORDS = 12           # sentences longer than this are also scored clause by clause...
CLAUSE_PENALTY = 0.5        # ...and a clause match ranks a little below a whole-sentence match
CLAUSE_SPLIT = re.compile(r"[,;:]\s+(?:and\s+|or\s+)?")
QUESTION_WORD = re.compile(r"\b(how|why|what|when|where|which|who|whom|whose)\b", re.IGNORECASE)
MIN_SCORE = -6.0            # never use a sentence scoring below this
DUPLICATE_SIMILARITY = 0.92

# (max sentences, how far below the best sentence a sentence may score and still be used)
LENGTH = {2: (2, 3.0), 5: (6, 6.0), 10: (12, 9.0), 15: (16, 10.0)}

# "It works by...", "This matters when...", "Splitting it into..." need the sentence before them
NEEDS_PREVIOUS = re.compile(r"^(?:Hence|Thus|So|Here|Such|That|Those|(?:\S+\s+){0,2}(?:it|its|this|these|they|them|their))\b",
                            re.IGNORECASE)
LIST_SPLIT = re.compile(r",|;|\band\b|\bvs\.?|\bversus\b|&", re.IGNORECASE)
WANTS_EXAMPLE = re.compile(r"\bexamples?\b|\be\.g\b", re.IGNORECASE)
DEFINITION = re.compile(r"\b(is|are|means|refers to|is defined as|is called|describes)\b", re.IGNORECASE)
EXAMPLE = re.compile(r"\b(examples?|e\.g\.|for instance)\b", re.IGNORECASE)
MARKS_PATTERN = re.compile(r"[\s\-–(\[]*(\d+)\s*-?\s*marks?[)\]]?", re.IGNORECASE)


@dataclass
class Answer:
    status: str                       # "ok" | "not_in_notes" | "no_notes"
    marks: int
    markdown: str = ""
    confidence: str = ""              # "high" | "medium" | "low"
    best_score: float = float("-inf")
    missing_terms: list = field(default_factory=list)
    sources: list = field(default_factory=list)   # sentences used, with file/page/score
    used: list = field(default_factory=list)      # sentence indexes used in the answer


def detect_marks(question: str, default: int = DEFAULT_MARKS) -> int:
    m = MARKS_PATTERN.search(question)
    return int(m.group(1)) if m else default


def clean_question(question: str) -> str:
    """Remove '- 10 marks' before searching: it's an instruction, not part of the topic."""
    return MARKS_PATTERN.sub("", question).strip() or question


def length_for(marks: int):
    key = min(LENGTH, key=lambda k: (abs(k - marks), k))
    return LENGTH[key]


def topic_words(question: str):
    """Words that name the topic (not 'explain', 'what', 'marks'...)."""
    return [w for w in TOKEN.findall(question.lower()) if tokenize(w, drop_instructions=True)]


def missing_terms(index: NotesIndex, question: str):
    """Topic words of the question that appear nowhere in the notes."""
    out = []
    for word in topic_words(question):
        toks = tokenize(word, drop_instructions=True)
        if not any(t in index.vocab for t in toks) and word not in index.acronyms and not word.isdigit():
            if word not in out:
                out.append(word)
    return out


def list_items(question: str):
    """'Explain 1NF, 2NF and 3NF' -> ['1nf', '2nf', '3nf']; [] when the question lists nothing."""
    items = []
    parts = LIST_SPLIT.split(question)
    if any(QUESTION_WORD.search(p) for p in parts[1:]):
        return []                      # "What is a deadlock and how is it prevented?" is not a list
    for part in parts:
        words = [w for w in TOKEN.findall(part.lower()) if w not in STOPWORDS | INSTRUCTION_WORDS]
        if words:
            items.append(" ".join(words[-3:]))
    return items if 2 <= len(items) <= 8 else []


def _context(index, i):
    s = index.sentences[i]
    return f"{s['heading']}: {s['text']}" if s["heading"] else s["text"]


def _cite(s):
    return f"[{s['file']} p.{s['page']}]"


def clauses(text: str):
    if len(text.split()) <= CLAUSE_WORDS:
        return []
    parts = [p.strip() for p in CLAUSE_SPLIT.split(text)]
    return [p for p in parts if len(p.split()) >= 3]


def rank(index: NotesIndex, embedder, reranker, question: str):
    """Candidate sentences scored by the cross-encoder, best first.

    Returns (indexes, scores, best score for the whole question, best sentence per listed item).
    Long sentences are also scored clause by clause, because a sentence like
    "GROUP BY ... summarises data, and HAVING filters groups" answers a HAVING question
    only in its last clause."""
    items = list_items(question)
    cands = list(dict.fromkeys(
        i for q in [question] + items for i in index.candidates(embedder, q, k=40 if q == question else 15)))
    if not cands:
        return [], np.array([]), float("-inf"), {}

    # every text to score: the sentence with its heading, then its clauses
    texts, owner = [], []
    heading = lambda i: index.sentences[i]["heading"]
    for k, i in enumerate(cands):
        texts.append(_context(index, i))
        owner.append((k, 0.0))
        for c in clauses(index.sentences[i]["text"]):
            texts.append(f"{heading(i)}: {c}" if heading(i) else c)
            owner.append((k, CLAUSE_PENALTY))

    queries = [question] + items
    raw = np.asarray(reranker.predict([(q, t) for q in queries for t in texts], show_progress_bar=False),
                     dtype=float).reshape(len(queries), len(texts))
    per_query = np.full((len(queries), len(cands)), -np.inf)
    for t, (k, penalty) in enumerate(owner):
        per_query[:, k] = np.maximum(per_query[:, k], raw[:, t] - penalty)

    scores = per_query[0].copy()
    question_best = float(scores.max())
    item_best = {}
    for q in range(1, len(queries)):
        scores = np.maximum(scores, per_query[q] - ITEM_PENALTY)
        j = int(np.argmax(per_query[q]))
        if per_query[q][j] >= GUARD_SCORE:
            item_best[queries[q]] = cands[j]
    order = np.argsort(-scores)
    return [cands[k] for k in order], scores[order], question_best, item_best


def has_lexical_support(index: NotesIndex, ranked, question: str, top: int = 10):
    """True when one of the top sentences (with its heading) contains every topic word of the question."""
    words = set(tokenize(question, drop_instructions=True))
    if not words:
        return False
    return any(words <= set(index._tokens(index.sentences[i])) for i in ranked[:top])


def select(index: NotesIndex, ranked, scores, marks: int, item_best=None, want_example=False):
    max_n, margin = length_for(marks)
    best = scores[0]
    floor = max(MIN_SCORE, best - margin)
    chosen = []

    def add(i):
        if i in chosen:
            return
        if chosen and (index.embeddings[chosen] @ index.embeddings[i]).max() >= DUPLICATE_SIMILARITY:
            return
        chosen.append(i)

    for i in (item_best or {}).values():       # every item of "1NF, 2NF and 3NF" gets covered
        add(i)
    for i, sc in zip(ranked, scores):
        if sc < floor or len(chosen) >= max_n:
            break
        add(i)

    if want_example and not any(EXAMPLE.search(index.sentences[i]["text"]) for i in chosen):
        headings = {(index.sentences[i]["file"], index.sentences[i]["heading"]) for i in chosen[:3]}
        for i in ranked:
            s = index.sentences[i]
            if EXAMPLE.search(s["text"]) and (s["file"], s["heading"]) in headings:
                add(i)
                break

    # add the sentence before any sentence that only makes sense with it
    for i in sorted(chosen):
        k = i
        while NEEDS_PREVIOUS.match(index.sentences[k]["text"]):
            prev = [j for j in index.neighbours(k) if j < k]
            if not prev:
                break
            k = prev[0]
            if k not in chosen:
                chosen.append(k)
    # ...and the sentence after an "Example:" that continues it
    for i in list(chosen):
        if EXAMPLE.search(index.sentences[i]["text"]):
            for j in index.neighbours(i):
                if j > i and NEEDS_PREVIOUS.match(index.sentences[j]["text"]) and j not in chosen:
                    chosen.append(j)
    return chosen


def format_answer(index: NotesIndex, chosen, score_of, marks: int, question: str) -> str:
    sents = index.sentences

    def line(i):
        return f"{sents[i]['text']} {_cite(sents[i])}"

    # keep the notes' own order inside each heading; headings ordered by their best sentence
    by_heading = {}
    for i in sorted(chosen, key=lambda i: -score_of.get(i, -99)):
        by_heading.setdefault((sents[i]["file"], sents[i]["heading"]), []).append(i)
    groups = [(h, sorted(ids)) for h, ids in by_heading.items()]

    if marks <= 2:
        return " ".join(line(i) for _, ids in groups for i in ids)

    # definition: the best-scoring sentence that reads like one ("X is ...", "X means ...")
    topic = set(tokenize(question, drop_instructions=True))
    definition = None
    for i in sorted(chosen, key=lambda i: -score_of.get(i, -99)):
        text = sents[i]["text"]
        head = " ".join(text.split()[:10])
        if DEFINITION.search(head) and topic & set(tokenize(head)) and not EXAMPLE.search(text) \
                and not NEEDS_PREVIOUS.match(text):
            definition = i
            break

    # example sentences, plus the sentence that continues an example ("Splitting it into...")
    examples = set()
    for i in sorted(chosen):
        if i == definition:
            continue
        if EXAMPLE.search(sents[i]["text"]) or (i - 1 in examples and NEEDS_PREVIOUS.match(sents[i]["text"])):
            examples.add(i)
    rest = set(chosen) - examples - {definition}

    blocks = []
    if definition is not None:
        blocks.append(f"**Definition.** {line(definition)}")
    point_groups = [(h, [i for i in ids if i in rest]) for h, ids in groups]
    point_groups = [(h, ids) for h, ids in point_groups if ids]
    if point_groups:
        lines = ["**Key points**"]
        for (_, heading), ids in point_groups:
            if len(point_groups) > 1 and heading:
                lines.append(f"\n*{heading}*")
            lines.extend(f"- {line(i)}" for i in ids)
        blocks.append("\n".join(lines))
    if examples:
        blocks.append("\n".join(["**Example**"] + [f"- {line(i)}" for i in sorted(examples)]))
    return "\n\n".join(blocks)


def answer_question(question: str, index: NotesIndex, embedder=None, reranker=None,
                    marks: int | None = None) -> Answer:
    embedder = embedder or load_embedder()
    reranker = reranker or load_reranker()
    if marks is None or "mark" in question.lower():
        marks = detect_marks(question, marks or DEFAULT_MARKS)
    if index is None or len(index) == 0:
        return Answer("no_notes", marks)
    topic = clean_question(question)

    ranked, scores, best, item_best = rank(index, embedder, reranker, topic)
    if not ranked:
        return Answer("no_notes", marks)
    sources = [{**index.sentences[i], "score": float(s)} for i, s in zip(ranked[:6], scores[:6])]
    missing = missing_terms(index, topic)
    words = topic_words(topic)

    # GUARD: refuse rather than answer with something merely nearby
    supported = best >= GUARD_SCORE or (best >= LEXICAL_GUARD and has_lexical_support(index, ranked, topic))
    mostly_unknown = words and len(missing) / len(words) > MOSTLY_UNKNOWN and best < HIGH_CONFIDENCE
    if not supported or mostly_unknown:
        return Answer("not_in_notes", marks, best_score=best, missing_terms=missing, sources=sources)

    chosen = select(index, ranked, scores, marks, item_best, bool(WANTS_EXAMPLE.search(topic)))
    score_of = {i: float(s) for i, s in zip(ranked, scores)}
    md = format_answer(index, chosen, score_of, marks, topic)
    confidence = "high" if best >= HIGH_CONFIDENCE and not missing else "medium" if best >= 0 else "low"
    used = [{**index.sentences[i], "score": score_of.get(i, float("nan"))} for i in sorted(chosen)]
    return Answer("ok", marks, md, confidence, best, missing, used, sorted(chosen))


def explain(ans: Answer) -> str:
    """Plain-text version for the command line."""
    if ans.status == "no_notes":
        return f"No notes found. Put PDFs or photos of your notes in {DOCS_DIR}."
    if ans.status == "not_in_notes":
        return ("Not in your notes. Nothing in your notes answers this, so ExamOracle won't guess."
                + (f"\nWords your notes never mention: {', '.join(ans.missing_terms)}" if ans.missing_terms else ""))
    extra = f"\n\nNot covered by your notes: {', '.join(ans.missing_terms)}" if ans.missing_terms else ""
    return f"[{ans.marks} marks, {ans.confidence} confidence]\n\n{ans.markdown}{extra}"


def main():
    print("Loading models...")
    embedder, reranker = load_embedder(), load_reranker()
    index = get_notes_index(embedder)
    if index is None:
        sys.exit(f"No notes found. Put PDFs or photos of your notes in {DOCS_DIR}.")

    from step3 import get_question_index, past_frequency
    qindex = get_question_index(embedder)

    def ask(q):
        print(f"\n{'=' * 70}\nQ: {q}")
        if qindex:
            print("Past papers: " + past_frequency(qindex, embedder, clean_question(q)).line)
        print(explain(answer_question(q, index, embedder, reranker)))

    if len(sys.argv) > 1:
        ask(" ".join(sys.argv[1:]))
        return
    while True:
        q = input("\nAsk an exam question (or 'quit'): ").strip()
        if q.lower() in {"quit", "exit", "q"}:
            break
        if q:
            ask(q)


if __name__ == "__main__":
    main()
