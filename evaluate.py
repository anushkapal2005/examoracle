"""
ExamOracle - accuracy check

Runs a fixed set of exam questions against the notes in docs/ and scores the answers:

  * IN-SCOPE questions: the answer is correct when it is given (not refused) and contains
    every required fact (each fact is a list of acceptable phrasings).
  * OUT-OF-SCOPE questions (topics the notes don't cover, many of them close to the
    syllabus on purpose): the answer is correct when ExamOracle refuses ("Not in your notes").
  * PRECISION: the share of answer sentences that come from the page the question is about,
    i.e. how much of the answer is on-topic.

    python evaluate.py                -> Deep Learning set (eval_deep_learning.json) on the default
                                         sample notes (python make_sample_pdf.py)
    python evaluate.py --dbms         -> the built-in DBMS sets below, on the DBMS sample notes
                                         (python make_sample_pdf.py --dbms, alone in docs/)
    python evaluate.py my_questions.json  -> your own set, for your own notes
JSON shape: {"in_scope": [{"q": "...", "marks": 5, "pages": [3], "facts": [["atomic"], ["2NF", "second normal form"]]}],
             "out_of_scope": ["..."]}
"""

import json
import sys
import time
from pathlib import Path

from step1 import get_notes_index, load_embedder, load_reranker
from step2 import answer_question

IN_SCOPE = [
    # --- Unit 1, page 1 ---
    {"q": "What is a DBMS?", "marks": 2, "pages": [1], "facts": [["stores, organises and retrieves data"]]},
    {"q": "Define DBMS and give examples", "marks": 2, "pages": [1], "facts": [["software that stores"]]},
    {"q": "What are the advantages of DBMS over a file system?", "marks": 5, "pages": [1],
     "facts": [["redundancy"], ["concurrent access"], ["backup and recovery"]]},
    {"q": "Explain the three-level architecture of DBMS", "marks": 5, "pages": [1],
     "facts": [["external level"], ["conceptual level"], ["internal level"]]},
    {"q": "What is data independence?", "marks": 2, "pages": [1],
     "facts": [["does not force changes"]]},
    {"q": "Explain ANSI-SPARC architecture - 5 marks", "marks": 5, "pages": [1],
     "facts": [["external level"], ["internal level"]]},
    {"q": "Differentiate logical and physical data independence", "marks": 5, "pages": [1],
     "facts": [["logical data independence"], ["physical data independence"]]},
    {"q": "Give examples of database management systems", "marks": 2, "pages": [1],
     "facts": [["mysql", "postgresql", "oracle"]]},
    # --- Unit 2, page 2 ---
    {"q": "Explain the ER model", "marks": 5, "pages": [2],
     "facts": [["entities"], ["attributes"], ["relationships"]]},
    {"q": "What is an entity?", "marks": 2, "pages": [2], "facts": [["real-world object"]]},
    {"q": "What is cardinality?", "marks": 2, "pages": [2], "facts": [["one-to-many", "one-to-one"]]},
    {"q": "Define primary key and foreign key", "marks": 5, "pages": [2],
     "facts": [["primary key is the candidate key"], ["foreign key is an attribute"]]},
    {"q": "Define foreign key", "marks": 2, "pages": [2], "facts": [["refers to the primary key"]]},
    {"q": "What is referential integrity?", "marks": 2, "pages": [2], "facts": [["referential integrity"]]},
    {"q": "Differentiate between candidate key, super key and primary key", "marks": 5, "pages": [2],
     "facts": [["super key is any set"], ["minimal super key"], ["primary key is the candidate key"]]},
    {"q": "What is a super key?", "marks": 2, "pages": [2], "facts": [["uniquely identifies a row"]]},
    {"q": "Can a primary key be null?", "marks": 2, "pages": [2], "facts": [["cannot be null"]]},
    {"q": "What are attributes in an ER diagram?", "marks": 2, "pages": [2], "facts": [["attributes describe an entity"]]},
    # --- Unit 3, page 3 ---
    {"q": "Explain normalization with example - 10 marks", "marks": 10, "pages": [3],
     "facts": [["reduce redundancy"], ["1nf"], ["2nf"], ["3nf"], ["example"]]},
    {"q": "What is normalization?", "marks": 2, "pages": [3], "facts": [["reduce redundancy"]]},
    {"q": "Why is normalization needed?", "marks": 2, "pages": [3], "facts": [["anomalies", "redundancy"]]},
    {"q": "What is 3NF?", "marks": 2, "pages": [3], "facts": [["transitive"]]},
    {"q": "Explain 1NF, 2NF and 3NF with examples", "marks": 10, "pages": [3],
     "facts": [["atomic"], ["partial dependencies"], ["transitive"]]},
    {"q": "What is BCNF?", "marks": 2, "pages": [3], "facts": [["super key"]]},
    {"q": "Explain 3NF and BCNF", "marks": 5, "pages": [3], "facts": [["transitive"], ["super key"]]},
    {"q": "What is second normal form?", "marks": 2, "pages": [3], "facts": [["partial dependencies", "whole primary key"]]},
    {"q": "What is a transitive dependency? Give an example", "marks": 5, "pages": [3],
     "facts": [["non-key attribute must not depend"], ["roll_no -> dept_id -> dept_name", "dept_name"]]},
    {"q": "What are update anomalies?", "marks": 2, "pages": [3], "facts": [["anomalies"]]},
    {"q": "What does atomic values mean in first normal form", "marks": 2, "pages": [3], "facts": [["atomic"]]},
    # --- Unit 4, page 4 ---
    {"q": "Explain ACID properties", "marks": 5, "pages": [4],
     "facts": [["atomicity"], ["consistency"], ["isolation"], ["durability"]]},
    {"q": "Explain atomicity, consistency, isolation and durability in transactions", "marks": 5, "pages": [4],
     "facts": [["all or nothing"], ["survive crashes"]]},
    {"q": "What is a transaction?", "marks": 2, "pages": [4], "facts": [["unit of work"]]},
    {"q": "Explain different types of joins in SQL", "marks": 5, "pages": [4],
     "facts": [["inner join"], ["left join"], ["full outer join"]]},
    {"q": "Explain DDL, DML, DCL and TCL commands", "marks": 5, "pages": [4],
     "facts": [["create"], ["select"], ["grant"], ["commit"]]},
    {"q": "What are concurrency problems?", "marks": 5, "pages": [4],
     "facts": [["dirty reads"], ["lost updates"]]},
    {"q": "Explain two-phase locking", "marks": 2, "pages": [4], "facts": [["2pl", "two-phase locking"]]},
    {"q": "What is 2PL?", "marks": 2, "pages": [4], "facts": [["two-phase locking"]]},
    {"q": "What is the use of GROUP BY and HAVING?", "marks": 2, "pages": [4],
     "facts": [["group by"], ["having filters groups"]]},
    {"q": "What does durability mean?", "marks": 2, "pages": [4], "facts": [["survive crashes"]]},
    {"q": "List aggregate functions in SQL", "marks": 2, "pages": [4], "facts": [["count"], ["sum"]]},
]

OUT_OF_SCOPE = [
    # near the syllabus (DBMS topics these notes don't cover) - the hard cases
    "Explain B+ tree indexing",
    "What is a deadlock and how is it prevented?",
    "Explain hashing techniques in DBMS",
    "What is a trigger in SQL?",
    "What is a stored procedure?",
    "Explain the CAP theorem",
    "What is a view in SQL?",
    "Explain Codd's 12 rules",
    "Explain the ARIES recovery algorithm",
    "What is sharding in distributed databases?",
    "Explain relational algebra operations",
    "What is query optimization?",
    # other subjects
    "What is photosynthesis?",
    "State Newton's laws of motion",
    "Explain the TCP three-way handshake",
    "What is a binary search tree?",
    "Explain paging in operating systems",
    "What is recursion in programming?",
    "Explain the causes of the French Revolution",
    "What is Ohm's law?",
]


# Written before any tuning. No thresholds were tuned on it, but the clause-level scoring was added
# after seeing its HAVING failure, so the FRESH set below is the cleaner test.
# Rewordings, casual phrasing, British spelling, and off-syllabus topics that sit very close to
# what the notes do cover (denormalization, weak entities, 4NF, timestamp ordering...).
HELD_OUT_IN = [
    {"q": "diff between primary key and foreign key", "marks": 5, "pages": [2],
     "facts": [["primary key is the candidate key"], ["foreign key is an attribute"]]},
    {"q": "What is normalisation in DBMS?", "marks": 2, "pages": [3], "facts": [["reduce redundancy"]]},
    {"q": "Explain DBMS architecture", "marks": 5, "pages": [1], "facts": [["external level"], ["conceptual level"]]},
    {"q": "what is a candidate key", "marks": 2, "pages": [2], "facts": [["minimal super key"]]},
    {"q": "Explain inner join", "marks": 2, "pages": [4], "facts": [["inner join returns matching rows"]]},
    {"q": "What is a left join?", "marks": 2, "pages": [4], "facts": [["left join returns all rows"]]},
    {"q": "Explain isolation property of transactions", "marks": 2, "pages": [4], "facts": [["do not interfere"]]},
    {"q": "What is the purpose of HAVING clause?", "marks": 2, "pages": [4], "facts": [["having filters groups"]]},
    {"q": "What is a relationship in ER model?", "marks": 2, "pages": [2], "facts": [["relationships connect entities"]]},
    {"q": "Define Boyce-Codd normal form", "marks": 2, "pages": [3], "facts": [["super key"]]},
    {"q": "What is a partial dependency?", "marks": 2, "pages": [3], "facts": [["partial dependencies"]]},
    {"q": "Name the TCL commands", "marks": 2, "pages": [4], "facts": [["commit"], ["rollback"]]},
    {"q": "What are DDL commands?", "marks": 2, "pages": [4], "facts": [["create"]]},
    {"q": "Explain the concept of keys in DBMS - 10 marks", "marks": 10, "pages": [2],
     "facts": [["super key"], ["candidate key"], ["primary key"], ["foreign key"]]},
    {"q": "What problems does concurrent execution of transactions cause?", "marks": 5, "pages": [4],
     "facts": [["dirty reads"]]},
    {"q": "How do locking protocols help?", "marks": 2, "pages": [4], "facts": [["locking"]]},
    {"q": "What is the conceptual level?", "marks": 2, "pages": [1], "facts": [["logical structure"]]},
    {"q": "What is logical data independence", "marks": 2, "pages": [1], "facts": [["logical data independence"]]},
    {"q": "Explain one-to-many relationship", "marks": 2, "pages": [2], "facts": [["one-to-many"]]},
    {"q": "What is consistency in ACID?", "marks": 2, "pages": [4], "facts": [["valid state"]]},
    {"q": "Why use a DBMS instead of files?", "marks": 5, "pages": [1], "facts": [["redundancy"]]},
    {"q": "What is the internal level in DBMS architecture?", "marks": 2, "pages": [1], "facts": [["physical storage"]]},
    {"q": "Explain normal forms", "marks": 10, "pages": [3], "facts": [["1nf"], ["2nf"], ["3nf"]]},
    {"q": "Write a short note on SQL joins", "marks": 5, "pages": [4], "facts": [["inner join"], ["left join"]]},
    {"q": "What is atomicity", "marks": 2, "pages": [4], "facts": [["all or nothing"]]},
]

HELD_OUT_OUT = [
    "What is a cursor in PL/SQL?",
    "Explain timestamp-based concurrency control",
    "What is a weak entity set?",
    "Explain 4NF and multivalued dependency",
    "What is denormalization?",
    "What is NoSQL?",
    "Explain two-tier and three-tier client-server architecture",
    "What is data mining?",
    "Explain the water cycle",
    "Explain object-oriented programming concepts",
    "What is a primary index vs a secondary index?",
    "Explain checkpoints in database recovery",
    "What is a SQL injection attack?",
    "Explain Dijkstra's algorithm",
    "How is the GDP of a country calculated?",
]


# A second untouched set, written before the last round of engine changes.
FRESH_IN = [
    {"q": "What is MongoDB an example of?", "marks": 2, "pages": [1], "facts": [["mongodb"]]},
    {"q": "Explain the external level", "marks": 2, "pages": [1], "facts": [["user views"]]},
    {"q": "What is a many-to-many relationship", "marks": 2, "pages": [2], "facts": [["many-to-many"]]},
    {"q": "Define cardinality in ER diagrams", "marks": 2, "pages": [2], "facts": [["one-to-one"]]},
    {"q": "What is a composite primary key and why does it matter in 2NF?", "marks": 5, "pages": [3],
     "facts": [["composite"]]},
    {"q": "How do you convert a table to 3NF?", "marks": 5, "pages": [3], "facts": [["splitting", "transitive"]]},
    {"q": "What are repeating groups?", "marks": 2, "pages": [3], "facts": [["repeating groups"]]},
    {"q": "Explain DML commands", "marks": 2, "pages": [4], "facts": [["select"]]},
    {"q": "What is FULL OUTER JOIN", "marks": 2, "pages": [4], "facts": [["returns all rows from both"]]},
    {"q": "What are dirty reads?", "marks": 2, "pages": [4], "facts": [["dirty reads"]]},
    {"q": "Explain GRANT and REVOKE", "marks": 2, "pages": [4], "facts": [["dcl"]]},
    {"q": "What is physical data independence?", "marks": 2, "pages": [1], "facts": [["physical data independence"]]},
    {"q": "What does the primary key mean", "marks": 2, "pages": [2], "facts": [["candidate key chosen"]]},
    {"q": "Explain anomalies in database design", "marks": 5, "pages": [3], "facts": [["insertion", "deletion"]]},
]
FRESH_OUT = [
    "Explain serializability of schedules",
    "What is a B-tree?",
    "Explain generalization and specialization in the EER model",
    "What is a materialized view?",
    "Explain lossless join decomposition",
    "What is the capital of Australia?",
    "Explain Kirchhoff's laws",
    "What is MapReduce?",
]


def run(in_scope, out_of_scope, verbose=False):
    embedder, reranker = load_embedder(), load_reranker()
    index = get_notes_index(embedder, log=lambda *_: None)
    if index is None:
        sys.exit("No notes in docs/. Run: python make_sample_pdf.py")

    ok_in, precisions, failures = 0, [], []
    t0 = time.time()
    for item in in_scope:
        ans = answer_question(item["q"], index, embedder, reranker, marks=item.get("marks"))
        text = ans.markdown.lower()
        missing = [f for f in item["facts"] if not any(alt.lower() in text for alt in f)]
        good = ans.status == "ok" and not missing
        ok_in += good
        if ans.status == "ok" and item.get("pages"):
            on_page = sum(1 for s in ans.sources if s["page"] in item["pages"])
            precisions.append(on_page / max(1, len(ans.sources)))
        if not good:
            failures.append((item["q"], ans.status, f"missing {missing}", round(ans.best_score, 2)))
        if verbose:
            print(f"\n### {item['q']}  [{ans.status}, best {ans.best_score:.2f}]\n{ans.markdown}")

    ok_out = 0
    for q in out_of_scope:
        ans = answer_question(q, index, embedder, reranker)
        good = ans.status == "not_in_notes"
        ok_out += good
        if not good:
            failures.append((q, ans.status, "should be refused", round(ans.best_score, 2)))
        if verbose:
            print(f"\n### (out of scope) {q}  [{ans.status}, best {ans.best_score:.2f}]")
    elapsed = time.time() - t0

    n_in, n_out = len(in_scope), len(out_of_scope)
    total = n_in + n_out
    print("\n" + "=" * 70)
    print(f"In-scope answers correct:     {ok_in}/{n_in}  ({100 * ok_in / max(1, n_in):.1f}%)")
    print(f"Out-of-scope refused:         {ok_out}/{n_out}  ({100 * ok_out / max(1, n_out):.1f}%)")
    print(f"OVERALL ACCURACY:             {ok_in + ok_out}/{total}  ({100 * (ok_in + ok_out) / max(1, total):.1f}%)")
    if precisions:
        print(f"Answer precision (on-topic):  {100 * sum(precisions) / len(precisions):.1f}%")
    print(f"Time per question:            {elapsed / max(1, total):.2f}s")
    if failures:
        print("\nFailures:")
        for f in failures:
            print("  -", *f)
    return (ok_in + ok_out) / max(1, total)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a not in ("-v", "--dbms")]
    if args or "--dbms" not in sys.argv:
        with open(args[0] if args else Path(__file__).parent / "eval_deep_learning.json", encoding="utf-8") as fh:
            data = json.load(fh)
        run(data.get("in_scope", []), data.get("out_of_scope", []), "-v" in sys.argv)
    else:
        print("TUNING SET (used while building the engine)")
        run(IN_SCOPE, OUT_OF_SCOPE, "-v" in sys.argv)
        print("\n\nHELD-OUT SET (written before tuning; clause scoring was added after seeing its failures)")
        run(HELD_OUT_IN, HELD_OUT_OUT, "-v" in sys.argv)
        print("\n\nFRESH SET (not seen before the final engine changes: the cleanest number)")
        run(FRESH_IN, FRESH_OUT, "-v" in sys.argv)
