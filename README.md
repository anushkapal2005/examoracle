# 📚 ExamOracle

**🚀 Live demo: [examoracle-ai.streamlit.app](https://examoracle-ai.streamlit.app)** (the first load can take about a minute while the app wakes up)

**An exam assistant that answers questions from *your own* notes, cites the page it used, tells you how often each topic appeared in past university papers, and lets students ask, answer and discuss questions together. Runs fully offline: no API key, no paid service.**

Students study from scattered notes and guess which topics matter. ExamOracle reads your notes and your university's previous question papers, then:

- answers an exam question **only from your notes**, sized to the marks (2 / 5 / 10 / 15), with a `[file p.N]` citation on every line;
- says **"Not in your notes"** instead of guessing when the notes don't cover a topic, and names the words the notes never mention;
- shows **how often the question was asked** in past papers (for example *"Asked in 2020, 2022, 2024 - HIGH priority"*) and ranks the **most-asked topics**;
- reads **scanned PDFs and phone photos** of papers and notes with OCR;
- has a **community**: post a question (typed, photographed, or every question of an uploaded paper at once), answer in Markdown, comment, vote, accept the answer that helped, earn reputation. ExamOracle adds its own answer from the notes to each question.

## How it works

```
Notes ──► text (OCR if scanned) ──► headings + sentences ──► keyword index (BM25) + meaning index (MiniLM)
Papers ─► text (OCR if scanned) ──► questions & sub-parts ──► embeddings + topic clusters

Question ─► strip "- 10 marks" ─► 40 candidate sentences (keyword + meaning search, fused)
              ─► rerank with a cross-encoder (sentence and clause level; each item of "1NF, 2NF and 3NF" too)
              ─► guard: low score / words the notes never mention? ─► "Not in your notes"
              ─► pick sentences for the marks, drop near-duplicates, keep "It..." sentences with their antecedent
              ─► Definition / Key points (by the notes' headings) / Example, each line cited
```

| Part | Technique |
|---|---|
| Reading | pypdf for typed PDFs; RapidOCR on pages with no text layer (scans, photos) |
| Retrieval | BM25 + sentence embeddings (`all-MiniLM-L6-v2`), reciprocal rank fusion, acronym expansion found in the notes (`1NF` -> *First Normal Form*) |
| Answering | Extractive: a local cross-encoder (`ms-marco-MiniLM-L6-v2`) picks the sentences; nothing is generated, so nothing is invented |
| Hallucination control | Reranker score guard + keyword evidence + "mostly unknown words" check; every line cited |
| Past-paper matching | Nearest-neighbour search **plus** greedy clustering of questions into topics |
| Community | SQLite (`community.db`), salted PBKDF2 password hashes, votes, comments, accepted answers, reputation |
| App | Streamlit |

## Accuracy

`python evaluate.py` scores the engine on the sample notes. An answer counts as correct when it is given and contains every required fact; an off-syllabus question counts as correct when it is refused. Many off-syllabus questions are deliberately close to the syllabus (deadlocks, B-trees, denormalization, 4NF, weak entities...).

| Set | Questions | Accuracy |
|---|---|---|
| Tuning set (used while building) | 40 answerable + 20 off-syllabus | 100% (60/60) |
| Held-out set (written before tuning) | 25 + 15 | 97.5% (39/40) |
| Fresh set (not seen before the final engine) | 14 + 8 | 95.5% (21/22) |
| **Deep Learning set 1** (`eval_deep_learning.json`, written before the engine saw these notes) | 58 + 22 | **97.5% (78/80)** (87.5% before the notes had a heading per topic) |
| **Deep Learning set 2** (`eval_deep_learning_2.json`, written before the headings were added; the cleanest Deep Learning number) | 44 + 15 | **88.1% (52/59)** (89.8% before the headings) |
| **Real exam papers** (`eval_real_papers.json`: every question from 4 scanned Deep Learning papers, 2022-2025, in the papers' own wording; labelled before the run, run once) | 60 + 3 | **77.8% (49/63)** |

The DBMS sets run on the DBMS sample notes (`python make_sample_pdf.py --dbms`, then `python evaluate.py --dbms`). The Deep Learning sets run on the default sample notes (`python evaluate.py` for set 1, `python evaluate.py eval_deep_learning_2.json` for set 2).

About 1 second per question on a laptop CPU. The two misses: *"What is the purpose of HAVING clause?"* is refused because the notes only say "HAVING filters groups" at the end of a long sentence, and *"Explain anomalies in database design"* is refused although the notes mention anomalies. Both are cases where the small reranker is too cautious; neither produces a wrong answer.

**Deep Learning: what the headings did.** The first run (87.5% on set 1) showed answers mixing in sentences from neighbouring topics, because the sample notes had one heading per unit with five to eight topics under it. The notes were given a heading per topic, with the text left word for word the same. Set 1 rose to 97.5%, but set 1 is where the problem was spotted, so it flatters the change. Set 2 was written before the change and measured on both versions: 89.8% before, 88.1% after, so on fresh questions the headings made no real difference. Its misses are mostly 2-mark answers that quote a true sentence but not the one asked for ("Give applications of RNNs" did not mention speech), and one off-syllabus question, "Explain gradient boosting", was answered from the gradient descent section instead of being refused. Across both sets: 93.5% (130/139).

**Real exam papers.** The hardest and most honest test. 5 of the 14 misses were wrong refusals of covered topics, caused by exam verbs such as "Elaborate", "Justify" and "Illustrate" ("Elaborate the importance of ReLu activation function" was refused). Most of the rest left out one required point, and "Discuss about the software libraries for deep learning" was answered when it should have been refused. No miss invented a fact.

**What the number means and doesn't:** these sets are small and written for the sample notes. On your own notes, accuracy depends mostly on the notes. If the notes state the answer clearly, it is found. If they don't, ExamOracle refuses rather than inventing one. Answers are quoted from the notes, so they read as notes rather than as an essay. Measure it on your material by writing a JSON file of questions (format in `evaluate.py`) and running `python evaluate.py my_questions.json`.

## Problems found and fixed

Earlier versions:

- **Rewordings that embeddings missed.** Searching "ACID properties" did not match the 2024 question *"Explain atomicity, consistency, isolation and durability"*. **Fix:** find direct matches first, then expand to every question in the same topic cluster.
- **Marks text hurt retrieval.** "- 10 marks" is stripped before searching and used only to set answer length.
- **OCR dropped whole lines** with `rapidocr_onnxruntime` 1.2; switching to `rapidocr` 3.x fixed it.

This version:

- **Answers needed a paid API key.** Without a paid AI API key the app only showed raw passages. Answers are now built locally from the notes by an extractive engine (above), with no key, cost or network.
- **First page load took minutes.** Streamlit's source-file watcher walked every imported module, which made `transformers` import hundreds of model files. `.streamlit/config.toml` now turns the watcher off.
- **chromadb failed to install/import** on Windows with Python 3.14 (a gRPC DLL error) and was heavy for a few hundred sentences. Replaced with a small numpy index saved in `vectordb/`, rebuilt automatically when files change.
- **Stale index for other users.** The past-paper index was cached per browser session, so other visitors kept old data after a rebuild. Both indexes are now cached by a fingerprint of the files.
- **Uploading your notes mixed them with the sample notes**, with no way to remove files, and the samples came back after a restart. Files can now be removed, and samples are created only on the very first launch.
- **Papers without a year in the file name were skipped silently** (a message only in the server console). The app now warns and lets you type the year.
- **Question extraction only understood `Q1.`.** It now also reads `1.`, `1)`, `Question 4`, `Q1.(a)` with OCR-dropped spaces, `a)` / `ii)` sub-parts, `[5]` / `(10 marks)` suffixes, trailing `OR`, and "Write short notes on: i) ... ii) ..." lead-ins.
- **`sys.exit()` inside the web app** when a folder had no readable text. It now shows a warning instead.
- **Crash risks:** `hits[0]` on an empty index, `n_results` larger than the collection.

## Run it

Requires Python 3.10+.

```bash
pip install -r requirements.txt

# sample data (Deep Learning notes + 5 invented DBMS sample papers)
python make_sample_pdf.py            # add --dbms for the DBMS sample notes
python make_sample_papers.py

# web app
streamlit run app.py
```

No API key is needed. The first run downloads two small models (~170 MB) from Hugging Face; after that everything works offline.

Command-line versions of each stage:

```bash
python step1.py "What is dropout?"                 # best matching sentences
python step2.py "Explain denoising autoencoder - 10 marks" # full answer + past-paper priority
python step3.py                                    # most-asked topics report
python step3.py "Explain ACID properties"          # how often was this asked?
python evaluate.py                                 # accuracy on the Deep Learning set (--dbms: DBMS sets)
```

Use your own material by uploading it in the sidebar (log in first), or by putting notes in `docs/` and papers in `papers/` with the year in the file name (e.g. `dbms_2021.pdf` or `dbms_2021.jpg`). PDFs, PNG and JPG are accepted; scanned pages are read with OCR, which takes a few seconds per page. Both folders are git-ignored.

### Community data

Accounts, questions, answers, votes and comments are stored in `community.db` (SQLite) and attachments in `community_uploads/`, both git-ignored. Set `EXAMORACLE_DB` to keep the database elsewhere. **On Streamlit Community Cloud the disk is wiped on every restart**, so a public deployment loses its community posts unless it uses persistent storage (a mounted volume, or a hosted database).

### Options

- `EXAMORACLE_RERANKER`: a different cross-encoder, e.g. `cross-encoder/ms-marco-MiniLM-L12-v2`. In testing it was 60% slower and no more accurate, so the default stays L6.

## Limitations and next steps

- Accuracy was measured on **sample** notes and **invented** sample papers. Run `evaluate.py` with questions about your own notes before relying on it.
- Answers are **quoted sentences**, not rewritten prose. That is what makes them reliable, but they read like notes. They can only be as complete as the notes are.
- Topic grouping is approximate (e.g. "3NF and BCNF" was not grouped with other normalization questions).
- Handwriting is not supported by the OCR.
- Community accounts are simple username + password, with no email recovery or moderation tools. Anyone signed in can add shared notes and papers. Only the uploader can remove a single file (anyone signed in can remove the bundled samples), but anyone signed in can use **Clear uploaded files** to reset everything to the samples (files are moved to `_cleared/`, not deleted).
- Login lasts for the browser session (a page refresh logs you out).

## Project files

| File | Purpose |
|---|---|
| `step1.py` | Read notes, split into sentences, keyword + meaning index, retrieval |
| `step2.py` | Reranking, guard, sentence selection and answer formatting (no API) |
| `pdf_text.py` | Text extraction; OCR for scanned pages and photos |
| `step3.py` | Past-paper question extraction, matching and topic ranking |
| `community.py` | Accounts, questions, answers, comments, votes, reputation (SQLite) |
| `evaluate.py`, `eval_deep_learning.json` | Accuracy check on fixed question sets, or your own JSON file |
| `app.py` | Streamlit web app |
| `make_sample_pdf.py`, `make_sample_papers.py` | Generate sample data (Deep Learning notes by default, `--dbms` for DBMS notes; DBMS papers) |
