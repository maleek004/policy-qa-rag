# Policy Q&A Assistant

Answers employee questions using only the policy documents in `policies/`. Every answer cites the document
and section it came from, and questions the documents don't cover are refused instead of guessed.
The API follows [`API_CONTRACT.md`](API_CONTRACT.md).

> Status: work in progress. The API contract and retrieval are in place; answering with Gemini is being added.

## Setup

Requirements: [uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs the right Python
(3.12) by itself.

```bash
git clone <this repo>
cd policy-qa-rag
uv sync
cp .env.example .env        # then put your GEMINI_API_KEY in .env
```

## Run the service

```bash
uv run python -m policy_qa
```

It listens on `http://127.0.0.1:8000`. To use another port, set `PORT`, e.g. `PORT=9000 uv run python -m policy_qa`
(PowerShell: `$env:PORT=9000; uv run python -m policy_qa`).

Check it:

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "How much paternity leave do I get?"}'
```

## Tests

```bash
uv run pytest -q                                   # offline: a fake embedder stands in for Gemini
RUN_LIVE_TESTS=1 uv run pytest -q                  # also the tests that call Gemini (needs the key)
uv run python -m policy_qa.eval_retrieval          # retrieval recall@k on 26 labelled questions (needs the key)
```

## Design choices

### How the documents are split
One chunk per numbered top-level section (`## N. Heading`): 48 chunks from the 10 policies. The contract cites a
`doc_id` and a top-level section number, so every chunk retrieval finds can be cited as it is. A fixed-size
splitter would cut sections in half or merge two, and the citation would be ambiguous. Sub-headings stay inside
their section. The title and policy code are added to the text that gets embedded (a section body often doesn't
name its policy), but quotes come only from the section body. Text above `## 1.` (title, version, owner) has no
section number, so it can't be cited, and questions that need it are refused (a known limitation).

### Retrieval: Gemini embeddings, chosen by measurement
Before choosing, I hand-labelled which section(s) answer each question: the 12 answerable test questions, plus 14
questions of my own written in different words from the policies, so retrieval isn't tuned to one phrasing
(`eval/retrieval_labels.csv`). Two test questions need two documents.

The metric is **recall@k**: of the sections a question needs, the share found in the top *k* results, averaged
over the 26 questions. For example, test question 11 needs the travel hotel limit *and* the expense approvals
section; if only the first is retrieved, it scores 0.5.

| Sections retrieved (k) | 1 | 3 | 5 | 10 |
|---|---|---|---|---|
| Keyword search (BM25, my first version) | 0.81 | 0.87 | 0.98 | 1.00 |
| Gemini embeddings (`gemini-embedding-001`, current) | 0.96 | **1.00** | 1.00 | 1.00 |

- **BM25 first, as a baseline.** It's simple, explainable and needs no API call. It reached 1.00 only at k=10,
  and building it exposed the limits of matching words:
  - "much" appears in a single section, so BM25 rated it a rare, important word and ranked the annual leave
    *Purpose* section above paternity leave for "How much paternity leave do I get?";
  - "approve" didn't match "Approvals" until I added stemming;
  - the approvals section for question 11 still ranked 9th.
- **Embeddings match meaning, not shared words.** 24 of 26 questions get their section ranked first, and every
  needed section is in the top 3. Question 11's approvals section moved from 9th to 3rd.
- **Why Gemini embeddings and not a local model:** the Gemini key is already needed for answers, so there's no
  second key and no ~100 MB model download.
  - Documents are embedded with task type `RETRIEVAL_DOCUMENT` and questions with `RETRIEVAL_QUERY`.
  - Vectors are 768-dimensional and normalised, so cosine similarity is a dot product.
- **The cost:** one extra API call per question, to embed the question. The 48 section vectors are computed once
  and shipped in `data/embeddings.json`, so a fresh clone makes no call to index the policies. Each cache entry is
  keyed by a hash of model, dimensions and section text, so an edited policy section is re-embedded automatically
  on start.
- The BM25 code was replaced, not kept. Its numbers above come from my measurement run before the switch.

### How many chunks are retrieved
`k = 10` of 48 (setting `TOP_K`). Embeddings need only 3 on the labelled questions, but 10 short sections cost
little (under ~1,000 tokens) and leave a margin for questions worded unlike any I tested. The model is asked to
cite only the sections it actually uses.

### How refusal works
Retrieval always returns the k closest sections, even for an off-topic question, because every section gets a
similarity score. So the retrieval score is **not** used to refuse:
- the three out-of-scope test questions score 0.55-0.64;
- the answerable ones score 0.66-0.77.

That 0.02 gap, from only three examples, is too thin to trust as a threshold. The model decides whether the
retrieved sections actually answer the question. (The rest of the refusal design is added with the answering
layer.)
