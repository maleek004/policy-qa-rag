# Policy Q&A Assistant

Answers employee questions using only the policy documents in `policies/`. Every answer cites the document
and section it came from, and questions the documents don't cover are refused instead of guessed.
The API follows [`API_CONTRACT.md`](API_CONTRACT.md).

> Status: work in progress. The service answers with Gemini and verified citations; the evaluation on the 15 test
> questions and `results.csv` are being added.

## Setup

Requirements: [uv](https://docs.astral.sh/uv/getting-started/installation/). uv installs the right Python
(3.12) by itself.

```bash
git clone <this repo>
cd policy-qa-rag
uv sync
cp .env.example .env        # then put your GEMINI_API_KEY in .env (free key: https://aistudio.google.com/apikey)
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

## Models used

| Purpose | Model | Setting |
|---|---|---|
| Answers | `gemini-3.5-flash-lite` (Google's stable low-cost model) | `GEMINI_MODEL` |
| Fallback when the answer model is overloaded | `gemini-3.1-flash-lite` | `GEMINI_FALLBACK_MODEL` |
| Retrieval embeddings | `gemini-embedding-001`, 768 dimensions | fixed; vectors shipped in `data/embeddings.json` |

The answer model runs with temperature 0 and a low thinking level (`GEMINI_THINKING_LEVEL`). Low thinking keeps
answers at a few seconds and still leaves room for the arithmetic two test questions need.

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

That 0.02 gap, from only three examples, is too thin to trust as a threshold. Refusal is decided in two places:
1. **The model decides whether the sections answer the question.** It returns JSON in a fixed schema (`answered`,
   `answer`, `citations`). Its instructions are:
   - answer only from the given sections;
   - set `answered: false` when the topic is missing, rather than guess or give general advice;
   - for a question with several parts, answer the covered parts and say which part isn't covered.
   A refusal always uses the same short sentence, with `citations: []`.
2. **The code decides whether the answer is supported.** Every citation is checked before it's returned (next
   section). If the model claims an answer but none of its citations survives the check, it is asked once more and
   told exactly what failed. If there's still no valid citation, the service refuses: an answer we can't support
   from the documents is a guess.

### How citations are verified
The contract checks that each quote appears word for word in the cited file, ignoring `**`, `#`, `-` and extra
spaces. `quotes.py` applies exactly that rule, and no looser, to the cited section:
- **Correct quote:** kept as it is.
- **Near miss** (the model typed `1-4` for the file's `1–4`, or dropped a comma): replaced by the source line it
  matches. This happens only if at least 80% of its words and **every number in it** appear in that line. The
  number rule came from a test: a planted fake quote, "maximum NGN 100,000 per night, no approval needed", shared
  enough words with the real 80,000 line that a looser repair would have turned it into a real citation.
- **Anything else** (an invented quote, a section that wasn't retrieved) is dropped.

So a returned quote is always text from the file. Across live runs of all 15 test questions, every quote passed
the graders' check.

### Failures are errors, never refusals
If Gemini can't be reached, returns malformed output, or takes too long, `/ask` returns `500 {"error": ...}`,
never a `200` that would look like a correct refusal:
- each call is limited to 15 s;
- overloads (429/5xx) and timeouts are retried twice, after 1 s and then 2 s, and the last attempt goes to the
  fallback model. During development, the free tier returned `503 high demand` on roughly a third of calls, and
  this brought the slowest of 15 questions from 49 s down to 25 s;
- the whole answer has a 50 s limit (`ANSWER_TIMEOUT_SECONDS`), inside the contract's 60 s.
