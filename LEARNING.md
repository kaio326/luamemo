# Learning from use

Turned on with `memo config set MEMO_FEEDBACK_ENABLED true`. The base embedder never
changes — only small learned layers adapt, and only when they demonstrably help.

## What the usage log keeps

It is off by default because it stores what was asked: the text of every search, its
scope and the ids it returned, in the project's database (and, if the project has joined
an organization with `MEMO_ORG_SHARE=triples`, the queries behind confirmed memories go
there too). A search is removed after `MEMO_FEEDBACK_RETENTION_DAYS` (90; 0 keeps
everything) unless a reinforcement labels it: it is the newest search offering that
memory in the 10 minutes before a praise, direct command, mistake or miss — those are
the learner's training examples. `memo doctor` says whether the log is on, how much it
holds and for how long; `memo usage` reads it, says whose miss a miss was (the ranking's,
an ignored result, or no search first) and when there are too few searches to read the
rates.

## How it learns

1. **Signals.** The agent relays the recent turns with `memory_sense` (or `memo
   sense`): explicit corrections, standing rules ("always …", "never …") and praise are
   attributed to the memories they concern (an optional in-process instruct model,
   `MEMO_GEN_MODEL`, also catches paraphrased ones). A standing rule that no memory
   holds ("always …", "from now on …": a short turn that begins with it, no question) is
   stored as a `decision` memory of its own, with the first 300 characters of what the
   assistant had just said (`MEMO_SENSE_CAPTURE`, on by default); `memory_brief` lists
   the ones stored in the last week, and `memory_delete` removes a wrong one. What you
   type is scrubbed of credentials before it is kept as a signal's note. **Misses** are
   automatic: a new write that nearly duplicates an existing memory means a search
   should have found it; a correction about a memory that was never retrieved counts as
   a miss, not a mistake.
2. **Self-maintenance.** The debounced digest (`MEMO_AUTO_DIGEST_ENABLED`, on by
   default) promotes memories that keep proving useful and escalates recurring mistakes
   into the core tier ([USAGE.md](USAGE.md#how-memory-stays-tidy)).
3. **Gated promotion.** `memo learn <scope>` (or `memory_learn`) turns the scope's
   feedback into training examples, trains a learned reranker and compares it with the
   current one on held-out data — promoting it **only if it is better and finds at least
   as many memories first by their own titles**. A confirmation trains on the search
   just before it, with the confirmation count as of that search; the rest of the
   example is rebuilt from today's memories. Versions are kept per scope; `--status`
   lists them, `--rollback` goes back one; every run is recorded. Where the learned
   reranker is chosen (`MEMO_RERANK_ADAPTER=learned`, with the usage log on) the
   background `memo maintain` does this for you, at most weekly per scope; the shipped
   reranker is still `noop`.

How the rerankers compare: [RETRIEVAL_TUNING.md](RETRIEVAL_TUNING.md).
