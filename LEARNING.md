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

With `MEMO_SENSE_NUDGE` on (it needs no usage log), the prompt hook's checks are kept
too (`lm_nudge_log`): for each typed prompt, when, the project's scope, the session,
whether the nudge fired and why — never the text. They go at the same age
(`MEMO_FEEDBACK_RETENTION_DAYS`); `memo usage` reports them.

## How it learns

1. **Signals.** The agent relays the recent turns with `memory_sense` (or `memo
   sense`): explicit corrections, standing rules ("always …", "never …") and praise are
   attributed to the memories they concern (an optional in-process instruct model,
   `MEMO_GEN_MODEL`, also catches paraphrased ones). What you type is scrubbed of
   credentials before it is kept as a signal's note. Only what a person typed counts:
   text the harness submits as a user turn (a subagent's hand-back, a task
   notification, a slash command's expansion) is skipped, as is a turn with pasted
   text; a block the harness adds beside your words (`<system-reminder>`,
   `<ide_opened_file>`, `<ide_selection>` …) is removed, even one left open, and the
   words beside it are read. Sensing never writes a memory: deciding what is worth
   keeping, a new rule included, is the agent's job (`memory_write`); with
   `MEMO_SENSE_NUDGE` on, the prompt hook reminds it in one line when what you typed
   looks like it settles something ([HOOKS.md](HOOKS.md)). **Misses** are automatic: a new write that nearly duplicates an existing memory means a search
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
