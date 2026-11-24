# Importance & decay scoring

luamemo weights search results by each memory's `importance` and an optional
`decay_rate`: relevance ranks, decay fades what is stale, and importance breaks
near-ties — without any filtering on the client's side.

## The math

For every candidate at search time:

```
relevance = (vector_weight × vector_score + fts_weight × text_score) × exp(−decay_rate × days_since_updated)
score     = relevance × factor(importance)
factor    = 1 + β × log(1 + importance) / log 11        (β = MEMO_IMPORTANCE_BONUS, 0.10)
```

So importance lifts a score by at most 10 %: a near-tie goes to the more
important memory, a clearly better match wins. One exception: a relevant **core**
memory (tier 3 — an org directive, a mistake the digest escalated, a memory
written with importance 9 or more) among the three most relevant memories comes
first ([RETRIEVAL_TUNING.md](../RETRIEVAL_TUNING.md), *How a search ranks*).

`MEMO_IMPORTANCE_CURVE` chooses the factor: `bonus` (the default, above), or the
order used until November 2026 — `sqrt` (√importance), `linear` (the importance
itself), `log` (log₂(1 + importance)), which multiply by the importance itself and
let the most important memories come first for unrelated questions with a dense
embedder.

| Field | Range | Default | Notes |
|---|---|---|---|
| `importance` | 0–10 | 1.0 | Breaks near-ties (at most +10 %). It also sets the tier: `< 0.3` → 0 (ephemeral; `memory_search` and `memory_recent` hide it by default, `memo search` shows it unless you pass `--tier-min 1`), `< 5` → 1, `< 9` → 2, `≥ 9` → 3 (core) |
| `decay_rate` | 0–1 per day | 0.0 | Exponential decay; 0 turns it off |

`days_since_updated` counts from `updated_at`, so editing a memory restarts its
decay clock. The defaults for new memories are settings:
`MEMO_DEFAULT_IMPORTANCE`, `MEMO_DEFAULT_DECAY_RATE`.

## Picking a decay rate

By half-life (`half_life_days = ln(2) / decay_rate`):

| Decay rate | Half-life | Use |
|---|---|---|
| 0.005 | ~138 days | Big architectural decisions — slow forgetting |
| 0.05  | ~14 days  | This sprint's facts |
| 0.1   | ~7 days   | Last week's working state |
| 0.5   | ~1.4 days | Today's scratchpad |
| 1.0   | ~17 hours | Gone from the top within a day |

## End-to-end (CLI)

```bash
memo write --scope demo --title low  --body "how to deploy"         --importance 1
memo write --scope demo --title med  --body "how to deploy the app" --importance 5
memo write --scope demo --title high --body "how to deploy it"      --importance 10 --decay-rate 0.1

memo search deploy --scope demo | jq -c '.results[] | {title, weight, score, tier}'
# {"title":"high","weight":1.0999…,"score":1.064…,"tier":3}
# {"title":"low","weight":1.0289…,"score":1.0289…,"tier":1}
# {"title":"med","weight":1.0747…,"score":0.958…,"tier":2}

memo search deploy --scope demo --ignore-decay 1     # raw hybrid scores, for debugging
```

(The hash embedder; the scores depend on the embedder.) `low` matches the
question best, so it comes before the more important `med`. `high` matches a
little less than `low` (relevance 0.967 against 1.0), but its factor 1.1 lifts it
past: a near-tie goes to the more important memory. As a core memory (importance
10 → tier 3) among the most relevant it would come first anyway. With
`MEMO_IMPORTANCE_CURVE=sqrt` the same search gives `high` 3.06, `med` 1.99,
`low` 1 — importance deciding the order. Each result carries its `weight` (the
factor × decay) and its `relevance`, so you can check the math: in a month the
`high` memory weighs `1.1 × e^(−0.1 × 30) ≈ 0.055`.

## End-to-end (MCP)

`memory_write` and `memory_update` take `importance` and `decay_rate`;
`memory_search` takes `ignore_decay`. Just ask the agent:

> "Save this as an important architectural decision (importance 8) that
> shouldn't decay much."

The model passes the right arguments.

## Expected weights

With the default `bonus` curve (`MEMO_IMPORTANCE_CURVE=sqrt` would give 2.24, 0.111 and 0.015):

- `importance = 5, decay_rate = 0`, any age → ≈ 1.075
- `importance = 5, decay_rate = 0.1`, 30 days → ≈ 0.0535 (1.075·e⁻³)
- `importance = 5, decay_rate = 0.5`, 10 days → ≈ 0.0072 (1.075·e⁻⁵)

Faded memories aren't deleted by decay alone: maintenance (`memo consolidate`,
`memory_consolidate`) expires the ones whose `importance × e^(−decay_rate × days)`
has fallen below its threshold — its own measure, the same whatever the search
curve — and the summarizer can fold old, light ones into summaries.
