# Team memory (federation)

One binary, three roles — chosen by configuration, never detected:

| Role | Set up with | What it does |
|---|---|---|
| **solo** (default) | nothing | Everything local, one database per project. Federation is inert. |
| **dev** | `memo calibrate --org-url URL --org-fingerprint FP` | Joins the org's central on your network: a **read-only local replica** of `org:<name>` (searchable offline), the org's promoted reranker, feedback on org memories pushed up, and filtered project knowledge **proposed** for the admin to approve. All of one org's projects on the machine share one database. |
| **org central** | `memo calibrate --role org --org-name NAME` | Serves the org (`memo serve`), holds its **directives** in a protected tier, reviews the devs' proposals and learns from everyone's feedback. |

```bash
# the admin — the central's memory is built by hand, nothing is ingested automatically
memo calibrate --role org --org-name acme        # identity + the join command for devs
memo serve --host 100.64.0.10 --port 8765        # a LAN / Tailscale address
memo org directives ./standards                  # org-wide; --project api for one project
memo org devs pending
memo org devs approve K7Q2-9XRM                  # ONLY after the dev read you the same code
memo org review                                  # proposals: show / approve / reject
memo org aggregate                               # schedule it (cron / systemd timer)

# a dev — per project; the first one pairs, the others join the same org database
memo calibrate --org-url http://100.64.0.10:8765 --org-fingerprint ABCD-EFGH-JKMN-PQRS-TVWX
memo org status | sync | proposals
memo calibrate --role solo                       # leave the org
```

Then search the org with the project: `memory_search` with `scopes =
["repo:my-app", "org:acme"]` (and `project = "my-app"`) — a directive that answers the question comes first
(one among the three most relevant candidates, at any limit, that stands clearly above the unrelated ones; an off-topic directive
stays where relevance puts it; a reranker, when on, may still reorder: RETRIEVAL_TUNING.md).

## Local network only — we hold no servers

`memo serve --host` takes a loopback, private (10/8, 172.16/12, 192.168/16, IPv6 ULA /
link-local) or Tailscale (100.64/10, fd7a:115c:a1e0::/48) address, or `0.0.0.0` / `::`
(all interfaces — every connection from a public address is then dropped); any other
address is refused. A dev refuses a central whose address resolves to a public IP. It
serves many connections at once — a slow client can't hold up the others.

## No passwords, no tokens — keys and a pairing code (the SSH model)

The central has an Ed25519 identity whose **fingerprint** (`XXXX-XXXX-XXXX-XXXX-XXXX`)
is public: the admin hands it out with the address. A dev's machine creates its own key
on first join (`~/.config/luamemo`, encrypted at rest, never leaves the machine).
Joining pins the central's key and asks to pair: both sides derive the same short
**pairing code** (`XXXX-XXXX`) from the two public keys, the dev reads it to the admin,
and the admin approves exactly that code (`memo org devs approve <CODE>`) — a man in the
middle would produce a different code. Nothing secret is typed, printed or sent, which
is also why an agent can run every step but the admin's approval. Pairing requests are
limited per address, expire after 24 h, and `memo org devs clear-pending` drops them all.

## Encrypted, mutually authenticated channel

Protocol 3, libsodium. A one-round handshake — Ed25519-signed transcripts, ephemeral
X25519 keys, HKDF-SHA256 session keys, so past sessions stay safe if a key leaks later —
then every message is sealed with XChaCha20-Poly1305 under a key per direction, with
numbered messages so none can be replayed or reordered. Unknown, pending or removed
keys are refused before any expensive work, and so is anyone who merely knows a
device's public key: each handshake carries a MAC only that device and the central can
compute (a static X25519 agreement of their identity keys). A central and a dev of
different protocol versions refuse each other with a message saying which side to
upgrade.

## One org database per machine; project tags

A dev's first project of an org records its database as the org's on this machine
(with the embedder it was built with); later projects of the org join it, each keeping
its own `repo:<project>` scope. A project that already has memories is offered a copy
into it (`memo org adopt`; the old database is never modified). In the copy, what looks like
a credential in tags or metadata is `[redacted]`: before you delete the old database, move
passwords you kept there to the vault (`memo secret-store`). Org memories can carry
a project tag: `memory_search` with `project = "api"` narrows the `org:` scope to that
project's memories plus the org-wide ones.

## Directives — the protected core tier

On the central, `memo org directives ./standards` turns Markdown standards into org
directives (tier 3, never decaying; one per `#` / `##` section; re-run on change —
edited sections update in place, removed ones go; a skipped or unreadable file stops
the pruning). `--project api` tags them for one project. Nothing else can write that
tier, and on a dev every `org:` scope is read-only.

## Down (sync)

A dev refreshes the replica at session start (`memo brief`), on an org-scope search
once it is stale (`MEMO_ORG_SYNC_TTL`, 15 min), or with `memo org sync`. Pulls are
paged, resumable and time-boxed; a versioned manifest keeps the replica exact. The
central's vectors are reused when both sides embed alike, else rows are re-embedded
locally. A failed pull keeps the last replica. A field the store does not keep (metadata
nested deeper than 16 levels, tags that are no list of words) is left out of the copy.
`memo org pull` and `memo org sync` say how many they left out of the memories they brought;
a pull at session start or before a search says nothing (`memo org pull --full` copies
everything again and counts them all).

## Up (feedback)

Reinforcements on org memories — and, with the default `MEMO_ORG_SHARE=triples`, the
searches behind them and when each happened — are pushed and attributed to the identity
the device paired with, never to what a push claims. With `MEMO_ORG_SHARE=signals` no
query text, note, proposal or event time ever leaves the machine.

## Knowledge proposals (dev → admin → org)

A dev never pushes its memories wholesale. A deterministic filter (no LLM) proposes a
memory only if it is a fact or decision of a `repo:` scope, **proven by use**, free of
anything secret-looking and of first-person preference or style, **grounded in the
code** (it names a file or symbol of the project's code map), and new to the org. The
central re-checks, merges the same knowledge from several devs, and keeps rejected
content rejected until it changes; the admin decides (`memo org review` → `approve` /
`reject` / `approve --top N`). Approved knowledge enters the org at tier 1 with its
project tag and decays unless used (`MEMO_ORG_KNOWLEDGE_DECAY`, 0.01/day); use revives
it, and only the admin removes it. Devs see their side with `memo org proposals
[candidates --explain | withdraw | private]`.

## Central learning

`memo org aggregate` (schedule it) digests the org scope and runs the promotion gate
over every dev's feedback, plus a **directives gate**: a candidate reranker that pushes
any directive out of the results the current one keeps it in is rejected. Devs pull a
promoted reranker on their next sync.
