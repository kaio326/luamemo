#!/usr/bin/env bash
# hooks/claude/user_prompt.sh
#
# UserPromptSubmit hook for Claude Code — lets memory learn from what the user says,
# without the agent having to remember to call memory_sense: the prompt (and the
# assistant's last message, for context) goes to `memo sense`, which attributes a
# correction, a standing rule or praise to the memory it is about.
#
# Claude Code runs it on the "UserPromptSubmit" event, with the hook input as JSON on
# stdin: prompt, transcript_path, cwd, …
#
# Install: `memo agent install` (memo calibrate runs it; skip with --no-agent), or by hand in
# ~/.claude/settings.json:
#   { "hooks": { "UserPromptSubmit": [
#       { "hooks": [ { "type": "command", "command": "/absolute/path/to/luamemo/hooks/claude/user_prompt.sh" } ] } ] } }
#
# Requires: memo (next to this script in a checkout or plugin, else on PATH) and jq. The
# project is the one the hook starts in (CLAUDE_PROJECT_DIR, else the input's cwd): memo
# reads its .luamemorc for the database and the scope; a project without one stores nothing.
# Never blocks and never exits non-zero. Each prompt waits for one `memo nudge` (memo's start-up, a
# few tens of milliseconds, with MEMO_SENSE_NUDGE on or off). It prints nothing, unless the setting
# is on and the message may settle something worth keeping (an approval, an instruction, a fact, a
# reference — luamemo.sensing.trigger): then the hook answer that adds one line to the agent's
# context (not shown to the user). With the setting on, `memo nudge` also starts a detached memo
# that records the check for memo usage. The learning from what was said (`memo sense`) runs in
# the background, so the prompt is not delayed by it.

set -uo pipefail
command -v jq >/dev/null 2>&1 || exit 0
INPUT=""
[[ -t 0 ]] || INPUT=$(cat 2>/dev/null || true)
[[ -n "$INPUT" ]] || exit 0

. "$(dirname "${BASH_SOURCE[0]}")/_project.sh" 2>/dev/null || exit 0
# (one jq for the fields; a project that does not use luamemo costs nothing: no memo is started for it)
IFS=$'\x1f' read -r CWD TRANSCRIPT SESSION PROMPT_LEN < <(jq -r \
    '"\(.cwd // "")\u001f\(.transcript_path // "")\u001f\(.session_id // "")\u001f\(.prompt // "" | length)"' \
    <<<"$INPUT" 2>/dev/null) || exit 0
PROJECT=$(luamemo_project_dir "$CWD") || exit 0
MEMO=$(luamemo_memo) || exit 0

# ── The turns: the assistant's last message (what the user is answering), then the prompt ──
# (its END: a question or a proposal the user answers is at the end of a message)
PREV=""
if [[ -n "$TRANSCRIPT" && -f "$TRANSCRIPT" ]]; then
    PREV=$(tail -n 400 "$TRANSCRIPT" 2>/dev/null | jq -Rr "$LUAMEMO_JQ_DEFS"'
        fromjson? | conversation | select(.type == "assistant") | text_of | select(test("\\S")) | .[-500:]' 2>/dev/null \
        | tail -n 1) || PREV=""
fi
# (a slash command is not something the person said)
TURNS=$(jq -c --arg prev "$PREV" '
    (.prompt // "") as $p
    | select(($p | test("\\S")) and ($p | startswith("/") | not))
    | [ (if $prev != "" then {role: "assistant", text: $prev} else empty end), {role: "user", text: $p} ]' \
    <<<"$INPUT" 2>/dev/null) || exit 0
[[ -n "$TURNS" ]] || exit 0

# ── The nudge (MEMO_SENSE_NUDGE): when the message may settle something worth keeping, one line for the agent's
# context — the hook answer `memo nudge` prints, or nothing. In the foreground (the agent must have it with this
# prompt), but cheap: no database, no embedder. Any message is checked, a short one too ("yes" to a proposal);
# with the setting on, memo nudge records the check itself, detached ──
( cd "$PROJECT" 2>/dev/null && printf '%s' "$TURNS" \
    | MEMO_SKIP_EMBED_PROBE=true bash "$MEMO" nudge ${SESSION:+--session "$SESSION"} ) 2>/dev/null </dev/null || true

# (a message too short to say anything is no correction, rule or praise for memo sense)
[[ "${PROMPT_LEN:-0}" =~ ^[0-9]+$ && "$PROMPT_LEN" -ge 8 ]] || exit 0

# ── In the background, in the project: memo finds its settings from there. The embedder is not probed: a prompt
# with nothing to learn from needs none, and one that has asks it lazily (a load of the model, or a request to a
# server, for every prompt was the cost of checking first) ──
{
    cd "$PROJECT" 2>/dev/null || exit 0
    printf '%s' "$TURNS" | MEMO_SKIP_EMBED_PROBE=true bash "$MEMO" sense
} >/dev/null 2>&1 </dev/null &
disown 2>/dev/null || true
exit 0
