#!/bin/sh
# hooks/claude/guard_live_db.sh
#
# PreToolUse hook for Claude Code (matcher Bash|Write|Edit|NotebookEdit) — an agent's command that names luamemo's data
# directory or one of its databases is not run without the person's yes. luamemo's databases are opened by memo and the
# MCP server; a command, a script's arguments or a file write that names one can destroy it — and the directory holds
# them all, with their backups. (It happened: an ad-hoc `luajit -e '…' out.jsonl ~/.local/share/luamemo/<project>-<hash>.db …`
# made the live database the script's first argument, and the script truncated it.) What to use instead: memo
# (search, export, backup) or a copy from `memo backup`.
#
# A name counts when the command (or the written file's path) holds
#   · luamemo's data directory — $XDG_DATA_HOME/luamemo, else ~/.local/share/luamemo; written out, or ending
#     .local/share/luamemo whatever comes before (~/, "$HOME"/, ${HOME}/, another home), or through XDG_DATA_HOME in any
#     form ("$XDG_DATA_HOME"/, ${XDG_DATA_HOME:-…}/) — on its own or with anything inside it (`rm -rf <dir>`, `<dir>/*`,
#     `find <dir>`, a database, a backup);
#   · anywhere, a file named like a project's database, <name>-<8 hex digits>.db (or -wal, -shm).
# Except a path that holds /eval-data/<name> (luamemo's eval-data/ holds benchmark databases) — not eval-data/ itself —
# in a command of plain words only: letters, digits, _ . / = ~ - and spaces, one line, no `..` (no $, quotes, pipes,
# ; & globs or brackets: none of the shell's ways to build another path — a program given the path can still compute
# one, see the limits below). `MEMO_DB=~/.local/share/luamemo/eval-data/x.db luajit
# eval/golden_run.lua` passes; anything more asks.
# A name ends where the path does, and at a space, a quote or ; | & < > ( ) (`luamemo-website`, `x.dbfoo` are other
# names). The answer is "ask": the person can still say yes to a command they mean.
#
# What it is for, and its limits: it stops an agent from NAMING a live database by accident — the incident's shape,
# a full path handed to a command or a script. It reads the command's text, so it is not a sandbox: a path built at
# run time, a relative one after `cd` (`cd ~/.local/share && rm luamemo/x.db`), `./` inside the path or a link to the
# directory are not seen. The rules for agents (never name a live database; read only copies) still apply.
#
# Install: `memo agent install` (memo calibrate runs it), or the plugin; by hand in ~/.claude/settings.json:
#   { "hooks": { "PreToolUse": [ { "matcher": "Bash|Write|Edit|NotebookEdit",
#       "hooks": [ { "type": "command", "command": "/absolute/path/to/luamemo/hooks/claude/guard_live_db.sh" } ] } ] } }
#
# Requires jq. Prints nothing (allows) on any doubt; never exits non-zero. It runs before EVERY command, so an input
# that names neither the directory (in any spelling) nor a project database's name is answered without starting jq —
# for a file write, the file's content is never what is judged (only its path).

INPUT=$(cat 2>/dev/null) || exit 0
DATA="${XDG_DATA_HOME:-${HOME:-/nonexistent}/.local/share}"
while :; do case "$DATA" in */) DATA=${DATA%/} ;; *) break ;; esac; done
DATA="$DATA/luamemo"
# (JSON may write "/" as "\/": the directory both ways — spelt here with the shell's own expansions, no process started)
ESC="" REST="$DATA"
while :; do case "$REST" in */*) ESC="$ESC${REST%%/*}\\/"; REST="${REST#*/}" ;; *) ESC="$ESC$REST"; break ;; esac; done
case "$INPUT" in
    *"$DATA"*|*"$ESC"*|*.local/share/luamemo*|*'.local\/share\/luamemo'*|*XDG_DATA_HOME*) ;;
    *-[0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f].db*) ;;
    *) exit 0 ;;
esac
# (no jq: this fails, and the hook allows)
TEXT=$(printf '%s' "$INPUT" | jq -r '.tool_input.command // .tool_input.file_path // .tool_input.notebook_path // empty' 2>/dev/null) || exit 0
[ -n "$TEXT" ] || exit 0

# (the directory as a regular expression: its dots and other special characters taken literally; and by its tail,
# whatever comes before it — ~, "$HOME", ${HOME}, another home — or through $XDG_DATA_HOME in any form:
# "$XDG_DATA_HOME", ${XDG_DATA_HOME:-$HOME/.local/share})
DATA_RE=$(printf '%s' "$DATA" | sed 's/[][\.*^$+?(){}|]/\\&/g')
# (what ends a name — the shell's separators —, written once: NAME is a character of a name with its prefix, STOP one
# after the directory, where a quote ends it too)
SEP=';|&<>()'
NAME="[^[:space:]$SEP]"
STOP="[^[:space:]'\"\`$SEP]"
DIRS="$DATA_RE|$NAME*\.local/share/luamemo|$NAME*XDG_DATA_HOME$NAME*/luamemo"
END="([^A-Za-z0-9._-]|\$)"
# (an eval-data/ name is let through only in a command of plain words, one line, with no "..": nothing in it can
# compute or climb to another path)
EXEMPT=yes
case "$TEXT" in *..*|*'
'*) EXEMPT=no ;; esac
if printf '%s' "$TEXT" | grep -q '[^A-Za-z0-9_./=~ -]'; then EXEMPT=no; fi
# (and only a name of one thing inside eval-data/: not eval-data/ itself — a cd target, a find whose -execdir runs in
# its parent)
HITS=$( { printf '%s\n' "$TEXT" | grep -oE "($DIRS)(/$STOP*)?$END" ;
          printf '%s\n' "$TEXT" | grep -oE "$STOP*-[0-9a-f]{8}\.db(-wal|-shm)?$END" ; } 2>/dev/null \
        | sed 's/[^A-Za-z0-9._/~*-]$//' \
        | awk -v exempt="$EXEMPT" '!(exempt == "yes" && $0 ~ /\/eval-data\/[^\/]/)' \
        | sort -u | head -3)
[ -n "$HITS" ] || exit 0

NAMES=$(printf '%s' "$HITS" | tr '\n' ' ')
jq -n --arg names "$NAMES" '{hookSpecificOutput: {hookEventName: "PreToolUse", permissionDecision: "ask",
    permissionDecisionReason: ("This names luamemo'"'"'s data directory or one of its databases (" + ($names | rtrimstr(" ")) + "). Its memory databases are opened by memo and the MCP server only: a command, a script argument or a write that names one — or the directory that holds them and their backups — can destroy it. Use memo (search, export) or read a copy made by `memo backup`. Say yes only if you mean to touch this.")}}'
exit 0
