# Secrets

The vault keeps API keys and tokens encrypted (XChaCha20-Poly1305, each value bound to
its name) in the project's database, under a key that never enters the database:
`~/.config/luamemo/vault.key`, which the first `memo secret-store` creates. Agents can
**use** a secret but never read it: there is no tool that returns a value.

```bash
memo secret-store github-token --desc "GitHub PAT, repo scope"   # prompts; nothing echoed
memo secret-list                                                 # names and metadata, no values
```

From the agent:

```
secret_execute(name = "github-token",
               url = "https://api.github.com/repos/me/my-app/issues",
               headers = { Authorization = "Bearer {secret}" })
```

`{secret}` goes in the URL's path or query, a header value or the body — never the host
or port; the server fills it in, makes the request and returns only the response body,
with every copy of the value masked (a service that echoes the request can't hand it
back) and, over MCP, at most 64 KB of it unless the call asks for more (`max_bytes`, up
to 1 MB). A failed request's error shows your template, never the value. **Never type a
secret into the chat** — the chat is processed (and possibly logged) by the model's
provider; `secret_store` exists, but the terminal command keeps the value out of the
conversation. Over MCP an agent can add a secret but never replace one (that is `memo
secret-store`), and `secret_delete` first shows which secret and asks for a confirm
token.

The same vault serves luamemo's own HTTP calls: an embedder, reranker or summarizer that
needs a key gets a header like `Bearer {secret:openai}`, filled in when the request is
made and masked in errors. Instead of `vault.key`, the key can come from a file you name
(`MEMO_MASTER_KEY_PATH`) or an environment variable (`MEMO_MASTER_KEY_ENV`).

A backup of the database ([USAGE.md](USAGE.md#where-your-data-lives)) holds the
encrypted secrets but not the key: keep `vault.key` too, or they can't be read.

## Guards on `secret_execute`

Only `http(s)://host[:port]/…` URLs without a `user@` part; the host is resolved and
**every** address must be public — loopback, private networks, Tailscale / CGNAT,
link-local, multicast and IPv6 forms that embed a private IPv4 are refused, as is a host
that doesn't resolve; an `http://` request connects to the address that was checked (DNS
rebinding can't redirect it); redirects are never followed; a file the MCP tool uploads
must be a regular file inside the project (symlinks resolved) and never a hidden or
credential file (`.env`, keys, `.luamemorc`, …) — and there are no uploads when the
server runs outside a project.
