# Releasing luamemo

A release is one manual run of the **Release** workflow. The workflow tests the code,
builds the rock, the prebuilt GGUF runtimes and the own engine's prebuilt C kernels, tags
the release and publishes it.
Every step can be checked locally first.

## Before the run (on `main`)

1. Set the version in `luamemo/init.lua` (`M.VERSION = "X.Y.Z"`).
2. Write its section in `CHANGELOG.md`: `## [X.Y.Z] — unreleased` (the workflow
   replaces "unreleased" with the date).
3. Generate the rockspec: `luajit eval/release/rockspec.lua X.Y.Z` (it lists every
   `luamemo/**/*.lua`; `--check` tells you whether the committed one is current).
4. Check it locally:
   ```bash
   luajit eval/tests/run.lua                               # the suite
   bash eval/release/smoke.sh luamemo-X.Y.Z-1.rockspec     # the rock, installed and used
   bash eval/release/source_build.sh ~/llama.cpp           # the GGUF shim built from source
   ```
5. Commit, push, and wait for **CI** to pass. CI runs the suite on Ubuntu,
   plus the smoke test. A macOS and an arm64 Linux job also run, but they don't
   block yet. The `GGUF shim from source` job (llama.cpp built as `memo calibrate`
   says, then `gguf/build.sh`) runs on Ubuntu **and macOS, and both block**. So do the
   `own engine's kernels, packed` jobs, which build the archives a release attaches
   (`eval/release/nnkern_bundle.sh`, on Linux x86-64, Linux arm64 and macOS arm64), and
   `no C compiler`, which installs the rock and the Linux x86-64 archive in a container
   without one.

## The run

**Actions → Release → Run workflow**: version `X.Y.Z`; tick **publish** to upload to
luarocks.org too. The publish step needs the repository secret `LUAROCKS_API_KEY`
(Settings → Secrets and variables → Actions) — a luarocks.org API key, never stored
anywhere else.

The workflow does this, and stops at the first failure:

1. **Checks:** the version is `luamemo.VERSION`, its rockspec is current, the
   CHANGELOG has its section, and no tag `vX.Y.Z` exists yet.
2. **CI:** the whole of CI on that commit. The release attaches the kernel archives this
   run packed.
3. **GGUF runtimes:** `eval/release/gguf_bundle.sh` runs on Linux x86_64 and on
   macOS arm64. It builds llama.cpp at `M.LLAMA_TAG` (in
   `luamemo/embedders/native/bundle.lua`) and the shim (`gguf/gguf_shim.c`). The
   **runtime-smoke** job then loads the Linux x86_64 runtime through an installed rock
   (`SMOKE_GGUF_BUNDLE`), in a job with a read-only token and no stored credentials,
   because it executes a library built from an upstream tag; the release needs it. The
   macOS runtime isn't checked this way: the smoke runs on Ubuntu.
4. **Eval kit:** `eval/release/eval_kit.sh` packs the benchmark runners, the
   personalization set, the fixtures, the baselines and the dataset list (the files
   `luamemo/cli/eval.lua` lists in `M.KIT_FILES`) into
   `luamemo-evalkit-X.Y.Z.tar.gz`.
5. **Release commit:** one commit holds the runtimes' and the kernels' checksums
   (`luamemo/native/prebuilt_sums.lua`, by `eval/release/write_bundles.lua`), the eval
   kit's (`luamemo/evalkit.lua`, by `eval/release/write_evalkit.lua`) and the CHANGELOG
   date. Only the tag `vX.Y.Z` points to it; `main` is left as it is.
6. **The source rock**, packed from that tag. It gets the smoke test, exactly as it
   will be published, with the kernels installed from their archive by the rock's own
   checksums.
7. **The GitHub Release:** the rock, the rockspec, the runtimes, the kernels and the eval
   kit with their `.sha256` files, and notes taken from the CHANGELOG section.
8. With **publish**: `luarocks upload`.

`memo gguf install` (offered by `memo calibrate`) downloads the runtime for its
machine from that release, `memo nn install` the own engine's kernels, and
`memo eval install` the eval kit. All three refuse any download that doesn't match the
checksum the installed rock carries. (The eval kit's release steps were tested against a
local asset — `eval/tests/test_eval_cli.lua` — and first run for real in 0.5.2's release.)

To publish new benchmark numbers, run `memo eval run --tier standard --embedder
gguf,hash,ollama,tei` and `memo eval run membench longmemeval_s --embedder hash` on the
release candidate, then merge each run's `summary.json` `results[bench][label]` into
`eval/baselines.json` (keep its `_comment`, `command`, `luamemo`, `machine` and
`measured` fields up to date) before the release: the kit carries the baselines users'
runs are compared with. Do not copy one summary over the file — a run holds only its own
benchmarks and embedders, so that would delete the other rows.

## After

- Install it on a machine and use it, e.g. `sudo luarocks install luamemo`, then
  `memo calibrate` in a project.
- luarocks.org takes the module's summary and description from the *first* rockspec ever
  uploaded and never updates them from a later one (they still showed the 0.1-era text
  after 0.5.1), and the site has no API for it — an API key reaches only the upload
  endpoints; the edit form needs a login session. So with **publish**, the last step of
  the workflow only *checks*: when the page's summary differs from the rockspec's it
  warns, and the job summary holds the text to paste (summary ≤ 512 characters,
  description ≤ 5120) and the link `https://luarocks.org/edit/modules/<user>/luamemo`.
  Paste it there, logged in as the owner; a page that is already current needs nothing.
  (The step never fails the release; `eval/release/luarocks_text.lua` extracts the text.)
- When a release adds a feature, re-read that description in the template first: it is
  what luarocks.org shows.
- Start the next version on `main`: bump `M.VERSION`, open its CHANGELOG section, and
  generate its rockspec.

## The models release

`memo model install` downloads a listed model (`luamemo/models.lua`) from one GitHub release of
its own, `models-1` (`models.RELEASE`), not from a version's release: a model doesn't change with
luamemo, so its URL stays the same. Each asset is named `<name>-<revision, 7 hex>-<file>`, and the
SHA-256 every install checks comes with the rock, from `models.lua` — never from the download. It
is published once per model listed, by the owner:

1. Download the model's files from its source at the listed revision (`source`, `revision` in
   `models.lua`) into a folder of their own, and check them before anything else (provenance,
   a scan).
2. Stage the assets — every file is checked against `models.lua` first, and the model's notice is
   written beside them for the release's text:
   ```bash
   luajit eval/release/model_assets.lua potion-base-8M ~/models/nn/potion-base-8M /tmp/model-assets
   ```
   A copy luamemo makes (potion-base-8M-f16, potion-base-8M-q8) is made from the checked source folder first, then
   staged the same way — `static_copy.lua` checks the source against the listing and prints each file's SHA-256,
   which must be the ones `models.lua` lists (it makes the same bytes every time):
   ```bash
   luajit eval/release/static_copy.lua potion-base-8M f16 ~/models/nn/potion-base-8M /tmp/potion-base-8M-f16
   luajit eval/release/model_assets.lua potion-base-8M-f16 /tmp/potion-base-8M-f16 /tmp/model-assets
   luajit eval/release/static_copy.lua potion-base-8M q8 ~/models/nn/potion-base-8M /tmp/potion-base-8M-q8
   luajit eval/release/model_assets.lua potion-base-8M-q8 /tmp/potion-base-8M-q8 /tmp/model-assets
   ```
   gemma-4-E2B is made from a folder holding Google's `model.safetensors`, `config.json`, `tokenizer.json` and
   `generation_config.json` (about half a minute, the same bytes every time), and its `LICENSE` is
   https://www.apache.org/licenses/LICENSE-2.0.txt:
   ```bash
   mkdir /tmp/gemma-4-E2B
   luajit eval/nn/gemma4_convert.lua ~/models/gemma-4-E2B-mobile /tmp/gemma-4-E2B/model.safetensors
   curl -fsS -o /tmp/gemma-4-E2B/LICENSE https://www.apache.org/licenses/LICENSE-2.0.txt
   luajit eval/release/model_assets.lua gemma-4-E2B /tmp/gemma-4-E2B /tmp/model-assets
   ```
   GitHub takes files under 2 GiB (this one is 1.9); another conversion of the same revision needs another name in
   `models.lua`, because an asset's name carries only the source's revision.
3. Publish with the `gh` commands it prints: `gh release create models-1 …` the first time,
   `gh release upload models-1 …` for a model added later. Then, on a clean machine,
   `memo model install NAME` for each model published (without a name it installs only the static
   model picked for that machine).

Adding a model is a change to `models.lua` (name, kind, a static model's dimensions, source,
revision, licence, notice, each file's size and SHA-256) and to its tests. A model under the Gemma
Terms of Use is never mirrored (Gemma 4 is not: it is under the Apache License 2.0).
