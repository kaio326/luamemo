-- luamemo.native.prebuilt_sums — the SHA-256 of each archive this release holds ready-built (luamemo.native.prebuilt).
-- Empty in a checkout: the release workflow writes the release's checksums here (eval/release/write_bundles.lua), in the
-- commit its tag points to, so a rock carries exactly its own.
--   { version = "<version>",
--     gguf   = { ["<os>-<arch>"] = { sha256 = "<hex>", asset = "luamemo-gguf-<version>-<os>-<arch>.tar.gz" } },
--     nnkern = { ["<os>-<arch>"] = { sha256 = "<hex>", asset = "luamemo-nnkern-<version>-<os>-<arch>.tar.gz" } } }
-- Used only when `version` is luamemo.VERSION.
return {}
