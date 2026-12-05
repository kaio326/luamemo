-- eval/tests/_isolated.lua — every test file runs only through eval/tests/run.lua (plan Phase 16.2).
--
-- The runner gives each file a database of its own, a temporary HOME and XDG directories, an empty MEMO_PROJECT and no
-- inherited MEMO_* variable. A file run on its own has none of that: it reads the checkout's .luamemorc — which
-- outranks an environment MEMO_DB — and the real data directory, and writes into the person's own memory database.
-- (On 2026-12-01 test_session_brief, run directly, wrote rows under scope repo:test_sb into the real database and
-- set off its maintenance.) Required first thing by eval/tests/_harness.lua and by every test file that does not
-- use it; eval/tests/test_runner.lua checks both.
if os.getenv("LUAMEMO_TEST_RUNNER") ~= "1" then
    io.stderr:write("this test file runs only through the test runner — luajit eval/tests/run.lua --only NAME:\n"
        .. "on its own it would read this project's .luamemorc and your real data directory, and write to your memory database\n")
    os.exit(2)
end
return true
