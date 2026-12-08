import tempfile

from rlm_tools.sandbox import Sandbox


def test_execute_simple_code():
    sandbox = Sandbox(base_path="/tmp", max_output_chars=10_000)
    result = sandbox.execute("x = 2 + 2\nprint(x)")
    assert result.stdout.strip() == "4"
    assert result.error is None


def test_variables_persist_between_executions():
    sandbox = Sandbox(base_path="/tmp", max_output_chars=10_000)
    sandbox.execute("my_var = 42")
    result = sandbox.execute("print(my_var)")
    assert result.stdout.strip() == "42"


def test_output_truncated():
    sandbox = Sandbox(base_path="/tmp", max_output_chars=50)
    result = sandbox.execute("print('a' * 200)")
    assert "... [output truncated]" in result.stdout
    assert "(50/201 chars, 1/1 lines)" in result.stdout
    assert len(result.stdout) <= 140


def test_truncated_stdout_saved_in_last_stdout_for_paging(tmp_path):
    sandbox = Sandbox(base_path=str(tmp_path), max_output_chars=50)
    try:
        payload = "".join(f"{i % 10}" for i in range(150))
        first = sandbox.execute(f"print({payload!r})")
        assert "... [output truncated] (50/151 chars, 1/1 lines)" in first.stdout
        assert "_last_stdout" in first.stdout
        assert "_last_stdout" not in sandbox.list_variables()

        page1 = sandbox.execute("print(_last_stdout[50:90])")
        assert page1.error is None
        assert page1.stdout == payload[50:90] + "\n"

        # Non-truncated paging call must not overwrite _last_stdout.
        page2 = sandbox.execute("print(_last_stdout[90:130])")
        assert page2.error is None
        assert page2.stdout == payload[90:130] + "\n"

        page3 = sandbox.execute("print(_last_stdout[130:150])")
        assert page3.error is None
        assert page3.stdout == payload[130:150] + "\n"
    finally:
        sandbox.close()


def test_page_output_builtin_pages_truncated_stdout(tmp_path):
    sandbox = Sandbox(base_path=str(tmp_path), max_output_chars=600)
    try:
        payload = "".join(f"{i % 10}" for i in range(780))
        first = sandbox.execute(f"print({payload!r})")
        assert "page_output()" in first.stdout
        assert "page_output" not in sandbox.list_variables()

        p1 = sandbox.execute("print(page_output())")
        assert p1.error is None
        assert payload[600:700] in p1.stdout
        assert "chars remaining" in p1.stdout

        p2 = sandbox.execute("print(page_output())")
        assert p2.error is None
        assert payload[700:780] in p2.stdout
        assert "end of _last_stdout" in p2.stdout

        # Explicit offset paging works without error
        p_off = sandbox.execute("print(page_output(offset=10, limit=25))")
        assert p_off.error is None
        assert payload[10:35] in p_off.stdout
    finally:
        sandbox.close()


def test_blocked_imports():
    sandbox = Sandbox(base_path="/tmp", max_output_chars=10_000)
    result = sandbox.execute("import subprocess")
    assert result.error is not None


def test_no_write_access():
    sandbox = Sandbox(base_path="/tmp", max_output_chars=10_000)
    result = sandbox.execute("open('/tmp/evil.txt', 'w').write('hack')")
    assert result.error is not None


def test_list_variables():
    sandbox = Sandbox(base_path="/tmp", max_output_chars=10_000)
    sandbox.execute("foo = 1\nbar = 'hello'")
    variables = sandbox.list_variables()
    assert "foo" in variables
    assert "bar" in variables


def test_helper_globals_are_not_visible_to_user_code(tmp_path):
    sandbox = Sandbox(base_path=str(tmp_path), max_output_chars=10_000)
    result = sandbox.execute("print(hasattr(read_file, '__globals__'))")
    assert result.stdout.strip() == "False"
    assert result.error is None


def test_helper_globals_cannot_escape_sandbox(tmp_path):
    target = tmp_path / "allowed.txt"
    target.write_text("allowed")

    sandbox = Sandbox(base_path=str(tmp_path), max_output_chars=10_000)
    result = sandbox.execute(
        "print(read_file.__globals__['pathlib'].Path('/etc/hosts').read_text())"
    )
    assert result.error is not None


def test_read_file_globals_escape_is_blocked():
    with tempfile.TemporaryDirectory() as tmpdir:
        sandbox = Sandbox(base_path=tmpdir, max_output_chars=10_000)
        result = sandbox.execute(
            "print(read_file.__globals__['pathlib'].Path('/etc/hosts').read_text())"
        )

        assert result.error is not None
        assert "AttributeError" in result.error or "PermissionError" in result.error


def test_object_cannot_expose_helper_proxy_internals(tmp_path):
    sandbox = Sandbox(base_path=str(tmp_path), max_output_chars=10_000)
    result = sandbox.execute("object.__getattribute__(read_file, '_conn')")
    assert result.error is not None


def test_object_cannot_expose_finalize_callback_internals(tmp_path):
    sandbox = Sandbox(base_path=str(tmp_path), max_output_chars=10_000)
    result = sandbox.execute("object.__getattribute__(rlm_finalize, '_callback')")
    assert result.error is not None


def test_mro_recovery_cannot_expose_helper_proxy_internals(tmp_path):
    sandbox = Sandbox(base_path=str(tmp_path), max_output_chars=10_000)
    result = sandbox.execute(
        "(()).__class__.__mro__[1].__getattribute__(read_file, '_conn')"
    )
    assert result.error is not None


def test_mro_recovery_cannot_expose_finalize_callback_internals(tmp_path):
    sandbox = Sandbox(base_path=str(tmp_path), max_output_chars=10_000)
    result = sandbox.execute(
        "(()).__class__.__mro__[1].__getattribute__(rlm_finalize, '_callback')"
    )
    assert result.error is not None


def test_preimported_modules_and_safe_type_and_dunder_name(tmp_path):
    sandbox = Sandbox(base_path=str(tmp_path), max_output_chars=10_000)
    try:
        res = sandbox.execute(
            "class Box:\n"
            "    pass\n"
            "def fn():\n"
            "    pass\n"
            "m = re.match(r'(\\d+)', '123abc')\n"
            "d = collections.Counter(['a', 'a', 'b'])\n"
            "print(m.group(1), json.dumps({'c': d['a']}), math.floor(3.7))\n"
            "print(type({}) is dict, type([1]).__name__, type(None).__name__)\n"
            "print(type(Box()).__name__, Box.__name__, fn.__name__)\n"
            "print(read_file.__name__, rlm_finalize.__name__)\n"
        )
        assert res.error is None
        lines = res.stdout.strip().splitlines()
        assert lines[0] == '123 {"c": 2} 3'
        assert lines[1] == "True list NoneType"
        assert lines[2] == "Box Box fn"
        assert lines[3] == "read_file rlm_finalize"
        # Pre-imported modules do not clutter user variable list.
        vars_list = sandbox.list_variables()
        for mod in ("re", "json", "collections", "math"):
            assert mod not in vars_list
    finally:
        sandbox.close()


def test_stale_executable_and_missing_entry_fallback(tmp_path, monkeypatch):
    import sys
    from pathlib import Path
    from rlm_tools import sandbox as sandbox_mod

    monkeypatch.setattr(sys, "executable", "/nonexistent/uv/archive-v0/deadbeef/bin/python")
    # Also test missing _worker_entry.py snapshot fallback by pointing __file__ to a temp path.
    monkeypatch.setattr(sandbox_mod, "__file__", str(tmp_path / "missing" / "sandbox.py"))

    sb = Sandbox(base_path=str(tmp_path), max_output_chars=10_000)
    try:
        res = sb.execute("print(re.sub('a', 'b', 'cat'))")
        assert res.error is None
        assert res.stdout.strip() == "cbt"
        assert sb._worker_temp_dir is not None
        temp_dir_path = Path(sb._worker_temp_dir.name)
        assert temp_dir_path.is_dir()
    finally:
        sb.close()
    assert not temp_dir_path.exists()
