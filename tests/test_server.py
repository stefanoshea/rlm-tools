import asyncio
import json
import os
import tempfile
import threading
from unittest.mock import MagicMock, patch

import pytest

from rlm_tools.server import _rlm_start, _rlm_execute, _rlm_end


def test_full_rlm_flow():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "example.py"), "w") as f:
            f.write("def hello():\n    return 'world'\n\ndef foo():\n    return 'bar'\n")

        start_result = _rlm_start(path=tmpdir, query="find all functions")
        result_data = json.loads(start_result)
        session_id = result_data["session_id"]
        assert session_id is not None
        assert "metadata" in result_data

        exec_result = _rlm_execute(
            session_id=session_id,
            code="files = glob_files('**/*.py')\nprint(f'Found {len(files)} Python files')"
        )
        exec_data = json.loads(exec_result)
        assert "Found 1 Python files" in exec_data["stdout"]

        exec_result2 = _rlm_execute(
            session_id=session_id,
            code="print(files)"
        )
        exec_data2 = json.loads(exec_result2)
        assert "example.py" in exec_data2["stdout"]

        end_result = _rlm_end(session_id=session_id)
        end_data = json.loads(end_result)
        assert end_data["success"] is True


def test_invalid_session():
    result = _rlm_execute(session_id="nonexistent", code="print('hi')")
    data = json.loads(result)
    assert "error" in data


def test_invalid_directory():
    result = _rlm_start(path="/nonexistent/path", query="test")
    data = json.loads(result)
    assert "error" in data


def test_server_shutdown_releases_open_sessions(tmp_path, monkeypatch):
    from rlm_tools import server
    from rlm_tools.session import SessionManager

    monkeypatch.setattr(server, "session_manager", SessionManager())
    monkeypatch.setattr(server, "_sandboxes", {})
    monkeypatch.setattr(server.mcp, "run", lambda transport: None)
    started = json.loads(server._rlm_start(str(tmp_path), "open session"))
    session_id = started["session_id"]
    worker = server._sandboxes[session_id]._process
    server.main()
    assert worker.poll() is not None
    assert server.session_manager.get(session_id) is None
    assert not server._sandboxes


@pytest.mark.asyncio
async def test_mcp_sessions_progress_independently_and_serialize_calls(tmp_path, monkeypatch):
    from rlm_tools import server

    limiter = server.to_thread.current_default_thread_limiter()
    monkeypatch.setattr(limiter, "total_tokens", 2)
    first_id = (await server.rlm_start(str(tmp_path), "first", max_execute_calls=2))["session_id"]
    other_id = (await server.rlm_start(str(tmp_path), "other"))["session_id"]
    entered = threading.Event()
    resume = threading.Event()

    def pause():
        entered.set()
        return resume.wait(timeout=5)

    server._sandboxes[first_id].register_tool("pause", pause)
    first = asyncio.create_task(server.rlm_execute(first_id, "pause()\nx = 41", "usage"))
    queued = None
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        queued = asyncio.create_task(server.rlm_execute(first_id, "print(x + 1)", "usage"))
        other = await asyncio.wait_for(server.rlm_execute(other_id, "print('other session')"), timeout=3)
        assert other["stdout"] == "other session\n"
        assert not first.done()
        assert not queued.done()

        resume.set()
        first_result, queued_result = await asyncio.gather(first, queued)
        assert first_result["usage"]["execute_calls_used"] == 1
        assert queued_result["usage"]["execute_calls_used"] == 2
        assert queued_result["stdout"] == "42\n"
        over_budget = await server.rlm_execute(first_id, "print(x)")
        assert "Execution call limit exceeded" in over_budget["error"]
    finally:
        resume.set()
        tasks = [first] if queued is None else [first, queued]
        await asyncio.gather(*tasks, return_exceptions=True)
        await asyncio.gather(server.rlm_end(first_id), server.rlm_end(other_id))


@pytest.mark.asyncio
async def test_mcp_start_preserves_positional_timeout_and_metadata(tmp_path):
    from rlm_tools import server

    result = await server.rlm_start(str(tmp_path), "test", 15_000, 50, 50, 1, True, True)
    try:
        assert result["limits"]["execution_timeout_seconds"] == 1
        assert "strategy" in result
        assert result["metadata"]["total_files"] == 0
    finally:
        await server.rlm_end(result["session_id"])


def test_worker_start_failure_releases_session_slot(tmp_path, monkeypatch):
    from rlm_tools import server
    from rlm_tools.session import SessionManager

    monkeypatch.setattr(server, "session_manager", SessionManager(max_sessions=1))
    with patch("rlm_tools.server.Sandbox", side_effect=RuntimeError("worker failed")):
        failed = json.loads(server._rlm_start(str(tmp_path), "test"))
    assert "worker failed" in failed["error"]

    started = json.loads(server._rlm_start(str(tmp_path), "try again"))
    server._rlm_end(started["session_id"])


def test_flat_query_retries_respect_session_budget(external_test_roots, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = MagicMock()
    client.messages.create.side_effect = ConnectionError("provider unavailable")

    with patch("rlm_tools.llm_bridge.get_client", return_value=client), \
            patch("rlm_tools.llm_bridge.time.sleep"):
        started = json.loads(_rlm_start(str(tmp_path), "test", max_llm_calls=1))
        session_id = started["session_id"]
        try:
            result = json.loads(_rlm_execute(
                session_id, "print(llm_query('question'))", detail_level="usage"
            ))
        finally:
            _rlm_end(session_id)

    assert "LLM call limit exceeded" in result["error"]
    assert result["usage"]["llm_calls_used"] == 1
    client.messages.create.assert_called_once()


def test_tool_install_failure_closes_the_worker(external_test_roots, tmp_path):
    from rlm_tools import server

    with patch.object(server, "Sandbox") as make_sandbox, \
            patch.object(server, "_install_session_llm_tools", side_effect=RuntimeError("tool registration failed")):
        failed = json.loads(server._rlm_start(str(tmp_path), "test"))

    assert "tool registration failed" in failed["error"]
    make_sandbox.return_value.close.assert_called_once()


def test_metadata_includes_file_types():
    with tempfile.TemporaryDirectory() as tmpdir:
        open(os.path.join(tmpdir, "a.py"), "w").close()
        open(os.path.join(tmpdir, "b.py"), "w").close()
        open(os.path.join(tmpdir, "c.txt"), "w").close()

        result = _rlm_start(path=tmpdir, query="test")
        data = json.loads(result)
        assert data["metadata"] == {}

        _rlm_end(data["session_id"])


def test_metadata_includes_file_types_when_enabled():
    with tempfile.TemporaryDirectory() as tmpdir:
        open(os.path.join(tmpdir, "a.py"), "w").close()
        open(os.path.join(tmpdir, "b.py"), "w").close()
        open(os.path.join(tmpdir, "c.txt"), "w").close()

        result = _rlm_start(path=tmpdir, query="test", include_metadata=True)
        data = json.loads(result)
        assert data["metadata"]["total_files"] == 3
        assert ".py" in data["metadata"]["file_types"]

        _rlm_end(data["session_id"])


def test_metadata_counts_regular_files_and_skips_binary_lines(tmp_path):
    from rlm_tools.server import _scan_metadata

    (tmp_path / "notes.txt").write_text("first\nsecond\n")
    (tmp_path / "image.PNG").write_bytes(b"image\ndata\n")
    (tmp_path / "missing.txt").symlink_to(tmp_path / "removed.txt")

    metadata = _scan_metadata(str(tmp_path))

    assert metadata["total_files"] == 2
    assert metadata["total_lines"] == 2
    assert metadata["file_types"] == {".txt": 1, ".PNG": 1}


def test_read_file_in_sandbox():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "data.txt"), "w") as f:
            f.write("important data")

        result = _rlm_start(path=tmpdir, query="read file")
        data = json.loads(result)
        session_id = data["session_id"]

        exec_result = _rlm_execute(
            session_id=session_id,
            code="content = read_file('data.txt')\nprint(content)"
        )
        exec_data = json.loads(exec_result)
        assert "important data" in exec_data["stdout"]
        assert exec_data["error"] is None

        _rlm_end(session_id)


def test_grep_in_sandbox():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "code.py"), "w") as f:
            f.write("class MyController:\n    def handle_error(self):\n        pass\n")

        result = _rlm_start(path=tmpdir, query="find controllers")
        data = json.loads(result)
        session_id = data["session_id"]

        exec_result = _rlm_execute(
            session_id=session_id,
            code="results = grep('class.*Controller')\nprint(len(results))"
        )
        exec_data = json.loads(exec_result)
        assert "1" in exec_data["stdout"]

        _rlm_end(session_id)


def test_skip_metadata_scan():
    with tempfile.TemporaryDirectory() as tmpdir:
        open(os.path.join(tmpdir, "a.py"), "w").close()

        result = _rlm_start(path=tmpdir, query="test", include_metadata=False)
        data = json.loads(result)
        assert data["metadata"] == {}
        assert "session_id" in data

        _rlm_end(data["session_id"])


def test_new_helpers_in_sandbox():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "a.txt"), "w") as f:
            f.write("hello from a")
        with open(os.path.join(tmpdir, "b.txt"), "w") as f:
            f.write("hello from b")

        result = _rlm_start(path=tmpdir, query="test helpers")
        data = json.loads(result)
        session_id = data["session_id"]

        exec_result = _rlm_execute(
            session_id=session_id,
            code="result = read_files(['a.txt', 'b.txt'])\nfor k, v in sorted(result.items()):\n    print(f'{k}: {v}')"
        )
        exec_data = json.loads(exec_result)
        assert "a.txt: hello from a" in exec_data["stdout"]
        assert "b.txt: hello from b" in exec_data["stdout"]

        exec_result2 = _rlm_execute(
            session_id=session_id,
            code="print(grep_summary('hello'))"
        )
        exec_data2 = json.loads(exec_result2)
        assert "2 matches" in exec_data2["stdout"]

        exec_result3 = _rlm_execute(
            session_id=session_id,
            code="result = grep_read('hello')\nprint(result['summary'])"
        )
        exec_data3 = json.loads(exec_result3)
        assert "2 matches" in exec_data3["stdout"]

        _rlm_end(session_id)


def test_new_defaults():
    with tempfile.TemporaryDirectory() as tmpdir:
        open(os.path.join(tmpdir, "a.py"), "w").close()

        result = _rlm_start(path=tmpdir, query="test defaults")
        data = json.loads(result)
        assert data["limits"]["max_llm_calls"] == 300
        assert data["limits"]["max_execute_calls"] == 100
        assert data["limits"]["execution_timeout_seconds"] == 30
        assert data["limits"]["max_memory_bytes"] == 64 * 1024 * 1024
        assert data["limits"]["max_scan_bytes"] == 256 * 1024 * 1024
        assert data["limits"]["max_scan_entries"] == 100_000
        assert data["limits"]["max_scan_seconds"] == 15.0

        _rlm_end(data["session_id"])


def test_full_detail_excludes_helper_functions_from_variables():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "a.txt"), "w") as f:
            f.write("hello")

        start = json.loads(_rlm_start(path=tmpdir, query="detail vars"))
        session_id = start["session_id"]

        result = json.loads(
            _rlm_execute(
                session_id=session_id,
                code="x = 123",
                detail_level="full",
            )
        )

        assert "x" in result["variables"]
        assert "read_files" not in result["variables"]
        assert "grep_summary" not in result["variables"]
        assert "grep_read" not in result["variables"]

        _rlm_end(session_id)


def test_usage_includes_memory_bytes():
    with tempfile.TemporaryDirectory() as tmpdir:
        with open(os.path.join(tmpdir, "a.txt"), "w") as f:
            f.write("hello")

        start = json.loads(_rlm_start(path=tmpdir, query="memory usage"))
        session_id = start["session_id"]
        result = json.loads(
            _rlm_execute(
                session_id=session_id,
                code="print(read_file('a.txt'))",
                detail_level="usage",
            )
        )

        assert result["usage"]["memory_bytes_used"] > 0
        _rlm_end(session_id)


def test_memory_limit_evicts_largest_variable_and_keeps_session_alive():
    with tempfile.TemporaryDirectory() as tmpdir:
        start = json.loads(
            _rlm_start(
                path=tmpdir,
                query="memory limit",
                max_memory_bytes=1024,
            )
        )
        session_id = start["session_id"]
        try:
            _rlm_execute(session_id, "keep = 'ok'")
            result = json.loads(
                _rlm_execute(
                    session_id=session_id,
                    code="blob = 'x' * 50_000\nprint(len(blob))",
                    detail_level="usage",
                )
            )
            assert result["error"] is not None
            assert "memory" in result["error"].lower()
            assert "dropped blob" in result["error"]
            assert result["usage"]["memory_bytes_used"] <= 1024

            follow_up = json.loads(_rlm_execute(session_id, "print(keep)"))
            assert follow_up["error"] is None
            assert follow_up["stdout"] == "ok\n"
        finally:
            _rlm_end(session_id)


def test_recursive_helpers_and_finalize(external_test_roots):
    # rlm_recurse wraps the recursive explorer; rlm_recurse_batched runs that
    # explorer once per prompt via the real batched wrapper (left unpatched).
    with tempfile.TemporaryDirectory() as tmpdir, \
            patch("rlm_tools.server.make_llm_query") as make_query, \
            patch("rlm_tools.server.make_recursive_query") as make_recursive:
        os.environ["ANTHROPIC_API_KEY"] = "test-key"
        make_query.return_value = lambda prompt, context="": f"flat:{prompt}:{context}"
        make_recursive.return_value = lambda prompt, context="": f"answer:{prompt}:{context}"

        start = json.loads(_rlm_start(path=tmpdir, query="recursive helpers"))
        session_id = start["session_id"]
        try:
            result = json.loads(
                _rlm_execute(
                    session_id=session_id,
                    code=(
                        "snippet = 'class DashboardReducer: pass'\n"
                        "response = rlm_recurse('What type is this?', snippet)\n"
                        "batched = rlm_recurse_batched(['one', 'two'], snippet)\n"
                        "rlm_finalize(response)\n"
                        "print(response)\n"
                        "print(','.join(batched))"
                    ),
                )
            )
            assert result["error"] is None
            assert result["final"] == {"final": "answer:What type is this?:class DashboardReducer: pass"}
            assert "answer:one:class DashboardReducer: pass" in result["stdout"]
            assert "answer:two:class DashboardReducer: pass" in result["stdout"]
        finally:
            _rlm_end(session_id)
            os.environ.pop("ANTHROPIC_API_KEY", None)


def test_the_gate_can_be_enabled_with_a_typesafe_key(tmp_path, monkeypatch):
    """The gate is server-side only: it must never appear in the sandbox surface."""
    import rlm_tools.server as server_module

    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    monkeypatch.setenv("RLM_RECURSE_GATE", "1")
    monkeypatch.setattr(server_module, "make_scorer", lambda **kwargs: (lambda items, q: []))

    gate = server_module._make_recurse_gate(session=None, reserve=lambda count: None)
    assert gate is not None

    response = json.loads(server_module._rlm_start(str(tmp_path), "query"))
    functions = " ".join(response["available_functions"])
    for removed in ("rank(", "keep(", "judge(", "classify("):
        assert removed not in functions
    server_module._rlm_end(response["session_id"])


def test_no_gate_without_a_typesafe_key(tmp_path, monkeypatch):
    import rlm_tools.server as server_module

    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)

    assert server_module._make_recurse_gate(session=None) is None


def test_the_gate_can_be_switched_off(tmp_path, monkeypatch):
    import rlm_tools.server as server_module

    monkeypatch.setenv("TYPESAFE_API_KEY", "test-key")
    monkeypatch.setenv("RLM_RECURSE_GATE", "0")

    assert server_module._make_recurse_gate(session=None) is None


def test_start_scans_metadata_for_authorized_symlinked_root(tmp_path):
    real_root = tmp_path / "real"
    real_root.mkdir()
    (real_root / "main.py").write_text("print('hi')\n")
    symlink_root = tmp_path / "link_root"
    symlink_root.symlink_to(real_root)

    started = json.loads(_rlm_start(str(symlink_root), "query", include_metadata=True))
    session_id = started["session_id"]
    try:
        metadata = started["metadata"]
        assert metadata["total_files"] == 1
        assert metadata["total_lines"] == 1
        assert metadata["file_types"] == {".py": 1}
    finally:
        _rlm_end(session_id)


def test_start_guidance_omits_unavailable_model_helpers(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    data = json.loads(_rlm_start(str(tmp_path), "query", include_guidance=True))
    try:
        assert "rlm_finalize" in data["strategy"]
        assert "rlm_recurse" not in data["strategy"]
        assert "llm_query" not in data["strategy"]
    finally:
        _rlm_end(data["session_id"])


def test_start_includes_allowed_imports_and_supports_code_and_end_session(tmp_path):
    (tmp_path / "data.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")

    # Initial code on rlm_start keeps the session open and returns stdout/allowed_imports.
    started_with_error = json.loads(_rlm_start(
        path=str(tmp_path),
        query="bad import",
        code="import os\nprint(1)",
    ))
    sid_err = started_with_error["session_id"]
    try:
        assert "not allowed" in started_with_error["error"]
        assert "json" in started_with_error["allowed_imports"]
        assert "os" not in started_with_error["allowed_imports"]

        recovered = json.loads(_rlm_execute(
            sid_err,
            "print(read_file('data.txt').splitlines()[0])",
            end_session=True,
        ))
        assert recovered["error"] is None
        assert recovered["stdout"] == "alpha\n"
        assert recovered["session_ended"] is True
        assert "not found or expired" in json.loads(_rlm_execute(sid_err, "print(1)"))["error"]
    finally:
        _rlm_end(sid_err)

    # Start with initial code preserves variables across rlm_execute and supports finalize + end_session=True.
    multi = json.loads(_rlm_start(
        path=str(tmp_path),
        query="keep state",
        code="items = read_file('data.txt').splitlines()\nprint('loaded')\nrlm_finalize(len(items))",
    ))
    sid = multi["session_id"]
    try:
        assert multi["error"] is None
        assert multi["stdout"] == "loaded\n"
        assert multi["final"] == {"final": 3}
        assert "re" in multi["allowed_imports"]
        assert "session_ended" not in multi

        mid = json.loads(_rlm_execute(sid, "print(items[1])"))
        assert mid == {"stdout": "beta\n", "error": None}
        assert "session_ended" not in mid

        err_end = json.loads(_rlm_execute(sid, "open('data.txt')", end_session=True))
        assert err_end["session_ended"] is False
        assert err_end["error"] is not None

        done = json.loads(_rlm_execute(sid, "print(items[2])", end_session=True))
        assert done["stdout"] == "gamma\n"
        assert done["error"] is None
        assert done["session_ended"] is True
        assert done["usage"]["execute_calls_used"] == 4
        assert "not found" in json.loads(_rlm_execute(sid, "print(1)"))["error"]
    finally:
        _rlm_end(sid)


def test_gemini_external_session_installs_llm_tools_and_gate(external_test_roots, tmp_path, monkeypatch):
    import rlm_tools.server as server_module

    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("RLM_RECURSE_GATE", "1")
    with patch.object(server_module, "make_scorer", return_value=lambda items, q: [0.9] * len(items)) as make_scorer_mock, \
            patch.object(server_module, "make_llm_query", return_value=lambda prompt, context="": f"gemini:{prompt}") as make_query_mock, \
            patch.object(server_module, "make_recursive_query", return_value=lambda prompt, context="": f"rec:{prompt}") as make_rec_mock:
        started = json.loads(server_module._rlm_start(str(tmp_path), "gemini external"))
        sid = started["session_id"]
        try:
            assert "llm_query(prompt, context='')" in started["available_functions"]
            assert "rlm_recurse(prompt, context='')" in started["available_functions"]
            make_scorer_mock.assert_called_once()
            make_query_mock.assert_called_once()
            assert make_rec_mock.call_args.kwargs["gate"] is not None
        finally:
            server_module._rlm_end(sid)


@pytest.mark.parametrize(
    ("env_key", "env_val"),
    [
        ("OPENAI_API_KEY", "test-openai-key"),
        ("OPENAI_BASE_URL", "http://localhost:11434/v1"),
    ],
)
def test_openai_compat_external_session_installs_llm_tools(external_test_roots, tmp_path, monkeypatch, env_key, env_val):
    import rlm_tools.server as server_module

    monkeypatch.setenv(env_key, env_val)
    with patch.object(server_module, "make_llm_query", return_value=lambda prompt, context="": f"oa:{prompt}") as make_query_mock, \
            patch.object(server_module, "make_recursive_query", return_value=lambda prompt, context="": f"rec:{prompt}") as make_rec_mock:
        started = json.loads(server_module._rlm_start(str(tmp_path), "openai compat external"))
        sid = started["session_id"]
        try:
            assert "llm_query(prompt, context='')" in started["available_functions"]
            assert "rlm_recurse(prompt, context='')" in started["available_functions"]
            make_query_mock.assert_called_once()
            make_rec_mock.assert_called_once()
        finally:
            server_module._rlm_end(sid)


def test_ast_helpers_and_return_shapes_exposed_in_server(tmp_path):
    (tmp_path / "mod.py").write_text(
        "class Widget:\n"
        "    def build(self):\n"
        "        self.items: list[str] = []\n"
        "        return self.items\n"
    )
    started = json.loads(_rlm_start(str(tmp_path), "ast helpers"))
    sid = started["session_id"]
    try:
        funcs = " ".join(started["available_functions"])
        assert "enclosing(path, line)" in funcs
        assert "find_assignments(path, target)" in funcs

        res = json.loads(_rlm_execute(
            sid,
            "import json\n"
            "e = enclosing('mod.py', 4)\n"
            "a = find_assignments('mod.py', 'self.items')\n"
            "print(json.dumps({'q': e['qualified'], 'a': a[0]['kind']}))",
            detail_level="full",
        ))
        assert res["error"] is None
        assert json.loads(res["stdout"]) == {"q": "Widget.build", "a": "ann_assign"}
        assert "enclosing" not in res["variables"]
        assert "find_assignments" not in res["variables"]
    finally:
        _rlm_end(sid)


def test_lru_eviction_closes_evicted_sandbox_immediately(tmp_path, monkeypatch):
    from rlm_tools import server
    from rlm_tools.session import SessionManager

    mgr = SessionManager(max_sessions=2, timeout_minutes=10, idle_evict_seconds=60.0)
    monkeypatch.setattr(server, "session_manager", mgr)
    monkeypatch.setattr(server, "_sandboxes", {})

    s1 = json.loads(server._rlm_start(str(tmp_path), "one"))["session_id"]
    s2 = json.loads(server._rlm_start(str(tmp_path), "two"))["session_id"]
    worker1 = server._sandboxes[s1]._process
    mgr.get(s1).last_used -= 120

    s3 = json.loads(server._rlm_start(str(tmp_path), "three"))["session_id"]
    try:
        assert s1 not in server._sandboxes
        assert worker1.poll() is not None
        assert s2 in server._sandboxes
        assert s3 in server._sandboxes
    finally:
        server._rlm_end(s2)
        server._rlm_end(s3)


def test_dynamic_execution_timeout_defaults(external_test_roots, tmp_path, monkeypatch):
    import rlm_tools.server as server_module
    import rlm_tools.llm_bridge as llm_bridge

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.delenv("RLM_EXECUTION_TIMEOUT_SECONDS", raising=False)
    api_start = json.loads(server_module._rlm_start(str(tmp_path), "api timeout"))
    try:
        assert api_start["limits"]["execution_timeout_seconds"] == 60
    finally:
        server_module._rlm_end(api_start["session_id"])

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("RLM_SUB_PROVIDER", "claude-cli")
    monkeypatch.setattr(llm_bridge.shutil, "which", lambda name: "/usr/bin/claude")
    monkeypatch.setattr(llm_bridge, "get_client", lambda *a, **kw: llm_bridge._ClaudeCLIClient())
    cli_start = json.loads(server_module._rlm_start(str(tmp_path), "cli timeout"))
    try:
        assert cli_start["limits"]["execution_timeout_seconds"] == 300
    finally:
        server_module._rlm_end(cli_start["session_id"])


def test_cleanup_expired_resources_isolates_close_errors_and_unpins_new_session(tmp_path, monkeypatch):
    from rlm_tools import server
    from rlm_tools.session import SessionManager

    mgr = SessionManager(max_sessions=2, timeout_minutes=10, idle_evict_seconds=60.0)
    monkeypatch.setattr(server, "session_manager", mgr)
    monkeypatch.setattr(server, "_sandboxes", {})

    s1 = json.loads(server._rlm_start(str(tmp_path), "one"))["session_id"]
    s2 = json.loads(server._rlm_start(str(tmp_path), "two"))["session_id"]
    mgr.get(s1).last_used -= 120

    # Make s1's sandbox.close() raise; s3 must still start cleanly and not stay pinned.
    real_close = server._sandboxes[s1].close

    def flaky_close():
        real_close()
        raise RuntimeError("boom on close")

    monkeypatch.setattr(server._sandboxes[s1], "close", flaky_close)

    s3 = json.loads(server._rlm_start(str(tmp_path), "three"))["session_id"]
    try:
        assert s1 not in server._sandboxes
        assert mgr.get(s3)._active_operations == 0
    finally:
        server._rlm_end(s2)
        server._rlm_end(s3)


def test_grep_read_signature_policy_block_and_skill_docs_stay_in_sync(tmp_path):
    from pathlib import Path
    from rlm_tools import setup_cli

    started = json.loads(_rlm_start(str(tmp_path), "signatures"))
    try:
        funcs = " ".join(started["available_functions"])
        assert "max_matches=None, max_bytes_read=None" in funcs
    finally:
        _rlm_end(started["session_id"])

    policy = setup_cli.render_policy_block()
    assert "`outline`" in policy
    assert "`enclosing`" in policy
    assert "`find_assignments`" in policy

    repo_root = Path(__file__).resolve().parent.parent
    skill_a = (repo_root / "skills" / "rlm-explore" / "SKILL.md").read_bytes()
    skill_b = (repo_root / "plugins" / "rlm-tools" / "skills" / "rlm-explore" / "SKILL.md").read_bytes()
    assert skill_a == skill_b


def test_rlm_end_returns_usage_and_budget_warning_and_outline_in_sandbox(external_test_roots, tmp_path, monkeypatch):
    import rlm_tools.llm_bridge as llm_bridge
    import rlm_tools.server as server_module

    monkeypatch.setenv("RLM_SUB_PROVIDER", "claude-cli")
    monkeypatch.setattr(llm_bridge.shutil, "which", lambda name: "/usr/bin/claude")
    monkeypatch.setattr(llm_bridge, "get_client", lambda *a, **kw: llm_bridge._ClaudeCLIClient())
    cli_reply = json.dumps({
        "type": "result",
        "subtype": "success",
        "is_error": False,
        "result": "ok",
        "usage": {"input_tokens": 10, "output_tokens": 5},
        "total_cost_usd": 0.001,
    })
    monkeypatch.setattr(llm_bridge.subprocess, "run", lambda cmd, **kw: type("P", (), {
        "stdout": cli_reply, "stderr": "", "returncode": 0
    })())

    (tmp_path / "mod.py").write_text(
        "class Svc:\n"
        "    flag: bool = True\n"
        "    def run(\n"
        "        self,\n"
        "        x: int,\n"
        "    ) -> int:\n"
        "        return x\n"
    )
    started = json.loads(server_module._rlm_start(str(tmp_path), "outline & end usage", max_execute_calls=2))
    sid = started["session_id"]
    try:
        funcs = " ".join(started["available_functions"])
        assert "outline(path, parent=None)" in funcs
        assert "start_line=None, end_line=None, numbered=False" in funcs
        assert "explicit max_matches caps count without error" in funcs

        out1 = json.loads(server_module._rlm_execute(
            sid,
            "import json\n"
            "o = outline('mod.py')\n"
            "s = read_file('mod.py', start_line=3, end_line=7)\n"
            "q = llm_query('hi')\n"
            "print(json.dumps({'methods': len(o['classes'][0]['methods']), 'slice_lines': len(s.splitlines())}))",
            detail_level="full",
        ))
        assert out1["error"] is None
        assert json.loads(out1["stdout"]) == {"methods": 1, "slice_lines": 5}
        assert "outline" not in out1["variables"]
        assert out1["budget_warning"] == "1 execute calls remaining"
    finally:
        ended = json.loads(server_module._rlm_end(sid))

    assert ended["success"] is True
    assert ended["usage"]["execute_calls_used"] == 1
    assert ended["usage"]["sub_llm_usage"]["total_cost_usd"] == pytest.approx(0.001)


def test_rlm_recurse_batched_preflight_budget_check_and_llm_budget_note(external_test_roots, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = MagicMock()

    with patch("rlm_tools.llm_bridge.get_client", return_value=client):
        started = json.loads(_rlm_start(str(tmp_path), "batch budget", max_llm_calls=10))
        sid = started["session_id"]
        try:
            assert "4×N" in started["llm_budget_note"]
            assert "max_llm_calls" in started["llm_budget_note"]

            res = json.loads(_rlm_execute(
                sid,
                "rlm_recurse_batched(['p1', 'p2', 'p3', 'p4'])",
                detail_level="usage",
            ))
            assert res["error"] is not None
            assert "LLM call budget too small" in res["error"]
            assert "max_llm_calls >= 16" in res["error"]
            assert res["usage"]["llm_calls_used"] == 0
            assert res["usage"]["llm_calls_remaining"] == 10
            client.messages.create.assert_not_called()
        finally:
            _rlm_end(sid)


def test_llm_call_budget_warning(external_test_roots, tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    client = MagicMock()
    client.messages.create.return_value = MagicMock(
        content=[MagicMock(type="text", text="ok")],
        usage=MagicMock(input_tokens=5, output_tokens=2),
    )

    with patch("rlm_tools.llm_bridge.get_client", return_value=client):
        started = json.loads(_rlm_start(str(tmp_path), "llm warning", max_llm_calls=5))
        sid = started["session_id"]
        try:
            out1 = json.loads(_rlm_execute(
                sid,
                "for _ in range(4):\n    llm_query('hi')\nprint('done')",
                detail_level="usage",
            ))
            assert out1["error"] is None
            assert out1["usage"]["llm_calls_used"] == 4
            assert out1["usage"]["llm_calls_remaining"] == 1
            assert "1 LLM calls remaining (of 5)" in out1["budget_warning"]

            out2 = json.loads(_rlm_execute(sid, "llm_query('last')\nprint('zero')"))
            assert out2["error"] is None
            assert "0 LLM calls remaining (of 5)" in out2["budget_warning"]
        finally:
            _rlm_end(sid)


def test_child_tool_output_budget_exhaustion_surfaced_in_usage_and_warning(external_test_roots, tmp_path, monkeypatch):
    from types import SimpleNamespace

    (tmp_path / "big.py").write_text("x = 1\n" * 50)
    (tmp_path / "small.py").write_text("ok = True\n")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setenv("RLM_CHILD_MAX_TOTAL_TOOL_CHARS", "60")
    monkeypatch.setenv("RLM_CHILD_MAX_TOOL_CHARS", "500")

    def fake_create(**kwargs):
        messages = kwargs["messages"]
        first_msg = messages[0]["content"]
        if len(messages) == 1:
            target = "big.py" if "big.py" in first_msg else "small.py"
            return SimpleNamespace(
                stop_reason="tool_use",
                content=[SimpleNamespace(type="tool_use", id="t1", name="read_file", input={"path": target})],
                usage=SimpleNamespace(input_tokens=10, output_tokens=5),
            )
        final_text = "[]" if "big.py" in first_msg else "clean"
        return SimpleNamespace(
            stop_reason="end_turn",
            content=[SimpleNamespace(type="text", text=final_text)],
            usage=SimpleNamespace(input_tokens=12, output_tokens=4),
        )

    client = MagicMock()
    client.messages.create.side_effect = fake_create

    with patch("rlm_tools.llm_bridge.get_client", return_value=client):
        started = json.loads(_rlm_start(str(tmp_path), "child budget"))
        sid = started["session_id"]
        try:
            out = json.loads(_rlm_execute(
                sid,
                "import json\n"
                "res = rlm_recurse_batched(['inspect big.py', 'inspect small.py'])\n"
                "print(json.dumps(res))",
                detail_level="usage",
            ))
            assert out["error"] is None
            items = json.loads(out["stdout"])
            assert items[0].startswith("[BUDGET_EXHAUSTED]")
            assert items[1] == "clean"
            assert "1 child(ren) hit the tool output budget" in out["budget_warning"]
            assert out["usage"]["child_budget_exhausted"] == 1
        finally:
            ended = json.loads(_rlm_end(sid))

    assert ended["usage"]["child_budget_exhausted"] == 1


def test_rlm_start_lists_other_open_sessions(tmp_path, monkeypatch):
    from rlm_tools import server
    from rlm_tools.session import SessionManager

    monkeypatch.setattr(server, "session_manager", SessionManager())
    monkeypatch.setattr(server, "_sandboxes", {})

    s1 = json.loads(server._rlm_start(str(tmp_path), "first"))
    sid1 = s1["session_id"]
    assert "other_open_sessions" not in s1

    s2 = json.loads(server._rlm_start(str(tmp_path), "second"))
    sid2 = s2["session_id"]
    assert s2["other_open_sessions"] == [sid1]

    server._rlm_end(sid1)
    s3 = json.loads(server._rlm_start(str(tmp_path), "third"))
    sid3 = s3["session_id"]
    try:
        assert s3["other_open_sessions"] == [sid2]
    finally:
        server._rlm_end(sid2)
        server._rlm_end(sid3)


@pytest.mark.asyncio
async def test_mcp_call_tool_returns_single_level_structured_content_and_tolerant_session_id(tmp_path):
    from rlm_tools import server

    content, structured = await server.mcp.call_tool(
        "rlm_start", {"path": str(tmp_path), "query": "structured check"}
    )
    assert "result" not in structured
    sid = structured["session_id"]
    assert isinstance(sid, str) and sid
    assert "limits" in structured
    assert "available_functions" in structured
    assert json.loads(content[0].text)["session_id"] == sid

    try:
        exec_content, exec_structured = await server.mcp.call_tool(
            "rlm_execute", {"session_id": sid, "code": "print('ok')"}
        )
        assert "result" not in exec_structured
        assert exec_structured == {"stdout": "ok\n", "error": None}
        assert json.loads(exec_content[0].text) == {"stdout": "ok\n", "error": None}

        # Missing session_id returns actionable error instead of Pydantic validation error.
        _, missing_structured = await server.mcp.call_tool(
            "rlm_execute", {"code": "print(1)"}
        )
        assert "rlm_start" in missing_structured["error"]
        assert "session_id" in missing_structured["error"]

        _, missing_end = await server.mcp.call_tool("rlm_end", {})
        assert "rlm_start" in missing_end["error"]

        # Integer session_id is coerced to str without validation error.
        _, int_structured = await server.mcp.call_tool(
            "rlm_execute", {"session_id": 12345, "code": "print(1)"}
        )
        assert "Session '12345' not found" in int_structured["error"]
        assert "rlm_start" in int_structured["error"]
    finally:
        _, end_structured = await server.mcp.call_tool("rlm_end", {"session_id": sid})
        assert end_structured["success"] is True


def test_rlm_start_reports_other_sessions_info_and_reaped_count(tmp_path, monkeypatch):
    from rlm_tools import server
    from rlm_tools.session import SessionManager

    mgr = SessionManager(max_sessions=5, timeout_minutes=5, idle_evict_seconds=60.0)
    monkeypatch.setattr(server, "session_manager", mgr)
    monkeypatch.setattr(server, "_sandboxes", {})

    s1 = json.loads(server._rlm_start(str(tmp_path), "first"))["session_id"]
    s2 = json.loads(server._rlm_start(str(tmp_path), "second"))["session_id"]
    mgr.get(s1).last_used -= 120  # stale (>= 60s)
    mgr.get(s2).last_used -= 400  # expired (> 300s)

    s3_data = json.loads(server._rlm_start(str(tmp_path), "third"))
    s3 = s3_data["session_id"]
    try:
        assert s3_data["reaped_expired_sessions"] == 1
        assert s3_data["other_open_sessions"] == [s1]
        info = s3_data["other_open_sessions_info"]
        assert len(info) == 1
        assert info[0]["session_id"] == s1
        assert info[0]["stale"] is True
        assert info[0]["active"] is False
    finally:
        server._rlm_end(s1)
        server._rlm_end(s3)


def test_rlm_execute_per_call_timeout_override_preserves_worker(tmp_path):
    started = json.loads(_rlm_start(str(tmp_path), "timeout override", execution_timeout_seconds=1))
    sid = started["session_id"]
    try:
        json.loads(_rlm_execute(sid, "kept = 'still here'"))
        # Slow helper hits 1s timeout; worker stays alive and keeps variables.
        def slow():
            import time
            time.sleep(1.3)
            return "late"

        from rlm_tools import server
        server._sandboxes[sid].register_tool("slow", slow)
        timed_out = json.loads(_rlm_execute(sid, "print(slow())", timeout_seconds=1))
        assert "TimeoutError" in timed_out["error"]

        # Same slow helper succeeds when per-call timeout_seconds=3 is passed.
        ok = json.loads(_rlm_execute(sid, "print(kept, slow())", timeout_seconds=3))
        assert ok["error"] is None
        assert ok["stdout"].strip() == "still here late"
    finally:
        _rlm_end(sid)


def test_extra_paths_multi_root_routing_and_security(tmp_path, monkeypatch):
    from rlm_tools import access_policy, server

    primary = tmp_path / "svc_a"
    secondary = tmp_path / "svc_b"
    forbidden = tmp_path / "secret_repo"
    for d in (primary, secondary, forbidden):
        d.mkdir()

    (primary / "app.py").write_text("def from_a():\n    return 1\n")
    (secondary / "app.py").write_text("def from_b():\n    return 2\n")
    (secondary / ".env").write_text("TOP_SECRET=1\n")

    monkeypatch.setenv("RLM_ALLOWED_ROOTS", f"{primary}{os.pathsep}{secondary}")
    monkeypatch.setenv("RLM_EXTERNAL_ROOTS", str(primary))
    access_policy.workspace_policy.cache_clear()
    try:
        # Unauthorized extra_paths rejected
        denied = json.loads(server._rlm_start(str(primary), "test", extra_paths=[str(forbidden)]))
        assert "RLM_ALLOWED_ROOTS" in denied["error"]

        # Primary is external-enabled, secondary is NOT -> allow_external must be False
        started = json.loads(server._rlm_start(str(primary), "multi", extra_paths=[str(secondary)]))
        sid = started["session_id"]
        try:
            assert "llm_query" not in " ".join(started["available_functions"])
            assert started["roots"]["primary"] == str(primary.resolve())
            assert started["roots"]["extra"] == {"svc_b": str(secondary.resolve())}

            res = json.loads(server._rlm_execute(
                sid,
                "a = read_file('app.py')\n"
                "b_alias = read_file('@svc_b/app.py', numbered=True)\n"
                f"b_abs = read_file({str((secondary / 'app.py').resolve())!r})\n"
                "g_b = grep_summary('from_b', path='@svc_b')\n"
                "o_b = outline('@svc_b/app.py')\n"
                "print(a.splitlines()[0], '|', b_alias.splitlines()[0], '|', o_b['path'], '|', len(g_b) > 0, '|', b_abs == read_file('@svc_b/app.py'))",
            ))
            assert res["error"] is None
            assert res["stdout"].strip() == "def from_a(): | 1: def from_b(): | @svc_b/app.py | True | True"

            # Private files inside extra_paths remain blocked
            env_err = json.loads(server._rlm_execute(sid, "read_file('@svc_b/.env')"))
            assert "PermissionError" in env_err["error"]
        finally:
            server._rlm_end(sid)
    finally:
        access_policy.workspace_policy.cache_clear()
