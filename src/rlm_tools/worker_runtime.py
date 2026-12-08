import ast
import builtins
import collections
import contextlib
import functools
import importlib
import io
import signal
import sys
import threading
from contextlib import contextmanager
from types import (
    FunctionType,
    GetSetDescriptorType,
    MemberDescriptorType,
    MethodDescriptorType,
    ModuleType,
    WrapperDescriptorType,
)

try:
    import resource
except ImportError:  # pragma: no cover - non-POSIX platforms
    resource = None

from rlm_tools.worker_isolation import confine_worker
from rlm_tools.worker_protocol import ExecuteResponse, WorkerChannel, receive_message, send_message


ALLOWED_MODULES = frozenset({
    "re", "json", "collections", "math",
    "fnmatch", "itertools", "functools", "operator", "string",
    "textwrap", "difflib", "statistics",
})

PREIMPORTED_MODULES = ("re", "json", "collections", "math")

BLOCKED_BUILTINS = frozenset({
    "compile", "eval", "exec", "__import__", "breakpoint",
    "delattr", "dir", "exit", "getattr", "globals",
    "help", "license", "credits", "copyright",
    "input", "locals", "open", "quit", "setattr",
    "object", "type", "vars",
})

_ALLOWED_DUNDER_BUILTINS = frozenset({"__build_class__", "__debug__", "__name__"})
_ALLOWED_DUNDER_ATTRS = frozenset({"__name__"})

# Method names that reach arbitrary attributes by string at runtime, bypassing
# the AST dot-attribute guard (e.g. "{0.__class__}".format(obj)), or expose type MRO.
BLOCKED_METHODS = frozenset({"format", "format_map", "mro"})

_SAFE_DIRECT_TYPES = frozenset({
    bool, int, float, complex, str, bytes, bytearray,
    list, tuple, dict, set, frozenset, range, slice, memoryview,
    builtins.type(None),
})


class _SafeTypeRef:
    """Opaque, non-callable type representation returned by sandbox type() for non-primitive types."""

    __slots__ = ("_name",)

    def __init__(self, name: str):
        object.__setattr__(self, "_name", name)

    def __getattribute__(self, name: str):
        if name == "__name__":
            return object.__getattribute__(self, "_name")
        raise AttributeError(name)

    def __repr__(self) -> str:
        return f"<class '{object.__getattribute__(self, '_name')}'>"

    def __eq__(self, other: object) -> bool:
        if builtins.type(other) is _SafeTypeRef:
            return object.__getattribute__(self, "_name") == object.__getattribute__(other, "_name")
        return False

    def __hash__(self) -> int:
        return hash((_SafeTypeRef, object.__getattribute__(self, "_name")))


def _safe_type(*args):
    if len(args) != 1:
        raise TypeError("type() takes 1 argument in the sandbox (3-argument class creation is blocked)")
    obj = args[0]
    cls = builtins.type(obj)
    if cls in _SAFE_DIRECT_TYPES:
        return cls
    if isinstance(obj, BaseException) and issubclass(cls, BaseException):
        return cls
    if (
        cls is not builtins.type
        and cls is not object
        and getattr(cls, "__module__", None) == "__sandbox__"
        and not issubclass(cls, (ModuleType, HelperProxy, LocalTool, _SafeTypeRef))
    ):
        return cls
    return _SafeTypeRef(cls.__name__)

# Members of otherwise-safe stdlib modules that defeat the AST guard by resolving
# attributes from a string name or wrapping functions to expose __wrapped__.
SANITIZED_MODULE_ATTRS: dict[str, tuple[str, ...]] = {
    "functools": ("update_wrapper", "wraps"),
    "operator": ("attrgetter", "methodcaller"),
    "string": ("Formatter",),
}


def _type_namespaces(cls):
    # Read class metadata through the built-in descriptors.
    mro = type.__dict__["__mro__"].__get__(cls)
    for base in mro:
        yield type.__dict__["__dict__"].__get__(base)


def _shallow_size(value) -> int:
    native_lookup = True
    value_type = type(value)
    for namespace in _type_namespaces(value_type):
        if "__sizeof__" not in namespace:
            continue
        descriptor = namespace["__sizeof__"]
        descriptor_type = type(descriptor)
        if (
            (descriptor_type is MethodDescriptorType or descriptor_type is WrapperDescriptorType)
            and issubclass(value_type, descriptor.__objclass__)
        ):
            if native_lookup:
                return sys.getsizeof(value)
            # Preserve the base storage estimate without running a Python override.
            return descriptor(value)
        native_lookup = False
    return object.__sizeof__(value)


class _OutputCapture(io.StringIO):
    def __init__(self, limit: int, full_limit: int = 0):
        super().__init__()
        self._limit = max(0, limit)
        self._full_limit = max(0, full_limit)
        self._full_buf = io.StringIO()
        self._full_len = 0
        self.full_truncated = False
        self.truncated = False
        self.total_chars = 0
        self._completed_total_lines = 0
        self._total_in_line = False
        self._completed_kept_lines = 0
        self._kept_in_line = False

    def write(self, text: str) -> int:
        if not text:
            return 0
        self.total_chars += len(text)
        nl_count = text.count("\n")
        if nl_count:
            self._completed_total_lines += nl_count
            self._total_in_line = not text.endswith("\n")
        else:
            self._total_in_line = True

        if self._full_limit > 0:
            full_remaining = self._full_limit - self._full_len
            if len(text) > full_remaining:
                self.full_truncated = True
                if full_remaining > 0:
                    self._full_buf.write(text[:full_remaining])
                    self._full_len += full_remaining
            else:
                self._full_buf.write(text)
                self._full_len += len(text)

        remaining = self._limit - self.tell()
        if len(text) > remaining:
            self.truncated = True
            text_to_keep = text[:max(0, remaining)]
        else:
            text_to_keep = text
        if text_to_keep:
            kept_nl = text_to_keep.count("\n")
            if kept_nl:
                self._completed_kept_lines += kept_nl
                self._kept_in_line = not text_to_keep.endswith("\n")
            else:
                self._kept_in_line = True
        super().write(text_to_keep)
        return len(text)

    def full_getvalue(self) -> str:
        return self._full_buf.getvalue()

    @property
    def total_lines(self) -> int:
        return self._completed_total_lines + (1 if self._total_in_line else 0)

    @property
    def kept_lines(self) -> int:
        return self._completed_kept_lines + (1 if self._kept_in_line else 0)


def apply_resource_limits(
    max_address_space_bytes: int | None,
    cpu_seconds: int | None,
) -> dict[str, int]:
    """Best-effort OS-level resource backstop for the worker process.

    Layered *under* the per-call SIGALRM timeout and post-exec memory accounting:
    it catches runaway allocations and CPU loops that evade those (e.g. a tight
    C-level loop, or a multi-gigabyte allocation that would OOM before the
    post-exec check runs). Limits are cumulative for the process lifetime, so
    callers should pass generous session-scoped values, not per-call ones.

    Returns the limits actually applied. Silently skips any the platform does not
    support (notably RLIMIT_AS on macOS), since this is defense in depth.
    """
    applied: dict[str, int] = {}
    if resource is None:
        return applied

    requested = [
        ("RLIMIT_AS", max_address_space_bytes),
        ("RLIMIT_CPU", cpu_seconds),
    ]
    for name, value in requested:
        if value is None or value <= 0:
            continue
        limit = getattr(resource, name, None)
        if limit is None:
            continue
        try:
            _soft, hard = resource.getrlimit(limit)
            target = value
            if hard != resource.RLIM_INFINITY:
                target = min(value, hard)
            resource.setrlimit(limit, (target, target))
            applied[name] = target
        except (ValueError, OSError):
            continue
    return applied


def _make_restricted_import(allowed: frozenset[str]):
    original_import = builtins.__import__
    sanitized_cache: dict[str, ModuleType] = {}

    def restricted_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0:
            raise ImportError("Relative imports are not allowed in the sandbox")
        if name not in allowed:
            raise ImportError(f"Import of '{name}' is not allowed in the sandbox")
        proxy = sanitized_cache.get(name)
        if proxy is None:
            module = original_import(name)
            candidates = (
                list(module.__all__)
                if hasattr(module, "__all__")
                else [k for k in vars(module) if not k.startswith("_")]
            )
            forbidden = set(SANITIZED_MODULE_ATTRS.get(name, ()))
            proxy = ModuleType(name)
            exported: list[str] = []
            for attr in candidates:
                if attr.startswith("_") or attr in forbidden or not hasattr(module, attr):
                    continue
                value = getattr(module, attr)
                if isinstance(value, ModuleType):
                    continue
                setattr(proxy, attr, value)
                exported.append(attr)
            proxy.__all__ = exported
            sanitized_cache[name] = proxy
        return proxy

    return restricted_import


class HelperProxy:
    __slots__ = ("_conn", "_name")

    def __init__(self, conn: WorkerChannel, name: str):
        object.__setattr__(self, "_conn", conn)
        object.__setattr__(self, "_name", name)

    def __getattribute__(self, name: str):
        if name == "__name__":
            return object.__getattribute__(self, "_name")
        raise AttributeError(name)

    def __call__(self, *args, **kwargs):
        conn = object.__getattribute__(self, "_conn")
        # Read the entire reply before delivering an execution timeout. A
        # partial read would leave the worker pipe out of sync.
        previous_mask = None
        if hasattr(signal, "pthread_sigmask") and hasattr(signal, "SIGALRM"):
            previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGALRM})
        try:
            send_message(conn, {
                "type": "helper_call",
                "name": object.__getattribute__(self, "_name"),
                "args": args,
                "kwargs": kwargs,
            })
            message = receive_message(conn)
        finally:
            if previous_mask is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
        if message["type"] != "helper_result":
            raise RuntimeError(f"Unexpected helper response: {message['type']}")
        if message["error"] is not None:
            raise RuntimeError(message["error"])
        return message["value"]


class LocalTool:
    __slots__ = ("_callback", "_name")

    def __init__(self, callback, name: str = ""):
        object.__setattr__(self, "_callback", callback)
        object.__setattr__(self, "_name", name)

    def __getattribute__(self, name: str):
        if name == "__name__":
            tool_name = object.__getattribute__(self, "_name")
            if tool_name:
                return tool_name
        raise AttributeError(name)

    def __call__(self, *args, **kwargs):
        callback = object.__getattribute__(self, "_callback")
        return callback(*args, **kwargs)


_MISSING = object()
_EVICT_NODE_BUDGET = 200_000
_EVICT_MAX_STEPS = 32


class WorkerRuntime:
    def __init__(
        self,
        conn: WorkerChannel,
        max_output_chars: int,
        execution_timeout_seconds: int,
        max_memory_bytes: int,
    ):
        self._conn = conn
        self._max_output_chars = max_output_chars
        self._execution_timeout_seconds = execution_timeout_seconds
        self._max_memory_bytes = max_memory_bytes
        self._namespace: dict = {}
        self._final_result: dict | None = None
        self._last_stdout_cursor: int = 0
        self._protected_bindings: dict[str, object] = {}
        self._setup_namespace()

    def _is_protected_binding(self, name: str, value: object) -> bool:
        expected = self._protected_bindings.get(name, _MISSING)
        return expected is not _MISSING and value is expected

    def _setup_namespace(self) -> None:
        safe_builtins = {
            k: v for k, v in builtins.__dict__.items()
            if k not in BLOCKED_BUILTINS
            and (not k.startswith("_") or k in _ALLOWED_DUNDER_BUILTINS)
        }
        restricted_import = _make_restricted_import(ALLOWED_MODULES)
        safe_builtins["__import__"] = restricted_import
        safe_builtins["type"] = _safe_type
        finalize_tool = LocalTool(self._finalize, name="rlm_finalize")
        page_tool = LocalTool(self._page_output, name="page_output")
        self._namespace["__builtins__"] = safe_builtins
        self._namespace["__name__"] = "__sandbox__"
        self._namespace["rlm_finalize"] = finalize_tool
        self._namespace["page_output"] = page_tool
        self._protected_bindings["__builtins__"] = safe_builtins
        self._protected_bindings["__name__"] = "__sandbox__"
        self._protected_bindings["rlm_finalize"] = finalize_tool
        self._protected_bindings["page_output"] = page_tool
        for mod_name in PREIMPORTED_MODULES:
            mod = restricted_import(mod_name)
            self._namespace[mod_name] = mod
            self._protected_bindings[mod_name] = mod

    def register_tools(self, names: list[str]) -> None:
        for name in names:
            proxy = HelperProxy(self._conn, name)
            self._namespace[name] = proxy
            self._protected_bindings[name] = proxy

    def _finalize(self, value):
        self._final_result = {"final": value}
        return self._final_result

    def _page_output(self, offset: int | None = None, limit: int | None = None) -> str:
        saved = self._namespace.get("_last_stdout")
        if not isinstance(saved, str) or not saved:
            return "[no saved truncated output in _last_stdout]"
        total = len(saved)
        chunk_limit = (
            limit
            if type(limit) is int and limit > 0
            else max(1, self._max_output_chars - 500)
        )
        if offset is not None:
            if type(offset) is not int or offset < 0:
                raise ValueError("offset must be a non-negative integer")
            start = min(offset, total)
        else:
            start = min(self._last_stdout_cursor, total)
        end = min(total, start + chunk_limit)
        chunk = saved[start:end]
        if offset is None:
            self._last_stdout_cursor = end
        remaining = total - end
        if remaining > 0:
            return (
                f"{chunk}\n... [page: chars {start}-{end} of {total}; "
                f"{remaining} chars remaining — call print(page_output())]"
            )
        return f"{chunk}\n... [end of _last_stdout: chars {start}-{end} of {total}]"

    def _validate_code(self, code: str) -> None:
        tree = ast.parse(code, mode="exec")
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                if node.attr.startswith("_"):
                    if not (node.attr in _ALLOWED_DUNDER_ATTRS and isinstance(node.ctx, ast.Load)):
                        raise PermissionError(
                            f"Access to private attribute '{node.attr}' is not allowed in the sandbox"
                        )
                if node.attr in BLOCKED_METHODS:
                    hint = "; use an f-string instead" if node.attr in {"format", "format_map"} else ""
                    detail = " (it can resolve attributes by name)" if hint else ""
                    raise PermissionError(
                        f"'{node.attr}' is not allowed in the sandbox{detail}{hint}"
                    )
            elif isinstance(node, ast.MatchClass):
                for attr in node.kwd_attrs:
                    if attr.startswith("_"):
                        raise PermissionError(
                            f"Access to private attribute '{attr}' is not allowed in the sandbox"
                        )
                    if attr in BLOCKED_METHODS:
                        raise PermissionError(
                            f"'{attr}' is not allowed in the sandbox "
                            "(it can resolve attributes by name); use an f-string instead"
                        )
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name.startswith("_"):
                        raise PermissionError(
                            f"Import of private name '{alias.name}' is not allowed in the sandbox"
                        )

    @contextmanager
    def _execution_timeout(self, timeout_seconds: int | None = None):
        effective = self._execution_timeout_seconds if timeout_seconds is None else timeout_seconds
        if (
            effective <= 0
            or threading.current_thread() is not threading.main_thread()
            or not hasattr(signal, "SIGALRM")
        ):
            yield
            return

        def _raise_timeout(_signum, _frame):
            raise TimeoutError(
                f"Execution timed out after {effective} seconds"
            )

        previous_handler = signal.getsignal(signal.SIGALRM)
        signal.signal(signal.SIGALRM, _raise_timeout)
        signal.setitimer(signal.ITIMER_REAL, effective)
        try:
            yield
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)

    def execute(self, code: str, timeout_seconds: int | None = None) -> ExecuteResponse:
        full_limit = min(self._max_memory_bytes // 4, 2_000_000)
        stdout_capture = _OutputCapture(self._max_output_chars, full_limit=full_limit)
        error = None
        self._final_result = None

        try:
            with contextlib.redirect_stdout(stdout_capture):
                with self._execution_timeout(timeout_seconds):
                    self._validate_code(code)
                    exec(code, self._namespace)
        except BaseException as e:
            error = f"{type(e).__name__}: {e}"

        stdout = stdout_capture.getvalue()
        if stdout_capture.truncated:
            self._last_stdout_cursor = len(stdout)
            more_chars = max(0, stdout_capture.total_chars - len(stdout))
            hint = f"; {more_chars} more"
            if full_limit > 0:
                saved_stdout = stdout_capture.full_getvalue()
                self._namespace["_last_stdout"] = saved_stdout
                if stdout_capture.full_truncated:
                    hint = f"; {more_chars} more (first {len(saved_stdout)} in _last_stdout / page_output())"
                else:
                    hint = f"; {more_chars} more — _last_stdout / page_output()"
            stdout += (
                f"\n... [output truncated] ({len(stdout)}/{stdout_capture.total_chars} chars, "
                f"{stdout_capture.kept_lines}/{stdout_capture.total_lines} lines){hint}"
            )

        memory_bytes_used = self._measure_user_memory(limit=self._max_memory_bytes)
        if memory_bytes_used > self._max_memory_bytes:
            peak_bytes = memory_bytes_used
            memory_bytes_used, dropped = self._evict_to_fit(peak_bytes)
            dropped_desc = ", ".join(dropped) if dropped else "user state"
            mem_error = (
                f"MemoryError: Session memory limit exceeded ({peak_bytes} > {self._max_memory_bytes}); "
                f"dropped {dropped_desc} to keep session alive"
            )
            error = f"{error}\n{mem_error}" if error is not None else mem_error

        return ExecuteResponse(
            stdout=stdout,
            error=error,
            variables=self.list_variables(),
            final=self._final_result if memory_bytes_used <= self._max_memory_bytes else None,
            memory_bytes_used=memory_bytes_used,
        )

    def _evict_to_fit(self, peak_bytes: int) -> tuple[int, list[str]]:
        dropped: list[str] = []
        current = peak_bytes
        if self._final_result is not None:
            self._final_result = None
            dropped.append("<final>")
            current = self._measure_user_memory(limit=self._max_memory_bytes)
            if current <= self._max_memory_bytes:
                return current, dropped

        candidates: list[tuple[int, str]] = []
        remaining_nodes = _EVICT_NODE_BUDGET
        budget_exhausted = False
        for name, value in list(self._namespace.items()):
            if self._is_protected_binding(name, value) or issubclass(type(value), ModuleType):
                continue
            if remaining_nodes <= 0:
                budget_exhausted = True
                break
            seen_item: set[int] = set()
            size = self._deep_size(
                value, seen_item, self._max_memory_bytes, max_nodes=remaining_nodes,
            )
            remaining_nodes -= len(seen_item)
            if remaining_nodes <= 0:
                budget_exhausted = True
            candidates.append((size, name))

        if not budget_exhausted and candidates:
            candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
            steps = 0
            for _, victim in candidates:
                if current <= self._max_memory_bytes or steps >= _EVICT_MAX_STEPS:
                    break
                if victim in self._namespace:
                    self._namespace.pop(victim, None)
                    dropped.append(victim)
                    steps += 1
                    current = self._measure_user_memory(
                        limit=self._max_memory_bytes, max_nodes=_EVICT_NODE_BUDGET,
                    )

        if current > self._max_memory_bytes:
            for name, value in list(self._namespace.items()):
                if self._is_protected_binding(name, value) or issubclass(type(value), ModuleType):
                    continue
                self._namespace.pop(name, None)
                dropped.append(name)
            current = self._measure_user_memory(limit=self._max_memory_bytes)
        return current, dropped

    def list_variables(self) -> list[str]:
        return [
            key for key, value in self._namespace.items()
            if not key.startswith("_") and not self._is_protected_binding(key, value)
        ]

    def _measure_user_memory(
        self, limit: int | None = None, *, max_nodes: int | None = None,
    ) -> int:
        seen: set[int] = set()
        total = 0
        for name, value in self._namespace.items():
            if self._is_protected_binding(name, value):
                continue
            remaining = None if limit is None else limit - total
            remaining_nodes = None if max_nodes is None else max(0, max_nodes - len(seen))
            total += self._deep_size(value, seen, remaining, max_nodes=remaining_nodes)
            # Stop walking the object graph once we know the cap is blown; the
            # exact over-limit figure does not matter, only that it is over.
            if limit is not None and total > limit:
                return total
            if max_nodes is not None and len(seen) >= max_nodes:
                return (limit + 1) if limit is not None else total
        if self._final_result is not None:
            remaining = None if limit is None else limit - total
            remaining_nodes = None if max_nodes is None else max(0, max_nodes - len(seen))
            total += self._deep_size(self._final_result, seen, remaining, max_nodes=remaining_nodes)
        return total

    def _deep_size(
        self,
        value,
        seen: set[int],
        limit: int | None,
        *,
        max_nodes: int | None = None,
    ) -> int:
        size = 0
        visited = 0
        stack = [iter((value,))]
        while stack:
            try:
                item = next(stack[-1])
            except StopIteration:
                stack.pop()
                continue
            obj_id = id(item)
            if obj_id in seen or issubclass(type(item), ModuleType):
                continue
            if max_nodes is not None and visited >= max_nodes:
                return (limit + 1) if limit is not None else size
            seen.add(obj_id)
            visited += 1
            size += _shallow_size(item)
            if limit is not None and size > limit:
                break
            stack.append(iter(self._children(item)))
        return size

    def _children(self, value):
        value_type = type(value)
        if issubclass(value_type, dict):
            for key, item in dict.items(value):
                yield key
                yield item
        elif issubclass(value_type, list):
            yield from list.__iter__(value)
        elif issubclass(value_type, tuple):
            yield from tuple.__iter__(value)
        elif issubclass(value_type, set):
            yield from set.__iter__(value)
        elif issubclass(value_type, frozenset):
            yield from frozenset.__iter__(value)
        elif issubclass(value_type, collections.deque):
            yield from collections.deque.__iter__(value)
        elif issubclass(value_type, functools.partial):
            for attr in ("func", "args", "keywords"):
                yield functools.partial.__dict__[attr].__get__(value)
        elif value_type is FunctionType:
            yield value.__defaults__
            yield value.__kwdefaults__
            if value.__closure__:
                for cell in value.__closure__:
                    try:
                        yield cell.cell_contents
                    except ValueError:
                        pass

        if value_type is str or value_type is bytes or value_type is bytearray:
            return
        has_instance_dict = False
        for namespace in _type_namespaces(value_type):
            dict_descriptor = namespace.get("__dict__")
            if not has_instance_dict and type(dict_descriptor) is GetSetDescriptorType:
                try:
                    yield dict_descriptor.__get__(value)
                except AttributeError:
                    pass
                has_instance_dict = True
            if "__slots__" in namespace:
                for descriptor in namespace.values():
                    if type(descriptor) is MemberDescriptorType:
                        try:
                            yield descriptor.__get__(value)
                        except AttributeError:
                            pass


def worker_main(
    conn: WorkerChannel,
    max_output_chars: int,
    execution_timeout_seconds: int,
    max_memory_bytes: int,
    max_address_space_bytes: int | None = None,
    cpu_seconds: int | None = None,
    *,
    channel_fd: int,
) -> None:
    try:
        # Imports may need files on disk at startup. Load the allowed modules
        # before confinement and before accepting any message from the parent.
        for name in sorted(ALLOWED_MODULES):
            importlib.import_module(name)
        apply_resource_limits(
            max_address_space_bytes=max_address_space_bytes,
            cpu_seconds=cpu_seconds,
        )
        if resource is not None:
            resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        confine_worker(channel_fd)
        runtime = WorkerRuntime(
            conn=conn,
            max_output_chars=max_output_chars,
            execution_timeout_seconds=execution_timeout_seconds,
            max_memory_bytes=max_memory_bytes,
        )
    except Exception as exc:
        send_message(conn, {"type": "startup_error", "error": str(exc)})
        return
    send_message(conn, {"type": "ready"})

    while True:
        try:
            message = receive_message(conn)
        except EOFError:
            break
        kind = message["type"]

        if kind == "register_tools":
            runtime.register_tools(message["names"])
            send_message(conn, {"type": "ack"})
            continue

        if kind == "execute":
            raw_timeout = message.get("timeout_seconds")
            call_timeout = raw_timeout if type(raw_timeout) is int and raw_timeout > 0 else None
            result = runtime.execute(message["code"], timeout_seconds=call_timeout)
            response = {
                "type": "execute_result",
                "stdout": result.stdout,
                "error": result.error,
                "variables": result.variables,
                "final": result.final,
                "memory_bytes_used": result.memory_bytes_used,
            }
            try:
                send_message(conn, response)
            except (TypeError, ValueError, RecursionError) as exc:
                send_message(conn, {
                    "type": "execute_result",
                    "stdout": "",
                    "error": f"{type(exc).__name__}: {str(exc)[:1000]}",
                    "variables": [],
                    "final": None,
                    "memory_bytes_used": result.memory_bytes_used,
                })
            continue

        if kind == "close":
            break

        send_message(conn, {
            "type": "execute_result",
            "stdout": "",
            "error": f"RuntimeError: Unknown worker message '{kind}'",
            "variables": runtime.list_variables(),
            "final": None,
            "memory_bytes_used": runtime._measure_user_memory(),
        })
