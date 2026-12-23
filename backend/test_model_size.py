"""Each Ollama model reports its real size (``context_limit``) from /api/show, asked once per model."""

from __future__ import annotations

import importlib.util
import os
import sys
import tempfile
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(os.path.abspath(__file__)).parents[1]
PKG = "ollama_size_gw"


@dataclass
class _ModelInfo:
    """Just the host ModelInfo fields these tests read; model_fetch drops the rest."""

    id: str
    display_name: str = ""
    supports_tools: bool = False
    supports_vision: bool = False
    context_limit: int | None = None
    price_in: float = 0.0
    price_out: float = 0.0
    is_local: bool = False


def _cache_put(cache: dict, key: Any, value: Any) -> None:
    cache[key] = value


class _Resp:
    def __init__(self, body: dict[str, Any]) -> None:
        self._body = body

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return self._body


class FakeOllama:
    """/api/tags lists ``models``; /api/show answers from ``shows`` and counts each ask."""

    def __init__(self, models: list[dict[str, Any]], shows: dict[str, dict[str, Any]]) -> None:
        self.models = models
        self.shows = shows
        self.show_calls: list[str] = []
        self.down = False

    def get(self, url: str, **_kw: Any) -> _Resp:
        if self.down:
            raise ConnectionError("refused")
        assert url.endswith("/api/tags"), url
        return _Resp({"models": self.models})

    def post(self, url: str, json: dict[str, Any] | None = None, **_kw: Any) -> _Resp:
        if self.down:
            raise ConnectionError("refused")
        assert url.endswith("/api/show"), url
        name = (json or {}).get("model", "")
        self.show_calls.append(name)
        return _Resp(self.shows.get(name, {}))


def _load(fake: FakeOllama):
    os.environ["LOCALAPPDATA"] = tempfile.mkdtemp(prefix="ollama-size-test-")
    for k in [k for k in sys.modules if k == PKG or k.startswith(PKG + ".")]:
        del sys.modules[k]
    pkg = types.ModuleType(PKG)
    pkg.__path__ = [str(ROOT / "backend")]
    sys.modules[PKG] = pkg
    # No VRAM cap or saved slider in these tests: the size is exactly what /api/show said.
    prov = types.ModuleType(f"{PKG}.ollama_provider")
    prov.vram_safe_ctx_cap = lambda n, vram_bytes=None: n
    sys.modules[prov.__name__] = prov
    store = types.ModuleType(f"{PKG}.settings_store")
    store.saved_num_ctx = lambda _name: None
    sys.modules[store.__name__] = store
    host = types.ModuleType("backend.plugin_api")
    host.ModelInfo = _ModelInfo
    host._cache_put = _cache_put
    saved = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "backend" or k.startswith("backend.")}
    host_pkg = types.ModuleType("backend")
    host_pkg.__path__ = []
    host_pkg.plugin_api = host
    sys.modules["backend"] = host_pkg
    sys.modules["backend.plugin_api"] = host
    try:
        mods = {}
        for sub in ("ollama_url", "local", "model_fetch"):
            spec = importlib.util.spec_from_file_location(f"{PKG}.{sub}", ROOT / "backend" / f"{sub}.py")
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            mods[sub] = mod
    finally:
        for k in [k for k in sys.modules if k == "backend" or k.startswith("backend.")]:
            del sys.modules[k]
        sys.modules.update(saved)
    mods["local"].shared_client = lambda: fake
    mods["local"].ensure_local_server = lambda _base: False
    fetch = mods["model_fetch"]
    fetch._OLLAMA_INFO_CACHE.clear()
    fetch._DISK_LOADED = True
    fetch._publish_host_catalog = lambda _models: None
    return fetch


def _show(arch: str, ctx: int | None) -> dict[str, Any]:
    info: dict[str, Any] = {"general.architecture": arch}
    if ctx is not None:
        info[f"{arch}.context_length"] = ctx
    return {"capabilities": ["completion"], "model_info": info}


def _fake() -> FakeOllama:
    return FakeOllama(
        models=[
            {"name": "small:latest", "digest": "aaa"},
            {"name": "big:latest", "digest": "bbb"},
            {"name": "nosize:latest", "digest": "ccc"},
        ],
        shows={
            "small:latest": _show("llama", 8192),
            "big:latest": _show("qwen2", 32768),
            "nosize:latest": _show("mystery", None),
        },
    )


def _limits(models: list[Any]) -> dict[str, int | None]:
    return {m.id: m.context_limit for m in models}


def test_each_model_reports_its_size() -> None:
    fake = _fake()
    fetch = _load(fake)
    limits = _limits(fetch.fetch_models("http://127.0.0.1:11434"))
    assert limits == {"small:latest": 8192, "big:latest": 32768, "nosize:latest": None}


def test_show_asked_once_per_model_across_two_loads() -> None:
    fake = _fake()
    fetch = _load(fake)
    first = _limits(fetch.fetch_models("http://127.0.0.1:11434"))
    second = _limits(fetch.fetch_models("http://127.0.0.1:11434"))
    assert first == second
    assert sorted(fake.show_calls) == ["big:latest", "nosize:latest", "small:latest"]


def test_model_pulled_again_is_asked_again() -> None:
    fake = _fake()
    fetch = _load(fake)
    fetch.fetch_models("http://127.0.0.1:11434")
    fake.models[0]["digest"] = "aaa2"
    fake.shows["small:latest"] = _show("llama", 16384)
    limits = _limits(fetch.fetch_models("http://127.0.0.1:11434"))
    assert limits["small:latest"] == 16384
    assert fake.show_calls.count("small:latest") == 2
    assert fake.show_calls.count("big:latest") == 1


def test_failed_show_is_not_remembered_as_no_size() -> None:
    fake = _fake()
    fetch = _load(fake)
    fake.down = True
    assert fetch.ollama_model_info("http://127.0.0.1:11434", "small:latest", "aaa")["context_length"] is None
    fake.down = False
    assert fetch.ollama_model_info("http://127.0.0.1:11434", "small:latest", "aaa")["context_length"] == 8192


def test_show_failing_still_lists_models() -> None:
    fake = _fake()
    fetch = _load(fake)

    def broken_post(*_a: Any, **_kw: Any) -> _Resp:
        raise ConnectionError("show refused")

    fake.post = broken_post
    limits = _limits(fetch.fetch_models("http://127.0.0.1:11434"))
    assert limits == {"small:latest": None, "big:latest": None, "nosize:latest": None}


if __name__ == "__main__":
    test_each_model_reports_its_size()
    test_show_asked_once_per_model_across_two_loads()
    test_model_pulled_again_is_asked_again()
    test_failed_show_is_not_remembered_as_no_size()
    test_show_failing_still_lists_models()
    print("ok")
