"""Owner admin routes of the desk server: view / edit persona cards and long-term memory from the page.

Contract and the "takes effect" rules: internal architecture. Every route is under ``/api/`` (so the
access gate answers 401 JSON without the cookie), takes and returns JSON, and exists only when its feature is
configured (else 404 ``not_configured``). Errors are ``{"error": {"code", "message"}}``. Disk and SQLite work runs
in worker threads; the live-session fan-out (``DeskHub``) runs on the event loop.

  GET    /api/personas/{id}                 one card: stored YAML, source, rendered persona section (ja / zh)
  POST   /api/personas/preview              {yaml} -> {label, prompt}; saves nothing
  PUT    /api/personas/default              {id}   -> owner default persona       (needs personas.user_dir)
  PUT    /api/personas/{id}                 {yaml} -> save owner card / override  (needs personas.user_dir)
  DELETE /api/personas/{id}                 remove owner card / override          (needs personas.user_dir)
  GET    /api/memory/users                  libraries on disk with counts
  GET    /api/memory?user_id=               active facts, near-term items, session summaries
  POST   /api/memory/facts                  PATCH / DELETE /api/memory/facts/{id}
  POST   /api/memory/near_items             PATCH / DELETE /api/memory/near_items/{id}
  DELETE /api/memory/episodes/{id}
  GET    /api/voices                        self-hosted custom voice catalog snapshot (no-store)
  POST   /api/voices                        upload custom ref audio + text (needs tts.custom_dir / env)
  POST   /api/voices/{id}/prepare           precompute TTS reference audio + prefix cache (NDJSON progress) and optionally activate
  PUT    /api/voices/active                 activate custom voice or restore server default per lang
  DELETE /api/voices/{id}                   delete custom voice and unlink files
  GET    /api/voices/{id}/audio             stream normalized WAV preview (same-origin, no-store)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from typing import Any, Callable
from urllib.parse import urlparse

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse

from alicization.harness.prompting import CardError, PersonaCatalog
from alicization.harness.runtime import load_factory, sanitize_user_id
from alicization.serving.voices import MAX_MULTIPART_BYTES, MAX_UPLOAD_BYTES, VoiceCatalog, VoiceError
from alicization.tts.client import TtsClient

log = logging.getLogger("serving.admin")

MAX_BODY_BYTES = 256 * 1024
PREPARE_WARM_TIMEOUT_S = 90.0


class ApiError(Exception):
    def __init__(self, code: str, message: str, status: int = 400):
        super().__init__(message)
        self.code, self.message, self.status = code, message, status


def error_response(code: str, message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


class DeskHub:
    """The open sessions of one server process, so an admin change reaches them. Used on the event loop only."""

    def __init__(self) -> None:
        self.sessions: set[Any] = set()

    def add(self, desk: Any) -> None:
        self.sessions.add(desk)

    def discard(self, desk: Any) -> None:
        self.sessions.discard(desk)

    def persona_changed(self, pid: str) -> int:
        """A card was saved or deleted: sessions on it re-apply it (or fall back to the default when it is gone)."""
        n = 0
        for d in list(self.sessions):
            try:
                n += bool(d.persona_changed(pid))
            except Exception:  # noqa: BLE001 - one session must not stop the others
                log.exception("persona refresh failed for a session")
        return n

    def memory_changed(self, user_id: str) -> int:
        """A user's memory was edited: sessions bound to that user reload their memory block in the background."""
        n = 0
        for d in list(self.sessions):
            h = getattr(getattr(d, "ctl", None), "harness", None)
            if h is None or getattr(h, "user_id", None) != user_id or not hasattr(h, "refresh_memory"):
                continue
            try:
                (h.owner_memory_changed if hasattr(h, "owner_memory_changed") else h.refresh_memory)()
                n += 1
            except Exception:  # noqa: BLE001
                log.exception("memory refresh failed for a session")
        return n

    def voice_changed(self) -> int:
        """Active custom reference voices changed: open sessions pick up the updated overrides from the next clause."""
        n = 0
        for d in list(self.sessions):
            fn = getattr(d, "voice_changed", None)
            if not callable(fn):
                continue
            try:
                n += bool(fn())
            except Exception:  # noqa: BLE001
                log.exception("voice refresh failed for a session")
        return n


ADMIN_CSRF_HEADER = "x-alicization-admin"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def _extract_hostname(raw_host: str) -> str | None:
    """Parse an HTTP Host header or hostname token into a lower-case bare hostname."""
    val = (raw_host or "").strip()
    if not val or any(ch.isspace() for ch in val) or "/" in val or "@" in val or "," in val:
        return None
    try:
        parsed = urlparse(f"http://{val}")
    except ValueError:
        return None
    if parsed.username is not None or parsed.password is not None or parsed.path or parsed.query or parsed.fragment:
        return None
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    return host or None


def allowed_hosts() -> frozenset[str]:
    """Return allowed Host hostnames: loopback by default plus ALICIZATION_ALLOWED_HOSTS."""
    extra_raw = os.environ.get("ALICIZATION_ALLOWED_HOSTS", "")
    extra: set[str] = set()
    for item in extra_raw.split(","):
        token = item.strip()
        if not token:
            continue
        if "://" in token:
            parsed = urlparse(token)
            host = (parsed.hostname or "").strip().lower().rstrip(".")
        else:
            host = _extract_hostname(token) or ""
        if host:
            extra.add(host)
    return _LOOPBACK_HOSTS | extra


def enforce_allowed_host(headers: Any, *, fallback_host: str = "") -> str:
    """Reject untrusted Host headers (blocks DNS rebinding against loopback listeners)."""
    raw = (headers.get("host") or fallback_host or "").strip()
    hostname = _extract_hostname(raw)
    if not hostname or hostname not in allowed_hosts():
        raise ApiError(
            "forbidden_host",
            "Host 未在允许列表中；本地请访问 127.0.0.1/localhost，使用 Cloudflare 隧道或反向代理请在 .env 设置 ALICIZATION_ALLOWED_HOSTS",
            403,
        )
    return raw


def _norm_netloc(netloc: str, scheme: str = "") -> str:
    val = (netloc or "").strip().lower()
    if scheme == "http" and val.endswith(":80"):
        return val[:-3]
    if scheme == "https" and val.endswith(":443"):
        return val[:-4]
    return val


def enforce_same_origin_headers(
    headers: Any,
    *,
    fallback_host: str = "",
    require_custom_header: bool = False,
) -> None:
    """Block DNS rebinding, cross-site CSRF, cross-origin reads, and cross-site WebSocket hijacking.

    Validates ``Host`` against loopback plus ``ALICIZATION_ALLOWED_HOSTS``, checks ``Sec-Fetch-Site``
    (when sent by browsers), matches ``Origin`` host:port against ``Host``, and optionally requires
    ``X-Alicization-Admin: 1`` so ``multipart/form-data`` or ``text/plain`` cannot trigger a CORS simple request.
    """
    host = enforce_allowed_host(headers, fallback_host=fallback_host)
    sfs = (headers.get("sec-fetch-site") or "").strip().lower()
    if sfs and sfs not in ("same-origin", "none"):
        raise ApiError("cross_origin_forbidden", "禁止跨站访问管理接口", 403)
    origin = (headers.get("origin") or "").strip()
    if origin:
        if origin.lower() == "null":
            raise ApiError("cross_origin_forbidden", "禁止匿名或跨站来源访问管理接口", 403)
        parsed = urlparse(origin)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ApiError("cross_origin_forbidden", "禁止跨站来源访问管理接口", 403)
        if _norm_netloc(parsed.netloc, parsed.scheme) != _norm_netloc(host, parsed.scheme):
            raise ApiError("cross_origin_forbidden", "禁止跨站来源访问管理接口", 403)
    if require_custom_header and (headers.get(ADMIN_CSRF_HEADER) or "").strip() != "1":
        raise ApiError("csrf_header_required", "缺少管理接口校验头（X-Alicization-Admin: 1）", 403)


def enforce_same_origin(request: Request, *, require_custom_header: bool = False) -> None:
    """HTTP wrapper around :func:`enforce_same_origin_headers`."""
    enforce_same_origin_headers(
        request.headers,
        fallback_host=request.url.netloc,
        require_custom_header=require_custom_header,
    )


async def read_json(request: Request) -> dict[str, Any]:
    """The request body as a JSON object (``application/json``, at most 256 KB, read incrementally)."""
    enforce_same_origin(request)
    ctype = request.headers.get("content-type", "")
    media_type = ctype.split(";", 1)[0].strip().lower()
    if media_type != "application/json":
        raise ApiError("invalid_json", "请求体必须是 JSON（Content-Type: application/json）")
    clen = request.headers.get("content-length")
    if clen and clen.isdigit() and int(clen) > MAX_BODY_BYTES:
        raise ApiError("body_too_large", f"请求体超过 {MAX_BODY_BYTES // 1024} KB", 413)
    buf = bytearray()
    async for chunk in request.stream():
        buf += chunk
        if len(buf) > MAX_BODY_BYTES:
            raise ApiError("body_too_large", f"请求体超过 {MAX_BODY_BYTES // 1024} KB", 413)
    try:
        body = json.loads(bytes(buf).decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise ApiError("invalid_json", f"JSON 解析失败：{e}") from None
    if not isinstance(body, dict):
        raise ApiError("invalid_json", "请求体必须是 JSON 对象")
    return body


async def read_bounded_form(request: Request, max_bytes: int = MAX_MULTIPART_BYTES) -> Any:
    """Parse ``multipart/form-data`` with a strict streaming byte cap (protects against chunked oversized uploads).

    Reads the stream up to ``max_bytes`` before handing off to Starlette's multipart parser so an
    oversized chunked request is rejected with 413 cleanly without leaking partially spooled temp files.
    """
    ctype = request.headers.get("content-type", "")
    if ctype.split(";", 1)[0].strip().lower() != "multipart/form-data":
        raise ApiError("invalid_form", "上传音频必须使用 multipart/form-data", 400)
    clen = request.headers.get("content-length")
    if clen and clen.isdigit() and int(clen) > max_bytes:
        raise ApiError("file_too_large", f"上传数据超过上限（{MAX_UPLOAD_BYTES // (1024 * 1024)} MB）", 413)
    buf = bytearray()
    async for chunk in request.stream():
        if not chunk:
            continue
        buf += chunk
        if len(buf) > max_bytes:
            raise ApiError("file_too_large", f"上传数据超过上限（{MAX_UPLOAD_BYTES // (1024 * 1024)} MB）", 413)

    payload = bytes(buf)
    sent = False

    async def replay_receive() -> dict[str, Any]:
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": payload, "more_body": False}
        return {"type": "http.request", "body": b"", "more_body": False}

    bounded_req = Request(request.scope, receive=replay_receive)
    try:
        return await bounded_req.form(max_files=4, max_fields=16)
    except Exception as e:  # noqa: BLE001
        raise ApiError("invalid_form", f"表单解析失败：{e}", 400) from None


def valid_user_id(raw: Any) -> str:
    """Same rule as ``session.update.user_id`` (``harness.runtime.sanitize_user_id``), but strict: an id the
    WebSocket would have changed (unsafe characters, empty, longer than 64) is refused instead of rewritten."""
    if not isinstance(raw, str) or not raw or sanitize_user_id(raw, "") != raw:
        raise ApiError("invalid_user_id", "user_id 只能由字母、数字和 _ . @ - 组成（1–64 个字符，不能以 . 开头或结尾）")
    return raw


def row_id(raw: str) -> int:
    if not raw.isdigit() or len(raw) > 18:
        raise ApiError("invalid_id", f"id 必须是正整数：{raw}")
    return int(raw)


def guarded(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Map the domain errors (``CardError``, ``VoiceError``, ``MemoryEditError``, ``ApiError``) to the error JSON."""
    import functools

    @functools.wraps(fn)
    async def wrapper(*args: Any, **kw: Any) -> Response:
        try:
            out = await fn(*args, **kw)
        except (ApiError, CardError, VoiceError) as e:
            return error_response(e.code, e.message, e.status)
        except Exception as e:  # noqa: BLE001
            from alicization.harness.memory.store import MemoryEditError
            if isinstance(e, MemoryEditError):
                return error_response(e.code, e.message, e.status)
            raise
        return out if isinstance(out, Response) else JSONResponse(out)
    return wrapper


class MemoryAccess:
    """The process-wide memory store of the harness (the same object the sessions use: ``harness_memory`` keeps
    one store per directory and embedding model), built on the first admin request."""

    def __init__(self, harness_cfg: dict[str, Any]):
        mem = dict(harness_cfg.get("memory") or {})
        self.factory = mem.get("factory")
        self.kwargs = dict(mem.get("kwargs") or {})
        self.configured = bool(harness_cfg.get("enabled")) and bool(self.factory) and self.kwargs.get("enabled", True) is not False
        self._store: Any = None
        self._lock = asyncio.Lock()

    async def store(self) -> Any:
        from alicization.harness.memory.store import MemoryStore
        if not self.configured:
            raise ApiError("not_configured", "这个服务器没有配置 harness 记忆", 404)
        async with self._lock:
            if self._store is None:
                bound = await asyncio.to_thread(lambda: load_factory(self.factory)(**self.kwargs))
                st = getattr(bound, "store", None)
                if not isinstance(st, MemoryStore):
                    self.configured = False
                    raise ApiError("not_configured", "这个服务器的记忆实现不支持网页编辑", 404)
                self._store = st
            elif self._store._closed:
                bound = await asyncio.to_thread(lambda: load_factory(self.factory)(**self.kwargs))
                self._store = bound.store
            return self._store


def install_admin_routes(app: FastAPI, *, catalog: PersonaCatalog | None,
                         harness_cfg: dict[str, Any] | None,
                         voices: VoiceCatalog | None = None,
                         tts_sockets: dict[str, str | None] | None = None) -> DeskHub:
    """Add the admin routes to ``app`` (before the static mount) and return the hub of open sessions."""
    hub = DeskHub()
    app.state.desk_hub = hub
    memory = MemoryAccess(dict(harness_cfg or {}))
    app.state.admin_memory = memory
    app.state.voice_catalog = voices
    tts_socks: dict[str, str | None] = dict(tts_sockets or {})
    prepare_sem = asyncio.Semaphore(1)

    def need_catalog() -> PersonaCatalog:
        if catalog is None:
            raise ApiError("not_configured", "这个服务器没有人格目录", 404)
        return catalog

    # ------------------------------------------------------------------ personas
    @app.post("/api/personas/preview")
    @guarded
    async def persona_preview(request: Request) -> Any:
        cat = need_catalog()
        body = await read_json(request)

        def run() -> dict[str, Any]:
            from alicization.harness.prompting import card_prompts, parse_card
            spec = parse_card(body.get("yaml"))
            return {"label": spec.name, "prompt": card_prompts(spec, localized_card=cat.localized_card)}
        return await asyncio.to_thread(run)

    @app.put("/api/personas/default")
    @guarded
    async def persona_set_default(request: Request) -> Any:
        cat = need_catalog()
        body = await read_json(request)
        return await asyncio.to_thread(cat.set_default, body.get("id"))

    @app.get("/api/personas/{pid}")
    @guarded
    async def persona_get(pid: str, request: Request) -> Any:
        enforce_same_origin(request)
        return await asyncio.to_thread(need_catalog().detail, pid)

    @app.put("/api/personas/{pid}")
    @guarded
    async def persona_put(pid: str, request: Request) -> Any:
        cat = need_catalog()
        if not cat.writable:
            raise ApiError("not_configured", "这个服务器没有配置 personas.user_dir，人格卡只读", 404)
        body = await read_json(request)
        out = await asyncio.to_thread(cat.save, pid, body.get("yaml"))
        out["sessions_updated"] = hub.persona_changed(pid)
        return out

    @app.delete("/api/personas/{pid}")
    @guarded
    async def persona_delete(pid: str, request: Request) -> Any:
        enforce_same_origin(request)
        cat = need_catalog()
        if not cat.writable:
            raise ApiError("not_configured", "这个服务器没有配置 personas.user_dir，人格卡只读", 404)
        out = await asyncio.to_thread(cat.delete, pid)
        out["sessions_updated"] = hub.persona_changed(pid)
        return out

    # ------------------------------------------------------------------ memory
    async def changed(uid: str, out: dict[str, Any]) -> dict[str, Any]:
        if out.get("changed", True) and not out.get("unchanged") and not out.get("duplicate"):
            out["sessions_refreshed"] = hub.memory_changed(uid)
        else:
            out["sessions_refreshed"] = 0
        return out

    def flat(res: dict[str, Any]) -> dict[str, Any]:
        """``{"item": {...}, flags}`` -> the item's fields with the flags next to them."""
        return {**res.pop("item"), **res}

    @app.get("/api/memory/users")
    @guarded
    async def memory_users(request: Request) -> Any:
        enforce_same_origin(request)
        st = await memory.store()
        return {"items": await asyncio.to_thread(st.list_users)}

    @app.get("/api/memory")
    @guarded
    async def memory_get(request: Request) -> Any:
        enforce_same_origin(request)
        st = await memory.store()
        uid = valid_user_id(request.query_params.get("user_id"))
        from alicization.harness.memory.consolidate import FACT_KEYS
        data = await asyncio.to_thread(st.export, uid)
        return {"user_id": uid, **data, "keys": list(FACT_KEYS)}

    @app.post("/api/memory/facts")
    @guarded
    async def memory_fact_add(request: Request) -> Any:
        st = await memory.store()
        body = await read_json(request)
        uid = valid_user_id(body.get("user_id"))
        res = await asyncio.to_thread(st.add_fact_web, uid, body.get("text"), body.get("key"))
        return await changed(uid, flat(res))

    @app.patch("/api/memory/facts/{rid}")
    @guarded
    async def memory_fact_edit(rid: str, request: Request) -> Any:
        st = await memory.store()
        fid = row_id(rid)
        body = await read_json(request)
        uid = valid_user_id(body.get("user_id"))
        if body.get("text") is None and body.get("key") is None:
            raise ApiError("invalid_body", "至少要给 text 或 key 之一")
        res = await asyncio.to_thread(st.edit_fact_web, uid, fid, body.get("text"), body.get("key"))
        return await changed(uid, flat(res))

    @app.delete("/api/memory/facts/{rid}")
    @guarded
    async def memory_fact_delete(rid: str, request: Request) -> Any:
        enforce_same_origin(request)
        st = await memory.store()
        fid = row_id(rid)
        uid = valid_user_id(request.query_params.get("user_id"))
        return await changed(uid, await asyncio.to_thread(st.retract_fact_web, uid, fid))

    @app.post("/api/memory/near_items")
    @guarded
    async def memory_near_add(request: Request) -> Any:
        st = await memory.store()
        body = await read_json(request)
        uid = valid_user_id(body.get("user_id"))
        res = await asyncio.to_thread(st.add_near_web, uid, body.get("text"), body.get("status"),
                                      body.get("event_date"), body.get("expires"))
        return await changed(uid, flat(res))

    @app.patch("/api/memory/near_items/{rid}")
    @guarded
    async def memory_near_edit(rid: str, request: Request) -> Any:
        st = await memory.store()
        nid = row_id(rid)
        body = await read_json(request)
        uid = valid_user_id(body.get("user_id"))
        fields = {k: body[k] for k in ("text", "status", "event_date", "expires", "kind", "ttl_days", "structured") if k in body}
        if "text" in fields and fields["text"] is None:
            fields.pop("text")
        if "status" in fields and fields["status"] is None:
            fields.pop("status")
        if not fields:
            raise ApiError("invalid_body", "至少要给 text、status、event_date、expires、kind、ttl_days、structured 之一")
        res = await asyncio.to_thread(st.edit_near_web, uid, nid, fields)
        return await changed(uid, flat(res))

    @app.delete("/api/memory/near_items/{rid}")
    @guarded
    async def memory_near_delete(rid: str, request: Request) -> Any:
        enforce_same_origin(request)
        st = await memory.store()
        nid = row_id(rid)
        uid = valid_user_id(request.query_params.get("user_id"))
        return await changed(uid, await asyncio.to_thread(st.retract_near_web, uid, nid))

    @app.delete("/api/memory/episodes/{rid}")
    @guarded
    async def memory_episode_delete(rid: str, request: Request) -> Any:
        enforce_same_origin(request)
        st = await memory.store()
        eid = row_id(rid)
        uid = valid_user_id(request.query_params.get("user_id"))
        return await changed(uid, await asyncio.to_thread(st.retract_episode_web, uid, eid))

    # ------------------------------------------------------------------ self-hosted custom voices
    def need_voices() -> VoiceCatalog:
        if voices is None:
            raise ApiError("not_configured", "这个服务器未初始化自定义音色目录", 404)
        return voices

    @app.get("/api/voices")
    @guarded
    async def voices_list(request: Request) -> Response:
        enforce_same_origin(request)
        vc = need_voices()
        snap = await asyncio.to_thread(vc.snapshot)
        return JSONResponse(snap, headers={"Cache-Control": "no-store"})

    @app.post("/api/voices")
    @guarded
    async def voices_upload(request: Request) -> Any:
        enforce_same_origin(request, require_custom_header=True)
        vc = need_voices()
        if not vc.writable:
            raise ApiError("not_configured", "这台服务器未开启自定义声音上传（仅自部署并在 .env 设置 ALICIZATION_CUSTOM_VOICES_DIR 或配置 tts.custom_dir 后可用）", 404)
        form = await read_bounded_form(request)
        try:
            upload_file = form.get("audio")
            if upload_file is None or not hasattr(upload_file, "read"):
                raise ApiError("missing_audio", "请选择要上传的音频文件（表单字段 audio）", 400)
            chunks: list[bytes] = []
            total = 0
            while True:
                piece = await upload_file.read(65536)
                if not piece:
                    break
                total += len(piece)
                if total > MAX_UPLOAD_BYTES:
                    raise ApiError("file_too_large", f"音频文件不能超过 {MAX_UPLOAD_BYTES // (1024 * 1024)} MB", 413)
                chunks.append(piece)
            audio_bytes = b"".join(chunks)
            lang = form.get("lang")
            text = form.get("text")
            name = form.get("name")
            raw_act = form.get("activate")
            activate = True if raw_act is None else str(raw_act).strip().lower() not in ("0", "false", "no", "off")
            filename = getattr(upload_file, "filename", "") or ""
        finally:
            await form.close()
        out = await asyncio.to_thread(
            vc.upload,
            lang=lang,
            audio_bytes=audio_bytes,
            filename=filename,
            text=text,
            name=name,
            activate=activate,
)
        out["sessions_updated"] = hub.voice_changed() if activate else 0
        return JSONResponse(out, headers={"Cache-Control": "no-store"})

    @app.put("/api/voices/active")
    @guarded
    async def voices_set_active(request: Request) -> Any:
        enforce_same_origin(request, require_custom_header=True)
        vc = need_voices()
        if not vc.writable:
            raise ApiError("not_configured", "这台服务器未开启自定义声音上传（仅自部署并在 .env 设置 ALICIZATION_CUSTOM_VOICES_DIR 或配置 tts.custom_dir 后可用）", 404)
        body = await read_json(request)
        snap = await asyncio.to_thread(vc.set_active, lang=body.get("lang"), voice_id=body.get("voice_id"))
        snap["sessions_updated"] = hub.voice_changed()
        return JSONResponse(snap, headers={"Cache-Control": "no-store"})

    @app.post("/api/voices/{vid}/prepare")
    @guarded
    async def voices_prepare(vid: str, request: Request) -> Response:
        enforce_same_origin(request, require_custom_header=True)
        vc = need_voices()
        if not vc.writable:
            raise ApiError("not_configured", "这台服务器未开启自定义声音上传（仅自部署并在 .env 设置 ALICIZATION_CUSTOM_VOICES_DIR 或配置 tts.custom_dir 后可用）", 404)
        ctype = (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
        body: dict[str, Any] = await read_json(request) if ctype == "application/json" else {}
        activate = bool(body.get("activate", True))
        ref = await asyncio.to_thread(vc.voice_reference, vid)
        lang = ref["lang"]
        sock = tts_socks.get("ja") if lang == "ja" else (tts_socks.get("multi") or tts_socks.get("ja"))

        async def stream_progress():
            def ndjson(payload: dict[str, Any]) -> bytes:
                return (json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8")

            t0 = time.monotonic()
            warm_ms: float | None = None
            warm_skipped = False
            codec_frames: int | None = None
            modes_warmed: list[str] = []
            try:
                yield ndjson({"stage": "queued", "progress": 30})
                if sock and os.path.exists(sock):
                    deadline = time.monotonic() + float(PREPARE_WARM_TIMEOUT_S)
                    sem_acquired = False
                    try:
                        rem_sem = max(0.01, deadline - time.monotonic())
                        await asyncio.wait_for(prepare_sem.acquire(), timeout=rem_sem)
                        sem_acquired = True
                    except asyncio.TimeoutError:
                        warm_skipped = True
                        log.warning("voice prepare queue timed out after %.1fs for %s (%s)", PREPARE_WARM_TIMEOUT_S, vid, lang)
                    if sem_acquired:
                        client = TtsClient(sock)
                        try:
                            await client.connect(retries=2)
                            yield ndjson({"stage": "encoding", "progress": 42})

                            # Stream live progress from worker while bounding total wait time
                            q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
                            warm_err: list[Exception] = []
                            warm_done = False

                            async def _pump():
                                nonlocal warm_ms, codec_frames, modes_warmed, warm_done
                                try:
                                    async for ev in client.warm_ref(
                                        ref["reference_audio"], ref["reference_text"], lang=lang
):
                                        if ev.get("done"):
                                            warm_done = True
                                            err_text = ev.get("error")
                                            if err_text:
                                                warm_err.append(RuntimeError(str(err_text)))
                                            elif ev.get("cancelled") or ev.get("ok") is False:
                                                warm_err.append(RuntimeError("warm_ref cancelled or failed"))
                                            else:
                                                warm_ms = ev.get("total_ms")
                                                codec_frames = ev.get("codec_frames")
                                                modes_warmed = list(ev.get("modes") or [])
                                        else:
                                            await q.put(ev)
                                except Exception as exc:  # noqa: BLE001
                                    warm_err.append(exc)
                                finally:
                                    q.put_nowait(None)

                            task = asyncio.create_task(_pump())
                            try:
                                while True:
                                    rem = deadline - time.monotonic()
                                    if rem <= 0:
                                        task.cancel()
                                        warm_skipped = True
                                        log.warning("voice prepare timed out after %.1fs for %s (%s)", PREPARE_WARM_TIMEOUT_S, vid, lang)
                                        break
                                    try:
                                        ev = await asyncio.wait_for(q.get(), timeout=rem)
                                    except asyncio.TimeoutError:
                                        task.cancel()
                                        warm_skipped = True
                                        log.warning("voice prepare timed out after %.1fs for %s (%s)", PREPARE_WARM_TIMEOUT_S, vid, lang)
                                        break
                                    if ev is None:
                                        break
                                    stg = str(ev.get("stage") or "prefill")
                                    raw_p = float(ev.get("progress") or 0.5)
                                    pct = max(42, min(88, int(round(30 + raw_p * 62))))
                                    msg_ev: dict[str, Any] = {"stage": stg, "progress": pct}
                                    if ev.get("mode"):
                                        msg_ev["mode"] = ev["mode"]
                                    yield ndjson(msg_ev)
                            finally:
                                if not task.done():
                                    task.cancel()
                                try:
                                    await task
                                except BaseException:  # noqa: BLE001
                                    pass
                            if not warm_skipped and warm_err:
                                exc = warm_err[0]
                                msg = str(exc)
                                low = msg.lower()
                                if (
                                    isinstance(exc, (OSError, ConnectionError))
                                    or "unknown op warm_ref" in low
                                    or "connection closed" in low
):
                                    warm_skipped = True
                                    log.warning("voice warm_ref skipped for %s (%s): %s", vid, lang, msg)
                                else:
                                    log.warning("voice warm_ref failed for %s (%s): %s", vid, lang, msg)
                                    yield ndjson({
                                        "stage": "error",
                                        "progress": 0,
                                        "error": {"code": "warm_failed", "message": "参考音频预处理失败，请检查音频文件后重试"},
                                    })
                                    return
                            elif not warm_skipped and not warm_done:
                                warm_skipped = True
                        except (OSError, ConnectionError) as exc:
                            warm_skipped = True
                            log.warning("TTS socket unavailable during voice prepare (%s): %s", sock, exc)
                        finally:
                            client.close()
                            prepare_sem.release()
                else:
                    warm_skipped = True

                yield ndjson({"stage": "activating", "progress": 92})
                if activate:
                    snap = await asyncio.to_thread(vc.set_active, lang=lang, voice_id=vid)
                    sessions_updated = hub.voice_changed()
                else:
                    snap = await asyncio.to_thread(vc.snapshot)
                    sessions_updated = 0
                total_ms = round((time.monotonic() - t0) * 1000.0, 1)
                yield ndjson({
                    "stage": "done",
                    "progress": 100,
                    "ok": True,
                    "warm_ms": warm_ms if warm_ms is not None else total_ms,
                    "total_ms": total_ms,
                    "warm_skipped": warm_skipped,
                    "codec_frames": codec_frames,
                    "modes": modes_warmed,
                    "sessions_updated": sessions_updated,
                    "snapshot": snap,
                })
            except VoiceError as exc:
                yield ndjson({"stage": "error", "progress": 0, "error": {"code": exc.code, "message": exc.message}})
            except Exception:  # noqa: BLE001
                log.exception("voice prepare failed for %s", vid)
                yield ndjson({"stage": "error", "progress": 0, "error": {"code": "prepare_failed", "message": "参考音频预处理失败，请稍后重试"}})

        return StreamingResponse(
            stream_progress(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
)

    @app.delete("/api/voices/{vid}")
    @guarded
    async def voices_delete(vid: str, request: Request) -> Any:
        enforce_same_origin(request, require_custom_header=True)
        vc = need_voices()
        if not vc.writable:
            raise ApiError("not_configured", "这台服务器未开启自定义声音上传（仅自部署并在 .env 设置 ALICIZATION_CUSTOM_VOICES_DIR 或配置 tts.custom_dir 后可用）", 404)
        out = await asyncio.to_thread(vc.delete, vid)
        out["sessions_updated"] = hub.voice_changed() if out.get("was_active") else 0
        return JSONResponse(out, headers={"Cache-Control": "no-store"})

    @app.get("/api/voices/{vid}/audio")
    @guarded
    async def voices_audio(vid: str, request: Request) -> Response:
        enforce_same_origin(request)
        vc = need_voices()
        path = await asyncio.to_thread(vc.audio_path, vid)
        return FileResponse(
            str(path),
            media_type="audio/wav",
            headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
)

    return hub
