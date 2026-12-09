#!/usr/bin/env python3
"""Local web server & dashboard for browsing SimToolReal interactive_viewer HTML rollouts.

Features:
- Auto-discovers all `interactive_viewer/*.html` files under `outputs/` (live-refreshable).
- Modern dark-mode web UI with run grouping, search/filter, Prev/Next step navigation,
  and embedded full-screen Three.js 3D viewer.
- On-the-fly local asset rewriting:
  * Rewrites GitHub raw robot URDF/mesh URLs -> `/local_assets/...` (instant local loading).
  * Resolves OakInk object relative mesh paths (`visual.obj`, `collision/...`) -> `/oakink/...`
    so every OakInk tool renders properly in the browser.

Usage:
    python3 scripts/viewer_server.py --port 8088
"""

from __future__ import annotations

import argparse
import html
import json
import mimetypes
import os
import re
import time
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = REPO_ROOT / "outputs"
ASSETS_DIR = REPO_ROOT / "assets"
OAKINK_DIR = Path("/home/szc/data/simtoolreal_oakink_assets")
OAKINK_UNSEEN_DIR = Path("/home/szc/data/simtoolreal_oakink_unseen_assets")
OAKINK_EXTRA7_DIR = Path("/home/szc/data/simtoolreal_oakink_assets_extra7")
OAKINK_UNSEEN_EXTRA6_DIR = Path("/home/szc/data/simtoolreal_oakink_unseen_extra6")

GITHUB_RAW_PREFIX = "https://raw.githubusercontent.com/tylerlum/simtoolreal/main/assets/"

_STEP_RE = re.compile(r"step_(\d+)")
_ROBOT_NAME_RE = re.compile(r'<robot\s+name=\\?"([^"\\]+)')


def build_oakink_index(oakink_dirs: list[tuple[str, Path]]) -> dict[str, tuple[str, str]]:
    """Map URDF `<robot name="...">` -> (url_prefix, relative_dir)."""
    index: dict[str, tuple[str, str]] = {}
    for url_prefix, oakink_dir in oakink_dirs:
        if not oakink_dir.is_dir():
            continue
        for urdf_path in oakink_dir.glob("*/*/*.urdf"):
            rel_dir = urdf_path.parent.relative_to(oakink_dir).as_posix()
            cat = urdf_path.parent.parent.name
            obj_id = urdf_path.parent.name
            index.setdefault(f"{cat}_{obj_id}", (url_prefix, rel_dir))
            try:
                head = urdf_path.read_text(encoding="utf-8", errors="ignore")[:512]
                m = _ROBOT_NAME_RE.search(head)
                if m:
                    index.setdefault(m.group(1), (url_prefix, rel_dir))
            except OSError:
                pass
    return index


OAKINK_INDEX = build_oakink_index([
    ("/oakink", OAKINK_DIR),
    ("/oakink_unseen", OAKINK_UNSEEN_DIR),
    ("/oakink_extra7", OAKINK_EXTRA7_DIR),
    ("/oakink_unseen_extra6", OAKINK_UNSEEN_EXTRA6_DIR),
])


def _extract_object_name(html_path: Path) -> str:
    try:
        chunk = html_path.read_text(encoding="utf-8", errors="ignore")[:40000]
        names = _ROBOT_NAME_RE.findall(chunk)
        for n in names:
            if n not in ("box", "table", "table_narrow"):
                return n
    except OSError:
        pass
    return ""


def discover_viewers() -> list[dict]:
    """Scan `outputs/` for all `interactive_viewer/*.html` files, newest first."""
    items: list[dict] = []
    if not OUTPUTS_DIR.is_dir():
        return items
    for html_path in OUTPUTS_DIR.glob("*/*/interactive_viewer/*.html"):
        try:
            st = html_path.stat()
        except OSError:
            continue
        rel = html_path.relative_to(OUTPUTS_DIR).as_posix()
        parts = html_path.relative_to(OUTPUTS_DIR).parts
        run_id = f"{parts[0]}/{parts[1]}" if len(parts) >= 2 else "unknown"
        m_step = _STEP_RE.search(html_path.name)
        step = int(m_step.group(1)) if m_step else -1
        items.append(
            {
                "rel_path": rel,
                "run_id": run_id,
                "filename": html_path.name,
                "step": step,
                "object_name": _extract_object_name(html_path),
                "size_kb": round(st.st_size / 1024.0, 1),
                "mtime": st.st_mtime,
                "mtime_str": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
    items.sort(key=lambda x: (x["run_id"], x["step"], x["mtime"]), reverse=True)
    return items


def rewrite_viewer_html(raw_html: str) -> str:
    """Rewrite robot GitHub URLs and OakInk relative mesh paths to local server endpoints."""
    # 1. Serve robot URDF & meshes locally instead of fetching from GitHub
    out = raw_html.replace(GITHUB_RAW_PREFIX, "/local_assets/")

    # 2. Resolve OakInk object relative mesh filenames (inside JSON-escaped embedded URDF strings)
    names = _ROBOT_NAME_RE.findall(out[:40000])
    obj_match = None
    for n in names:
        if n in OAKINK_INDEX:
            obj_match = OAKINK_INDEX[n]
            break

    if obj_match:
        url_prefix, obj_rel_dir = obj_match
        prefix = f"{url_prefix}/{obj_rel_dir}/"

        def _repl_mesh(match: re.Match) -> str:
            quote_esc = match.group(1)  # either `\"` or `"`
            fname = match.group(2)
            if fname.startswith(("http://", "https://", "data:", "/", "package://")):
                return match.group(0)
            return f"filename={quote_esc}{prefix}{fname}{quote_esc}"

        out = re.sub(r'filename=(\\?")([^"\\]+)\1', _repl_mesh, out)

    return out


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>SimToolReal Interactive Viewer Hub</title>
<style>
  :root {
    --bg: #0d1117;
    --panel: #161b22;
    --panel-2: #1c222b;
    --border: #2b323d;
    --text: #e6edf3;
    --muted: #8b949e;
    --accent: #58a6ff;
    --accent-dim: rgba(88, 166, 255, 0.14);
    --green: #3fb950;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    background: var(--bg);
    color: var(--text);
    height: 100vh;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  header {
    height: 52px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0 16px;
    gap: 12px;
    flex-shrink: 0;
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 600;
    font-size: 15px;
    letter-spacing: 0.2px;
  }
  .dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 8px var(--green);
  }
  .controls {
    display: flex;
    align-items: center;
    gap: 8px;
  }
  button, select {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 11px;
    font-size: 12.5px;
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }
  button:hover { border-color: var(--accent); background: #222934; }
  button.primary { border-color: var(--accent); color: var(--accent); }
  button:disabled { opacity: 0.45; cursor: not-allowed; }
  .toggle-label {
    display: flex;
    align-items: center;
    gap: 5px;
    font-size: 12.5px;
    color: var(--muted);
    user-select: none;
    cursor: pointer;
  }
  .main {
    flex: 1;
    display: flex;
    min-height: 0;
  }
  aside {
    width: 330px;
    background: var(--panel);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
    flex-shrink: 0;
  }
  .search-box {
    padding: 10px 12px;
    border-bottom: 1px solid var(--border);
  }
  .search-box input {
    width: 100%;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 10px;
    font-size: 13px;
    outline: none;
  }
  .search-box input:focus { border-color: var(--accent); }
  .stats-bar {
    padding: 6px 12px;
    font-size: 11.5px;
    color: var(--muted);
    border-bottom: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
  }
  .list {
    flex: 1;
    overflow-y: auto;
    padding: 8px;
  }
  .run-group { margin-bottom: 12px; }
  .run-header {
    font-size: 11.5px;
    font-weight: 600;
    color: var(--muted);
    padding: 4px 6px 6px;
    display: flex;
    justify-content: space-between;
    text-transform: uppercase;
    letter-spacing: 0.4px;
  }
  .item {
    padding: 8px 10px;
    border-radius: 7px;
    border: 1px solid transparent;
    cursor: pointer;
    margin-bottom: 4px;
    transition: background 0.12s, border-color 0.12s;
  }
  .item:hover { background: var(--panel-2); }
  .item.active {
    background: var(--accent-dim);
    border-color: var(--accent);
  }
  .item-top {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 6px;
    margin-bottom: 3px;
  }
  .step-title {
    font-size: 13px;
    font-weight: 600;
    color: var(--text);
  }
  .badge {
    font-size: 11px;
    padding: 1px 6px;
    border-radius: 10px;
    background: rgba(63, 185, 80, 0.15);
    color: var(--green);
    max-width: 145px;
    overflow: hidden;
    text-overflow: ellipsis;
    white-space: nowrap;
  }
  .item-meta {
    font-size: 11.5px;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
  }
  .viewer-pane {
    flex: 1;
    display: flex;
    flex-direction: column;
    min-width: 0;
    background: #090c10;
  }
  .viewer-bar {
    height: 38px;
    background: var(--panel-2);
    border-bottom: 1px solid var(--border);
    padding: 0 14px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    font-size: 12.5px;
    color: var(--muted);
    flex-shrink: 0;
  }
  .viewer-bar strong { color: var(--text); font-weight: 500; }
  iframe {
    flex: 1;
    width: 100%;
    border: none;
    background: #0b0e14;
  }
  .empty {
    flex: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    color: var(--muted);
    font-size: 14px;
    flex-direction: column;
    gap: 8px;
  }
</style>
</head>
<body>
  <header>
    <div class="brand">
      <span class="dot"></span>
      <span>SimToolReal Interactive Viewer Hub</span>
    </div>
    <div class="controls">
      <button id="prevBtn" title="上一个 (↑)">◀ 上一个</button>
      <button id="nextBtn" title="下一个 (↓)">下一个 ▶</button>
      <label class="toggle-label">
        <input type="checkbox" id="autoRefresh" checked />
        自动刷新 (10s)
      </label>
      <button id="refreshBtn">⟳ 刷新列表</button>
      <button id="openTabBtn" class="primary" disabled>↗ 新标签打开</button>
    </div>
  </header>

  <div class="main">
    <aside>
      <div class="search-box">
        <input type="text" id="searchInput" placeholder="搜索 run 日期、step 或物体名..." />
      </div>
      <div class="stats-bar">
        <span id="countLabel">加载中...</span>
        <span id="updatedLabel"></span>
      </div>
      <div class="list" id="fileList"></div>
    </aside>

    <section class="viewer-pane">
      <div class="viewer-bar">
        <span id="currentMeta">未选择 Rollout</span>
        <span id="shortcutHint">快捷键：↑ / ↓ 切换</span>
      </div>
      <div class="empty" id="emptyState">
        <div>暂无可预览的 HTML Rollout</div>
        <div style="font-size:12px;">训练开启 --capture_viewer 后会自动出现在左侧列表</div>
      </div>
      <iframe id="viewerFrame" style="display:none;"></iframe>
    </section>
  </div>

<script>
  let allItems = [];
  let filteredItems = [];
  let selectedPath = null;

  const fileListEl = document.getElementById("fileList");
  const searchEl = document.getElementById("searchInput");
  const countEl = document.getElementById("countLabel");
  const updatedEl = document.getElementById("updatedLabel");
  const frameEl = document.getElementById("viewerFrame");
  const emptyEl = document.getElementById("emptyState");
  const metaEl = document.getElementById("currentMeta");
  const openTabBtn = document.getElementById("openTabBtn");
  const prevBtn = document.getElementById("prevBtn");
  const nextBtn = document.getElementById("nextBtn");

  function selectItem(relPath) {
    selectedPath = relPath;
    const item = allItems.find(x => x.rel_path === relPath);
    if (!item) return;
    const url = "/view/" + encodeURI(relPath);
    frameEl.style.display = "block";
    emptyEl.style.display = "none";
    if (frameEl.getAttribute("data-src") !== url) {
      frameEl.src = url;
      frameEl.setAttribute("data-src", url);
    }
    metaEl.innerHTML = `<strong>${item.run_id}</strong> &nbsp;/&nbsp; Step ${item.step >= 0 ? item.step.toLocaleString() : item.filename} ${item.object_name ? `&nbsp;·&nbsp; <span style="color:#3fb950">${item.object_name}</span>` : ""} &nbsp;·&nbsp; ${item.mtime_str}`;
    openTabBtn.disabled = false;
    renderList();
    updateNavButtons();
  }

  function updateNavButtons() {
    const idx = filteredItems.findIndex(x => x.rel_path === selectedPath);
    prevBtn.disabled = idx <= 0;
    nextBtn.disabled = idx < 0 || idx >= filteredItems.length - 1;
  }

  function renderList() {
    const q = searchEl.value.trim().toLowerCase();
    filteredItems = allItems.filter(it => {
      if (!q) return true;
      return (
        it.run_id.toLowerCase().includes(q) ||
        it.filename.toLowerCase().includes(q) ||
        String(it.step).includes(q) ||
        (it.object_name || "").toLowerCase().includes(q)
      );
    });
    countEl.textContent = `共 ${filteredItems.length} 份 Rollout`;

    const groups = new Map();
    for (const it of filteredItems) {
      if (!groups.has(it.run_id)) groups.set(it.run_id, []);
      groups.get(it.run_id).push(it);
    }

    fileListEl.innerHTML = "";
    for (const [runId, items] of groups.entries()) {
      const grp = document.createElement("div");
      grp.className = "run-group";
      grp.innerHTML = `<div class="run-header"><span>${runId}</span><span>${items.length}</span></div>`;
      for (const it of items) {
        const div = document.createElement("div");
        div.className = "item" + (it.rel_path === selectedPath ? " active" : "");
        const title = it.step >= 0 ? `Step ${it.step.toLocaleString()}` : it.filename;
        div.innerHTML = `
          <div class="item-top">
            <span class="step-title">${title}</span>
            ${it.object_name ? `<span class="badge" title="${it.object_name}">${it.object_name}</span>` : ""}
          </div>
          <div class="item-meta">
            <span>${it.mtime_str.slice(5)}</span>
            <span>${it.size_kb} KB</span>
          </div>
        `;
        div.onclick = () => selectItem(it.rel_path);
        grp.appendChild(div);
      }
      fileListEl.appendChild(grp);
    }
    updateNavButtons();
  }

  async function fetchList(autoSelectFirst = false) {
    try {
      const res = await fetch("/api/list");
      const data = await res.json();
      const prevLen = allItems.length;
      allItems = data.items || [];
      updatedEl.textContent = new Date().toLocaleTimeString();
      renderList();
      if ((autoSelectFirst || (!selectedPath && allItems.length > 0)) && filteredItems.length > 0) {
        selectItem(filteredItems[0].rel_path);
      } else if (prevLen === 0 && allItems.length > 0 && !selectedPath) {
        selectItem(allItems[0].rel_path);
      }
    } catch (err) {
      countEl.textContent = "加载失败";
    }
  }

  searchEl.addEventListener("input", renderList);
  document.getElementById("refreshBtn").onclick = () => fetchList(false);
  openTabBtn.onclick = () => {
    if (selectedPath) window.open("/view/" + encodeURI(selectedPath), "_blank");
  };
  prevBtn.onclick = () => {
    const idx = filteredItems.findIndex(x => x.rel_path === selectedPath);
    if (idx > 0) selectItem(filteredItems[idx - 1].rel_path);
  };
  nextBtn.onclick = () => {
    const idx = filteredItems.findIndex(x => x.rel_path === selectedPath);
    if (idx >= 0 && idx < filteredItems.length - 1) selectItem(filteredItems[idx + 1].rel_path);
  };
  window.addEventListener("keydown", (e) => {
    if (document.activeElement === searchEl) return;
    if (e.key === "ArrowUp") { prevBtn.click(); e.preventDefault(); }
    if (e.key === "ArrowDown") { nextBtn.click(); e.preventDefault(); }
  });

  fetchList(true);
  setInterval(() => {
    if (document.getElementById("autoRefresh").checked) fetchList(false);
  }, 10000);
</script>
</body>
</html>
"""


class ViewerHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args) -> None:  # noqa: A002
        return  # Keep logs quiet unless error

    def _send_bytes(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, base_dir: Path, rel_path: str) -> None:
        try:
            target = (base_dir / unquote(rel_path)).resolve()
            base_resolved = base_dir.resolve()
            if not str(target).startswith(str(base_resolved)) or not target.is_file():
                self._send_bytes(b"Not Found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)
                return
            mime, _ = mimetypes.guess_type(str(target))
            if target.suffix.lower() in (".urdf", ".xml"):
                mime = "application/xml; charset=utf-8"
            elif target.suffix.lower() in (".obj", ".mtl"):
                mime = "text/plain; charset=utf-8"
            elif target.suffix.lower() == ".stl":
                mime = "application/octet-stream"
            elif not mime:
                mime = "application/octet-stream"
            self._send_bytes(target.read_bytes(), mime)
        except OSError as exc:
            self._send_bytes(str(exc).encode("utf-8"), "text/plain; charset=utf-8", HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path in ("/", "/index.html"):
            self._send_bytes(INDEX_HTML.encode("utf-8"), "text/html; charset=utf-8")
            return

        if path == "/api/list":
            payload = json.dumps({"items": discover_viewers()}, ensure_ascii=False).encode("utf-8")
            self._send_bytes(payload, "application/json; charset=utf-8")
            return

        if path.startswith("/view/"):
            rel = unquote(path[len("/view/") :])
            target = (OUTPUTS_DIR / rel).resolve()
            if not str(target).startswith(str(OUTPUTS_DIR.resolve())) or not target.is_file():
                self._send_bytes(b"Viewer HTML not found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)
                return
            raw = target.read_text(encoding="utf-8", errors="ignore")
            rewritten = rewrite_viewer_html(raw)
            self._send_bytes(rewritten.encode("utf-8"), "text/html; charset=utf-8")
            return

        if path.startswith("/local_assets/"):
            self._serve_file(ASSETS_DIR, path[len("/local_assets/") :])
            return

        if path.startswith("/oakink/"):
            self._serve_file(OAKINK_DIR, path[len("/oakink/") :])
            return

        if path.startswith("/oakink_unseen/"):
            self._serve_file(OAKINK_UNSEEN_DIR, path[len("/oakink_unseen/") :])
            return

        if path.startswith("/oakink_extra7/"):
            self._serve_file(OAKINK_EXTRA7_DIR, path[len("/oakink_extra7/") :])
            return

        if path.startswith("/oakink_unseen_extra6/"):
            self._serve_file(OAKINK_UNSEEN_EXTRA6_DIR, path[len("/oakink_unseen_extra6/") :])
            return

        self._send_bytes(b"Not Found", "text/plain; charset=utf-8", HTTPStatus.NOT_FOUND)


def main() -> None:
    parser = argparse.ArgumentParser(description="Local web server for SimToolReal interactive_viewer HTMLs.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8088)
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), ViewerHandler)
    print(
        f"[viewer_server] Serving SimToolReal Interactive Viewer Hub on http://{args.host}:{args.port} "
        f"(indexed {len(OAKINK_INDEX)} OakInk objects)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
