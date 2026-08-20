"""FastAPI web UI for Mini Agent Harness.

Note: the POST handler runs the agent synchronously inside an async route.
This keeps the demo simple but means a long-running task blocks the worker.
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

from fastapi import FastAPI, Form, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mini_agent.agent import run_agent  # noqa: E402
from mini_agent.config import load_config  # noqa: E402

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("server")

app = FastAPI(title="Mini Agent Harness", version="0.2.0")
templates = Jinja2Templates(directory=str(ROOT / "templates"))


def _history_dirs(config_trace_dir: str) -> list[Path]:
    return [Path(config_trace_dir), Path("logs")]


def load_recent_logs(limit: int = 10) -> list[dict]:
    """Load recent traces for the history sidebar."""
    cfg = load_config()
    entries: list[tuple[float, dict]] = []

    for log_dir in _history_dirs(cfg.agent.trace_dir):
        if not log_dir.exists():
            continue
        for file in log_dir.glob("*.json"):
            if file.name.endswith(".tmp"):
                continue
            try:
                data = json.loads(file.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue

            # Support both v0.2 traces and legacy run_*.json logs.
            if "task_id" in data:
                entries.append(
                    (
                        file.stat().st_mtime,
                        {
                            "file": file.name,
                            "timestamp": data.get("started_at", ""),
                            "user_input": data.get("goal", ""),
                            "answer": data.get("final_answer") or "",
                        },
                    )
                )
            else:
                entries.append(
                    (
                        file.stat().st_mtime,
                        {
                            "file": file.name,
                            "timestamp": data.get("timestamp", ""),
                            "user_input": data.get("user_input", ""),
                            "answer": data.get("result", {}).get("answer", "") or "",
                        },
                    )
                )

    entries.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in entries[:limit]]


def load_log_file(filename: str) -> dict | None:
    """Load a single history/trace file and normalize to UI result shape."""
    if "/" in filename or "\\" in filename or ".." in filename:
        return None

    cfg = load_config()
    for log_dir in _history_dirs(cfg.agent.trace_dir):
        path = log_dir / filename
        if not path.exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None

        if "result" in data and "user_input" in data:
            return data

        # v0.2 structured trace → UI shape
        status = data.get("status")
        ok = status == "succeeded"
        return {
            "user_input": data.get("goal", ""),
            "result": {
                "ok": ok,
                "answer": data.get("final_answer"),
                "error": data.get("failure_reason"),
                "trace": data.get("ui_trace") or [],
                "log_file": str(path),
                "status": status,
                "task_id": data.get("task_id"),
            },
        }
    return None


@app.get("/", response_class=HTMLResponse)
async def home(
    request: Request,
    log_file: str | None = Query(default=None),
):
    selected_log = load_log_file(log_file) if log_file else None
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "result": selected_log.get("result") if selected_log else None,
            "user_input": selected_log.get("user_input") if selected_log else "",
            "logs": load_recent_logs(),
        },
    )


@app.post("/", response_class=HTMLResponse)
async def run(request: Request, user_input: str = Form("")):
    """Run the agent synchronously (blocks the event loop for the task duration)."""
    user_input = user_input.strip()
    if not user_input:
        result = {
            "ok": False,
            "error": "Please enter a task before running the agent.",
            "trace": [],
        }
    else:
        try:
            config = load_config()
            result = run_agent(user_input, config=config)
        except Exception as exc:  # noqa: BLE001 — keep the server alive
            logger.exception("Agent run failed")
            result = {
                "ok": False,
                "error": f"Agent failed: {exc}",
                "trace": [],
            }

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "result": result,
            "user_input": user_input,
            "logs": load_recent_logs(),
        },
    )


@app.post("/api/run")
async def api_run(payload: dict):
    """JSON API for programmatic runs. Synchronous; see module docstring."""
    goal = str(payload.get("goal") or payload.get("user_input") or "").strip()
    if not goal:
        return JSONResponse(
            status_code=400,
            content={"ok": False, "error": "Missing goal"},
        )
    try:
        result = run_agent(goal, config=load_config())
        status_code = 200 if result.get("ok") else 422
        return JSONResponse(status_code=status_code, content=result)
    except Exception as exc:  # noqa: BLE001
        logger.exception("API agent run failed")
        return JSONResponse(
            status_code=500,
            content={"ok": False, "error": str(exc)},
        )
