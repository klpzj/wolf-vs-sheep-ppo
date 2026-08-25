from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from wvs_ppo.web_game.session import GameSession, InferenceSession, default_web_config


STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(project_root: str | Path | None = None) -> FastAPI:
    root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
    app = FastAPI(title="Wolf vs Sheep Web Game")
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/default-config")
    async def default_config() -> dict[str, Any]:
        session = GameSession(root)
        try:
            return session.public_config()
        finally:
            session.close()

    @app.websocket("/ws/game")
    async def websocket_game(websocket: WebSocket) -> None:
        await websocket.accept()
        session = GameSession(root)
        last_sent = 0.0
        try:
            await websocket.send_json({"type": "hello", "config": session.public_config()})
            while True:
                try:
                    message = await asyncio.wait_for(websocket.receive_json(), timeout=0.001)
                    _handle_message(session, message)
                except asyncio.TimeoutError:
                    pass

                try:
                    session.tick()
                except Exception as exc:  # Keep the UI connected so the error is visible.
                    session.error = str(exc)
                    session.paused = True

                loop_time = asyncio.get_running_loop().time()
                fps = max(5, min(240, int(session.config.fps)))
                if loop_time - last_sent >= 1.0 / fps:
                    await websocket.send_json(session.snapshot())
                    last_sent = loop_time
                await asyncio.sleep(max(0.001, 1.0 / (fps * 2.0)))
        except WebSocketDisconnect:
            pass
        finally:
            session.close()

    @app.websocket("/ws/infer")
    async def websocket_infer(websocket: WebSocket) -> None:
        await websocket.accept()
        session = InferenceSession(root)
        try:
            await websocket.send_json({"type": "hello", "config": session.public_config(), "error": session.error})
            while True:
                message = await websocket.receive_json()
                if not isinstance(message, dict):
                    continue
                msg_type = str(message.get("type", ""))
                if msg_type in {"start", "configure"}:
                    config = message.get("config", {})
                    if isinstance(config, dict):
                        session.configure(config)
                    await websocket.send_json({"type": "configured", "config": session.public_config(), "error": session.error})
                elif msg_type == "infer":
                    role = str(message.get("role", ""))
                    if role not in {"wolf", "sheep"}:
                        await websocket.send_json(
                            {"type": "action", "request_id": message.get("request_id"), "error": f"unknown role: {role}"}
                        )
                        continue
                    try:
                        result = session.action(
                            role,  # type: ignore[arg-type]
                            str(message.get("source", "checkpoint")),
                            message.get("obs", []),
                        )
                        await websocket.send_json(
                            {
                                "type": "action",
                                "request_id": message.get("request_id"),
                                "role": role,
                                **result,
                            }
                        )
                    except Exception as exc:
                        await websocket.send_json(
                            {
                                "type": "action",
                                "request_id": message.get("request_id"),
                                "role": role,
                                "action": [0.0, 0.0],
                                "error": str(exc),
                            }
                        )
        except WebSocketDisconnect:
            pass
        finally:
            session.close()

    return app


def _handle_message(session: GameSession, message: object) -> None:
    if not isinstance(message, dict):
        return
    msg_type = str(message.get("type", ""))
    if msg_type in {"start", "configure"}:
        config = message.get("config", {})
        if isinstance(config, dict):
            session.configure(config)
    elif msg_type == "input":
        for role in ("wolf", "sheep"):
            if role in message:
                session.set_input(role, message.get(role))  # type: ignore[arg-type]
    elif msg_type == "command":
        name = str(message.get("name", ""))
        session.command(name, message.get("value"))


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the Wolf vs Sheep browser game UI.")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface for uvicorn.")
    parser.add_argument("--port", type=int, default=8765, help="HTTP port.")
    parser.add_argument("--reload", action="store_true", help="Enable uvicorn reload.")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("WebUI dependencies are missing. Install with: pip install -e .[web]") from exc
    uvicorn.run(
        "wvs_ppo.web_game.server:create_app",
        factory=True,
        host=str(args.host),
        port=int(args.port),
        reload=bool(args.reload),
    )


if __name__ == "__main__":
    main()
