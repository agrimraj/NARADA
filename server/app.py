"""REST and WebSocket endpoints."""

import importlib
from contextlib import asynccontextmanager
from typing import Optional

import anyio
from fastapi import (
    FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from server.session import Conflict, SessionManager

ALLOWED_ORIGINS = ("http://localhost:5173", "http://127.0.0.1:5173")


class StopRequest(BaseModel):
    session_id: Optional[str] = None


class SpeakerRequest(BaseModel):
    session_id: str
    selection_id: str
    speaker: Optional[str]  # null skips enrollment for now


def create_app(run_engine=None, allowed_origins=ALLOWED_ORIGINS,
               **manager_options):

    @asynccontextmanager
    async def lifespan(app):
        runner = run_engine

        if runner is None:
            # Loads Whisper and the Gemini client before serving requests.
            engine = importlib.import_module("audio.continuous_listen")
            runner = engine.listen_continuously

        app.state.manager = SessionManager(runner, **manager_options)

        try:
            yield

        finally:
            await app.state.manager.shutdown()

    app = FastAPI(title="NARADA", lifespan=lifespan)

    # Other websites must not be able to turn on the microphone or read
    # transcripts. Requests without an Origin (curl, scripts) are allowed.
    @app.middleware("http")
    async def check_origin(request: Request, call_next):
        origin = request.headers.get("origin")

        if (request.method not in ("GET", "HEAD", "OPTIONS")
                and origin and origin not in allowed_origins):
            return JSONResponse({"detail": "Origin not allowed."}, 403)

        return await call_next(request)

    app.add_middleware(
        CORSMiddleware, allow_origins=list(allowed_origins),
        allow_methods=["GET", "POST"], allow_headers=["content-type"],
    )
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"],
    )

    @app.get("/api/session")
    async def get_session():
        return app.state.manager.status()

    @app.post("/api/session/start", status_code=202)
    async def start_session():
        try:
            return await app.state.manager.start()

        except Conflict as error:
            raise HTTPException(409, str(error))

    @app.post("/api/session/stop")
    async def stop_session(response: Response,
                           body: Optional[StopRequest] = None):
        manager = app.state.manager

        try:
            stopping = manager.stop(body.session_id if body else None)

        except Conflict as error:
            raise HTTPException(409, str(error))

        response.status_code = 202 if stopping else 200
        return manager.status()

    @app.post("/api/session/speaker")
    async def select_speaker(body: SpeakerRequest):
        manager = app.state.manager

        try:
            manager.answer_selection(
                body.session_id, body.selection_id, body.speaker
            )

        except Conflict as error:
            raise HTTPException(409, str(error))

        except ValueError as error:
            raise HTTPException(422, str(error))

        return manager.status()

    @app.websocket("/api/events")
    async def events(websocket: WebSocket):
        origin = websocket.headers.get("origin")

        if origin and origin not in allowed_origins:
            await websocket.close(code=1008)
            return

        await websocket.accept()
        manager = app.state.manager

        # No await between these two, so no event is missed or repeated.
        client = manager.add_client()
        snapshot = manager.snapshot()

        async def send():
            await websocket.send_json(snapshot)

            while True:
                message = await client.get()

                if message is None:
                    await websocket.close(code=1013)
                    return

                await websocket.send_json(message)

        async def receive():
            # Commands go over REST; this only notices disconnection.
            while (await websocket.receive())["type"] != "websocket.disconnect":
                pass

        async def until_first_ends(group, work):
            try:
                await work()

            except (WebSocketDisconnect, RuntimeError, OSError):
                pass  # the client went away mid-send

            group.cancel_scope.cancel()

        try:
            async with anyio.create_task_group() as group:
                group.start_soon(until_first_ends, group, send)
                group.start_soon(until_first_ends, group, receive)

        finally:
            manager.remove_client(client)

    return app
