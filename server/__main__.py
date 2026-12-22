"""Run with: python -m server  (localhost only, one process)."""

import uvicorn

from server.app import create_app

uvicorn.run(create_app(), host="127.0.0.1", port=8000, workers=1)
