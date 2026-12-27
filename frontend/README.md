# Video BGM Engine React UI

See the [project README](../README.md) for catalog import, tag refresh, testing and recovery.

This Vite app talks to the FastAPI bridge in `src/api/server.py`. The bridge calls the existing `EngineController`; it does not replace the Gradio fallback.

## Development

From the repository root, start the Python API in one terminal:

```powershell
.venv\Scripts\python.exe -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000 --reload
```

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. The Vite server proxies `/api` to `http://127.0.0.1:8000`.

## Production build

```powershell
cd frontend
npm run build
cd ..
.venv\Scripts\python.exe -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000
```

When `frontend/dist` exists before the API process starts, FastAPI also serves the built frontend at `/` and the local showcase images at `/assets/`.