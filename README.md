# Video BGM Engine

Match a video to local background music, audition three ranked suggestions, and export an MP4. Use **Global score** for one soundtrack or **Chapter timeline** to assign music by scene. The React studio communicates with FastAPI on the same computer.

## Start an existing installation

From the repository root in PowerShell, run the following command.

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000
```

Open [the studio](http://127.0.0.1:8000/) if you already built the frontend. Restart the server after updating Python code. Use one backend worker. Sessions are held in process memory.

## Set up a clean checkout

Use Python 3.11, Node.js with npm, and FFmpeg with FFprobe, AAC and libx264 on PATH. The default configuration prefers CUDA with half precision. For GPU acceleration install a compatible CUDA build of PyTorch. The models need local cache files or internet access on first use.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[api,dev,ui]"
New-Item -ItemType Directory -Force data\music_inbox
Push-Location frontend
npm ci
npm run build
Pop-Location
```

Put music you can use in `data/music_inbox` before running the importer. The repository excludes the local database, audio, models and exports. A fresh checkout needs its own catalog. See [frontend development](frontend/README.md) for Vite instructions.

## Import or correct music

```powershell
.\.venv\Scripts\python.exe -m src.audio_worker.ingest_worker
```

The importer scans subfolders for MP3, WAV, FLAC, OGG and M4A. It copies new tracks into `data/catalog_audio`, stores metadata in SQLite and vectors in local Qdrant, then publishes calibration. Identical files count once. Silent or invalid audio fails validation. A nonzero exit status signals import failures. Check each reported filename and error.

To refresh labels after changing filenames, folder names or classification rules, run the following command. Existing indexed files reuse their audio vectors. Keep one preferred filename per unique recording.

```powershell
.\.venv\Scripts\python.exe -m src.audio_worker.ingest_worker --refresh-tags
```

- Examples of useful names include `wedding-piano.wav`, `suspense-strings.mp3`, and `drift-phonk.mp3`. Embedded titles can override filenames. The engine leaves low-confidence moods blank.
- Run one importer at a time. A running studio uses an in-memory snapshot and reloads on the next recommendation after calibration changes. Wait for an import to finish before starting another process that needs disk access.
- If interrupted, rerun the importer. Startup can recompute missing or stale calibration when indexed vectors are present. Changes to model, vocabulary or other incompatible settings require a separate rebuilt catalog. Back up the whole data directory before changing these settings. A switch between FP16 and FP32 alone is supported.
- Removing a source file from the inbox does not remove the managed copy. Keep the catalog stores together and preserve their paths.

## Use the studio

1. Upload an MP4, MOV, MKV or AVI and choose **Analyze video**. The first run loads the vision models. Cached profiles are versioned.
2. Compare ranked suggestions. Search considers mood, occasion, tempo, duration and audio similarity. The final list discourages near-duplicates. Replacing a video in the same session discourages recent selections. A small or specialized catalog can still repeat songs.
3. Turn on **Keep source audio** to preserve foreground sound and consider speech when ranking. Vocal score estimates vocal presence. It is not the percentage of the song containing vocals.
4. Review each chapter. Adjacent chapters assigned the same song play continuously. Short tracks can loop. Optional custom generation uses the selected chapter when in timeline mode.
5. Export to `data/exports`. The engine copies compatible video streams and retries with H.264 when required. A name collision gets a unique suffix. Re-export after changing selections or mix settings.

Refreshing the tab can restore its session while the same backend is running. **Clear session** removes the current uploaded copy and keeps exports. Old uploads, cached profiles and generated files can occupy disk space. The app does not purge historical sessions automatically.

## Validate

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m eval.eval_retrieval --out eval/retrieval_report.json
Push-Location frontend
npm run build
Pop-Location
```

The full suite includes GPU, decoder, latency, desktop UI and catalog integration checks. It expects CUDA, installed UI dependencies, cached or downloadable models, and a populated local catalog with birthday and general-purpose tracks. Tests also cover corrupt replacement uploads, silent music, tag refresh, ranking diversity, catalog locking, and AVI export.

The default evaluation uses each song’s own metadata as a search query. It measures self-retrieval. For video relevance, use `--pairs-json path/to/pairs.json` with a JSON array of objects containing `video_path` and `ground_truth_track_id`. Review the final three suggestions by ear as well. The report distinguishes final-list diversity from intermediate shortlist diversity.
