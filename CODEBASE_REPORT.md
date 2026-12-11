# Video BGM Engine — Codebase Technical Audit

**Audit date:** 11 December 2026  
**Repository:** C:/Users/HP/Desktop/mini project/video-bgm-engine  
**Review type:** Read-only source inspection. No existing source, configuration, or asset files were modified. Tests/builds were not run as part of this audit.

## Executive Summary

Video BGM Engine is a local-first system with two pipelines that share a controller:

- **Pipeline A** catalogs music files. It computes audio features and CLAP embeddings, stores structured track metadata in SQLite, and stores 512-dimensional vectors plus filterable metadata in an embedded Qdrant collection.
- **Pipeline B** analyzes an uploaded video. It probes media with FFprobe, detects voice activity, shot/motion/color cues, applies video-text/action models, and routes those signals into one global profile and chapter profiles.
- **Retrieval** maps sparse video tags into the same CLAP space as catalog audio, searches local Qdrant, then applies BPM/context filters, MMR diversity selection, and a weighted reranker.
- **Mastering** creates an exact-duration music timeline, applies edits, transitions, loudness/peak handling and optional source-audio ducking, then muxes audio with the original video stream through FFmpeg.
- **Interfaces** include React + TypeScript + Tailwind + Three.js, a Gradio fallback, and a PySide6 desktop UI. The React app talks to a FastAPI bridge that delegates work to the existing EngineController.

The project is well separated into stages, and it makes deliberate choices for local storage, deterministic IDs, cache reuse, and GPU memory. Its important operational dependency is the local catalog: the API needs the tag bank, calibrated metadata and compatible SQLite/Qdrant catalog before recommendations can work. The working copy contains local data files, but data/ is ignored by Git, so those artifacts are not guaranteed to exist in a fresh checkout.

---

## 1. System Architecture & Directory Breakdown

### Architecture

~~~mermaid
flowchart LR
  Browser[React Studio<br/>Vite / TypeScript] -->|JSON + multipart /api| API[FastAPI server]
  API --> Controller[EngineController facade]
  Gradio[Gradio fallback] --> Controller
  Desktop[PySide6 desktop UI] --> Controller

  Controller --> Video[Pipeline B: video analysis]
  Controller --> Recommender[BGMRecommender]
  Controller --> Master[Timeline planner + FFmpeg mastering]
  Controller --> DB[(SQLite tracks.db)]

  Video --> Probe[FFprobe metadata + SHA-256]
  Video --> VAD[Silero VAD]
  Video --> Motion[OpenCV shot cuts + Farneback flow]
  Video --> Vision[X-CLIP / optional InternVideo2<br/>+ VideoMAE]
  Video --> Router[Narrative / chapter router]
  Video --> Cache[(JSON analysis cache)]

  Recommender --> Search[CLAP sparse query projection]
  Search --> Vectors[(Embedded Qdrant<br/>512D cosine)]
  Search --> Rerank[Context + BPM + MMR + late fusion]
  DB --> Recommender

  MusicInbox[Music inbox] --> Ingest[Pipeline A: audio ingestion]
  Ingest --> CLAP[CLAP embeddings + tags]
  Ingest --> Structure[Librosa / key / BPM / loudness]
  Ingest --> DB
  Ingest --> Vectors
  Ingest --> Calibration[Calibration JSON + CLAP tag bank]

  Recommender --> MusicGen[Optional MusicGen-Small]
  MusicGen --> DB
  Master --> FFmpeg[FFmpeg / AAC output]
  Master --> Exports[(Local session exports)]
  API --> Media[Uploads, previews, exports, images]
~~~

The three UIs call the same controller rather than implementing independent inference logic. The React-to-Python boundary is HTTP; Gradio and PySide call Python directly. The main orchestration facade is **src/ui/controller.py: EngineController**. Video analysis is implemented in **src/video_engine/pipeline.py: VideoAnalysisPipeline**; catalog search and reranking live in **src/retrieval/**; export planning/rendering lives in **src/mastering/**.

### Directory map

| Path | Responsibility |
|---|---|
| **configs/config.yaml** | Runtime paths, model IDs, hardware preferences, video/router thresholds, retrieval weights, and mastering settings. |
| **configs/canonical_tags.yaml** | 150 canonical tags across mood, genre, instruments, and occasion, used to build text prompts/tag embeddings. |
| **configs/kinetics_tag_map.json** | Heuristic projection from VideoMAE Kinetics action labels to canonical tags. |
| **src/api/** | FastAPI wrapper, in-memory studio sessions, async job state, upload and media endpoints. |
| **src/audio_worker/** | Catalog ingestion, CLAP tag bank/embedding, track structure analysis, semantic metadata, vocal estimates, and catalog calibration. |
| **src/common/** | YAML config/path resolution, atomic JSON artifacts, hashing, SQLite schema/access, local Qdrant operations, event/context tags, and funeral/somber semantic helpers. |
| **src/video_engine/** | FFprobe/decode, VAD, optical flow, scene features, vision models, cue selection, and narrative/chapter routing. |
| **src/retrieval/** | Sparse query projection, vector search, MMR selection, weighted reranking, recommendation assembly, and lazy MusicGen. |
| **src/mastering/** | Camelot/BPM transition planning and audio render/mix/mux implementation. |
| **src/ui/controller.py** | UI-independent facade over video analysis, recommendations, generated-track registration and export. |
| **src/ui/gradio_app.py**, **src/ui/gradio_styles.py** | Gradio web fallback and its HTML/CSS theme and presentation helpers. |
| **src/ui/app.py** | PySide6 desktop UI, with Qt worker threads for analysis, generation and export. |
| **frontend/src/** | React app, typed API, page sections, Studio workspace, shadcn-style UI components, CSS and TypeScript schemas. |
| **frontend/public/images/** | 16 local PNG images used by the hero orbit/media presentation. |
| **images/** | Root copies of the same 16 PNG assets. |
| **eval/** | Retrieval, latency/VRAM, and blind A/B evaluation scripts plus saved JSON results. |
| **tests/** | Unit/integration-style coverage for ingestion, motion, vision/router, retrieval, mastering, UI, semantic context and environment smoke checks. |
| **data/** | Local runtime store in this working copy: cache, audio folders, Qdrant files, SQLite DB, calibration and tag-bank artifacts. Ignored by .gitignore. |
| **design.md** | A long pasted component integration prompt/source listing, rather than a conventional concise design-token document. |
| **pyproject.toml** | Python package metadata, core and optional dependencies, pytest and Ruff configuration. |
| **frontend/package.json**, **package-lock.json**, **vite.config.ts**, **tailwind.config.ts** | Frontend dependencies, scripts, alias/proxy, and visual token configuration. |

### Actual frontend visual system and local imagery

The frontend palette is defined in **frontend/tailwind.config.ts**: background #0B0E14, panel #121721, control #1A212F, border #263042, accent #3B82F6, accent-hover #2563EB, muted accent #1E3A5F, ink #F1F5F9, secondary #94A3B8, muted #64748B, speech #D97706, success #10B981, and danger #EF4444. Sans typography prefers Inter, then Segoe UI/system fonts; mono values use system monospace. The extended tokens also define panel/glow shadows and a subtle studio grid. **frontend/src/index.css** supplies additional studio and hero treatments.

**frontend/src/components/Hero.tsx** renders the catchphrase, CTA, local artwork cards and AsteroidBeltPlanet; **HowItWorks.tsx** renders the workflow; **Studio.tsx** is the working surface; **StudioBlocks.tsx** contains timeline, recommendation and audio-preview widgets. The hero artwork list is assembled in **frontend/src/lib/assets.ts**, and URLs resolve to the copied files under **frontend/public/images/**. There are 16 files in each of root images/ and public images in this checkout.

**Documentation mismatch:** design.md begins with generic component-integration instructions and embeds a large Three.js component implementation/demo, including instructions to fill images with external stock URLs. It is not organized as a standalone palette, spacing, typography, and surface specification. The implemented palette above is therefore evidenced by Tailwind/CSS source, and the application uses local files rather than the external-image instruction in that pasted prompt. The file also contains an earlier planet implementation than the current frontend component, so treat the checked-in frontend as the runtime source of truth.

---

## 2. Tech Stack

### Python backend and processing

Python is constrained to **>=3.11,<3.12** in pyproject.toml. Packaging uses Setuptools and Wheel. Direct project dependencies are:

- Numerics/science: NumPy, SciPy.
- Configuration/schema: PyYAML, Pydantic.
- Storage/search: qdrant-client (embedded/local Qdrant), Python sqlite3 (SQLite; not an external server).
- Media: OpenCV, PyAV (av), EVA-DECord, librosa, SoundFile, pyloudnorm.
- ML/runtime: Transformers, PyTorch, TorchVision, Silero VAD, Accelerate, timm, einops.
- System/utilities: psutil, tqdm.
- Optional extras: dev adds pytest and Ruff; audio-extra adds Demucs and laion-clap; ui adds PySide6 and Gradio; api adds FastAPI, Uvicorn standard extras, and python-multipart.

The actual CLAP implementation imports ClapModel/ClapProcessor from Transformers. FFmpeg and FFprobe are external command-line executables invoked with subprocess calls; they are not declared as Python package dependencies. Hugging Face model repositories are downloaded/loaded by Transformers when weights are not already cached. The application itself makes no configured cloud inference API calls.

### Frontend

frontend/package.json declares:

- React 18 and ReactDOM 18, TypeScript 5.7, Vite 6.
- Tailwind CSS 3, PostCSS and Autoprefixer.
- Three.js 0.171 and matching @types/three.
- Radix UI Slider, Switch and Slot primitives; class-variance-authority, clsx and tailwind-merge.
- lucide-react icons.

The code uses a shadcn-style component layout (**frontend/src/components/ui/**) and **frontend/components.json** configuration. The shadcn CLI itself is not a runtime dependency; the UI primitives are checked-in project components built on Radix and Tailwind. Vite aliases @ to frontend/src and proxies /api to 127.0.0.1:8000 in dev.

### APIs, schemas and storage

- **HTTP API:** FastAPI JSON endpoints, multipart upload, CORS for localhost development ports, and FileResponse media. The frontend uses relative /api paths through **frontend/src/lib/api.ts**.
- **Relational data:** SQLite tracks plus catalog_metadata, WAL mode, synchronous NORMAL, a 15-second connection timeout, and an in-process reentrant lock in **src/common/db.py:TrackDB**.
- **Vector data:** Embedded Qdrant, collection bgm_tracks_v1, 512-dimensional cosine vectors in **src/common/vector_store.py:LocalVectorStore**.
- **File artifacts:** Local catalog audio, generated WAVs, source uploads, exported MP4s, JSON analysis cache, tag_bank.pt, and calibration.json, rooted by **configs/config.yaml**.
- **Media toolchain:** FFprobe for container/stream metadata; FFmpeg for audio decode, tempo filters, and final mux. OpenCV and Decord are used for video frame processing.

---

## 3. Models Used

| Model / algorithm | Source and configured identity | Purpose, inputs and outputs |
|---|---|---|
| **CLAP audio/text embedding** | Transformers ClapModel/ClapProcessor; HF ID laion/larger_clap_music_and_speech; configured in configs/config.yaml. Embedding width is checked against 512. | Pipeline A resamples music to 48 kHz mono, splits it into overlapping 10-second windows with 8-second hops (sampling at most eight windows), encodes each, averages and L2-normalizes the vectors. Outputs include a 512-D audio vector, top canonical tags and similarities, an occasion margin, somber margin and a CLAP-derived vocal estimate. Text prompts for canonical tags and vocal/somber/celebration anchors are embedded with the same checkpoint. |
| **X-CLIP** | Transformers XCLIPModel/XCLIPProcessor; default ID microsoft/xclip-base-patch32. | Branch A compares sampled RGB video frames with text embeddings for canonical mood/genre/instrument/occasion prompts and detailed event cues. It outputs frame/window prompt similarity scores, not captions or transcripts. |
| **InternVideo2-CLIP-S** | Optional AutoModel ID OpenGVLab/InternVideo2_CLIP_S, loaded with trust_remote_code=True if internvideo_model_id is configured and model loading succeeds. | Alternate Branch A visual/text embedding path. The checked-in config sets internvideo_model_id: "", so it is not selected by default; X-CLIP is active in the checked-in configuration. |
| **VideoMAE Kinetics-400** | Transformers VideoMAEForVideoClassification/VideoMAEImageProcessor; ID MCG-NJU/videomae-base-finetuned-kinetics. | Branch B receives 16 frames from a 2.5-second burst around peak optical flow in each selected motion window, constrained by window/shot bounds. Outputs action-class logits/top labels, projected through configs/kinetics_tag_map.json into weighted canonical-tag evidence. |
| **Silero VAD** | silero-vad package constraint >=6.2,<7; load_silero_vad() and get_speech_timestamps() in src/video_engine/vad_gatekeeper.py. | FFmpeg extracts mono audio at 16 kHz. VAD returns speech timestamps; interval closing merges gaps (1.2 s configured). Outputs include speech intervals and speech/runtime ratio. It does not recognize words, speakers, or speech meaning. |
| **MusicGen Small** | Transformers MusicgenForConditionalGeneration/AutoProcessor; HF ID facebook/musicgen-small in src/retrieval/generative_fallback.py. | Lazy text-to-music generation from a prompt made from global query tags, target BPM, optional action labels, user hint and instrumental preference. Output waveform is gently peak-normalized and written as WAV, then registered in SQLite for selection/mastering. It is not conditioned on raw video frames or audio. |
| **Demucs HTDemucs (optional)** | Optional demucs extra; get_model("htdemucs") in src/audio_worker/vocal_check.py. | Optional stem separation used for a more direct vocal estimate when enabled and the fast score is ambiguous. It is disabled by default in batch ingestion; normal ingestion uses the CLAP estimate. |
| **Kinetics-to-tag mapping** | Local JSON rules in configs/kinetics_tag_map.json, applied by src/video_engine/kinetics_mapper.py. | Hand-authored weights map action class strings such as “applauding” to semantic/music tags. This is a heuristic rule layer over VideoMAE output, not a separately trained model. |
| **Optical flow / scene and color heuristics** | OpenCV Farneback flow, HSV histogram changes, luminance thresholds, and custom Log-Chroma features in motion_analyzer.py and color_mood.py. | Resized video frames produce motion magnitude, cut/change cues, darkness/blackout evidence, and warmth/brightness/saturation features. These are deterministic signal-processing features, not learned neural models. |
| **Music structure / tonal heuristics** | librosa beat/chroma/tempo routines; Krumhansl-Schmuckler pitch-class profiles implemented in structure_analyzer.py; pyloudnorm meter. | Audio samples produce tempo/downbeats, Camelot key, silence bounds, LUFS, loop/body boundaries, energy arc/std, and proxy valence/arousal values. These estimates are feature heuristics and can be unreliable on ambiguous, noisy, very short or rhythmically unusual material. |
| **Vocal fast path and interval morphology** | Hand-coded spectral-band/flatness scoring in vocal_check.py; custom morphological closing in vad_gatekeeper.py. | Heuristic vocal-ratio fallback and merge of short non-speech gaps. Not speech recognition. |
| **Retrieval and score models** | Custom cosine query projection, Qdrant similarity, MMR and weighted late-fusion code in searcher.py and reranker.py. | These are deterministic scoring algorithms. They combine CLAP similarity, tag Jaccard, optional energy-arc similarity, BPM and valence/arousal penalties, speech/vocal risk, occasion/context fit, and hubness correction. There is no additional learned reranker checkpoint. |

No model repository revision/commit SHA is pinned in config.yaml; the identifiers name repositories/checkpoints but not immutable revisions. Transformers and several ML libraries are lower-bounded rather than locked to exact versions by pyproject.toml.

---

## 4. Inter-Model Data Flow & Pipeline Connections

### A. Catalog ingestion (Pipeline A)

1. **src/audio_worker/ingest_worker.py:run_batch_ingest** scans music_inbox recursively for MP3, WAV, FLAC, OGG and M4A files; it also retries SQLite rows marked PENDING/FAILED.
2. **compute_sha256** and **track_id_from_sha256** create a content hash and deterministic UUID5 track ID. Inbox files are copied to a managed catalog path. The worker writes a SQLite PENDING row before feature extraction.
3. librosa decodes/resamples to configured 48 kHz mono. **analyze_track_structure** computes duration, BPM/downbeats, Camelot key, integrated loudness, active/silent boundaries, loop body, normalized energy arc and proxy valence/arousal.
4. **ClapAudioEmbedder.embed_and_tag** encodes up to eight music windows. The normalized CLAP audio vector is matched against the canonical text embedding matrix. Top tags, score maps, occasion evidence, vocal anchors and somber/celebration anchors are derived.
5. **semantic_tags.py** combines CLAP evidence with filename/embedded audio labels and occasion metadata; **context_tags.py**/**semantics.py** preserve event aliases and special context rules. Optional Demucs may refine vocal presence.
6. Qdrant receives the vector and a payload containing IDs, title, BPM/key, V/A, vocal ratio, energy, tags, occasion and declared semantic context. SQLite is then committed as INDEXED. Failure marks the row FAILED; batch completion reconciles orphan/missing Qdrant IDs and recomputes calibration.
7. **build_tag_bank.py** stores the canonical prompt vectors and checkpoint signature in data/tag_bank.pt. **calibrate_catalog.py** estimates a global CLAP center/scale and per-track hubness from indexed vectors and text probes, saved to data/calibration.json.

This is a two-store transaction pattern, not a single atomic cross-database commit: Qdrant is upserted first and SQLite second. **LocalVectorStore.reconcile_with_db** repairs the interrupted state on a later ingestion run.

### B. Video analysis (Pipeline B)

1. **EngineController.analyze_video** lazily creates VideoAnalysisPipeline, locks access to the video/vision pipeline, and calls **probe_video**. FFprobe plus SHA-256 produce a VideoMetadata record: filepath, sha256, duration_sec, fps, width, height, total_frames, and has_audio.
2. The cache key is the video SHA-256. The stored JSON is reused only when cache_signature matches version 7, hardware/video/router config and the canonical-tag/Kinetics mapping contents. A cache hit refreshes metadata and marks cache_hit.
3. **analyze_speech** uses FFmpeg to create 16 kHz mono audio and Silero VAD to emit speech intervals/ratio. There is no ASR stage.
4. **analyze_video_motion** streams frames through FFmpeg at configured 8 fps and 256×256 RGB. HSV changes detect cuts; Farneback flow supplies mean/peak motion, motion windows, optical-flow-derived pace targets, luminance and motion summaries.
5. **WarmVisionManager.extract_window_features** samples 8 frames per window for Branch A prompt matching and 16 frames around a peak-flow burst for VideoMAE. VideoMAE action scores are projected by the Kinetics map; visual tag evidence is fused with Log-Chroma/color cues, motion and V/A priors.
6. **build_narrative_plan** aggregates window tag vectors and evidence into a global single-song profile, chapter boundaries and suspense events. The router uses configured minimum duration/dwell, semantic shift and V/A thresholds; cue-selection rules require supporting evidence and avoid conflicting event/mood cues.
7. **VideoAnalysisPipeline.analyze_video** serializes the result through atomic JSON. Top-level analysis fields include video_id, cache_hit, cache_signature, metadata, speech, recommended_mode, single_song_profile, chapters, suspense_events, and telemetry. Telemetry contains actual branch IDs, VRAM allocation and stage timings.

### C. Retrieval and recommendation

1. **BGMRecommender.recommend_from_analysis** builds one query for single_song_profile and one for every chapter.
2. **HybridTrackSearcher.build_sparse_query_vector** takes sparse tag probabilities, selects their CLAP text embeddings from the tag bank, and combines them into an audio-space vector (the configured query weights and occasion context adjust this projection).
3. Qdrant performs vector search with occasion/neutral context filtering. The candidate search uses a BPM tolerance cascade (configured ±12 BPM, then ±25 BPM, then a context-compatible relaxed tier), while respecting a minimum candidate goal when possible.
4. The searcher applies style/context penalties and MMR selection to improve list diversity. The reranker adds calibrated CLAP similarity, tag overlap, energy arc for global mode, BPM and V/A distance, speech-to-vocal risk, occasion boosts/penalties and catalog hubness correction. Output is sorted to a top-k list.
5. The recommendation payload contains video ID, duration, source audio/speech ratio, suggested mode, global query tags/tracks, per-chapter time/mood/occasion/BPM/context/query tags/tracks, retrieval counts/tier and latency.

The API forces top_k=3 for its browser cards in **src/api/server.py**; controller/recommender defaults are larger (10). Thus the React surface intentionally receives fewer candidates than the Python evaluation and desktop workflows.

### D. Generation, selection and mastering

- MusicGen builds a textual prompt from the **global** profile and current recommendations. The generated WAV is analyzed for structure, inserted into SQLite with indexed_status='CUSTOM', and prepended to the global list or active chapter list. It is not inserted into Qdrant, so it is an explicit user selection candidate rather than a normal catalog search result.
- Track selection stores one global ID or a chapter-ID-to-track-ID map. Export resolves each selected ID from SQLite.
- **build_mastering_plan** validates that chapters cover a continuous timeline and the end matches video duration. Adjacent identical tracks are merged. It chooses crossfade when BPM difference is within threshold and Camelot keys are compatible; otherwise it chooses a clean fade. It snaps cuts to downbeats when possible and only allows slight tempo adjustment (configured 0.97–1.03).
- **render_mastered_video** loads/resamples chosen audio to stereo 48 kHz, loop/trim-fits each segment to exact sample counts, equalizes segment loudness, splices transitions, optionally mixes original audio, applies speech/transient ducking and suspense dips, measures integrated loudness/true peak, writes an intermediate 24-bit PCM WAV and invokes FFmpeg to copy the source video stream and encode AAC at 256 kbps.
- The final result reports output path, duration, LUFS and true-peak measurements, gain/limiting, ducking, suspense accent, transition details and render time.

### API payload schemas

The API request schemas in **src/api/server.py** use Pydantic:

- **AnalyzeRequest:** use_cache: bool.
- **RecommendationRequest:** valence_offset, arousal_offset, each constrained to [-1, 1].
- **ModeRequest:** mode is single_song | multi_song; optional nonnegative active_chapter.
- **TrackSelectionRequest:** track_id, optional nonnegative chapter_id.
- **MusicGenRequest:** duration_sec in [6, 20], hint max 400 chars.
- **MixSettings:** keep original audio, BGM gain [-12, 6] dB, duck toggle/strength [0, 1.5], crossfade and clean fade [0, 4] seconds, and maximum BPM difference [0.01, 0.5].
- **ExportRequest:** optional filename max 120 chars plus MixSettings.

The React-side equivalents are in **frontend/src/types.ts**: Track, Chapter, Recommendations, VideoAnalysis, ExportResult, JobStatus, StudioSession, MixSettings. SQLite’s tracks table in **src/common/db.py** stores IDs/hash/path/title, duration/BPM/Camelot key, V/A/vocal ratio/LUFS, energy and loop-boundary values, JSON downbeats/tags/scores/semantic metadata, occasion, status/error and update time. JSON columns are decoded at use sites rather than normalized into child tables.

---

## 5. End-to-End Working of the Project

### Catalog preparation

The API recommendation code requires an initialized EngineController, which constructs BGMRecommender. The recommender validates the local tag bank and, for a non-empty Qdrant index, verifies calibration version/count/track IDs. A fresh installation therefore needs its tag bank and catalog initialized before recommendations can succeed.

The batch ingestion entry point is:

    python -m src.audio_worker.ingest_worker

It builds a missing tag bank, requires the configured inbox directory, ingests/retries audio, reconciles local stores, and writes calibration. data/ is ignored by Git, so catalog audio, tracks.db, tag_bank.pt, and calibration must be supplied or generated locally.

### React + FastAPI browser flow

1. Start API and Vite using the commands documented in **frontend/README.md**:
   - From repository root: .venv\Scripts\python.exe -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000 --reload
   - In another terminal: cd frontend; npm install; npm run dev
2. **frontend/src/App.tsx** calls api.createSession() on mount. A new StudioSession is held in React state and mirrored in a ref.
3. The user drops/selects MP4/MOV/MKV/AVI. **Studio.tsx** posts multipart form data to POST /api/sessions/{id}/upload; the API stores it under data/cache/web_sessions/{id}/uploads/source.ext.
4. Analyze starts a queued job. The single API worker calls EngineController.analyze_video(..., top_k=3, use_cache=...), then stores analysis/recommendations and initial selections. **waitForJob** polls session state about every 900 ms.
5. The user can apply valence/arousal offsets, switch global/chapter modes, select tracks, inspect chapter and voice-activity timelines, and play preview audio. The API exposes corresponding recommendation/mode/selection/audio routes.
6. Optional MusicGen sends duration and hint to a background job. Completion adds the custom track to available recommendations and selects it by default in the active context.
7. Export sends the filename and mix controls, validates that each active global/chapter selection is present, launches the controller’s planner/masterer, then exposes an inline video preview and download route.
8. Static local images are mounted under /images. If frontend/dist exists when the API module is imported, FastAPI mounts it at /. The README’s claim that these local images are served under /assets/ does not match the server mount.

### Alternative interfaces and CLI paths

- **Gradio:** python -m src.ui.gradio_app calls launch_gradio_studio(). The app contains upload/analysis, cache selection, global and chapter modes, mood sliders/reset, chapter timeline and track selection, custom MusicGen, keep-original-audio control, mastering/export, preview and download.
- **PySide6:** python -m src.ui.app calls launch_desktop_app(); Qt worker threads keep analysis, MusicGen and export away from the UI thread.
- **Video analysis CLI:** python -m src.video_engine.pipeline --video <path>.
- **Evaluation:** eval/eval_retrieval.py, eval/eval_latency_vram.py, and eval/eval_ab_gradio.py are separate analysis/benchmark workflows.

---

## 6. Failure Points, Bottlenecks & Edge Cases

These are findings from static source inspection, not observed runtime failures.

### Operational and configuration risks

1. **Local catalog bootstrap is mandatory for recommendations.** BGMRecommender.__init__ calls load_validated_tag_bank; absent/mismatched data/tag_bank.pt fails controller construction. With indexed Qdrant points, stale or missing calibration metadata also fails initialization. The API health route only reports whether the controller was already initialized; it does not initialize/probe the catalog, so {"status":"ok"} is not proof recommendations are ready.
2. **Required model weights may need external downloads.** Checkpoints are referenced by repository ID, not checked into source. Offline first-start or a model-hub outage blocks cold initialization. The CPU fallback avoids a hard CUDA requirement but will materially increase latency.
3. **The checked-in vision configuration selects X-CLIP, not InternVideo2.** internvideo_model_id is empty; the code only tries InternVideo2 when set. Comments describing it as a primary model do not reflect the active config.
4. **Runtime data is local and ignored.** The .gitignore excludes data/, caches, model artifacts and video files. Reproducing the reported local benchmark or using recommendations requires rebuilding/supplying catalog state and source media.

### Latency, concurrency and memory

5. **The HTTP job executor serializes all heavy work.** _jobs in src/api/server.py has max_workers=1; an analysis, MusicGen generation or export blocks queued work from every other browser session. This protects shared GPU/controller access but limits throughput.
6. **State and controller are process-local.** _sessions, locks, executor and singleton controller exist only in one API process. Multiple Uvicorn workers would split session state and can duplicate GPU/model memory; a worker restart loses sessions/job status even though uploaded files remain on disk.
7. **Mastering scales with full program duration in RAM.** ffmpeg_master.py loads full selected tracks, concatenates full-length stereo arrays, decodes foreground audio and builds mix/gain arrays. Memory grows linearly with video duration and intermediate copies can multiply the peak. Long clips or concurrent outside-API workloads can exhaust RAM.
8. **Several FFmpeg paths have no subprocess timeout.** FFprobe has a 60-second timeout, but VAD audio extraction, atempo processing and final mux use subprocess calls without a timeout. A broken decoder or pathological input can leave a job running for a long time.
9. **Progress is coarse and can appear stalled.** API analysis updates at a few boundaries around a single controller call; export reports planning/rendering milestones before the actual blocking render completes. The frontend polls, but there is no cancellation or timeout policy.
10. **The intended VRAM budget is configuration, not admission control.** max_steady_vram_gb is recorded in config but does not cap model allocations. GPU availability selects CUDA and FP16, otherwise CPU/FP32 is used. MusicGen offloads the vision models, but peak host RAM can rise during CPU offload/generation.

### Input, cache and output handling

11. **Upload validation is extension-only and has no byte limit.** The API accepts MP4/MOV/MKV/AVI by filename suffix and rejects empty files, but does not cap total bytes or validate codec/content until later probing. Large/invalid uploads can consume disk or fail deep in analysis.
12. **Cache invalidation does not include immutable model revisions or all dependency versions.** The cache signature includes a manual version, relevant config and tag/map contents, but not model repository commit hashes, Transformers/librosa versions, or source-code hashes. A model/library update may reuse old analysis under the same signature.
13. **Video probing can return weak metadata for unusual media.** FPS falls back to 30 when invalid; duration is inferred from frames when possible. A valid-looking stream with unavailable/incorrect timing can create bad windows or fail the router/export timeline.
14. **Final mux copies video without transcoding.** -c:v copy preserves quality and speed, but input codecs/stream layouts not accepted by the MP4 muxer can make export fail. The API always names the output .mp4.
15. **Session state has no persistence or expiry.** Refresh creates a new session; there is no resume/recovery endpoint or cleanup of abandoned upload/export directories. API session maps also grow until process restart.
16. **The API exposes local files and has no authentication.** The documented launch binds to loopback, which is appropriate for a local studio. If deployed on a reachable interface, CORS allowlisting is not authentication, session routes are unauthenticated, upload size is unbounded, and exception text is surfaced as job status.
17. **Preview route availability depends on current SQLite paths.** Track preview reads the track’s stored absolute filepath. Moving/deleting catalog or generated files leaves stale DB rows and unavailable audio.
18. **Documentation has an image URL mismatch.** frontend/README.md says production serves images from /assets/; src/api/server.py mounts the image directory at /images, which is what Vite’s public directory convention and frontend asset paths use.

### Model quality and behavior trade-offs

19. **VAD is activity detection only.** Ducking is based on timestamps plus audio RMS/transient thresholds, not ASR, speaker identity or dialogue importance. It can duck on music-like speech and miss quiet dialogue.
20. **Several semantic outputs are proxies.** Occasion and mood depend on open-vocabulary similarity, hard thresholds and rule maps; BPM/key/V-A, visual tone and event selection are heuristic or weakly supervised estimates, not calibrated film-composer judgments.
21. **CLAP music windows compress long-term structure.** At most eight 10-second windows are averaged into a single track vector; highly non-uniform tracks may have intros/sections underrepresented in one global embedding.
22. **MusicGen is text-conditioned, not video-conditioned.** It synthesizes from global tags and BPM plus optional user text. In chapter mode, it is still prompted from the global profile and then inserted into the active chapter’s list; it does not synthesize from that chapter’s raw video frames.
23. **MusicGen duration controls tokens rather than exact samples.** The code approximates generation with about 50 codec tokens per second and caps at 1,500. The result’s actual duration is measured, but exact target length is subsequently handled only when the mastering planner fits the generated track.
24. **Evaluation evidence is narrow.** The checked-in retrieval report has 15 catalog pseudo-queries and perfect Recall@1/5/10 and MRR; the script’s default mode perturbs a track’s own indexed features, so this is not evidence of generalization to unseen real videos. The saved 30-second benchmark is a local snapshot, not a guarantee for other hardware, model caches, catalogs or inputs. A separate paired-video mode exists but requires labeled input.
25. **No runtime verification was performed for this audit.** Tests exist, including GPU/environment checks and synthetic end-to-end cases, but this report does not claim they pass on the current machine. The checked-in test suite is listed in Section 7.

---

## 7. Advantages & Disadvantages

### Advantages

- **Clear pipeline boundaries:** catalog ingestion, video understanding, narrative routing, retrieval, mastering and interfaces are separated into focused packages.
- **Single orchestration facade:** Gradio, PySide and FastAPI share EngineController, reducing duplicated core logic.
- **Local-first and reproducible IDs:** content hashes, deterministic UUID5 IDs, local SQLite/Qdrant, and local cache paths make catalog operations idempotent and avoid mandatory hosted services.
- **Crash recovery for two stores:** write-ahead PENDING status plus Qdrant/SQLite reconciliation repairs interrupted ingestion.
- **Warm model reuse and memory cooperation:** video models are lazy-loaded and reused; MusicGen is lazy-loaded and explicitly offloads vision weights while generating.
- **Useful caching:** video SHA and a versioned configuration/tag signature avoid redoing expensive visual analysis when valid.
- **Hybrid matching:** vector similarity is constrained by BPM/context and diversified with MMR, then reranked using multiple acoustic and semantic features.
- **Music-aware export:** downbeat trimming, Camelot compatibility, transition rules, exact output sample count, loudness and true-peak measurement, optional dialogue-aware ducking, and preservation of the source video stream are all explicit.
- **Good local test coverage shape:** test modules are organized by pipeline phase, and semantic-context/funeral retrieval tests target edge cases beyond simple happy paths.
- **Responsive, accessible frontend patterns:** the React UI has typed request/session contracts, drag/drop and keyboard upload behavior, inline preview players, visible job status, local artwork and responsive Tailwind styles. The hero 3D component has reduced-motion/offscreen/hidden-tab handling and a fallback illustration path.

### Disadvantages

- **Data bootstrap is a hidden prerequisite:** the source tree alone does not include the local runtime catalog/tag bank/calibration required by the browser workflow. Fresh setup needs a clearly documented ingest and calibration path.
- **Large, coupled inference stack:** Transformers/PyTorch plus multiple video decoders and GPU models make installation, startup, model downloads and Windows compatibility substantial.
- **Process-local state and one worker:** adequate for a local single-user tool, but not horizontally scalable or restart-resilient.
- **Long clip memory behavior:** final audio mixing uses full-program arrays rather than streaming/chunked rendering.
- **Heuristic model fusion requires calibration:** weights and thresholds in YAML/JSON/code are hand-selected; quality may vary by catalog, domain and language.
- **Mutable external model IDs:** checkpoint revisions are not pinned, weakening reproducibility and cache validity across time.
- **Uneven progress/error diagnostics:** several operations expose only coarse progress; raw exceptions are returned to the browser and FFmpeg failure strings may be verbose.
- **Large Three.js component and bundle:** the hero component is a substantial custom shader/rendering implementation inside the app bundle; package scripts show no frontend test or chunk-splitting setup.
- **Documentation drift:** design.md is mostly component source/integration prompt, not a maintainable design system. The production image path in frontend README also differs from the actual API mount.
- **UI surfaces are not identical:** Gradio, PySide and React have different defaults and top-k behavior (the API returns three results; Python flows commonly use ten), so feature parity does not imply identical recommendations or presentation.

---

## 8. Comparable Real-World Implementations & Similar Projects

These systems solve overlapping problems but use different approaches and should not be read as drop-in replacements.

| Project / product | Similarity | How this repository differs |
|---|---|---|
| [VidMuse (CVPR 2025)](https://vidmuse.github.io/) | Research framework for video-conditioned music generation using long- and short-term visual cues; its project page describes a 360K video/music-pair dataset. | Video BGM Engine is primarily local catalog retrieval and deterministic mastering. Its optional MusicGen path uses text assembled from tags/BPM, rather than a dedicated model conditioned on raw video. VidMuse is a closer research comparator for direct video-to-music generation. |
| [SymMV (ICCV 2023)](https://github.com/zhuole1025/SymMV) | Video background-music generation dataset/method/evaluation research; its repository provides dataset material and reports code as forthcoming. | This project prioritizes a usable local editing pipeline, track catalog metadata and export controls. Its current saved retrieval metric is based on 15 pseudo-queries and is not a substitute for evaluation on a held-out video/music set such as a research benchmark. |
| [Adobe Premiere Pro Remix](https://helpx.adobe.com/premiere/desktop/add-audio-effects/apply-audio-effects/remix-in-premiere.html) | Commercial editing workflow that analyzes beat structure and rearranges/crossfades music to meet a target duration while preserving parts of the original clip. | Video BGM Engine additionally analyzes visual semantics, motion, speech activity, selects global/chapter catalog tracks, applies speech ducking, and exports locally. Premiere Remix focuses on adapting the selected music clip to timeline length; it is proprietary and integrated into a broader NLE. |
| [Meta AudioCraft / MusicGen](https://ai.meta.com/resources/models-and-libraries/audiocraft/) | Open research/library stack for text-conditioned MusicGen music synthesis; the current project uses the facebook/musicgen-small checkpoint for optional custom generation. | AudioCraft supplies model generation primitives. This repository wraps a small text-to-music option into a larger video analysis, catalog retrieval, timeline planning and mastering workflow rather than training an end-to-end audiovisual model. |

### Audit conclusion

The codebase is a substantial local prototype/product workflow rather than a single model demo: it connects video features, catalog semantics, retrieval, timeline rules and mastering into one controller-driven application. The strongest next engineering priorities, based on source evidence, are to document and validate first-run catalog setup, pin model revisions and include them in cache signatures, make session/job state restart-safe if multi-user operation is needed, and reduce mastering memory by streaming/chunking long programs. For research-quality recommendation claims, evaluate against held-out, labeled video/music pairs rather than catalog pseudo-queries.
