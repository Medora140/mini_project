# Video BGM Engine

**Find background music for a video, hear your options, and download a finished MP4.**

Video BGM Engine helps you choose a soundtrack that fits what’s happening on screen. Upload a video and the studio looks at the scenes, how quickly they change, and where people speak. It suggests up to three tracks from the studio’s music library. You can listen to each one, pick a favorite, and decide how it should sound alongside the original audio.

BGM stands for *background music*. You can use the studio without knowing how to edit audio or read musical notation.

[How to use the studio](#how-to-use-the-studio) · [Example walkthrough](#example-walkthrough) · [Common questions](#common-questions) · [Hosting the website](#hosting-the-website) · [Installation](#installation)

## What can it help you make?

| If you’re making… | Try this |
|---|---|
| A travel reel or sports highlight | Pick one energetic track to carry the whole edit. Replace the camera sound if you don’t need it. |
| A tutorial, interview, or narrated presentation | Keep the speaker’s voice and let the studio lower the music while they talk. |
| A birthday or family video | Compare tracks that suit the occasion. Keep the original audio if you want to hear the singing, laughter, or applause. |
| A short film or longer vlog | Give quieter and faster sections different music, then listen to how the tracks change at each boundary. |

The studio narrows down the music choices and handles common editing tasks. It can trim a long song, repeat part of a short one, fade between tracks, and combine the result with your video. You make the final creative choices.

## How to use the studio

If someone has shared a working studio link with you, open it in your browser. The person running the website handles installation and the music library.

> **Want to keep voices or camera sound?** Turn on **Keep source audio** before exporting. The default setting replaces the original audio with music.

### 1. Upload your video

Choose **Open the studio** or **Score a video**. In **Video input**, drag in one video or use the file picker. The studio accepts MP4, MOV, MKV, and AVI files.

Play a few seconds of the preview to check that you chose the right file. Use **Replace video** if you need a different one. Replacing it starts a new edit in the same session, so download any finished version you want to keep first.

### 2. Analyze the video

Choose **Analyze video** and wait for the progress indicator to finish. The first analysis may take longer while the server loads its models.

Under **Story signals**, you’ll see what the studio detected.

| Signal | What it means for your edit |
|---|---|
| **Duration** | How long the soundtrack needs to last. |
| **Speech** | An estimate of how much of the video contains voices. The timeline shows where speech occurs. |
| **Chapters** | Sections where the studio detected a sustained change in the scene or mood. A short video may have only one. |
| **Target pace** | A suggested musical speed in beats per minute (BPM). Higher values generally suggest a faster rhythm. |
| **Mood and occasion cues** | Descriptions such as *emotional*, *energetic*, or *birthday* that help guide the search. |

Leave **Use SHA-256 cache** on to reuse a previous analysis of the same file. To run a fresh analysis, turn it off and choose **Re-analyze video**.

### 3. Choose one song or several

In **Recommendations & preview**, pick the mode that suits your edit.

- **Global score** uses one track for the entire video. This is a good starting point for a short reel or a video with a consistent mood.
- **Chapter timeline** lets you choose a track for each detected section. Select a chapter, listen to its suggestions, and choose a track. Repeat for every chapter. If you assign the same song to neighboring chapters, it continues across the boundary.

Press **Play** to hear a song. Select its title or rank to assign it, then look for the check mark and **Selected** label. Playing a preview and assigning a song are separate actions.

The rank shows the suggested order. Tags describe the music, and the **Vocal score** estimates how strongly the track features voices. For a voice-over, try a lower vocal score first. You can ignore the musical key and tempo labels if you prefer to choose by ear.

### 4. Set the balance between music and voices

Open **Mix & master export**. If you switch **Keep source audio** on or off, review your selection again because the studio can update its suggestions.

| Control | When to use it |
|---|---|
| **Keep source audio** | Turn it on to keep dialogue, narration, and ambient sounds. Leave it off for music only. |
| **BGM gain** | Adjust the music level. Start at 0 dB. If the music competes with a voice, try −3 dB or −6 dB. |
| **Speech ducking** | With source audio on, automatically lower the music during speech and prominent sounds. |
| **Ducking strength** | Start at 1×. Increase it if words are hard to hear, or reduce it if the volume changes are distracting. |
| **Transition settings** | Adjust how one track fades into the next. Start with the defaults and change them after listening to a chapter boundary. |

Keeping source audio preserves **everything** on the original soundtrack, including any music already in the recording. The studio does not isolate just the speaker’s voice.

### 5. Preview and download

1. Enter an **Output name**, or leave it blank for an automatic name.
2. Choose **Master & export video**. Wait for **Master complete**.
3. Play the finished video. Check a talking section, a quiet section, and any place where the music changes.
4. If you adjust the mix or change songs, export again to hear the new version.
5. Choose **Download MP4** to save the finished file to your device.

### Optional custom music

If the library suggestions don’t fit, open **Generate a custom track**. In chapter mode, select the intended chapter first. Enter a short style or instrument hint, such as *warm acoustic piano, soft strings, gentle rhythm*. Choose a duration from 6 to 20 seconds and press **Generate**.

Listen to the result before exporting. The studio may loop the clip to cover a longer section. This feature depends on the server having the optional music model and enough computing resources.

## Example walkthrough

Imagine a one-minute travel vlog with a spoken introduction, a walking montage, and a quiet sunset.

1. Upload the vlog, choose **Analyze video**, and turn on **Keep source audio**.
2. If the studio finds several chapters, try a quiet instrumental for the introduction, a livelier track for the walk, and something gentler for the sunset. If it finds one chapter, start with **Global score** and choose a song that works under the introduction.
3. Leave **Speech ducking** on at 1×. Start with **BGM gain** at −3 dB.
4. Export and listen to the opening sentence. If you have to strain to hear it, reduce the gain. Check the transition into the sunset before downloading.

## Common questions

**Where do the songs come from?**

The website operator provides the music library. The studio searches those tracks. Visitors upload a video through the web interface. Adding songs to the shared library is an administrator task.

**Why do two videos get some of the same songs?**

Similar pacing, moods, or occasions can lead to similar suggestions. The studio favors variety and considers recent selections within the session, but a small library can limit the choices.

**Why are fewer than three songs showing?**

There may be too few suitable tracks for the detected occasion. Try the other soundtrack mode or the optional custom track feature. If every video returns no songs, the website operator should check the catalog.

**Will the music stop before my video ends?**

The studio fits the soundtrack to the video length. It can repeat part of a short track. If you notice the repetition, try a longer song or different tracks by chapter.

**Where does my video go?**

When you use a hosted website, your video is uploaded to the computer running the service. When you run the whole project on your own computer, processing happens there. The studio detects voice activity without producing a transcript.

**Can I come back to an edit later?**

Refreshing the same tab can restore the session while the backend is running. A server restart clears active sessions. Download important exports before leaving. **Clear session** removes the current uploaded copy and session. Exported videos, cached analysis, and generated audio can remain on the server.

**Can I publish my finished video?**

Check that you have permission to use the footage and soundtrack for your intended audience and platform. A recommendation does not grant music rights.

---

## Hosting the website

This section is for the person running the service. Visitors can start with [How to use the studio](#how-to-use-the-studio).

**The website needs a running Python backend.** The React frontend displays the controls. FastAPI receives videos, runs analysis, searches the music library, and uses FFmpeg to create the finished MP4. Uploading only the frontend files to a static host will leave those features unavailable.

### Recommended setup for a small private demo

Use one machine with enough storage for the library, model downloads, uploaded videos, and exports. Build the frontend on that machine or deploy its complete build folder. FastAPI serves both the built website and the API from one address.

```text
Visitor’s browser
       |
       | HTTPS
       v
Reverse proxy with access controls
       |
       v
FastAPI on 127.0.0.1:8000
       |-- /         Built React website
       |-- /api      Uploads, analysis, recommendations, and exports
       |
       +-- Private storage on disk (data/)
```

Keep `data/` outside any directory served directly by your web server.

1. Follow [Installation](#installation) on the host machine, including the music import.
2. Start the backend with **one worker**. The current app stores sessions in memory and queues heavy jobs one at a time. Several visitors may have to wait.
3. Configure your hosting service or reverse proxy to forward the website and `/api` requests to the same backend. For a proxy on the same machine, use `http://127.0.0.1:8000` as the upstream address.
4. Keep the process running with a service manager. Preserve the project’s `data/` directory and model cache across deployments. Build the catalog on the host because track records include local file paths.
5. From another device, sign in through your access controls and test a short video from upload through **Download MP4**. Check that the downloaded file plays with the intended audio.

### Before opening access to the public

The current studio is designed for local or controlled use. It has no built-in user accounts or per-user file ownership checks. Keep a demo private until you address the following items.

- **Access and privacy.** Add authentication and verify who may read each session, preview, and export. Use HTTPS. Explain where uploads are processed and how long files remain.
- **Resource limits.** Set upload size, video duration, request rate, and storage limits. Monitor disk space and queue times.
- **File retention.** Define when to remove abandoned uploads, cached analyses, generated clips, and exports. Exclude the music catalog from cleanup. The app does not automatically clear all historical files.
- **Music permissions.** Confirm that the library and any optional generation model allow the way you plan to offer previews and downloads.
- **Website wording.** Review labels that describe the engine or project cache as local. On a hosted site, visitors should understand that the server receives their files.

## Installation

The commands below use Windows PowerShell from the repository root. If the environment, website build, and library already exist, skip to [Start the server](#3-start-the-server).

### Requirements

- Python **3.11** and a virtual environment.
- Node.js and npm to build the React website.
- FFmpeg and FFprobe on the system PATH, with AAC audio and H.264 encoding through libx264.
- Internet access for initial package and model downloads, or existing local caches.
- A CUDA-capable GPU is recommended. CPU processing is supported by the main models and can be considerably slower.

### 1. Install dependencies and build the website

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[api,dev,ui]"
ffmpeg -version
ffprobe -version
Push-Location frontend
npm ci
npm run build
Pop-Location
```

The build creates `frontend/dist`. Build it before starting FastAPI so the server can serve the website at the root address. For frontend development with Vite, see the [frontend guide](frontend/README.md).

### 2. Create the music library

```powershell
New-Item -ItemType Directory -Force data\music_inbox
```

Place your permitted MP3, WAV, FLAC, OGG, or M4A tracks inside `data/music_inbox`. Subfolders are supported. Include a mix of moods, tempos, and general-purpose instrumentals. Descriptive names such as `wedding-piano.wav` or `suspense-strings.mp3` help the labeler.

```powershell
.\.venv\Scripts\python.exe -m src.audio_worker.ingest_worker
```

Wait for the import summary. Confirm that the indexed track count is greater than zero and review any failed files. The repository excludes local music, models, and catalog data, so a fresh checkout needs this step.

### 3. Start the server

```powershell
.\.venv\Scripts\python.exe -m uvicorn src.api.server:app --host 127.0.0.1 --port 8000 --workers 1
```

Open [the studio on this computer](http://127.0.0.1:8000/). The [health endpoint](http://127.0.0.1:8000/api/health) checks whether the API responds. The engine loads on demand, so also test a real upload and export. Use the hosting setup above to give other people access.

### 4. Add music or refresh tags

Add new files to the inbox and run the importer again. Exact duplicate files are skipped. After a successful import, the running studio can load the new catalog on its next recommendation request.

If you corrected filenames, folders, or labeling rules, refresh existing tags using the saved audio features.

```powershell
.\.venv\Scripts\python.exe -m src.audio_worker.ingest_worker --refresh-tags
```

Embedded titles can override filenames. Keep one preferred filename per recording. The system can leave uncertain moods blank. Removing a file from the inbox does not remove its managed copy.

## Operations and troubleshooting

| Problem | What to check |
|---|---|
| The API responds but the home page is missing | Confirm that `frontend/dist/index.html` exists. Build the frontend and restart FastAPI. |
| The site loads but uploads fail | Confirm that the proxy forwards `/api` and accepts the file size. Check the backend logs. |
| The first analysis is slow | Allow time for model loading. Check model availability, memory, and GPU support on the host. |
| The catalog is busy or calibration is stale | Run one importer at a time. Let it finish. If interrupted, rerun it. Close older processes that still hold the catalog. |
| A video fails to export | Verify FFmpeg, FFprobe, AAC, libx264, free disk space, and write access to `data/exports`. Try a short MP4 to isolate a source-file issue. |
| The downloaded video has no speech | Turn on **Keep source audio**, check that the source contains sound, and export again. |

Back up the entire `data/` directory before changing model or vocabulary settings. Keep SQLite, Qdrant, the tag bank, calibration, and managed audio together. Incompatible model or vocabulary changes can require rebuilding the catalog. Switching between FP16 and FP32 alone is supported.

### Run the checks

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m eval.eval_retrieval --out eval/retrieval_report.json
Push-Location frontend
npm run build
Pop-Location
```

The full test suite includes CUDA, video decoding, latency, desktop UI, and catalog checks. It expects installed UI dependencies, available models, and a populated library with birthday and general-purpose tracks.

The default evaluation searches for songs using their own metadata. To evaluate how well songs fit actual videos, supply `--pairs-json path/to/pairs.json` with a JSON array of objects containing `video_path` and `ground_truth_track_id`. Listen to the final suggestions alongside the videos as well.
