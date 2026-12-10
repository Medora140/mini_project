# Lazy-loaded facebook/musicgen-small (FP16) running in a background thread that offloads vision models to CPU RAM, generates a custom WAV track, clears CUDA cache, and restores vision models cleanly.

import gc
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration


def build_musicgen_prompt(
    top_tags: list[str],
    target_bpm: float,
    top_actions: list[str] | None = None,
    prefer_instrumental: bool = True,
    user_extra_prompt: str = "",
) -> str:
    clean_tags = ", ".join(t.replace("_", " ") for t in top_tags[:6])
    inst_clause = "purely instrumental, no vocals, " if prefer_instrumental else ""
    action_clause = (
        f"fitting a scene with {', '.join(top_actions[:2])}, " if top_actions else ""
    )
    extra = f"{user_extra_prompt.strip()}, " if user_extra_prompt.strip() else ""
    return (
        f"{inst_clause}{extra}{clean_tags} background soundtrack, "
        f"{action_clause}steady rhythm around {int(round(target_bpm))} BPM, studio quality mix"
    )


class LazyMusicGenFallback:
    """
    Tier-2 generative fallback. Never stays resident in VRAM:
    offloads vision models -> loads MusicGen-Small (FP16) -> generates WAV ->
    frees VRAM -> restores vision models cleanly in a `finally` guard.
    """

    def __init__(
        self,
        model_id: str = "facebook/musicgen-small",
        device: str = "cuda",
        use_fp16: bool = True,
    ):
        self.model_id = model_id
        self.device = device if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if (use_fp16 and self.device == "cuda") else torch.float32
        self._executor = ThreadPoolExecutor(max_workers=1)

    def close(self) -> None:
        self._executor.shutdown(cancel_futures=True)

    def _load_and_run_model(
        self, prompt: str, duration_sec: float
    ) -> tuple[np.ndarray, int]:
        processor = AutoProcessor.from_pretrained(self.model_id)
        model = (
            MusicgenForConditionalGeneration.from_pretrained(self.model_id)
            .to(device=self.device, dtype=self.dtype)
            .eval()
        )
        try:
            # MusicGen audio codec runs at ~50 tokens per second
            max_new_tokens = max(50, min(1500, int(round(duration_sec * 50))))
            inputs = processor(text=[prompt], padding=True, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                audio_values = model.generate(**inputs, max_new_tokens=max_new_tokens)

            sr = int(model.config.audio_encoder.sampling_rate)
            wav = audio_values[0, 0].float().cpu().numpy()
            # Normalize peak gently to -1 dBFS
            peak = float(np.max(np.abs(wav))) + 1e-9
            wav = (wav / peak * 0.89).astype(np.float32)
            return wav, sr
        finally:
            del model
            del processor
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def generate_custom_track(
        self,
        prompt: str,
        output_wav_path: Path | str,
        duration_sec: float = 12.0,
        vision_manager: Any | None = None,
        progress_cb: Callable[[str, float], None] | None = None,
    ) -> dict[str, Any]:
        out_path = Path(output_wav_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)

        moved_vision = False
        try:
            if progress_cb:
                progress_cb("Offloading vision models to CPU RAM...", 0.10)
            if vision_manager is not None:
                moved_vision = True
                vision_manager.offload_to_cpu()
            if progress_cb:
                progress_cb(f"Loading {self.model_id} and synthesizing audio...", 0.35)
            wav, sr = self._load_and_run_model(prompt, duration_sec=duration_sec)

            if progress_cb:
                progress_cb("Writing generated WAV file...", 0.85)
            sf.write(str(out_path), wav, sr)
            actual_dur = round(len(wav) / float(sr), 3)
            result = {
                "filepath": str(out_path.resolve()),
                "prompt": prompt,
                "sample_rate": sr,
                "duration_sec": actual_dur,
            }
        finally:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if moved_vision:
                vision_manager.restore_to_gpu()
        if progress_cb:
            progress_cb("Done", 1.0)
        return result

    def generate_custom_track_async(
        self,
        prompt: str,
        output_wav_path: Path | str,
        duration_sec: float = 12.0,
        vision_manager: Any | None = None,
        progress_cb: Callable[[str, float], None] | None = None,
    ) -> Future:
        return self._executor.submit(
            self.generate_custom_track,
            prompt,
            output_wav_path,
            duration_sec,
            vision_manager,
            progress_cb,
        )