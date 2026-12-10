# Loads Branch A (OpenGVLab/InternVideo2_CLIP_S FP16 with automatic fallback to microsoft/xclip-base-patch32 FP16) and Branch B (MCG-NJU/videomae-base-finetuned-kinetics FP16) once at startup, logs exact RTX 5060 VRAM, runs peak-motion 2.5s VideoMAE bursts strictly inside shot bounds, and exposes offload_to_cpu() / restore_to_gpu() for Phase 4's lazy MusicGen fallback

import gc
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from transformers import (
    AutoModel,
    VideoMAEForVideoClassification,
    VideoMAEImageProcessor,
    XCLIPModel,
    XCLIPProcessor,
)

from src.common.context_tags import EVENT_CUES
from src.video_engine.color_mood import compute_log_chroma_features
from src.video_engine.kinetics_mapper import build_or_load_kinetics_map, project_kinetics_to_tags
from src.video_engine.media_loader import VideoMetadata, sample_frames_at_timestamps

# Visual-oriented prompt templates for Branch A video-text matching
_VISUAL_PROMPT_TEMPLATES = {
    "mood": "a video scene with a {label} mood and atmosphere",
    "genre": "a cinematic video clip fitting {label} style",
    "instruments": "a video scene matching {label} music",
    "occasion": "a video showing a {label} scene or event",
}

# Lightweight Valence/Arousal priors for mood tags to fuse with Log-Chroma color mood
_TAG_VA_PRIORS: dict[str, tuple[float, float]] = {
    "happy": (0.85, 0.65),
    "joyful": (0.90, 0.70),
    "uplifting": (0.80, 0.55),
    "cheerful": (0.80, 0.60),
    "energetic": (0.55, 0.90),
    "exciting": (0.65, 0.85),
    "triumphant": (0.75, 0.80),
    "heroic": (0.60, 0.80),
    "epic": (0.40, 0.85),
    "inspiring": (0.75, 0.55),
    "romantic": (0.70, -0.20),
    "peaceful": (0.60, -0.75),
    "calm": (0.45, -0.80),
    "relaxing": (0.55, -0.85),
    "dreamy": (0.35, -0.55),
    "nostalgic": (0.15, -0.35),
    "melancholic": (-0.65, -0.55),
    "sad": (-0.85, -0.60),
    "emotional": (-0.25, -0.10),
    "lonely": (-0.75, -0.65),
    "dark": (-0.70, 0.25),
    "eerie": (-0.75, 0.35),
    "spooky": (-0.65, 0.45),
    "ominous": (-0.80, 0.50),
    "tense": (-0.55, 0.75),
    "suspenseful": (-0.55, 0.65),
    "dramatic": (-0.20, 0.75),
    "intense": (-0.15, 0.90),
    "aggressive": (-0.65, 0.95),
    "angry": (-0.80, 0.90),
    "playful": (0.75, 0.55),
    "comedic": (0.80, 0.50),
    "horror_thriller": (-0.85, 0.75),
    "sports_action": (0.45, 0.90),
    "birthday": (0.90, 0.70),
    "wedding": (0.85, 0.15),
    "funeral_memorial": (-0.90, -0.70),
}


def _unwrap_tensor(out: Any) -> torch.Tensor:
    if isinstance(out, torch.Tensor):
        return out
    for attr in ("video_embeds", "text_embeds", "image_embeds", "pooler_output"):
        if hasattr(out, attr) and getattr(out, attr) is not None:
            return getattr(out, attr)
    return out[0]


def _load_visual_tags(tags_yaml: Path | str) -> tuple[list[str], list[str], list[str]]:
    with Path(tags_yaml).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    tags, categories, prompts = [], [], []
    for cat, tag_list in raw["tags"].items():
        tmpl = _VISUAL_PROMPT_TEMPLATES[cat]
        for tag in tag_list:
            tags.append(tag)
            categories.append(cat)
            prompts.append(tmpl.format(label=tag.replace("_", " ")))
    return tags, categories, prompts


def compute_peak_burst_timestamps(
    w_start: float, w_end: float, peak_flow_sec: float, burst_sec: float = 2.5, n_frames: int = 16
) -> list[float]:
    """
    Centers a dense `burst_sec` window (16 frames) on `peak_flow_sec` strictly inside
    [w_start, w_end] so VideoMAE never bleeds across shot boundaries or aliases fast actions.
    """
    win_len = max(0.1, w_end - w_start)
    actual_burst = min(burst_sec, win_len)
    half = 0.5 * actual_burst

    b_start = max(w_start, peak_flow_sec - half)
    b_end = b_start + actual_burst
    if b_end > w_end:
        b_end = w_end
        b_start = max(w_start, b_end - actual_burst)

    return [round(float(t), 4) for t in np.linspace(b_start, b_end, n_frames)]


class WarmVisionManager:
    """
    Keeps Branch A (InternVideo2-CLIP or X-CLIP fallback) and Branch B (VideoMAE-base)
    resident in FP16 VRAM (~0.8–2.6 GB total) with clean CPU offload hooks.
    """

    def __init__(self, cfg: dict[str, Any]):
        self.cfg = cfg
        ve_cfg = cfg["video_engine"]
        self.device = cfg["hardware"]["device"] if torch.cuda.is_available() else "cpu"
        self.dtype = (
            torch.float16
            if (cfg["hardware"]["dtype"] == "float16" and self.device == "cuda")
            else torch.float32
        )

        self.tags, self.categories, self.visual_prompts = _load_visual_tags(
            cfg["resolved_paths"]["canonical_tags_yaml"]
        )

        self.detailed_event_tags = [tag for tag in self.tags if tag in EVENT_CUES]
        self.visual_prompts.extend(
            f"a video showing {EVENT_CUES[tag][0]}" for tag in self.detailed_event_tags
        )

        # --- Branch A: InternVideo2-CLIP with automatic X-CLIP fallback ---
        self.branch_a_backend = "xclip"
        self.branch_a_model_id = ve_cfg.get("fallback_clip_model_id", "microsoft/xclip-base-patch32")
        self.branch_a_model: Any = None
        self.branch_a_processor: Any = None
        self._init_branch_a(
            primary_id=ve_cfg.get("internvideo_model_id", "OpenGVLab/InternVideo2_CLIP_S"),
            fallback_id=self.branch_a_model_id,
        )

        # Pre-encode all 150 visual tag prompts ONCE at startup
        try:
            self.tag_text_embeds = self._encode_all_visual_prompts()
        except Exception as exc:
            if self.branch_a_backend != "internvideo2":
                raise
            warnings.warn(f"InternVideo2 prompt encoding failed: {exc}. Using X-CLIP.", RuntimeWarning)
            self.branch_a_model = None
            self._init_branch_a("", ve_cfg["fallback_clip_model_id"])
            self.tag_text_embeds = self._encode_all_visual_prompts()

        # --- Branch B: VideoMAE-base (Kinetics-400) ---
        self.videomae_id = ve_cfg.get("videomae_model_id", "MCG-NJU/videomae-base-finetuned-kinetics")
        self.videomae_processor = VideoMAEImageProcessor.from_pretrained(self.videomae_id)
        self.videomae_model = (
            VideoMAEForVideoClassification.from_pretrained(self.videomae_id)
            .to(device=self.device, dtype=self.dtype)
            .eval()
        )
        self.kinetics_map = build_or_load_kinetics_map(
            cfg["resolved_paths"]["kinetics_tag_map_json"],
            self.videomae_model.config.id2label,
            set(self.tags),
        )

    def _init_branch_a(self, primary_id: str, fallback_id: str) -> None:
        # Attempt InternVideo2_CLIP_S first; fall back cleanly to native X-CLIP on Windows if remote code fails
        if primary_id:
            try:
                model = AutoModel.from_pretrained(primary_id, trust_remote_code=True)
                if hasattr(model, "encode_vision") and hasattr(model, "encode_text"):
                    self.branch_a_model = model.to(device=self.device, dtype=self.dtype).eval()
                    self.branch_a_backend = "internvideo2"
                    self.branch_a_model_id = primary_id
                    return
            except Exception as exc:
                warnings.warn(
                    f"InternVideo2 ({primary_id}) could not load natively ({exc}). "
                    f"Falling back to {fallback_id}.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        self.branch_a_processor = XCLIPProcessor.from_pretrained(fallback_id)
        self.branch_a_model = (
            XCLIPModel.from_pretrained(fallback_id)
            .to(device=self.device, dtype=self.dtype)
            .eval()
        )
        self.branch_a_backend = "xclip"
        self.branch_a_model_id = fallback_id

    def _encode_all_visual_prompts(self) -> torch.Tensor:
        embeds = []
        batch_size = 32
        with torch.no_grad():
            for i in range(0, len(self.visual_prompts), batch_size):
                batch_txt = self.visual_prompts[i : i + batch_size]
                if self.branch_a_backend == "internvideo2":
                    tokenizer = self.branch_a_model.tokenizer
                    tokens = torch.stack([
                        torch.as_tensor(tokenizer(text), dtype=torch.long).flatten()
                        for text in batch_txt
                    ]).to(self.device)
                    feats = _unwrap_tensor(self.branch_a_model.encode_text(tokens)).float()
                else:
                    tok = self.branch_a_processor(
                        text=batch_txt, return_tensors="pt", padding=True, truncation=True
                    )
                    tok = {k: v.to(self.device) for k, v in tok.items()}
                    feats = _unwrap_tensor(self.branch_a_model.get_text_features(**tok)).float()
                embeds.append(F.normalize(feats, p=2, dim=-1).cpu())
        return torch.cat(embeds, dim=0)  # (150, D)

    def vram_allocated_gb(self) -> float:
        if self.device != "cuda" or not torch.cuda.is_available():
            return 0.0
        return round(torch.cuda.memory_allocated(0) / (1024**3), 3)

    def offload_to_cpu(self) -> None:
        """Frees GPU VRAM cleanly before lazy-loading MusicGen-Small in Phase 4."""
        self.branch_a_model.to("cpu")
        self.videomae_model.to("cpu")
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def restore_to_gpu(self) -> None:
        self.branch_a_model.to(device=self.device, dtype=self.dtype).eval()
        self.videomae_model.to(device=self.device, dtype=self.dtype).eval()

    def _score_branch_a(self, frames_8: np.ndarray) -> np.ndarray:
        """Score canonical prompts and concrete event descriptions for an 8-frame clip."""
        with torch.no_grad():
            if self.branch_a_backend == "internvideo2":
                # Standard [1, T, C, H, W] normalized tensor path for InternVideo2_CLIP_S
                arr = torch.from_numpy(frames_8).permute(0, 3, 1, 2).float() / 255.0
                mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
                std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
                vid = ((arr - mean) / std).unsqueeze(0).to(device=self.device, dtype=self.dtype)
                v_feat = _unwrap_tensor(self.branch_a_model.encode_vision(vid)).float()
            else:
                frame_list = [frames_8[i] for i in range(len(frames_8))]
                try:
                    inputs = self.branch_a_processor(videos=frame_list, return_tensors="pt")
                except TypeError:
                    inputs = self.branch_a_processor(images=frame_list, return_tensors="pt")
                pv = inputs["pixel_values"]
                if pv.ndim == 4:  # (T, C, H, W) -> (1, T, C, H, W)
                    pv = pv.unsqueeze(0)
                pv = pv.to(device=self.device, dtype=self.dtype)
                v_feat = _unwrap_tensor(self.branch_a_model.get_video_features(pixel_values=pv)).float()

            v_feat = F.normalize(v_feat, p=2, dim=-1).squeeze(0).cpu()
            if v_feat.shape != self.tag_text_embeds.shape[1:] or not torch.isfinite(v_feat).all():
                raise ValueError(f"{self.branch_a_backend} returned an invalid video projection.")
            sims = torch.matmul(self.tag_text_embeds, v_feat).numpy()
        return sims

    def _score_branch_b(self, frames_16: np.ndarray) -> list[tuple[str, float]]:
        """Runs VideoMAE-base on a 16-frame peak-motion burst; returns top-5 (label, prob)."""
        frame_list = [frames_16[i] for i in range(len(frames_16))]
        inputs = self.videomae_processor(frame_list, return_tensors="pt")
        pv = inputs["pixel_values"].to(device=self.device, dtype=self.dtype)

        with torch.no_grad():
            logits = self.videomae_model(pixel_values=pv).logits.float()
            probs = F.softmax(logits, dim=-1).squeeze(0)
            top_vals, top_idx = torch.topk(probs, k=5)

        id2label = self.videomae_model.config.id2label
        return [
            (str(id2label[int(idx)]), round(float(val), 4))
            for idx, val in zip(top_idx.cpu(), top_vals.cpu())
        ]

    def extract_window_features(
        self,
        video_path: Path | str,
        meta: VideoMetadata,
        windows: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        ve_cfg = self.cfg["video_engine"]
        n_iv_frames = int(ve_cfg["internvideo_frames"])
        n_mae_frames = int(ve_cfg["videomae_frames"])
        burst_sec = float(ve_cfg["videomae_burst_sec"])

        enriched: list[dict[str, Any]] = []

        for w in windows:
            w_start = float(w["start_sec"])
            w_end = float(w["end_sec"])
            peak_sec = float(w["peak_flow_sec"])

            # Branch A: 8 evenly spaced frames inside the window
            ts_a = [
                round(float(t), 4)
                for t in np.linspace(w_start, max(w_start, w_end - 0.05), n_iv_frames)
            ]
            frames_8 = sample_frames_at_timestamps(video_path, meta, ts_a, resize=(224, 224))
            sims_a = self._score_branch_a(frames_8)
            color_stats = compute_log_chroma_features(frames_8)

            # Branch B: 16 frames in a dense 2.5s burst centered on peak_flow_sec
            ts_b = compute_peak_burst_timestamps(
                w_start, w_end, peak_sec, burst_sec=burst_sec, n_frames=n_mae_frames
            )
            frames_16 = sample_frames_at_timestamps(video_path, meta, ts_b, resize=(224, 224))
            top_actions = self._score_branch_b(frames_16)
            action_tag_boosts = project_kinetics_to_tags(top_actions, self.kinetics_map)

            # Fuse Branch A visual similarity with Branch B Kinetics action boosts
            fused_scores: dict[str, float] = {}
            for tag, raw_sim in zip(self.tags, sims_a):
                boost = action_tag_boosts.get(tag, 0.0)
                fused_scores[tag] = round(float(raw_sim) + 0.12 * boost, 4)

            top_sorted = sorted(fused_scores.items(), key=lambda x: x[1], reverse=True)
            top_10 = dict(top_sorted[:10])

            # Estimate window Valence & Arousal by fusing top-tag priors, Log-Chroma color, and motion
            val_num, aro_num, w_sum = 0.0, 0.0, 0.0
            for tag, score in top_sorted[:12]:
                if tag in _TAG_VA_PRIORS:
                    v_p, a_p = _TAG_VA_PRIORS[tag]
                    weight = max(0.05, score)
                    val_num += weight * v_p
                    aro_num += weight * a_p
                    w_sum += weight

            tag_val = (val_num / w_sum) if w_sum > 0 else 0.0
            tag_aro = (aro_num / w_sum) if w_sum > 0 else 0.0
            motion_aro = float(np.clip((float(w["target_bpm"]) - 105.0) / 50.0, -1.0, 1.0))

            win_valence = round(float(np.clip(0.60 * tag_val + 0.40 * float(color_stats["color_valence"]), -1.0, 1.0)), 4)
            win_arousal = round(
                float(np.clip(0.45 * tag_aro + 0.35 * motion_aro + 0.20 * float(color_stats["color_arousal"]), -1.0, 1.0)),
                4,
            )

            enriched.append(
                {
                    **w,
                    "top_actions": [{"label": lbl, "prob": prob} for lbl, prob in top_actions],
                    "top_tags": top_10,
                    "all_tag_scores": fused_scores,
                    "detailed_event_scores": dict(zip(
                        self.detailed_event_tags,
                        (round(float(x), 4) for x in sims_a[len(self.tags):]),
                        strict=True,
                    )),
                    "color_valence": color_stats["color_valence"],
                    "color_arousal": color_stats["color_arousal"],
                    "valence": win_valence,
                    "arousal": win_arousal,
                }
            )

        return enriched