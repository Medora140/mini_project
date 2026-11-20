# Chunked FP16 CLAP + Top-8 Canonical Tagging

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import ClapModel, ClapProcessor

from src.audio_worker.build_tag_bank import unwrap_clap_tensor


class ClapAudioEmbedder:
    """Encodes full-length tracks via overlapping 10s windows into 512-dim CLAP space."""

    def __init__(
        self,
        tag_bank_path: Path | str,
        model_id: str = "laion/larger_clap_music_and_speech",
        device: str = "cuda",
        use_fp16: bool = True,
    ):
        self.device = device if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if (use_fp16 and self.device == "cuda") else torch.float32
        self.model_id = model_id

        bank = torch.load(Path(tag_bank_path), map_location="cpu", weights_only=False)
        self.tags: list[str] = bank["tags"]
        self.categories: list[str] = bank["categories"]
        self.tag_embeddings: torch.Tensor = F.normalize(bank["embeddings"].float(), p=2, dim=-1)

        self.processor = ClapProcessor.from_pretrained(model_id)
        self.model = ClapModel.from_pretrained(model_id).to(device=self.device, dtype=self.dtype).eval()

        # Pre-encode vocal vs instrumental anchors once for accurate vocal_ratio scoring
        self._vocal_anchors = self._encode_texts([
            "a song with human singing vocals and lyrics",
            "music with a lead singer singing words",
            "spoken voice narration over music",
        ])
        self._inst_anchors = self._encode_texts([
            "purely instrumental music with no vocals and no singing",
            "background instrumental soundtrack without human voice",
            "solo piano or orchestral instrumental music",
        ])

    def _encode_texts(self, texts: list[str]) -> torch.Tensor:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            feats = unwrap_clap_tensor(self.model.get_text_features(**inputs)).float()
            return F.normalize(feats, p=2, dim=-1).cpu()

    def _slice_chunks(
        self, y_48k: np.ndarray, sr: int = 48000, window_sec: float = 10.0, hop_sec: float = 8.0
    ) -> list[np.ndarray]:
        win = int(window_sec * sr)
        hop = int(hop_sec * sr)
        if len(y_48k) <= win:
            return [y_48k.astype(np.float32)]

        chunks = [y_48k[s : s + win].astype(np.float32) for s in range(0, len(y_48k) - win + 1, hop)]
        # Cap chunks to keep long mixes fast while covering intro/mid/outro
        if len(chunks) > 8:
            idx = np.linspace(0, len(chunks) - 1, 8, dtype=int)
            chunks = [chunks[i] for i in idx]
        return chunks

    def embed_and_tag(
        self, y_48k: np.ndarray, sr: int = 48000, top_k: int = 8
    ) -> dict[str, Any]:
        chunks = self._slice_chunks(y_48k, sr=sr)
        try:
            inputs = self.processor(audio=chunks, sampling_rate=sr, return_tensors="pt", padding=True)
        except (TypeError, ValueError):
            inputs = self.processor(audios=chunks, sampling_rate=sr, return_tensors="pt", padding=True)

        moved = {}
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                moved[k] = v.to(device=self.device, dtype=self.dtype if v.is_floating_point() else v.dtype)
            else:
                moved[k] = v

        with torch.no_grad():
            chunk_feats = unwrap_clap_tensor(self.model.get_audio_features(**moved)).float()
            chunk_feats = F.normalize(chunk_feats, p=2, dim=-1)
            track_vec = F.normalize(chunk_feats.mean(dim=0, keepdim=True), p=2, dim=-1).squeeze(0).cpu()

        sims = torch.matmul(self.tag_embeddings, track_vec)  # (150,)
        top_vals, top_idx = torch.topk(sims, k=min(top_k, len(self.tags)))
        top_tags = [self.tags[int(i)] for i in top_idx]
        tag_scores = {self.tags[int(i)]: round(float(v), 4) for i, v in zip(top_idx, top_vals)}

        # Detect top occasion tag if its score clearly stands out
        occasion_indices = [i for i, c in enumerate(self.categories) if c == "occasion"]
        occ_scores = [(self.tags[i], float(sims[i])) for i in occasion_indices]
        occ_scores.sort(key=lambda x: x[1], reverse=True)
        detected_occasion = None
        if len(occ_scores) >= 2 and occ_scores[0][1] >= 0.25 and (occ_scores[0][1] - occ_scores[1][1]) >= 0.05:
            detected_occasion = occ_scores[0][0]

        vocal_sim = float(torch.matmul(self._vocal_anchors, track_vec).mean().item())
        inst_sim = float(torch.matmul(self._inst_anchors, track_vec).mean().item())
        # Sharp sigmoid on (vocal_sim - inst_sim) -> clean [0.0, 1.0] vocal probability
        clap_vocal_ratio = float(1.0 / (1.0 + np.exp(-18.0 * (vocal_sim - inst_sim))))

        return {
            "vector": track_vec.tolist(),
            "top_tags": top_tags,
            "tag_scores": tag_scores,
            "occasion": detected_occasion,
            "clap_vocal_ratio": round(clap_vocal_ratio, 4),
        }