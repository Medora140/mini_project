import hashlib
import os
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from transformers import ClapModel, ClapProcessor

from src.common.config import load_config
from src.common.semantics import AUDIO_PROMPT_OVERRIDES


def unwrap_clap_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    for attr in ("text_embeds", "audio_embeds", "pooler_output"):
        if hasattr(output, attr) and getattr(output, attr) is not None:
            return getattr(output, attr)
    return output[0]


def load_canonical_tags(tags_yaml_path: Path | str) -> tuple[list[str], list[str], list[str]]:
    with Path(tags_yaml_path).open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    templates: dict[str, str] = raw["prompt_templates"]
    tags: list[str] = []
    categories: list[str] = []
    prompts: list[str] = []

    for category, tag_list in raw["tags"].items():
        tmpl = templates[category]
        for tag in tag_list:
            tags.append(tag)
            categories.append(category)
            prompts.append(AUDIO_PROMPT_OVERRIDES.get(tag, tmpl.format(label=tag.replace("_", " "))))

    if len(tags) != len(set(tags)):
        raise ValueError("Duplicate tags detected in canonical_tags.yaml")

    return tags, categories, prompts


def tag_bank_signature(cfg: dict[str, Any]) -> str:
    path = cfg["resolved_paths"]["canonical_tags_yaml"]
    vocabulary = load_canonical_tags(path)
    identity = (cfg["audio_worker"]["clap_model_id"], vocabulary)
    return hashlib.sha256(repr(identity).encode("utf-8")).hexdigest()


def load_validated_tag_bank(path: Path | str, cfg: dict[str, Any]) -> dict[str, Any]:
    try:
        bank = torch.load(Path(path), map_location="cpu", weights_only=True)
    except FileNotFoundError as exc:
        raise ValueError("Missing CLAP tag bank. Run offline audio ingestion first.") from exc
    if not isinstance(bank, dict) or bank.get("signature") != tag_bank_signature(cfg):
        raise ValueError("CLAP tag bank is stale. Rebuild the catalog with matching model and vocabulary.")
    tags, categories, _ = load_canonical_tags(cfg["resolved_paths"]["canonical_tags_yaml"])
    embeddings = bank.get("embeddings")
    if (
        bank.get("tags") != tags
        or bank.get("categories") != categories
        or not isinstance(embeddings, torch.Tensor)
        or tuple(embeddings.shape) != (len(tags), int(cfg["qdrant"]["vector_size"]))
        or not torch.isfinite(embeddings).all()
        or torch.any(torch.linalg.vector_norm(embeddings.float(), dim=1) <= 0)
    ):
        raise ValueError("CLAP tag bank contains invalid labels or vectors.")
    return bank


def build_tag_bank(config_path: Path | str | None = None) -> Path:
    cfg = load_config(config_path)
    tags_yaml = cfg["resolved_paths"]["canonical_tags_yaml"]
    out_pt = Path(cfg["resolved_paths"]["tag_bank_pt"])
    model_id = cfg["audio_worker"].get("clap_model_id", "laion/larger_clap_music_and_speech")
    device = cfg["hardware"]["device"] if torch.cuda.is_available() else "cpu"

    tags, categories, prompts = load_canonical_tags(tags_yaml)
    print(f"[TagBank] Encoding {len(tags)} canonical tags using {model_id} on {device}...")

    processor = ClapProcessor.from_pretrained(model_id)
    model = ClapModel.from_pretrained(model_id).to(device).eval()

    embeddings = []
    batch_size = 32
    with torch.no_grad():
        for i in range(0, len(prompts), batch_size):
            batch_prompts = prompts[i : i + batch_size]
            inputs = processor(text=batch_prompts, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            feats = unwrap_clap_tensor(model.get_text_features(**inputs))
            feats = F.normalize(feats.float(), p=2, dim=-1)
            embeddings.append(feats.cpu())

    embed_matrix = torch.cat(embeddings, dim=0)  # (150, 512)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out_pt.parent, suffix=".pt", delete=False) as temp:
        staged = Path(temp.name)
    try:
        torch.save(
            {
                "model_id": model_id,
                "signature": tag_bank_signature(cfg),
                "tags": tags,
                "categories": categories,
                "prompts": prompts,
                "embeddings": embed_matrix,
            },
            staged,
        )
        os.replace(staged, out_pt)
    finally:
        staged.unlink(missing_ok=True)
    print(f"[TagBank] Saved {tuple(embed_matrix.shape)} tensor to {out_pt}")
    return out_pt


if __name__ == "__main__":
    build_tag_bank()