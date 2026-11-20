from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from transformers import ClapModel, ClapProcessor

from src.common.config import load_config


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
            prompts.append(tmpl.format(label=tag.replace("_", " ")))

    if len(tags) != len(set(tags)):
        raise ValueError("Duplicate tags detected in canonical_tags.yaml")

    return tags, categories, prompts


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
    torch.save(
        {
            "model_id": model_id,
            "tags": tags,
            "categories": categories,
            "prompts": prompts,
            "embeddings": embed_matrix,
        },
        out_pt,
    )
    print(f"[TagBank] Saved {tuple(embed_matrix.shape)} tensor to {out_pt}")
    return out_pt


if __name__ == "__main__":
    build_tag_bank()