from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MODEL_ID = "Qwen/Qwen3-4B"
MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
SYSTEM_PROMPT = (
    "Assign ICD-10-CM diagnosis codes to the discharge summary. "
    "Return only a JSON array of codes without decimal points."
)


def model_snapshot():
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "vocab.json", "merges.txt"],
    )
