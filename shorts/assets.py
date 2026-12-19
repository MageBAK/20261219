"""Download only the Diffusers components used by the default SD-Turbo pipeline."""
from .progress import log

SD_MODEL = "stabilityai/sd-turbo"
SD_FILES = [
    "model_index.json",
    "scheduler/*.json",
    "tokenizer/*.json",
    "tokenizer/*.txt",
    "text_encoder/config.json",
    "text_encoder/model.safetensors",
    "unet/config.json",
    "unet/diffusion_pytorch_model.safetensors",
    "vae/config.json",
    "vae/diffusion_pytorch_model.safetensors",
]


def main():
    from huggingface_hub import snapshot_download

    log("DOWNLOAD | SD-Turbo | Diffusers components only")
    path = snapshot_download(repo_id=SD_MODEL, allow_patterns=SD_FILES)
    log(f"READY | SD-Turbo | {path}")


if __name__ == "__main__":
    main()
