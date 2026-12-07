"""Resolve local directories and pinned Hugging Face snapshots."""

from pathlib import Path


def resolve_checkpoint(source, *, revision=None, allow_download=False):
    """Resolve an existing directory or a Hub revision. Network access is opt-in."""
    directory = Path(source).expanduser()
    if directory.is_dir():
        return directory
    if directory.exists():
        raise NotADirectoryError(f"Expected a checkpoint directory, found a file: {directory}")
    if isinstance(source, Path) or directory.is_absolute() or str(source).startswith((".", "~")):
        raise FileNotFoundError(f"Local checkpoint directory does not exist: {directory}")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        snapshot = snapshot_download(
            repo_id=str(source), revision=revision, local_files_only=not allow_download,
            allow_patterns=[
                "config.json", "generation_config.json", "model*.safetensors",
                "model.safetensors.index.json", "tokenizer*.json", "vocab.json", "vocab.txt", "*.model",
                "merges.txt", "special_tokens_map.json", "added_tokens.json",
                "chat_template.jinja", "chat_templates/*.jinja",
            ],
        )
    except LocalEntryNotFoundError as error:
        if allow_download:
            raise
        raise FileNotFoundError(
            f"No local snapshot for {source!r} at {revision or 'main'!r}. "
            "Pass a local checkpoint directory or allow a download with --allow-download."
        ) from error
    return Path(snapshot)
