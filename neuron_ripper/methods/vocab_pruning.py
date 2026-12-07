"""Byte-level BPE vocabulary pruning with ancestor-closure over merge rules."""

from collections.abc import Callable
from dataclasses import dataclass
import json
from numbers import Integral
from pathlib import Path

__all__ = (
    "EXTRA_ALLOWED_CHARS",
    "VocabPlan",
    "build_vocab_plan",
    "is_ru_en_text",
    "plan_from_checkpoint_dir",
    "token_to_raw_bytes",
)

EXTRA_ALLOWED_CHARS = frozenset("«»—–…№§₽€£°±×÷•©®™“”‘’\u00a0")


@dataclass(frozen=True)
class VocabPlan:
    kept_old_ids: tuple[int, ...]
    old_to_new_id: dict[int, int]
    new_vocab: dict[str, int]
    new_merges: list
    new_added_tokens: list[dict]
    merges_are_lists: bool
    padded_vocab_size: int

    @property
    def real_vocab_size(self) -> int:
        return len(self.kept_old_ids)


def is_ru_en_text(text: str) -> bool:
    """Keep Cyrillic, ASCII (English, digits, code), and common punctuation."""
    for ch in text:
        cp = ord(ch)
        if not (cp < 128 or 0x0400 <= cp <= 0x04FF or ch in EXTRA_ALLOWED_CHARS):
            return False
    return True


def token_to_raw_bytes(token: str) -> bytes:
    """Decode a GPT-2 byte-level BPE token string back into raw UTF-8 bytes."""
    return bytes(_UNICODE_TO_BYTE[ch] for ch in token)


def build_vocab_plan(
    tokenizer_json: dict,
    *,
    predicate: Callable[[str], bool] = is_ru_en_text,
    pad_to_multiple: int = 128,
) -> VocabPlan:
    """Select kept tokens, close BPE merge ancestors, and compute contiguous new IDs."""
    multiple = _validate_positive_int(pad_to_multiple, name="pad_to_multiple")

    model_section = tokenizer_json["model"]
    vocab: dict[str, int] = model_section["vocab"]
    raw_merges = model_section["merges"]
    added_tokens: list[dict] = tokenizer_json.get("added_tokens", [])

    merges_are_lists, merges = _parse_merges(raw_merges)
    creator_merge = _build_creator_map(merges)
    keep_tokens = _select_seed_tokens(vocab, predicate=predicate)
    _close_merge_ancestors(keep_tokens, creator_merge=creator_merge, vocab=vocab)

    kept_vocab_items = sorted(
        (old_id, tok) for tok, old_id in vocab.items() if tok in keep_tokens
    )
    kept_added = sorted(added_tokens, key=lambda element: element["id"])

    old_to_new_id: dict[int, int] = {}
    new_vocab: dict[str, int] = {}
    kept_old_ids: list[int] = []

    for new_id, (old_id, tok) in enumerate(kept_vocab_items):
        old_to_new_id[old_id] = new_id
        new_vocab[tok] = new_id
        kept_old_ids.append(old_id)

    new_added_tokens: list[dict] = []
    for item in kept_added:
        old_id = item["id"]
        if old_id in old_to_new_id:
            new_id = old_to_new_id[old_id]
        else:
            new_id = len(kept_old_ids)
            old_to_new_id[old_id] = new_id
            kept_old_ids.append(old_id)
        updated = dict(item)
        updated["id"] = new_id
        new_added_tokens.append(updated)

    new_merges = [
        ([left, right] if merges_are_lists else f"{left} {right}")
        for left, right in merges
        if left in new_vocab and right in new_vocab and (left + right) in new_vocab
    ]

    real_size = len(kept_old_ids)
    padded_size = ((real_size + multiple - 1) // multiple) * multiple

    return VocabPlan(
        kept_old_ids=tuple(kept_old_ids),
        old_to_new_id=old_to_new_id,
        new_vocab=new_vocab,
        new_merges=new_merges,
        new_added_tokens=new_added_tokens,
        merges_are_lists=merges_are_lists,
        padded_vocab_size=padded_size,
    )


def plan_from_checkpoint_dir(
    checkpoint_dir: Path | str,
    *,
    predicate: Callable[[str], bool] = is_ru_en_text,
    pad_to_multiple: int = 128,
) -> VocabPlan:
    """Load tokenizer.json from a checkpoint directory and build a VocabPlan."""
    path = Path(checkpoint_dir) / "tokenizer.json"
    if not path.is_file():
        raise FileNotFoundError(f"tokenizer.json not found in {checkpoint_dir}")
    tokenizer_json = json.loads(path.read_text(encoding="utf-8"))
    return build_vocab_plan(
        tokenizer_json,
        predicate=predicate,
        pad_to_multiple=pad_to_multiple,
    )


def _validate_positive_int(value: int, *, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _parse_merges(raw_merges: list) -> tuple[bool, list[tuple[str, str]]]:
    merges_are_lists = bool(raw_merges) and isinstance(raw_merges[0], list)
    if merges_are_lists:
        return True, [(m[0], m[1]) for m in raw_merges]
    return False, [tuple(m.split(" ", 1)) for m in raw_merges]


def _build_creator_map(merges: list[tuple[str, str]]) -> dict[str, tuple[str, str]]:
    creator_merge: dict[str, tuple[str, str]] = {}
    for left, right in merges:
        merged = left + right
        if merged not in creator_merge:
            creator_merge[merged] = (left, right)
    return creator_merge


def _select_seed_tokens(
    vocab: dict[str, int],
    *,
    predicate: Callable[[str], bool],
) -> set[str]:
    keep_tokens: set[str] = set()
    for tok_str in vocab:
        try:
            raw = token_to_raw_bytes(tok_str)
        except KeyError:
            continue
        if len(raw) == 1:
            keep_tokens.add(tok_str)
            continue
        try:
            decoded = raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError:
            continue
        if predicate(decoded):
            keep_tokens.add(tok_str)
    return keep_tokens


def _close_merge_ancestors(
    keep_tokens: set[str],
    *,
    creator_merge: dict[str, tuple[str, str]],
    vocab: dict[str, int],
) -> None:
    stack = list(keep_tokens)
    while stack:
        tok = stack.pop()
        parents = creator_merge.get(tok)
        if parents is None:
            continue
        for parent in parents:
            if parent not in keep_tokens and parent in vocab:
                keep_tokens.add(parent)
                stack.append(parent)


def _build_unicode_to_byte() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_UNICODE_TO_BYTE = _build_unicode_to_byte()
