"""A deterministic whitespace tokenizer and shared vocabulary."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)


@dataclass
class Vocabulary:
    tokens: list[str]

    def __post_init__(self) -> None:
        if self.tokens[: len(SPECIAL_TOKENS)] != list(SPECIAL_TOKENS):
            raise ValueError("vocabulary must start with pad, bos, eos, and unk tokens")
        if len(set(self.tokens)) != len(self.tokens):
            raise ValueError("vocabulary tokens must be unique")
        self.token_to_id = {token: index for index, token in enumerate(self.tokens)}

    @classmethod
    def build(cls, texts: list[str], min_frequency: int = 1) -> Vocabulary:
        if min_frequency < 1:
            raise ValueError("min_frequency must be at least 1")
        counts = Counter(token for text in texts for token in text.split())
        words = sorted(
            (word for word, count in counts.items() if count >= min_frequency and word not in SPECIAL_TOKENS),
            key=lambda word: (-counts[word], word),
        )
        return cls([*SPECIAL_TOKENS, *words])

    @property
    def pad_id(self) -> int:
        return 0

    @property
    def bos_id(self) -> int:
        return 1

    @property
    def eos_id(self) -> int:
        return 2

    @property
    def unk_id(self) -> int:
        return 3

    def encode(self, text: str, *, bos: bool = False, eos: bool = True) -> list[int]:
        tokens = [self.token_to_id.get(token, self.unk_id) for token in text.split()]
        if bos:
            tokens.insert(0, self.bos_id)
        if eos:
            tokens.append(self.eos_id)
        return tokens

    def decode(self, token_ids: list[int], *, skip_special: bool = True) -> str:
        words: list[str] = []
        for token_id in token_ids:
            if not 0 <= token_id < len(self.tokens):
                raise ValueError(f"token id {token_id} is outside this vocabulary")
            token = self.tokens[token_id]
            if skip_special and token in (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN):
                continue
            words.append(token)
        return " ".join(words)

    def to_dict(self) -> dict[str, object]:
        return {"tokens": self.tokens}

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> Vocabulary:
        tokens = data.get("tokens")
        if not isinstance(tokens, list) or not all(isinstance(token, str) for token in tokens):
            raise ValueError("invalid vocabulary in checkpoint")
        return cls(tokens)
