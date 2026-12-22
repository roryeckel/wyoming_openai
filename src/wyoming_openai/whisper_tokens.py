"""Count the tokens multilingual Whisper makes of a text.

Whisper keeps at most 223 prompt tokens and drops the start of a longer prompt, so a prompt of names sized for it has
to be counted in its own tokens. This counts them as OpenAI's reference tokenizer does, from the vocabulary that
tokenizer ships (assets/multilingual.tiktoken, under assets/LICENSE.whisper), with the standard library alone. Every
multilingual Whisper model shares that vocabulary for text. Other models, the English-only Whisper ones included, have
tokenizers of their own, which is what --stt-prompt-max-chars is for.
"""

import base64
import functools
import heapq
import unicodedata
from importlib import resources

_VOCABULARY_FILE = "multilingual.tiktoken"
# Split off before anything else, as the tokenizer's pattern does:
# 's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
_CONTRACTIONS = ("'s", "'t", "'re", "'ve", "'m", "'ll", "'d")
# str.isspace() takes these separators for whitespace, and the pattern's \s does not
_NOT_WHITESPACE = frozenset("\x1c\x1d\x1e\x1f")

_LETTER, _NUMBER, _SPACE, _OTHER = range(4)


def _kind(character: str) -> int:
    category = unicodedata.category(character)
    if category.startswith("L"):
        return _LETTER
    if category.startswith("N"):
        return _NUMBER
    if character.isspace() and character not in _NOT_WHITESPACE:
        return _SPACE
    return _OTHER


def split_pieces(text: str) -> list[str]:
    """
    The pieces the tokenizer makes tokens of, none of which spans two pieces: a run of letters, of numbers or of other
    characters, each with the one space before it, a contraction, or whitespace.
    """
    pieces: list[str] = []
    position, end = 0, len(text)
    while position < end:
        contraction = next((c for c in _CONTRACTIONS if text.startswith(c, position)), None)
        if contraction is not None:
            pieces.append(contraction)
            position += len(contraction)
            continue
        start = position
        # A single space goes with the letters, numbers or other characters after it
        if text[position] == " " and position + 1 < end and _kind(text[position + 1]) != _SPACE:
            position += 1
        kind = _kind(text[position])
        while position < end and _kind(text[position]) == kind:
            position += 1
        # Whitespace before something else leaves its last character to it, which a space then joins
        if kind == _SPACE and position < end and position - start > 1:
            position -= 1
        pieces.append(text[start:position])
    return pieces


@functools.cache
def _ranks() -> dict[bytes, int]:
    """The vocabulary: each token's bytes and its rank, where a lower rank is merged first."""
    lines = resources.files(__package__).joinpath("assets", _VOCABULARY_FILE).read_bytes().splitlines()
    return {base64.b64decode(token): int(rank) for token, rank in (line.split() for line in lines if line)}


def load_vocabulary() -> None:
    """Read the vocabulary now, so the first transcription does not wait for it, and a missing file stops startup."""
    _ranks()


@functools.cache
def max_token_bytes() -> int:
    """The bytes of the longest token: a text of more than this many bytes for each token of a limit cannot fit it."""
    return max(map(len, _ranks()))


# A longer piece is not a word that names share, and a client could fill the cache with such pieces
_CACHED_PIECE_CHARACTERS = 64


def _piece_tokens(piece: str) -> int:
    """How many tokens byte pair encoding makes of a piece."""
    ranks = _ranks()
    # A lone surrogate, which JSON can carry, is counted in the bytes it would have
    parts = [bytes([byte]) for byte in piece.encode("utf-8", "surrogatepass")]
    tokens = len(parts)
    # The pair with the lowest rank is merged first, and the leftmost of equals, until no pair is a token. The pairs
    # wait in a heap, so a long piece is not scanned once for every merge. A merged part keeps the place of its left
    # half, and a pair whose halves have since merged with something is no longer there when its turn comes
    following = list(range(1, tokens + 1))
    preceding = list(range(-1, tokens - 1))
    merged_away = [False] * tokens
    pairs: list[tuple[int, int, bytes, bytes]] = []

    def add_pair(index: int) -> None:
        after = following[index]
        if after < len(parts) and (rank := ranks.get(parts[index] + parts[after])) is not None:
            heapq.heappush(pairs, (rank, index, parts[index], parts[after]))

    for index in range(tokens - 1):
        add_pair(index)
    while pairs:
        _, index, left, right = heapq.heappop(pairs)
        after = following[index]
        if merged_away[index] or after >= len(parts) or parts[index] != left or parts[after] != right:
            continue
        parts[index] = left + right
        merged_away[after] = True
        following[index] = following[after]
        if following[after] < len(parts):
            preceding[following[after]] = index
        tokens -= 1
        if preceding[index] >= 0:
            add_pair(preceding[index])
        add_pair(index)
    return tokens


# Names repeat their words, so each piece is encoded once
_cached_piece_tokens = functools.lru_cache(maxsize=16384)(_piece_tokens)


def count_whisper_tokens(text: str) -> int:
    """
    How many tokens multilingual Whisper's tokenizer makes of a text, as given: Whisper puts a space before a prompt,
    which the caller adds.
    """
    return sum(
        (_cached_piece_tokens if len(piece) <= _CACHED_PIECE_CHARACTERS else _piece_tokens)(piece)
        for piece in split_pieces(text)
    )
