import hashlib
import random
from importlib import resources

import pytest

import wyoming_openai
from wyoming_openai.whisper_tokens import (
    _ranks,
    count_whisper_tokens,
    load_vocabulary,
    max_token_bytes,
    split_pieces,
)

# What Whisper's multilingual tokenizer makes of these, with the space it puts before a prompt
WHISPER_TOKENS = [
    ("Living Room, Kitchen Ceiling Light, Garage Door, Ecobee, Hallway Thermostat.", 19),
    ("Wohnzimmerlampe, Küchenlicht, Schlafzimmerrollladen, Garagentor, Gästebadheizung.", 31),
    ("Light salon, Światło w kuchni, Żaluzje sypialnia, Łazienka grzejnik.", 29),
    ("Свет в гостиной, Лампа на кухне, Шторы в спальне, Гаражные ворота.", 30),
    ("Φως σαλονιού, Κουζίνα, Γκαράζ, Θερμοστάτης.", 30),
    ("リビングの照明, キッチンライト, 寝室のカーテン, ガレージのドア.", 35),
    ("客厅灯, 厨房吊灯, 主卧窗帘, 车库门, 浴室暖气.", 42),
    ("거실 조명, 주방 천장등, 안방 커튼, 차고 문.", 22),
    ("QW-ZK47M, XQ-ZB4500, Zigbee2MQTT, Aqara FP2, Roborock S8.", 35),
]


@pytest.mark.parametrize(("text", "tokens"), WHISPER_TOKENS)
def test_counts_what_whispers_tokenizer_makes_of_a_prompt(text, tokens):
    assert count_whisper_tokens(f" {text}") == tokens


@pytest.mark.parametrize(
    ("text", "tokens"),
    [
        ("", 0),
        (" Kitchen", 1),
        ("Kitchen", 2),
        (" Kitchen,", 2),
        # Capitals make more tokens of a name
        (" Living Room Ceiling Light", 5),
        (" LIVING ROOM CEILING LIGHT", 10),
        (" Кухня", 3),
        (" КУХНЯ", 5),
        # A character the vocabulary lacks is counted in the bytes it has
        (" 😀", 2),
    ],
)
def test_counts_tokens(text, tokens):
    assert count_whisper_tokens(text) == tokens


@pytest.mark.parametrize(
    ("text", "pieces"),
    [
        # A space goes with what follows it, and a contraction is a piece of its own
        ("Bob's lamp", ["Bob", "'s", " lamp"]),
        ("x'll'd 'tis", ["x", "'ll", "'d", " '", "tis"]),
        # Letters, numbers and other characters do not share a piece; Chinese numerals are letters
        (" a_b{c}|d", [" a", "_", "b", "{", "c", "}|", "d"]),
        ("客厅灯[主] 101房间", ["客厅灯", "[", "主", "]", " 101", "房间"]),
        ("½ cup 一二", ["½", " cup", " 一二"]),
        # Whitespace leaves its last character to what follows, which only a space joins
        ("it's  two\n lines ", ["it", "'s", " ", " two", "\n", " lines", " "]),
        ("  lead", [" ", " lead"]),
        ("tab\there", ["tab", "\t", "here"]),
        ("end  ", ["end", "  "]),
        # The separators str.isspace() takes for whitespace are not whitespace to the tokenizer
        ("a\x1cb \x1d", ["a", "\x1c", "b", " \x1d"]),
        ("", []),
    ],
)
def test_split_pieces(text, pieces):
    assert split_pieces(text) == pieces


def _merged_one_pair_at_a_time(piece: str) -> int:
    """The tokens of a piece by the plain algorithm: scan every pair, merge the leftmost of the lowest rank, repeat."""
    ranks = _ranks()
    parts = [bytes([byte]) for byte in piece.encode("utf-8")]
    while len(parts) > 1:
        best_rank, best_index = None, 0
        for index in range(len(parts) - 1):
            rank = ranks.get(parts[index] + parts[index + 1])
            if rank is not None and (best_rank is None or rank < best_rank):
                best_rank, best_index = rank, index
        if best_rank is None:
            break
        parts[best_index : best_index + 2] = [parts[best_index] + parts[best_index + 1]]
    return len(parts)


def test_counts_a_piece_as_merging_one_pair_at_a_time_does():
    """Test the heap of pairs gives the tokens of the plain algorithm, also for runs where equal pairs overlap."""
    randomness = random.Random(138)
    alphabets = ["ab", "aaab", "the", "Schlafzim", "кухня", "客厅灯房", "-_=", "0123456789"]
    for _ in range(400):
        alphabet = randomness.choice(alphabets)
        piece = "".join(randomness.choice(alphabet) for _ in range(randomness.randint(1, 60)))
        # Letters, numbers and other characters are pieces of their own, so each of these is a single piece
        assert split_pieces(piece) == [piece]
        assert count_whisper_tokens(piece) == _merged_one_pair_at_a_time(piece), piece


def test_counts_a_very_long_piece_without_scanning_it_for_every_merge():
    """Test a name of 100,000 letters, which a client can send, is counted: scanned for every merge it took minutes."""
    assert count_whisper_tokens("a" * 100_000) == 25_000


def test_counts_a_lone_surrogate_in_the_bytes_it_would_have():
    # JSON can carry one, and it has no UTF-8 encoding
    assert count_whisper_tokens("a\ud800b") == 5


def test_no_token_is_longer_than_the_longest():
    assert max_token_bytes() == 33


def test_the_vocabulary_is_the_one_openai_whisper_ships():
    """Test the file is whisper/assets/multilingual.tiktoken of openai/whisper, byte for byte, and is packaged."""
    load_vocabulary()
    vocabulary = resources.files(wyoming_openai).joinpath("assets", "multilingual.tiktoken").read_bytes()

    assert hashlib.sha256(vocabulary).hexdigest() == "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126"
    assert len(vocabulary.splitlines()) == 50257
    assert resources.files(wyoming_openai).joinpath("assets", "LICENSE.whisper").read_text().startswith("MIT License")
