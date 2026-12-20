import hashlib
from importlib import resources

import pytest

import wyoming_openai
from wyoming_openai.whisper_tokens import count_whisper_tokens, load_vocabulary, split_pieces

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
        ("", []),
    ],
)
def test_split_pieces(text, pieces):
    assert split_pieces(text) == pieces


def test_the_vocabulary_is_the_one_openai_whisper_ships():
    """Test the file is whisper/assets/multilingual.tiktoken of openai/whisper, byte for byte, and is packaged."""
    load_vocabulary()
    vocabulary = resources.files(wyoming_openai).joinpath("assets", "multilingual.tiktoken").read_bytes()

    assert hashlib.sha256(vocabulary).hexdigest() == "b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126"
    assert len(vocabulary.splitlines()) == 50257
    assert resources.files(wyoming_openai).joinpath("assets", "LICENSE.whisper").read_text().startswith("MIT License")
