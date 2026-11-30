import argparse
import functools
import html.entities
import json
import logging
import math
import re
import struct
from collections.abc import Callable, Iterable
from enum import Enum
from io import BytesIO
from typing import TypeGuard

from .const import (
    REALTIME_AUDIO_CHANNELS,
    REALTIME_AUDIO_FORMAT,
    REALTIME_AUDIO_RATE,
    REALTIME_AUDIO_WIDTH,
    REALTIME_MIN_AUDIO_RATE,
    REALTIME_TTS_MAX_SPEED,
    REALTIME_TTS_MIN_SPEED,
)

_LOGGER = logging.getLogger(__name__)

MAX_AUDIO_RATE = 384_000  # Hz, above the highest consumer audio rate

# Pause/block elements separate words even without surrounding whitespace;
# inline elements (emphasis, prosody, say-as, ...) wrap text and must not.
SSML_PAUSE_TAG_NAMES = frozenset(("break", "p", "s"))
# Known inline elements are removed transparently without a word boundary.
SSML_INLINE_TAG_NAMES = frozenset(
    ("audio", "emphasis", "lang", "mark", "phoneme", "prosody", "say-as", "speak", "sub", "voice", "w")
)

# XML named and numeric character references only: HTML-only names (e.g.
# "&nbsp;") are markup text here, and a numeric reference ends at its ";" so
# "&#65mp;" decodes as "A" followed by the literal text "mp;".
_XML_ENTITY_NAMES = frozenset(("amp", "apos", "gt", "lt", "quot"))
# Bound the held-back partial token so a stream that never completes a tag or
# reference cannot grow the pending buffer (and its per-chunk rescan/copy)
# without limit. Far above any realistic SSML token; an oversized token is
# spilled and re-walked as literal text rather than reassembled.
SSML_MAX_TOKEN_LENGTH = 4096

_TAG_NAME_CHARS = frozenset("._:-")
_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")


def truncate_for_log(text: str, max_length: int = 100) -> str:
    """Truncate text for logging, adding ellipsis only if truncated."""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."


def _normalize_language_tag(tag: str) -> str:
    """A language tag in one spelling: 'en_US' and 'EN-us' both become 'en-us'."""
    return tag.replace("_", "-").lower()


def primary_language_subtag(tag: str) -> str:
    """The primary subtag of a BCP-47 tag ('en-US' -> 'en'); never a prefix of it ('fil' is not 'fi')."""
    return _normalize_language_tag(tag).split("-")[0]


def _is_bare_or_regional_tag(subtags: list[str]) -> bool:
    """A bare language ('en') or a language and region ('en-us', 'es-419'), nothing else such as a script."""
    if len(subtags) == 1:
        return True
    region = subtags[1]
    return len(subtags) == 2 and ((len(region) == 2 and region.isalpha()) or (len(region) == 3 and region.isdigit()))


def language_tags_match(requested: str, advertised: str) -> bool:
    """
    Whether a requested language tag is one an advertised tag covers: the same tag in any spelling, or a bare
    language and a regional tag of it ('en-US' and 'en'). Two different regions ('en-GB', 'en-US') do not match,
    and a tag with a script or other subtag ('sr-Latn', 'zh-Hant-TW') only matches itself.
    """
    requested, advertised = _normalize_language_tag(requested), _normalize_language_tag(advertised)
    if requested == advertised:
        return True
    requested_subtags, advertised_subtags = requested.split("-"), advertised.split("-")
    if len(requested_subtags) > 1 and len(advertised_subtags) > 1:
        return False
    return (
        requested_subtags[0] == advertised_subtags[0]
        and _is_bare_or_regional_tag(requested_subtags)
        and _is_bare_or_regional_tag(advertised_subtags)
    )


def supports_language(language: str | None, advertised: list[str]) -> bool:
    """
    Whether an STT model or TTS voice advertising `advertised` takes `language`, by `language_tags_match`. No
    language, or nothing advertised, places no restriction. STT and TTS share this so WYOMING_LANGUAGES reads alike.
    """
    return not language or not advertised or any(language_tags_match(language, tag) for tag in advertised)


def advertised_language(language: str, advertised: list[str]) -> str:
    """
    The advertised tag that `language` matched, in the operator's spelling, for a backend that may only take that
    spelling ('en-US' requested, 'en' advertised -> 'en'). An exact match, or nothing advertised, keeps `language`.
    """
    if not advertised or language in advertised:
        return language
    return next((tag for tag in advertised if language_tags_match(language, tag)), language)


def _decode_entity_reference(body: str) -> str | None:
    """Decode an XML character/entity reference body (without '&' and ';').

    Returns the decoded text, or None when the body is not a well-formed XML
    reference. Out-of-range codepoints and lone surrogates stay literal.
    """
    if body.startswith("#"):
        digits = body[1:]
        if digits.startswith(("x", "X")):
            digits = digits[1:]
            base = 16
            valid = bool(digits) and all(c in _HEX_DIGITS for c in digits)
        else:
            base = 10
            valid = bool(digits) and digits.isdigit()
        if not valid:
            return None
        try:
            codepoint = int(digits, base)
            if not (
                codepoint in (0x09, 0x0A, 0x0D)
                or 0x20 <= codepoint <= 0xD7FF
                or 0xE000 <= codepoint <= 0xFFFD
                or 0x10000 <= codepoint <= 0x10FFFF
            ):
                return None
            return chr(codepoint)
        except (ValueError, OverflowError):
            return None
    if body in _XML_ENTITY_NAMES:
        return chr(html.entities.name2codepoint[body])
    return None


def _is_entity_prefix(body: str) -> bool:
    """Return whether body can still become a complete XML reference."""
    if body.startswith("#"):
        digits = body[1:]
        if not digits:
            return True
        if digits.startswith(("x", "X")):
            return len(digits) == 1 or all(char in _HEX_DIGITS for char in digits[1:])
        return all(char in "0123456789" for char in digits)
    return any(name.startswith(body) for name in _XML_ENTITY_NAMES)


def _parse_tag_name(markup: str) -> str | None:
    """Return the lower-case local tag name of a complete "<...>" construct.

    Namespace prefixes are dropped; names are matched case-insensitively.
    Returns None for comments, CDATA sections, processing instructions, and
    declarations, which are removed transparently.
    """
    pos = 1
    if pos < len(markup) and markup[pos] == "/":
        pos += 1
    while pos < len(markup) and markup[pos] in " \t\r\n":
        pos += 1
    name_start = pos
    while pos < len(markup) and (markup[pos].isalnum() or markup[pos] in _TAG_NAME_CHARS):
        pos += 1
    return markup[name_start:pos].rsplit(":", 1)[-1].lower() or None


class SsmlTextTransformer:
    """Incrementally project lenient SSML to backend-safe plain text."""

    def __init__(self) -> None:
        self._token = ""
        self._token_kind: str | None = None
        self._tag_quote: str | None = None
        self._space_pending = False

    def feed(self, text: str) -> str:
        """Consume one chunk and return the text that is safe to emit now."""
        output: list[str] = []
        for char in text:
            if self._token_kind is not None:
                self._consume_token_char(char, output)
            elif char == "<":
                self._start_token("tag")
            elif char == "&":
                self._start_token("entity")
            else:
                self._consume_plain_char(char, output)
        return "".join(output)

    def finish(self) -> str:
        """Flush an incomplete token and pending whitespace at end of stream."""
        output: list[str] = []
        if self._token_kind is not None:
            token = self._token
            self._clear_token()
            self._emit_literal_text(token, output)
        if self._space_pending:
            self._space_pending = False
            output.append(" ")
        return "".join(output)

    def _start_token(self, kind: str) -> None:
        self._token = "<" if kind == "tag" else "&"
        self._token_kind = kind
        self._tag_quote = None

    def _clear_token(self) -> None:
        self._token = ""
        self._token_kind = None
        self._tag_quote = None

    def _consume_token_char(self, char: str, output: list[str]) -> None:
        if self._token_kind == "entity":
            self._consume_entity_char(char, output)
            return

        if self._token.startswith("<!--"):
            self._token += char
            if self._token.endswith("-->"):
                self._clear_token()
            elif len(self._token) > SSML_MAX_TOKEN_LENGTH:
                self._flush_oversized_literal(output)
            return

        if self._token.startswith("<![CDATA["):
            self._token += char
            if self._token.endswith("]]>"):
                content = self._token[9:-3]
                self._clear_token()
                self._emit_literal_text(content, output)
            elif len(self._token) > SSML_MAX_TOKEN_LENGTH:
                self._flush_oversized_literal(output)
            return

        if self._token.startswith("<?"):
            self._token += char
            if self._token.endswith("?>"):
                self._clear_token()
            elif len(self._token) > SSML_MAX_TOKEN_LENGTH:
                self._flush_oversized_literal(output)
            return

        if self._tag_quote is not None:
            self._token += char
            if char == self._tag_quote:
                self._tag_quote = None
        elif char in "\"'":
            self._token += char
            self._tag_quote = char
        elif char == ">":
            self._token += char
            token = self._token
            self._clear_token()
            self._resolve_tag(token, output)
            return
        elif char == "<":
            # A nested opening bracket makes the preceding construct invalid.
            # Preserve it literally and let the new bracket start a token.
            self._emit_literal_text(self._token, output)
            self._start_token("tag")
            return
        else:
            self._token += char

        if len(self._token) > SSML_MAX_TOKEN_LENGTH:
            self._flush_oversized_literal(output)

    def _consume_entity_char(self, char: str, output: list[str]) -> None:
        if char == ";":
            token = self._token + char
            decoded = _decode_entity_reference(token[1:-1])
            self._clear_token()
            if decoded is None:
                self._emit_literal_text(token, output)
            else:
                self._emit_literal_text(decoded, output)
            return

        if char in "<&" or char.isspace():
            token = self._token
            self._clear_token()
            self._emit_literal_text(token, output)
            if char == "<":
                self._start_token("tag")
            elif char == "&":
                self._start_token("entity")
            else:
                self._consume_plain_char(char, output)
            return

        candidate = self._token + char
        if not _is_entity_prefix(candidate[1:]):
            token = self._token
            self._clear_token()
            self._emit_literal_text(token, output)
            self._consume_plain_char(char, output)
            return

        self._token = candidate
        if len(self._token) > SSML_MAX_TOKEN_LENGTH:
            self._flush_oversized_literal(output)

    def _flush_oversized_literal(self, output: list[str]) -> None:
        token = self._token
        self._clear_token()
        self._emit_literal_text(token, output)

    def _resolve_tag(self, token: str, output: list[str]) -> None:
        if token.startswith("<!"):
            # Complete declarations are markup and have no text projection.
            return
        name = _parse_tag_name(token)
        if name is None:
            self._emit_literal_text(token, output)
        elif name in SSML_PAUSE_TAG_NAMES:
            self._request_space()
        elif name in SSML_INLINE_TAG_NAMES:
            return
        else:
            self._request_space()

    def _consume_plain_char(self, char: str, output: list[str]) -> None:
        if char == " ":
            self._request_space()
        else:
            self._emit_plain_char(char, output)

    def _emit_plain_char(self, char: str, output: list[str]) -> None:
        if self._space_pending:
            output.append(" ")
            self._space_pending = False
        output.append(char)

    def _emit_literal_text(self, text: str, output: list[str]) -> None:
        for char in text:
            self._consume_plain_char(char, output)

    def _request_space(self) -> None:
        self._space_pending = True


# A name followed by its aliases, kept together so a prompt that runs out of room drops whole entities or areas
NameGroup = tuple[str, ...]

# A prefix that already ends a sentence or a list, in ASCII or full-width punctuation, is not given another period
_PROMPT_PREFIX_ENDINGS = (".", ":", ",", ";", "!", "?", "。", "．", "：", "，", "、", "；", "！", "？")
_WHITESPACE = re.compile(r"\s+")
# The pieces a prompt is counted in: a word of Latin letters, whitespace, or any other character on its own
_PROMPT_TOKEN_PIECES = re.compile(
    r"(?P<latin>[A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u024f\u1e00-\u1eff]+)|(?P<space>\s+)|(?P<other>.)",
    re.DOTALL,
)
# What estimate_prompt_tokens() counts for each piece, in tenths of a token. They were fitted to what Whisper's
# multilingual tokenizer makes of 240,000 entity names in 42 languages, from Home Assistant's own translations, in
# their own case, Title Case and capitals, so that a prompt filled to the default budget of 200 stays within Whisper's
# 223 tokens. The scripts outside those languages count their UTF-8 bytes, except Arabic and Thai, whose rates come from
# a few dozen names
_LATIN_WORD = 7
_LATIN_WORD_LETTERS = 5  # A word of up to this many letters is usually a single token, as most English words are
_LATIN_LETTER_BEYOND = 7
_LATIN_ACCENTED_LETTER = 15
_LATIN_CAPITAL = 1  # At the start of a word, which is also in the rate of the word
_LATIN_CAPITAL_INSIDE = 5  # Words in capitals are split into more tokens
_ASCII_DIGIT_OR_PUNCTUATION = 20
_SCRIPT_CHARACTERS = (
    # (first, after the last, tenths of a token). Other characters in capitals count their UTF-8 bytes inside a word
    (0x0370, 0x0400, 8),  # Greek
    (0x0400, 0x0460, 5),  # Cyrillic, but those below
    (0x0530, 0x0590, 15),  # Armenian
    (0x0590, 0x0700, 8),  # Hebrew and Arabic
    (0x0E00, 0x0E80, 10),  # Thai
    (0x1F00, 0x2000, 8),  # Greek Extended
    (0x3040, 0x3100, 11),  # Hiragana and katakana
    (0x3400, 0xA000, 16),  # Chinese characters
    (0xAC00, 0xD7B0, 11),  # Hangul
)
# Cyrillic letters of Serbian, Macedonian and Belarusian
_RARE_CYRILLIC = frozenset("ЂЃЅЈЉЊЋЌЎЏђѓѕјљњћќўџ")
_RARE_CYRILLIC_LETTER = 15
_OTHER_BYTE = 10  # Whisper's tokenizer never makes more tokens than a text has UTF-8 bytes
# OpenAI rejects a whole transcription request, or session update, with a keyword that holds one of these
_KEYWORD_REJECTED_CHARACTERS = re.compile(r"[<>\r\n]")


def clean_name(name: object) -> str | None:
    """A name with its whitespace collapsed, or None when it is not a string or is blank."""
    if not isinstance(name, str):
        return None
    return _WHITESPACE.sub(" ", name).strip() or None


def _estimate_tenths(text: str) -> int:
    tenths = 0
    inside_word = False
    for piece in _PROMPT_TOKEN_PIECES.finditer(text):
        if word := piece.group("latin"):
            tenths += _LATIN_WORD + _LATIN_LETTER_BEYOND * max(0, len(word) - _LATIN_WORD_LETTERS)
            tenths += _LATIN_ACCENTED_LETTER * sum(not character.isascii() for character in word)
            tenths += _LATIN_CAPITAL * word[0].isupper()
            tenths += _LATIN_CAPITAL_INSIDE * sum(character.isupper() for character in word[1:])
        elif space := piece.group("space"):
            # A space joins the word after it, as in Whisper's tokenizer, and other whitespace counts its bytes
            tenths += _OTHER_BYTE * (len(space.encode("utf-8")) - space.endswith(" "))
        elif (other := piece.group("other")).isascii():
            tenths += _ASCII_DIGIT_OR_PUNCTUATION
        else:
            tenths += _script_tenths(other, inside_word)
        inside_word = piece.group("latin") is not None or piece.group().isalpha()
    return tenths


def _script_tenths(character: str, inside_word: bool) -> int:
    if character in _RARE_CYRILLIC:
        return _RARE_CYRILLIC_LETTER
    if not (inside_word and character.isupper()):
        code = ord(character)
        for first, after_last, tenths in _SCRIPT_CHARACTERS:
            if first <= code < after_last:
                return tenths
    return _OTHER_BYTE * len(character.encode("utf-8"))


def estimate_prompt_tokens(text: str) -> int:
    """
    An estimate of how many tokens Whisper's tokenizer makes of a prompt, from the kinds of characters in it: a word of
    Latin letters by its length, as a short one is usually a single token, and a character of another script at a rate
    for that script. Capitals count more. The rates err high, so that a prompt filled to the default budget usually
    stays within Whisper's 223 tokens. It is not an upper bound: names unlike the ones the rates were fitted to, such as
    many rare first names or acronyms, can take more. Other models' tokenizers make more or fewer tokens of the same
    text.
    """
    return -(-_estimate_tenths(text) // 10)


_SEPARATOR_TENTHS = 2 * 10  # ", " after a name
# The least a name can take in the prompt: one character of the cheapest script, and the separator after it
_MIN_NAME_TENTHS = 5 + _SEPARATOR_TENTHS


def _prompt_head(prefix: str | None) -> str:
    """The prefix as it starts the prompt: stripped, and ended with a "." unless it already ends a sentence."""
    head = (prefix or "").strip()
    if head and not head.endswith(_PROMPT_PREFIX_ENDINGS):
        head += "."
    return head


def prompt_has_room_for_names(prefix: str | None, max_tokens: int) -> bool:
    """Whether the prefix leaves room in max_tokens estimated tokens for at least one name; always, when it is 0."""
    return not max_tokens or _estimate_tenths(_prompt_head(prefix)) + _MIN_NAME_TENTHS <= max_tokens * 10


@functools.lru_cache(maxsize=8192)
def _name_cost(name: str) -> tuple[str, int] | None:
    """
    A name cleaned for the prompt and its estimated tenths of a token with the separator after it, or None when it is
    blank. The same names come with every transcription, so each is cleaned and estimated once.
    """
    cleaned = clean_name(name)
    if cleaned is None:
        return None
    return cleaned, _estimate_tenths(cleaned) + _SEPARATOR_TENTHS


def build_prompt(prefix: str | None, groups: Iterable[NameGroup], max_tokens: int) -> str | None:
    """
    The STT prompt: the prefix (STT_PROMPT) first, then the name groups that fit in max_tokens estimated tokens (see
    estimate_prompt_tokens), or every group when max_tokens is 0, in the form "<prefix>. Name1, Name2.". A group goes
    in whole or not at all; one that does not fit is left out, and a later, shorter one can still take the room left.
    Names already added, compared case-insensitively, are skipped. The prefix is never shortened, and when no names
    fit, or there are none, the prompt is the prefix exactly as given.
    """
    head = _prompt_head(prefix)
    chosen = select_names(groups, max_tokens, used_tenths=_estimate_tenths(head))
    if not chosen:
        return prefix
    return _join_prompt(head, chosen)


def build_keywords(groups: Iterable[NameGroup], max_tokens: int) -> list[str]:
    """
    The `keywords` of an OpenAI transcription: the names of the groups that fit in max_tokens estimated tokens, or of
    every group when max_tokens is 0, picked as build_prompt picks them, without the characters OpenAI rejects the
    whole request for: angle brackets and line breaks.
    """
    safe_groups = (
        tuple(_KEYWORD_REJECTED_CHARACTERS.sub(" ", name) for name in group if isinstance(name, str))
        for group in groups
    )
    return select_names(safe_groups, max_tokens)


def select_names(groups: Iterable[NameGroup], max_tokens: int, used_tenths: int = 0) -> list[str]:
    """
    The names of the groups that fit in max_tokens estimated tokens, of which used_tenths tenths are already taken, in
    order; a max_tokens of 0 sets no limit. A group goes in whole or not at all; one that does not fit is left out, and
    a later, shorter one can still take the room left. Names already chosen, compared case-insensitively, are skipped.
    """
    # In tenths of a token: rounding each name up would waste half a token on each. The sum of the parts covers the
    # joined prompt: each name adds its own estimate, and two tokens for the ", " after it, which also covers the "."
    # that ends the list and the space between the prefix and the names
    tenths = used_tenths
    max_tenths = max_tokens * 10
    seen: set[str] = set()
    chosen: list[str] = []
    for group in groups:
        if max_tokens and max_tenths - tenths < _MIN_NAME_TENTHS:
            break  # No name fits in what is left
        unique: dict[str, tuple[str, int]] = {}
        for name in group:
            if isinstance(name, str) and (named := _name_cost(name)) is not None:
                if (key := named[0].casefold()) not in seen:
                    unique.setdefault(key, named)
        if not unique:
            continue
        cost = sum(name_tenths for _, name_tenths in unique.values())
        if max_tokens and tenths + cost > max_tenths:
            # In order, so the most useful names are kept and the names are the same for the same groups
            continue
        tenths += cost
        seen.update(unique)
        chosen.extend(name for name, _ in unique.values())
    return chosen


def _join_prompt(head: str, names: list[str]) -> str:
    body = ", ".join(names) + "."
    return f"{head} {body}" if head else body


def strip_ssml(text: str) -> str:
    """Project SSML to backend-safe plain text with shared stream semantics."""
    transformer = SsmlTextTransformer()
    return transformer.feed(text) + transformer.finish()


def create_enum_parser[E: Enum](enum_class: type[E], case_insensitive: bool = True) -> Callable[[str], E]:
    """
    Create a type-safe parser function for argparse that converts strings to enum members.

    This function generates a parser that:
    - Handles case-insensitive matching (optional)
    - Provides clear error messages listing all valid options
    - Raises argparse.ArgumentTypeError for invalid inputs

    Args:
        enum_class: The Enum class to parse into
        case_insensitive: Whether to allow case-insensitive matching (default: True)

    Returns:
        A callable that takes a string and returns the corresponding enum member

    Raises:
        argparse.ArgumentTypeError: When the input string doesn't match any enum member

    Example:
        >>> from enum import Enum
        >>> class Color(Enum):
        ...     RED = 1
        ...     BLUE = 2
        >>> parser = argparse.ArgumentParser()
        >>> parser.add_argument('--color', type=create_enum_parser(Color))
        >>> args = parser.parse_args(['--color', 'red'])
        >>> args.color == Color.RED
        True
    """

    def parse_enum(value: str) -> E:
        lookup_value = value.upper() if case_insensitive else value
        try:
            return enum_class[lookup_value]
        except KeyError as exc:
            valid_options = ", ".join(member.name for member in enum_class)
            raise argparse.ArgumentTypeError(
                f"Invalid {enum_class.__name__}: '{value}'. Valid options are: {valid_options}"
            ) from exc

    return parse_enum


def validate_api_key(option: str, key: str | None) -> None:
    """
    Reject an API key that cannot be sent in a header: the error of each request that tried would quote the whole key.

    Raises:
        ValueError: When the key has a line break or a NUL character in it. The key is left out of the message.
    """
    if key and any(char in "\0\n\v\f\r" for char in key):
        raise ValueError(f"{option} must not contain a line break or a NUL character")


# The parts of a URL up to its query or fragment, and of its host part, as the HTTP client splits them. urlsplit() is
# stricter: it rejects a user name or password with a square bracket, for example.
_URL_PARTS = re.compile(r"(?P<scheme>(?:[a-zA-Z][a-zA-Z0-9+.-]*)?:)?//(?P<authority>[^/?#]*)(?P<path>[^?#]*)")
_HOST_AND_PORT = re.compile(r"(?P<host>\[[^\"<>\s]*\]|[^:\"]*):?(?P<port>.*)")


def validate_base_url(option: str, url: str | None) -> None:
    """
    Reject a base URL without a valid host and port. Without its scheme, its user name and password are not recognized
    as such, and after a password with a "/", "?" or "#" in it, the start of that password is taken for the port, which
    the error of the HTTP client quotes. A start that is a number is a port, which leaves an "@" in the path.

    Raises:
        ValueError: When the host or port is not valid, or the path has an "@". The URL is left out of the message.
    """
    if not url:
        return
    parts = _URL_PARTS.match(url)
    host_and_port = _HOST_AND_PORT.fullmatch(parts["authority"].rpartition("@")[2]) if parts else None
    try:
        valid = bool(parts and "@" not in parts["path"] and host_and_port and host_and_port["host"])
        if host_and_port and host_and_port["port"]:
            int(host_and_port["port"])
    except ValueError:
        valid = False
    if not valid:
        raise ValueError(
            f"{option} must be a URL with a valid host and port, such as http://localhost:8000/v1 (a special character "
            "in a user name or password has to be percent-encoded, and so does an @ in the path)"
        )


def public_url(url: str) -> str:
    """A configured URL as Wyoming clients and the log see it: without its user name, password, query and fragment."""
    parts = _URL_PARTS.match(url)
    if parts is None or ("@" not in parts["authority"] and parts.end() == len(url)):
        return url
    return f"{parts['scheme'] or ''}//{parts['authority'].rpartition('@')[2]}{parts['path']}"


# What comes before the last @ of a URL's host part, with or without a scheme before it, and a URL up to the next
# whitespace. The HTTP client percent-encodes the characters "<> in a URL, except for some in the host, which
# validate_base_url() refuses, so one of them ends it.
_USERINFO_IN_TEXT = re.compile(r"(?<=//)[^\s/?#\"<>]*@")
_URL_IN_TEXT = re.compile(r"(?:https?|wss?)://[^\s\"<>]*", re.IGNORECASE)
_QUERY_OR_FRAGMENT = re.compile(r"([?#]).*")


def without_url_credentials(text: str) -> str:
    """
    A text with "..." for the user name and password of each URL in it, and for its query and fragment, which can hold
    a key as well. The time it takes is linear: clients decide on part of what is logged.
    """
    text = _USERINFO_IN_TEXT.sub("...@", text)
    return _URL_IN_TEXT.sub(lambda url: _QUERY_OR_FRAGMENT.sub(r"\1...", url[0], count=1), text)


# What the name of a header or a JSON field that holds a credential has in it
_CREDENTIAL_NAMES = ("authorization", "cookie", "api-key", "api_key", "apikey", "token", "secret", "password")

# How libraries log such a value at DEBUG: websockets logs a header and the path of a request as lines of their own, and
# a JSON message with its middle left out; httpcore2 logs response headers as a list of tuples of bytes, and a proxy's
# user name and password as one. The last is h11's error for a header that cannot be sent.
_HEADER_LINE = re.compile(r"([<>] )([\w-]++)(: )(.*)")
_HEADER_TUPLE = re.compile(r"""(\(b')([\w-]++)(', )(b(?:'(?:[^'\\\n]|\\.)*+'?|"(?:[^"\\\n]|\\.)*+"?))""")
_JSON_FIELD = re.compile(r'''(")([\w-]++)("\s*+:\s*+")((?:[^"\\\n]|\\.)*+)''')
_REQUEST_LINE_QUERY = re.compile(r"([<>] GET [^\s?]*+)\?\S*")
# websockets leaves out the middle of a long frame, which can be the name of the field that its end is the value of. A
# continuation frame need not have the name either, and a binary frame is in hex, so nothing of those is left
_FRAME_END = re.compile(
    r"^(DEBUG:websockets\.\w+:[<>] (?:TEXT .*?(?=\.\.\.)|(?:BINARY|CONT) )).*?( \[(?:\w+, )?\d+ bytes[\w, ]*\])?$",
    re.MULTILINE,
)
_PROXY_AUTH = re.compile(r"(\bauth=)\(b.*")
_ILLEGAL_HEADER = re.compile(r"(Illegal header value )b.*")

# A shorter key can be part of an ordinary word, or be one, as a placeholder such as "none" is
_MIN_DISTINCTIVE_KEY_LENGTH = 16


def _censor_keys(text: str, keys: list[str], *, whole_words: bool) -> str:
    # As repr() and JSON show them as well, and the longest first, as one can be the start of another
    shown = {form for key in keys for form in (key, repr(key)[1:-1], json.dumps(key)[1:-1])}
    pattern = "|".join(re.escape(form) for form in sorted(shown, key=len, reverse=True))
    if not pattern:
        return text
    return re.sub(rf"(?<!\w)(?:{pattern})(?!\w)" if whole_words else pattern, "...", text)


def _censor_named_value(match: re.Match[str]) -> str:
    if any(name in match[2].lower() for name in _CREDENTIAL_NAMES):
        return f"{match[1]}{match[2]}{match[3]}..."
    if match[2].lower() == "location":
        # A redirect without a host in it, which can repeat the query of the configured URL
        return match[1] + match[2] + match[3] + _QUERY_OR_FRAGMENT.sub(r"\1...", match[4], count=1)
    return match[0]


def without_credentials(text: str, secrets: Iterable[str | None] = ()) -> str:
    """
    A text to log with "..." for each secret in it, and for what has the form of a credential in a library's messages.
    A library that logs a credential in another form needs a rule of its own here. Like without_url_credentials(), it
    takes linear time.
    """
    keys = [secret for secret in secrets if secret]
    text = _censor_keys(text, [key for key in keys if len(key) >= _MIN_DISTINCTIVE_KEY_LENGTH], whole_words=False)
    # Before the URLs: censoring a URL's query takes the end of the header it is in along
    for pattern in (_HEADER_LINE, _HEADER_TUPLE, _JSON_FIELD):
        text = pattern.sub(_censor_named_value, text)
    text = without_url_credentials(text)
    text = _FRAME_END.sub(r"\1...\2", text)
    text = _REQUEST_LINE_QUERY.sub(r"\1?...", text)
    for pattern in (_PROXY_AUTH, _ILLEGAL_HEADER):
        text = pattern.sub(r"\1...", text)
    # Last, as a short key can be a word the rules above go by, such as "token"
    return _censor_keys(text, [key for key in keys if len(key) < _MIN_DISTINCTIVE_KEY_LENGTH], whole_words=True)


def create_json_object_parser(option_name: str) -> Callable[[str], dict[str, object]]:
    """
    Create an argparse parser that validates a JSON object string.

    Args:
        option_name: Human-readable option name to include in error messages.

    Returns:
        A callable that parses a JSON object string into a dictionary.

    Raises:
        argparse.ArgumentTypeError: When the value is not valid JSON or is not a JSON object.
    """

    def parse_json_object(value: str) -> dict[str, object]:
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as exc:
            raise argparse.ArgumentTypeError(f"Invalid {option_name}: {exc.msg}") from exc

        if not isinstance(parsed, dict):
            raise argparse.ArgumentTypeError(
                f"Invalid {option_name}: expected a JSON object, got {type(parsed).__name__}"
            )

        return parsed

    return parse_json_object


def parse_voice_labels(value: str) -> dict[str, str]:
    """
    Parse an argparse value holding a JSON object that maps TTS voice names to display names.

    Example: '{"af_heart": "Heart", "af_bella": "Bella"}'

    Returns:
        A dictionary of voice name to display name, with surrounding whitespace removed from both.

    Raises:
        argparse.ArgumentTypeError: When the value is not a JSON object whose keys and values are non-empty strings.
    """
    parsed = create_json_object_parser("TTS voice labels")(value)

    labels: dict[str, str] = {}
    for voice_name, label in parsed.items():
        if not voice_name.strip():
            raise argparse.ArgumentTypeError("Invalid TTS voice labels: voice names must be non-empty strings")
        if not isinstance(label, str) or not label.strip():
            raise argparse.ArgumentTypeError(
                f"Invalid TTS voice labels: the label for '{voice_name}' must be a non-empty string"
            )
        labels[voice_name.strip()] = label.strip()

    return labels


def parse_finite_float(value: str) -> float:
    """
    Parse an argparse value that must be a finite number, since a request cannot carry inf or nan as JSON.

    Raises:
        argparse.ArgumentTypeError: When the value is not a number or is not finite.
    """
    try:
        number = float(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number, got '{value}'") from None

    if not math.isfinite(number):
        raise argparse.ArgumentTypeError(f"expected a finite number, got {number}")

    return number


_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})
_FALSE_VALUES = frozenset({"0", "false", "no", "off"})


def parse_bool(value: str) -> bool:
    """
    Parse an argparse value that must be true or false: true, yes, on or 1, or false, no, off or 0, in any case.

    Raises:
        argparse.ArgumentTypeError: When the value is none of these.
    """
    normalized = value.strip().lower()
    if normalized in _TRUE_VALUES:
        return True
    if normalized in _FALSE_VALUES:
        return False
    raise argparse.ArgumentTypeError(f"expected true or false, got '{value}'")


def parse_positive_int(value: str) -> int:
    """
    Parse an argparse value that must be a whole number of at least 1.

    Raises:
        argparse.ArgumentTypeError: When the value is not an integer or is smaller than 1.
    """
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number of at least 1, got '{value}'") from None

    if number < 1:
        raise argparse.ArgumentTypeError(f"expected a whole number of at least 1, got {number}")

    return number


def parse_non_negative_int(value: str) -> int:
    """
    Parse an argparse value that must be a whole number of at least 0, where 0 disables a limit.

    Raises:
        argparse.ArgumentTypeError: When the value is not an integer or is smaller than 0.
    """
    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number of at least 0, got '{value}'") from None

    if number < 0:
        raise argparse.ArgumentTypeError(f"expected a whole number of at least 0, got {number}")

    return number


def validate_extra_body_response_format(
    extra_body: dict[str, object] | None, *, allowed_formats: set[str], body_name: str
) -> None:
    """
    Reject response formats that the handler cannot decode.

    Args:
        extra_body: Optional extra request fields to validate.
        allowed_formats: Response formats supported by the consumer.
        body_name: Human-readable request name for the error message.

    Raises:
        ValueError: When extra_body requests an unsupported response_format.
    """
    if not extra_body:
        return

    if "response_format" not in extra_body:
        return

    response_format = extra_body["response_format"]
    if isinstance(response_format, str) and response_format in allowed_formats:
        return

    expected_formats = ", ".join(repr(fmt) for fmt in sorted(allowed_formats))
    raise ValueError(
        f"{body_name} extra_body response_format must be one of {expected_formats}; "
        f"got {response_format!r}"
    )


def validate_extra_body_boolean_field(
    extra_body: dict[str, object] | None, *, field_name: str, body_name: str
) -> None:
    """Reject non-boolean extra_body fields that affect response parsing."""
    if not extra_body or field_name not in extra_body:
        return

    field_value = extra_body[field_name]
    if isinstance(field_value, bool):
        return

    raise ValueError(f"{body_name} extra_body {field_name} must be a boolean; got {field_value!r}")


def validate_extra_body_disallowed_fields(
    extra_body: dict[str, object] | None,
    *,
    field_names: set[str] | frozenset[str],
    body_name: str,
    reason: str = "Wyoming expects raw audio bytes",
) -> None:
    """Reject extra_body fields that would change the response transport."""
    if not extra_body:
        return

    disallowed_fields = sorted(field_name for field_name in field_names if field_name in extra_body)
    if not disallowed_fields:
        return

    formatted_fields = ", ".join(repr(field_name) for field_name in disallowed_fields)
    raise ValueError(f"{body_name} extra_body does not support overriding {formatted_fields}; {reason}")


def get_extra_body_boolean_field(
    extra_body: dict[str, object] | None, *, field_name: str, default: bool, body_name: str
) -> bool:
    """Return a boolean override from extra_body or fall back to a default value."""
    if not extra_body or field_name not in extra_body:
        return default

    field_value = extra_body[field_name]
    if isinstance(field_value, bool):
        return field_value

    raise ValueError(f"{body_name} extra_body {field_name} must be a boolean; got {field_value!r}")


def validate_extra_body_languages(extra_body: dict[str, object] | None, *, body_name: str, allow_null: bool) -> None:
    """
    Reject a `languages` override that is not a list of language codes. It replaces the request language, so a
    wrong one would otherwise only fail at the first transcription; `null` drops it where a null drops a field.
    """
    if not extra_body or "languages" not in extra_body:
        return
    languages = extra_body["languages"]
    if languages is None and allow_null:
        return
    if isinstance(languages, list) and languages and all(isinstance(code, str) and code for code in languages):
        return
    raise ValueError(f"{body_name} extra_body languages must be a list of language codes; got {languages!r}")


def validate_stt_extra_body(extra_body: dict[str, object] | None) -> None:
    """Validate STT extra_body fields that can affect client-side parsing."""
    validate_extra_body_response_format(extra_body, allowed_formats={"json"}, body_name="STT")
    validate_extra_body_boolean_field(extra_body, field_name="stream", body_name="STT")
    validate_extra_body_languages(extra_body, body_name="STT", allow_null=False)


def validate_tts_extra_body(extra_body: dict[str, object] | None) -> None:
    """Validate TTS extra_body fields that can affect response decoding."""
    validate_extra_body_response_format(extra_body, allowed_formats={"pcm", "wav"}, body_name="TTS")
    validate_extra_body_disallowed_fields(
        extra_body,
        field_names={"stream", "stream_format"},
        body_name="TTS",
    )


def validate_realtime_stt_extra_body(extra_body: dict[str, object] | None) -> None:
    """Validate Realtime STT extra_body fields; the model is the one the Wyoming client selected."""
    validate_extra_body_disallowed_fields(
        extra_body, field_names={"model"}, body_name="STT Realtime", reason="use STT_REALTIME_MODELS"
    )
    validate_extra_body_languages(extra_body, body_name="STT Realtime", allow_null=True)


# Session fields Realtime TTS sets itself: the ones it relies on to get speech, and only speech, back,
# the model the Wyoming client selected, and the read-aloud instructions
REALTIME_TTS_FIXED_SESSION_FIELDS = frozenset(
    ("type", "output_modalities", "tool_choice", "tools", "model", "instructions")
)


def validate_realtime_tts_extra_body(extra_body: dict[str, object] | None) -> None:
    """Validate Realtime TTS extra_body fields that affect the audio Wyoming is told to expect."""
    if not extra_body:
        return

    validate_extra_body_disallowed_fields(
        extra_body,
        field_names=REALTIME_TTS_FIXED_SESSION_FIELDS,
        body_name="TTS Realtime",
        reason=(
            "the session has to stay audio-only speech, the model comes from TTS_REALTIME_MODELS "
            "and the delivery style from TTS_INSTRUCTIONS"
        ),
    )

    # These pre-GA top-level voice and speed fields conflict with the supported audio.output settings.
    validate_extra_body_disallowed_fields(
        extra_body,
        field_names={"voice", "speed"},
        body_name="TTS Realtime",
        reason="the voice is chosen per request by the Wyoming client and the speed is set with audio.output.speed",
    )

    # A null audio or audio.output is the same as leaving it out, as get_realtime_tts_audio_output reads it
    audio = extra_body.get("audio")
    if audio is None:
        audio = {}
    audio_output = audio.get("output") if isinstance(audio, dict) else None
    if not isinstance(audio, dict) or not (audio_output is None or isinstance(audio_output, dict)):
        raise ValueError("TTS Realtime extra_body audio must be an object whose output, if set, is an object")

    output = get_realtime_tts_audio_output(extra_body)
    if "voice" in output:
        raise ValueError(
            "TTS Realtime extra_body audio.output.voice is not supported; "
            "the voice is chosen per request by the Wyoming client"
        )

    speed = output.get("speed")
    if speed is not None and not _is_finite_number(speed):
        raise ValueError(f"TTS Realtime extra_body audio.output.speed must be a finite number; got {speed!r}")

    if "format" not in output:
        return

    audio_format = output["format"]
    if isinstance(audio_format, dict) and {"rate": REALTIME_AUDIO_FORMAT["rate"], **audio_format} == (
        REALTIME_AUDIO_FORMAT
    ):
        return

    raise ValueError(
        f"TTS Realtime extra_body audio.output.format must be {REALTIME_AUDIO_FORMAT!r}; got {audio_format!r}"
    )


def get_realtime_tts_audio_output(extra_body: dict[str, object] | None) -> dict[str, object]:
    """Return a copy of the audio.output object of a Realtime TTS extra_body, or an empty dict when unset."""
    audio = (extra_body or {}).get("audio")
    output = audio.get("output") if isinstance(audio, dict) else None
    return dict(output) if isinstance(output, dict) else {}


def get_realtime_tts_speed(tts_speed: float | None, extra_body: dict[str, object] | None) -> float | None:
    """
    Return the speed requested for Realtime TTS, or None for the default.
    An audio.output.speed in the extra body overrides the TTS speed.
    """
    speed = get_realtime_tts_audio_output(extra_body).get("speed")
    if speed is None:
        # A null override is the same as no override
        speed = tts_speed
    if not _is_finite_number(speed):
        # A speed that is not a finite number cannot be clamped or serialized, so the default is used
        return None
    return speed


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    """Check for a finite int or float; booleans are not numbers here."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        # An int too large for a float is not a usable number either
        return False


def _coerce_audio_format_int(value: object, name: str) -> int:
    """Coerce one client-declared audio-start field to an integer, rejecting fractions and non-numbers."""
    if isinstance(value, int) and not isinstance(value, bool):
        # An int can be arbitrarily large; the range checks below reject it without a float conversion
        return value
    if isinstance(value, float):
        if not _is_finite_number(value):
            raise ValueError(f"audio-start {name} must be finite, got {truncate_for_log(repr(value), 40)}")
        if not value.is_integer():
            raise ValueError(f"audio-start {name} must be a whole number, got {truncate_for_log(repr(value), 40)}")
        return int(value)
    raise ValueError(f"audio-start {name} must be a finite number, got {type(value).__name__}")


def validate_audio_format(sample_rate: object, audio_width: object, audio_channels: object) -> tuple[int, int, int]:
    """
    Coerce and validate the audio format of an audio-start once, before either transport uses it.

    The limits are those of a WAV header: rate and byte rate fit in 32 bits, channel count and frame size in 16.
    """
    rate = _coerce_audio_format_int(sample_rate, "rate")
    width = _coerce_audio_format_int(audio_width, "width")
    channels = _coerce_audio_format_int(audio_channels, "channels")

    if not 1 <= rate <= MAX_AUDIO_RATE:
        raise ValueError(
            f"audio-start rate must be between 1 and {MAX_AUDIO_RATE} Hz, "
            f"got {truncate_for_log(repr(rate), 40)}"
        )
    if width not in (1, 2, 3, 4):
        raise ValueError(f"audio-start width must be 1, 2, 3 or 4 bytes, got {truncate_for_log(repr(width), 40)}")
    if not 1 <= channels <= 0xFFFF:
        raise ValueError(
            f"audio-start channels must be between 1 and 65535, got {truncate_for_log(repr(channels), 40)}"
        )
    if width * channels > 0xFFFF:
        raise ValueError("audio-start width and channels give a frame larger than 65535 bytes")
    if rate * width * channels > 0xFFFFFFFF:
        raise ValueError("audio-start rate, width and channels give a byte rate above 4294967295 B/s")
    return rate, width, channels


def decode_pcm_samples(audio: bytes, audio_width: int) -> list[int]:
    """Decode validated PCM bytes into signed 16-bit sample values."""
    if audio_width not in (1, 2, 3, 4):
        raise ValueError(f"Unsupported audio sample width for realtime transcription: {audio_width}")

    sample_count = len(audio) // audio_width
    if sample_count == 0:
        return []

    audio = audio[: sample_count * audio_width]
    if audio_width == 1:
        return [(sample - 128) << 8 for sample in audio]

    if audio_width == 2:
        return list(struct.unpack(f"<{sample_count}h", audio))

    # 24-bit and 32-bit samples, shifted to 16-bit
    shift = 8 * (audio_width - 2)
    return [
        int.from_bytes(audio[index : index + audio_width], "little", signed=True) >> shift
        for index in range(0, len(audio), audio_width)
    ]


def downmix_pcm_samples(samples: list[int], audio_channels: int) -> list[int]:
    """Downmix validated PCM samples to mono."""
    if audio_channels <= 0:
        raise ValueError(f"Unsupported audio channel count for realtime transcription: {audio_channels}")

    if audio_channels == REALTIME_AUDIO_CHANNELS:
        return samples

    frame_count = len(samples) // audio_channels
    mono_samples = []
    for frame_index in range(frame_count):
        start = frame_index * audio_channels
        mono_samples.append(round(sum(samples[start : start + audio_channels]) / audio_channels))
    return mono_samples


def take_whole_frames(*, partial: bytes, audio: bytes, frame_size: int) -> tuple[bytes, bytes]:
    """
    Take the whole frames of partial and audio, holding back the start of one that continues in the next bytes.

    A frame can be split wherever a stream is, for one by a header of odd length.
    """
    if frame_size <= 1:
        return partial + audio, b""
    audio = partial + audio
    whole = len(audio) - len(audio) % frame_size
    return audio[:whole], audio[whole:]


def encode_pcm16_samples(samples: list[int]) -> bytes:
    """Encode signed sample values as little-endian PCM16."""
    if not samples:
        return b""

    clamped_samples = (max(-32768, min(32767, int(sample))) for sample in samples)
    return struct.pack(f"<{len(samples)}h", *clamped_samples)


class RealtimePcmResampler:
    """
    Linear resampler whose phase and last sample span the chunks of a Realtime stream.

    Output sample k sits at input position k * source_rate / target_rate from the start of the stream. The position is
    kept in whole target-rate units from the carried sample, so a long stream does not drift, and the last sample of
    a chunk is carried so the next output interpolates towards the next chunk's first sample.
    """

    def __init__(self, source_rate: int, target_rate: int) -> None:
        if source_rate <= 0 or target_rate <= 0:
            raise ValueError("sample rates must be positive")
        self._source_rate = source_rate
        self._target_rate = target_rate
        self._position = 0  # The next output sample, in 1/target_rate input samples, after the carried sample
        self._last_sample: int | None = None  # The last input sample of the previous chunk

    def process(self, samples: list[int]) -> list[int]:
        """Resample one chunk, carrying the position and last sample to the next one."""
        if not samples:
            return []
        source_rate = self._source_rate
        target_rate = self._target_rate
        if source_rate == target_rate:
            return samples

        carried = self._last_sample
        offset = 0 if carried is None else 1
        length = len(samples) + offset
        end_position = (length - 1) * target_rate
        resampled: list[int] = []
        position = self._position
        while position < end_position:
            left_index, remainder = divmod(position, target_rate)
            # A carried sample takes virtual index 0, and the chunk's samples follow it
            left_sample = carried if carried is not None and left_index < offset else samples[left_index - offset]
            right_sample = samples[left_index + 1 - offset]
            if remainder:
                fraction = remainder / target_rate
                resampled.append(round(left_sample + (right_sample - left_sample) * fraction))
            else:
                resampled.append(left_sample)
            position += source_rate

        # The next position is relative to the last sample, which the next chunk carries
        self._position = position - end_position
        self._last_sample = samples[-1]
        return resampled

    def flush(self) -> list[int]:
        """
        Emit the outputs held for the end of the stream: each starts at or after its last input sample, so all are
        repeats of it. This follows the position walk rather than a rounded sample count, so nothing emitted by
        process() is ever beyond the stream's own length.
        """
        last_sample = self._last_sample
        if last_sample is None or self._source_rate == self._target_rate:
            return []

        # Ceiling division of the distance to one input sample past the carried sample
        remaining = max(0, -(-(self._target_rate - self._position) // self._source_rate))
        self._position = 0
        self._last_sample = None
        return [last_sample] * remaining


class RealtimeAudioConverter:
    """Converts one Realtime stream's Wyoming PCM to 24 kHz mono PCM16, carrying frame and resampling state."""

    def __init__(self, sample_rate: int, audio_width: int, audio_channels: int) -> None:
        sample_rate, audio_width, audio_channels = validate_audio_format(sample_rate, audio_width, audio_channels)
        if sample_rate < REALTIME_MIN_AUDIO_RATE:
            raise ValueError(
                f"realtime transcription requires at least {REALTIME_MIN_AUDIO_RATE} Hz, got {sample_rate}"
            )
        self._audio_width = audio_width
        self._audio_channels = audio_channels
        self._frame_size = audio_width * audio_channels
        self._passthrough = (
            sample_rate == REALTIME_AUDIO_RATE
            and audio_width == REALTIME_AUDIO_WIDTH
            and audio_channels == REALTIME_AUDIO_CHANNELS
        )
        self._pcm_tail = b""
        self._resampler = RealtimePcmResampler(sample_rate, REALTIME_AUDIO_RATE)

    def convert_chunk(self, audio: bytes) -> bytes:
        """Convert the complete frames of one chunk, carrying a partial frame to the next chunk."""
        audio, self._pcm_tail = take_whole_frames(
            partial=self._pcm_tail, audio=audio, frame_size=self._frame_size
        )
        if not audio:
            return b""

        if self._passthrough:
            return audio

        samples = decode_pcm_samples(audio, self._audio_width)
        samples = downmix_pcm_samples(samples, self._audio_channels)
        return encode_pcm16_samples(self._resampler.process(samples))

    def flush(self) -> bytes:
        """Encode the resampler's held samples and drop a final partial frame."""
        audio = encode_pcm16_samples(self._resampler.flush())
        if self._pcm_tail:
            _LOGGER.debug("Dropping %d bytes that end the Realtime audio in the middle of a frame", len(self._pcm_tail))
            self._pcm_tail = b""
        return audio


def clamp_realtime_tts_speed(speed: float) -> float:
    """Clamp a speed to the range the Realtime API accepts."""
    return min(max(speed, REALTIME_TTS_MIN_SPEED), REALTIME_TTS_MAX_SPEED)


class NamedBytesIO(BytesIO):
    """
    A subclass of BytesIO that adds a 'name' attribute to the file-like object.
    """

    def __init__(self, *args, name="audio.wav", **kwargs):
        """
        Initialize a new NamedBytesIO instance.

        Args:
            *args: Variable length argument list passed to BytesIO constructor.
            name (str): The name or filename associated with this byte stream.
                        Default is 'audio.wav'.
            **kwargs: Arbitrary keyword arguments passed to BytesIO constructor.
        """
        super().__init__(*args, **kwargs)
        self._name = name

    @property
    def name(self):
        """
        Returns the name of the byte stream.

        Returns:
            str: The name or filename associated with this byte stream.
        """
        return self._name
