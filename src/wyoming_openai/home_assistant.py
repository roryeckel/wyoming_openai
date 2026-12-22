"""Bias speech-to-text toward the names Home Assistant exposes to Assist.

The names of the entities exposed to Assist, with their aliases and the areas and floors they are in, are read over
the Home Assistant websocket API and added to the STT prompt after STT_PROMPT, so a model that has never heard of
"Ecobee" has a reason to write it.
"""

import asyncio
import contextlib
import itertools
import json
import logging
import re
import unicodedata
from collections.abc import AsyncIterator, Collection, Iterable, Iterator
from typing import Any
from urllib.parse import SplitResult, unquote, urlsplit, urlunsplit

from websockets.asyncio.client import ClientConnection, connect
from websockets.headers import build_authorization_basic

from .const import (
    HASS_CHANGE_DEBOUNCE_SECONDS,
    HASS_CHANGE_MAX_WAIT_SECONDS,
    HASS_CLOSE_TIMEOUT,
    HASS_NAME_EVENTS,
    HASS_PRIORITY_DOMAINS,
    HASS_REFRESH_SECONDS,
    HASS_REQUEST_TIMEOUT,
    HASS_RETRY_SECONDS,
)
from .utilities import NameGroup, clean_name, validate_base_url

_LOGGER = logging.getLogger(__name__)

# Paths a Home Assistant URL can already end in, such as the REST API URL wyoming-faster-whisper's --hass-api takes
_HASS_API_PATHS = ("/api/websocket", "/api")

# Have to be percent-encoded: nothing does it here, as the HTTP client does in the other URLs, and the log's redaction
# takes one for the end of a URL
_NOT_IN_A_URL = re.compile(r"[\s\"<>]")


_JOINERS = "\u200c\u200d"  # Zero-width non-joiner and joiner, inside words of Persian and of Indian scripts
_VARIATION_SELECTORS = frozenset(map(chr, range(0xFE00, 0xFE10)))
# Symbols nobody says in a name
_MACHINE_SYMBOL = re.compile(r"[_{}|<>\\]")
# A model code: a word of capitals, digits and hyphens with 2 capitals and 3 digits or more in it
_MODEL_CODE = re.compile(r"(?=(?:[^A-Z]*[A-Z]){2})(?=(?:[^0-9]*[0-9]){3})[A-Z0-9-]+")
# A serial number in hexadecimal, such as the end of a MAC address: 6 or more characters with a digit among them
_SERIAL_NUMBER = re.compile(r"(?=.*[0-9])(?:0x)?[0-9a-f]{6,}")


class HomeAssistantError(Exception):
    """Raised when the names cannot be read from Home Assistant."""


class HomeAssistantAuthError(HomeAssistantError):
    """
    Raised when Home Assistant rejects the access token, or refuses a command to it, so it is not tried again: Home
    Assistant counts a rejected token as a failed login, which it reports and can answer by banning the address, and
    logs an error for each command it refuses to a user who is not an administrator.
    """


def _split_hass_url(url: str) -> SplitResult:
    """
    The parts of a Home Assistant URL.

    Raises:
        ValueError: When it is not an http or https URL with a valid host and port, or has a character in it that has to
            be percent-encoded. An @ after the host is one: a password with a "/", "?" or "#" in it can look like a path
            that ends in one. The URL, which can hold a password, is left out of the message.
    """
    url = url.strip()
    parts = None
    try:
        validate_base_url("Home Assistant URL", url)
        split = urlsplit(url)
        # Reading the port raises when it is not valid
        valid = split.scheme in ("http", "https") and split.hostname and split.port != 0
        # Basic authentication has no way to send a user name with a colon
        valid = valid and ":" not in unquote(split.username or "")
        if valid and "@" not in f"{split.path}{split.query}{split.fragment}":
            parts = split
    except ValueError:
        pass
    if parts is None or _NOT_IN_A_URL.search(url):
        raise ValueError(
            "Home Assistant URL must be an http or https URL with a valid host and port, such as "
            "http://homeassistant.local:8123 (a special character in a user name or password has to be "
            "percent-encoded, and so does an @ after the host)"
        )
    return parts


def hass_websocket_url(url: str) -> str:
    """
    The websocket API URL of a Home Assistant instance at a URL such as http://homeassistant.local:8123, without its
    user name and password. A URL that already ends in /api or /api/websocket is taken for the same instance.

    Raises:
        ValueError: When the URL is not valid, as _split_hass_url() says.
    """
    parts = _split_hass_url(url)
    scheme = "wss" if parts.scheme == "https" else "ws"
    path = parts.path.rstrip("/")
    for api_path in _HASS_API_PATHS:
        if path.endswith(api_path):
            path = path.removesuffix(api_path)
            break
    return urlunsplit((scheme, parts.netloc.rpartition("@")[2], f"{path}/api/websocket", "", ""))


def hass_basic_auth(url: str) -> str | None:
    """
    The Authorization header for the user name and password in a Home Assistant URL, as for a reverse proxy in front of
    it, or None without them. websockets would send those of its own URL without decoding them.

    Raises:
        ValueError: When the URL is not valid, as _split_hass_url() says.
    """
    parts = _split_hass_url(url)
    if parts.username is None:
        return None
    return build_authorization_basic(unquote(parts.username), unquote(parts.password or ""))


def parse_hass_names(
    exposed_ids: Iterable[str],
    states: Iterable[dict[str, Any]],
    entity_entries: dict[str, Any],
    devices: Collection[dict[str, Any]],
    areas: Iterable[dict[str, Any]],
    floors: Iterable[dict[str, Any]],
) -> tuple[NameGroup, ...]:
    """
    The name groups of the entities exposed to Assist and of the areas and floors, in the order they are added to the
    prompt:

    1. Areas and floors that hold an exposed entity
    2. One entity of each of HASS_PRIORITY_DOMAINS, which spoken commands usually control: the first whose name does not
       look like a machine's, or the first
    3. Their other entities with a new word: one, in the name or an alias, that nothing placed before has
    4. Entities of every other domain, such as vacuums, scripts and sensors, with a new word
    5. The rest of the entities in HASS_PRIORITY_DOMAINS: those without a new word, as "Living Room Lights" is after
       "Living Room" and "Kitchen Lights", then the machine-looking ones, whatever their words
    6. Areas and floors without an exposed entity
    7. The rest of the other entities, in the same way
    8. Entities that are unavailable, so they are the first left out of a prompt that runs out of room

    A model is helped by words it does not know, not by another order of those the prompt already has, so 4 is before 5.
    Within each group of entities but the last, the domains take turns: an entity of each, then the next of each, and so
    on. A number is not a new word, so numbered sensors do not each go before the lights (see _group_words). The words
    of STT_PROMPT and of the names a client sends are not considered, and those of a name that ends up not fitting the
    budget count all the same.

    A reply that does not have this shape raises, and HomeAssistantNames reports it as a failure.
    """
    friendly_names = {state["entity_id"]: state["attributes"].get("friendly_name") for state in states}
    unavailable_ids = {state["entity_id"] for state in states if state.get("state") == "unavailable"}
    device_areas = {device["id"]: device.get("area_id") for device in devices}
    # A child device, which Home Assistant 2026.9 added, without an area of its own is in its parent's
    for device in devices:
        if not device_areas[device["id"]] and (parent_id := device.get("parent_device_id")):
            device_areas[device["id"]] = device_areas.get(parent_id)

    used_area_ids: set[str] = set()
    priority_entities: dict[str, list[NameGroup]] = {}  # By domain, in the order of the entity ids
    other_entities: dict[str, list[NameGroup]] = {}
    unavailable_entities: list[NameGroup] = []
    for entity_id in exposed_ids:
        # An entity that is not in the entity registry, such as one set up in YAML without a unique id, has no entry
        entry = entity_entries.get(entity_id) or {}
        if entry.get("disabled_by"):
            continue
        area_id = entry.get("area_id") or device_areas.get(entry.get("device_id"))
        if area_id:
            used_area_ids.add(area_id)

        # The displayed name comes first: the registry name can lack the device's name ("Blinds" for "Bedroom Blinds")
        name = (
            clean_name(friendly_names.get(entity_id))
            or clean_name(entry.get("name"))
            or clean_name(entry.get("original_name"))
        )
        if name is None:
            continue
        group = _name_group(name, entry.get("aliases"))
        domain = entity_id.split(".", 1)[0]
        if entity_id in unavailable_ids:
            unavailable_entities.append(group)
        else:
            entities = priority_entities if domain in HASS_PRIORITY_DOMAINS else other_entities
            entities.setdefault(domain, []).append(group)

    used_floor_ids: set[str] = set()
    used_areas: list[NameGroup] = []
    empty_areas: list[NameGroup] = []
    for area in areas:
        if (name := clean_name(area["name"])) is None:
            continue
        used = area["area_id"] in used_area_ids
        if used and area.get("floor_id"):
            used_floor_ids.add(area["floor_id"])
        (used_areas if used else empty_areas).append(_name_group(name, area.get("aliases")))
    for floor in floors:
        if (name := clean_name(floor["name"])) is None:
            continue
        target = used_areas if floor["floor_id"] in used_floor_ids else empty_areas
        target.append(_name_group(name, floor.get("aliases")))

    seen_words = {word for group in used_areas for word in _group_words(group)}
    ordered_by_domain = {domain: _machine_made_last(groups) for domain, groups in priority_entities.items()}
    first_of_each = [groups[0] for groups in ordered_by_domain.values()]
    seen_words.update(word for group in first_of_each for word in _group_words(group))
    remaining = {domain: groups[1:] for domain, groups in ordered_by_domain.items()}
    new_priority, rest_of_priority = _split_by_new_words(remaining, seen_words)
    new_others, rest_of_others = _split_by_new_words(other_entities, seen_words)
    return (
        *used_areas,
        *first_of_each,
        *new_priority,
        *new_others,
        *rest_of_priority,
        *empty_areas,
        *rest_of_others,
        *unavailable_entities,
    )


def _take_turns(groups_by_domain: dict[str, list[NameGroup]]) -> list[NameGroup]:
    """The groups of every domain in turn: the first of each domain, then the second of each, and so on."""
    turns = itertools.zip_longest(*groups_by_domain.values())
    return [group for turn in turns for group in turn if group is not None]


def _group_words(group: NameGroup) -> set[str]:
    """
    The words of a group's names, with the marks and joiners of scripts such as Hindi, and without their digits, since
    every model knows the numbers: "Lamp 3" has only "lamp", and "Shelly1PM" has "shellypm". A serial number such as
    "0x00158d01" or "12ab34" is no word.
    """
    words: set[str] = set()
    for name in group:
        text = unicodedata.normalize("NFC", name).casefold()
        for part in "".join(_word_character(character) for character in text).split():
            if _SERIAL_NUMBER.fullmatch(part):
                continue
            word = "".join(character for character in part if not character.isdigit())
            if any(character.isalnum() for character in word):
                words.add(word)
    return words


def _word_character(character: str) -> str:
    # A variation selector, as emoji have, is a mark too
    if character in _VARIATION_SELECTORS:
        return " "
    in_word = character.isalnum() or character in _JOINERS or unicodedata.category(character).startswith("M")
    return character if in_word else " "


def _split_by_new_words(
    groups_by_domain: dict[str, list[NameGroup]], seen_words: set[str]
) -> tuple[list[NameGroup], list[NameGroup]]:
    """
    The groups with a word that seen_words and the groups placed before them lack, and the rest: those without one, then
    the machine-looking ones, whatever their words. The domains take turns in each of the three, and a group without a
    new word does not use up its domain's turn among those with one. The words of the first part are added to
    seen_words; those of a machine-looking name are not, as names that share them can be placed before it. A name
    written without spaces, as in Chinese, is a word of its own.
    """
    new: list[NameGroup] = []
    known: dict[str, list[NameGroup]] = {domain: [] for domain in groups_by_domain}
    machine: dict[str, list[NameGroup]] = {domain: [] for domain in groups_by_domain}
    waiting: dict[str, Iterator[NameGroup]] = {}
    for domain, groups in groups_by_domain.items():
        others: list[NameGroup] = []
        for group in groups:
            (machine[domain] if _is_machine_made(group) else others).append(group)
        waiting[domain] = iter(others)
    while waiting:
        for domain, groups in list(waiting.items()):
            for group in groups:
                words = _group_words(group)
                if not words <= seen_words:
                    new.append(group)
                    seen_words |= words
                    break
                known[domain].append(group)  # Words are only ever added to seen_words, so it stays without a new one
            else:
                del waiting[domain]
    return new, [*_take_turns(known), *_take_turns(machine)]


def _machine_made_last(groups: Iterable[NameGroup]) -> list[NameGroup]:
    return sorted(groups, key=_is_machine_made)


def _is_machine_made(group: NameGroup) -> bool:
    """
    Whether a group's name has a symbol nobody says, or a model code such as "XQ-ZB4500". A name someone gave an alias
    is one they say.
    """
    name, *aliases = group
    if aliases:
        return False
    return _MACHINE_SYMBOL.search(name) is not None or any(_MODEL_CODE.fullmatch(word) for word in name.split())


def _name_group(name: str, aliases: Iterable[object] | None) -> NameGroup:
    """
    A name followed by its aliases, in a stable order since Home Assistant stores aliases as a set. Aliases that
    differ only in case are ordered by their spelling, so their order does not depend on the set's iteration.
    """
    cleaned = {clean_name(alias) for alias in aliases or ()}
    ordered = sorted((alias for alias in cleaned if alias is not None), key=lambda alias: (alias.casefold(), alias))
    return (name, *ordered)


class HomeAssistantNames:
    """
    The names Home Assistant exposes to Assist, kept current over one websocket connection shared by every Wyoming
    connection.

    The names are read when the connection opens, again whenever the entity, device, area or floor registry changes,
    which includes exposing an entity to Assist or hiding it, again when Home Assistant finishes starting, for a
    connection opened while it started, and again every refresh_seconds for changes no event reports. A connection
    that fails or closes is opened again after a while; meanwhile the names read before are used, or none when none
    were ever read. An access token that is rejected, or that is not an administrator's, is not tried again.
    """

    def __init__(
        self,
        token: str,
        url: str,
        *,
        request_timeout: float = HASS_REQUEST_TIMEOUT,
        read_timeout: float | None = None,
        retry_seconds: float = HASS_RETRY_SECONDS,
        debounce_seconds: float = HASS_CHANGE_DEBOUNCE_SECONDS,
        max_wait_seconds: float = HASS_CHANGE_MAX_WAIT_SECONDS,
        refresh_seconds: float = HASS_REFRESH_SECONDS,
    ) -> None:
        """
        Raises:
            ValueError: When the URL is not valid, as _split_hass_url() says.
        """
        self._token = token
        self.websocket_url = hass_websocket_url(url)
        self._basic_auth = hass_basic_auth(url)
        self._request_timeout = request_timeout
        # Connecting, logging in and subscribing have request_timeout; each read has read_timeout, which defaults to it
        self._read_timeout = request_timeout if read_timeout is None else read_timeout
        self._retry_seconds = retry_seconds
        self._debounce_seconds = debounce_seconds
        self._max_wait_seconds = max_wait_seconds
        self._refresh_seconds = refresh_seconds
        self._names: tuple[NameGroup, ...] = ()
        self._task: asyncio.Task[None] | None = None

    @property
    def names(self) -> tuple[NameGroup, ...]:
        """The names read last, or none when none were ever read."""
        return self._names

    def start(self) -> None:
        """Connect in the background and keep the names current until aclose()."""
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="home_assistant_names")

    async def aclose(self) -> None:
        """Close the connection."""
        task, self._task = self._task, None
        if task is not None:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _run(self) -> None:
        target = urlsplit(self.websocket_url)
        failing = False
        while True:
            try:
                async with connect(
                    self.websocket_url,
                    max_size=None,
                    open_timeout=self._request_timeout,
                    close_timeout=HASS_CLOSE_TIMEOUT,
                    additional_headers={"Authorization": self._basic_auth} if self._basic_auth else None,
                    # Given the host and port, websockets refuses a redirect to another server, which would get the
                    # header and the access token
                    host=target.hostname,
                    port=target.port or (443 if target.scheme == "wss" else 80),
                    # Home Assistant is usually on the local network: a proxy set in the environment for the STT and TTS
                    # APIs would get the access token, or fail to reach Home Assistant at all
                    proxy=None,
                ) as websocket:
                    session = _Session(
                        websocket,
                        self._token,
                        request_timeout=self._request_timeout,
                        read_timeout=self._read_timeout,
                        debounce_seconds=self._debounce_seconds,
                        max_wait_seconds=self._max_wait_seconds,
                        refresh_seconds=self._refresh_seconds,
                    )
                    first = True
                    async for names in session:
                        # The first read of each connection is worth seeing in the log, even when it finds no names or
                        # the ones read before; later reads only when debugging, and only when the names changed
                        if first or names != self._names:
                            _LOGGER.log(
                                logging.INFO if first else logging.DEBUG,
                                "Read %d names from Home Assistant",
                                sum(len(group) for group in names),
                            )
                        first = failing = False
                        self._names = names
            except HomeAssistantAuthError as err:
                _LOGGER.error(
                    "%s. Not connecting to Home Assistant at %s again; using %s until the token is fixed and the "
                    "server restarted",
                    err,
                    self.websocket_url,
                    "the names read before" if self._names else "no Home Assistant names",
                )
                return
            except Exception as err:
                # Logged as a warning once per outage
                _LOGGER.log(
                    logging.DEBUG if failing else logging.WARNING,
                    "No connection to Home Assistant at %s (%s); using %s, and connecting again in %g seconds",
                    self.websocket_url,
                    _describe(err),
                    "the names read before" if self._names else "no Home Assistant names",
                    self._retry_seconds,
                )
                failing = True
            await asyncio.sleep(self._retry_seconds)


def _describe(err: Exception) -> str:
    """An error as a log reads best: the message of a HomeAssistantError, or the type and message of another."""
    if isinstance(err, HomeAssistantError):
        return str(err)
    return f"{type(err).__name__}: {err}" if str(err) else type(err).__name__


def _changes_names(event: dict[str, Any]) -> bool:
    """
    Whether an event can change the names: a registry event that creates or removes an entry, or updates a field the
    names come from, such as a device's firmware version does not, and the end of Home Assistant's startup. An event of
    an unexpected shape is taken to.
    """
    fields = HASS_NAME_EVENTS.get(event.get("event_type", ""))
    data = event.get("data") or {}
    changes = data.get("changes")
    if fields is None or data.get("action") != "update" or not isinstance(changes, dict):
        return True
    return not fields.isdisjoint(changes)


class _Session:
    """
    One websocket connection to Home Assistant, iterated for the names: once it opens, then each time the registries
    change or Home Assistant finishes starting, and every refresh_seconds without a change. A single reader takes every
    message in order: command results, and the events it subscribes to, which mark the names as changed.
    """

    def __init__(
        self,
        websocket: ClientConnection,
        token: str,
        *,
        request_timeout: float,
        read_timeout: float,
        debounce_seconds: float,
        max_wait_seconds: float,
        refresh_seconds: float,
    ):
        self._websocket = websocket
        self._token = token
        self._request_timeout = request_timeout
        self._read_timeout = read_timeout
        self._debounce_seconds = debounce_seconds
        self._max_wait_seconds = max_wait_seconds
        self._refresh_seconds = refresh_seconds
        self._message_ids = itertools.count(1)
        self._changed = False

    async def __aiter__(self) -> AsyncIterator[tuple[NameGroup, ...]]:
        async with asyncio.timeout(self._request_timeout):
            await self._authenticate()
            for event_type in HASS_NAME_EVENTS:
                await self._command("subscribe_events", event_type=event_type)
        while True:
            self._changed = False
            async with asyncio.timeout(self._read_timeout):
                names = await self._read_names()
            yield names
            # A change that arrived during the read, or one within refresh_seconds, is read once the burst it is part of
            # ends; without one, the names are read again anyway
            if self._changed or await self._wait_for_change(self._refresh_seconds):
                await self._settle()

    async def _wait_for_change(self, timeout: float) -> bool:
        """Wait up to timeout seconds for a registry change that can change the names, and return whether one came."""
        try:
            async with asyncio.timeout(timeout):
                await self._receive_event()
        except TimeoutError:
            return False
        return True

    async def _settle(self) -> None:
        """
        Wait for a burst of changes to end, such as a new entity and then its exposure: until debounce_seconds pass
        without another change, or max_wait_seconds pass in all, so a steady stream of changes cannot put off the read.
        """
        deadline = asyncio.get_running_loop().time() + self._max_wait_seconds
        with contextlib.suppress(TimeoutError):
            async with asyncio.timeout_at(deadline):
                while await self._wait_for_change(self._debounce_seconds):
                    pass

    async def _receive(self) -> dict[str, Any]:
        message = json.loads(await self._websocket.recv())
        if message.get("type") == "event" and _changes_names(message.get("event") or {}):
            self._changed = True
        return message

    async def _receive_event(self) -> None:
        """Wait for a registry change that can change the names."""
        self._changed = False
        while not self._changed:
            await self._receive()

    async def _authenticate(self) -> None:
        if (message := await self._receive()).get("type") != "auth_required":
            raise HomeAssistantError(f"Expected auth_required from Home Assistant, got {message.get('type')}")
        await self._websocket.send(json.dumps({"type": "auth", "access_token": self._token}))
        message = await self._receive()
        if message.get("type") == "auth_invalid":
            raise HomeAssistantAuthError(
                f"Home Assistant rejected the access token: {message.get('message', 'no reason given')}. It counts "
                "each attempt as a failed login"
            )
        if message.get("type") != "auth_ok":
            raise HomeAssistantError(f"Expected auth_ok from Home Assistant, got {message.get('type')}")

    async def _command(self, command_type: str, *, optional: bool = False, **fields: Any) -> Any:
        """
        The result of a command. An optional command that this Home Assistant does not have, such as one added in a
        later release, returns None.
        """
        message_id = next(self._message_ids)
        await self._websocket.send(json.dumps({"id": message_id, "type": command_type, **fields}))
        while (message := await self._receive()).get("id") != message_id or message.get("type") != "result":
            pass  # An event, or the result of another command
        if message.get("success"):
            return message.get("result")
        error = message.get("error") or {}
        if optional and error.get("code") == "unknown_command":
            return None
        if error.get("code") == "unauthorized":
            raise HomeAssistantAuthError(
                f"{command_type} was refused as unauthorized: the access token must belong to a Home Assistant "
                "administrator. Home Assistant logs an error for each attempt"
            )
        raise HomeAssistantError(f"{command_type} failed: {error.get('message') or error}")

    async def _read_names(self) -> tuple[NameGroup, ...]:
        exposed = (await self._command("homeassistant/expose_entity/list")).get("exposed_entities") or {}
        exposed_ids = sorted(entity_id for entity_id, assistants in exposed.items() if assistants.get("conversation"))
        states = await self._command("get_states")
        entries = (
            await self._command("config/entity_registry/get_entries", entity_ids=exposed_ids) if exposed_ids else {}
        )
        # Devices are only needed for an entity that takes its area from its device
        needs_devices = any(entry and entry.get("device_id") and not entry.get("area_id") for entry in entries.values())
        devices = await self._command("config/device_registry/list") if needs_devices else []
        areas = await self._command("config/area_registry/list")
        # Floors came in Home Assistant 2024.4; an older one has none
        floors = await self._command("config/floor_registry/list", optional=True) or []
        return parse_hass_names(exposed_ids, states, entries, devices, areas, floors)
