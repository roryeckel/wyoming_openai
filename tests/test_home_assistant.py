import asyncio
import base64
import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
import pytest_asyncio
from websockets.asyncio.server import serve

import wyoming_openai.home_assistant as home_assistant_module
from wyoming_openai.const import HASS_CLOSE_TIMEOUT
from wyoming_openai.home_assistant import (
    HomeAssistantNames,
    _changes_names,
    hass_basic_auth,
    hass_websocket_url,
    parse_hass_names,
)

TOKEN = "secret-token"

EXPOSED = {
    "exposed_entities": {
        "climate.ecobee": {"conversation": True},
        "light.blinds_lamp": {"conversation": True},
        "sensor.outdoor_temperature": {"conversation": True},
        "switch.hidden": {"conversation": False},
        "light.disabled": {"conversation": True},
        "light.yaml_lamp": {"conversation": True},
    }
}
EXPOSED_IDS = ["climate.ecobee", "light.blinds_lamp", "light.disabled", "light.yaml_lamp", "sensor.outdoor_temperature"]
STATES = [
    {"entity_id": "climate.ecobee", "attributes": {"friendly_name": "Ecobee"}},
    {"entity_id": "light.blinds_lamp", "attributes": {"friendly_name": "Bedroom  Lamp"}},
    {"entity_id": "sensor.outdoor_temperature", "attributes": {}},
    {"entity_id": "switch.hidden", "attributes": {"friendly_name": "Hidden"}},
    {"entity_id": "light.yaml_lamp", "attributes": {"friendly_name": "Porch Lamp"}},
]
ENTRIES = {
    "climate.ecobee": {"area_id": "living_room", "aliases": ["Thermostat"]},
    # The device gives this entity its area
    "light.blinds_lamp": {"device_id": "dev1", "area_id": None, "aliases": []},
    "sensor.outdoor_temperature": {"original_name": "Outdoor Temperature", "aliases": []},
    "light.disabled": {"name": "Disabled", "disabled_by": "user", "area_id": "attic"},
    # Not in the entity registry, so Home Assistant answers with null
    "light.yaml_lamp": None,
}
DEVICES = [{"id": "dev1", "area_id": "bedroom"}]
AREAS = [
    {"area_id": "living_room", "name": "Living Room", "aliases": ["Lounge"], "floor_id": "ground"},
    {"area_id": "bedroom", "name": "Bedroom", "aliases": [], "floor_id": "upstairs"},
    {"area_id": "attic", "name": "Attic", "aliases": [], "floor_id": None},
]
FLOORS = [
    {"floor_id": "ground", "name": "Ground Floor", "aliases": []},
    {"floor_id": "upstairs", "name": "Upstairs", "aliases": []},
    {"floor_id": "basement", "name": "Basement", "aliases": []},
]
RESULTS = {
    "homeassistant/expose_entity/list": EXPOSED,
    "get_states": STATES,
    "config/entity_registry/get_entries": ENTRIES,
    "config/device_registry/list": DEVICES,
    "config/area_registry/list": AREAS,
    "config/floor_registry/list": FLOORS,
}
EXPECTED_NAMES = (
    # Areas and floors in use
    ("Living Room", "Lounge"),
    ("Bedroom",),
    ("Ground Floor",),
    ("Upstairs",),
    # Entities in the priority domains
    ("Ecobee", "Thermostat"),
    ("Bedroom Lamp",),
    ("Porch Lamp",),
    # Other entities whose name adds a word
    ("Outdoor Temperature",),
    # Areas and floors not in use
    ("Attic",),
    ("Basement",),
)


class FakeHomeAssistant:
    """
    A websocket server that answers like Home Assistant, with a result or an error per command type, and sends a
    registry change event to every connection on change(). after_reply, when set, is awaited with each command after
    its reply is sent.
    """

    def __init__(self):
        self.results = dict(RESULTS)
        self.errors = {}
        self.token = TOKEN
        self.stall: bool | str = False  # True, or the type of the one command that is never answered
        self.commands = []
        self.connections = []
        self.logins = 0
        self.after_reply: Callable[[dict[str, Any]], Awaitable[None]] | None = None
        self.url = ""

    def reads(self):
        """How many times the names were read: the first command of each read."""
        return sum(command["type"] == "homeassistant/expose_entity/list" for command in self.commands)

    async def change(self, event_type="area_registry_updated", data=None):
        for websocket, subscriptions in self.connections:
            for subscription_id, subscribed_type in subscriptions.items():
                if subscribed_type == event_type:
                    event = {"event_type": event_type, "data": data or {"action": "create"}}
                    event = {"id": subscription_id, "type": "event", "event": event}
                    await websocket.send(json.dumps(event))

    async def disconnect(self):
        for websocket, _ in self.connections:
            await websocket.close()

    async def handler(self, websocket):
        await websocket.send(json.dumps({"type": "auth_required", "ha_version": "2026.11.0"}))
        auth = json.loads(await websocket.recv())
        self.logins += 1
        if auth.get("access_token") != self.token:
            await websocket.send(json.dumps({"type": "auth_invalid", "message": "Invalid access token or password"}))
            return
        await websocket.send(json.dumps({"type": "auth_ok"}))
        subscriptions = {}
        self.connections.append((websocket, subscriptions))
        try:
            async for raw in websocket:
                message = json.loads(raw)
                self.commands.append(message)
                if self.stall is True or self.stall == message["type"]:
                    # Never answers, until the client gives up and closes the connection
                    await websocket.wait_closed()
                    return
                reply = {"id": message["id"], "type": "result"}
                if message["type"] == "subscribe_events":
                    subscriptions[message["id"]] = message["event_type"]
                    reply.update(success=True, result=None)
                elif message["type"] in self.errors:
                    reply.update(success=False, error=self.errors[message["type"]])
                else:
                    reply.update(success=True, result=self.results[message["type"]])
                await websocket.send(json.dumps(reply))
                if self.after_reply is not None:
                    await self.after_reply(message)
        finally:
            self.connections.remove((websocket, subscriptions))


def _port(server):
    return next(iter(server.sockets)).getsockname()[1]


@pytest_asyncio.fixture
async def fake_hass():
    fake = FakeHomeAssistant()
    async with serve(fake.handler, "127.0.0.1", 0) as server:
        fake.url = f"http://127.0.0.1:{_port(server)}"
        yield fake


@pytest_asyncio.fixture
async def watch(fake_hass):
    """Start watching the fake Home Assistant, and stop when the test ends."""
    started = []

    def start(token=TOKEN, **kwargs):
        # Only the tests about them read again without a change, or cut a burst of changes short
        kwargs = {
            "retry_seconds": 0.01,
            "debounce_seconds": 0.01,
            "max_wait_seconds": 60,
            "refresh_seconds": 60,
            **kwargs,
        }
        names = HomeAssistantNames(token, fake_hass.url, **kwargs)
        names.start()
        started.append(names)
        return names

    yield start
    for names in started:
        await names.aclose()


async def until(condition, timeout=5.0):
    """Wait for a condition the background connection makes true; the timeout only bounds a failing test."""
    async with asyncio.timeout(timeout):
        while not condition():
            await asyncio.sleep(0.005)


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("http://homeassistant.local:8123", "ws://homeassistant.local:8123/api/websocket"),
        ("https://ha.example.com/", "wss://ha.example.com/api/websocket"),
        # A reverse proxy may serve Home Assistant under a path
        ("https://example.com/ha", "wss://example.com/ha/api/websocket"),
        # The REST API URL, as wyoming-faster-whisper's --hass-api takes, or the websocket API URL itself
        ("http://homeassistant.local:8123/api", "ws://homeassistant.local:8123/api/websocket"),
        ("https://example.com/ha/api/", "wss://example.com/ha/api/websocket"),
        ("http://ha:8123/api/websocket", "ws://ha:8123/api/websocket"),
        (" http://ha:8123\n", "ws://ha:8123/api/websocket"),
        ("http://[::1]:8123", "ws://[::1]:8123/api/websocket"),
        # Without the user name and password, which are sent in a header
        ("https://user:p%40ss@ha.example.com:8123", "wss://ha.example.com:8123/api/websocket"),
    ],
)
def test_hass_websocket_url(url, expected):
    assert hass_websocket_url(url) == expected


@pytest.mark.parametrize(
    ("userinfo", "expected"),
    [
        ("", None),
        ("user:hunter2@", "user:hunter2"),
        # Decoded, as the HTTP client does with those of the other URLs
        ("user:p%40s%2Fs%20%22%C3%A4@", 'user:p@s/s "\u00e4'),
        ("us%40er:p\u00e4ss@", "us@er:p\u00e4ss"),
        ("user:a:b@", "user:a:b"),
        ("user@", "user:"),
    ],
)
def test_hass_basic_auth(userinfo, expected):
    header = hass_basic_auth(f"http://{userinfo}ha:8123")

    if expected is None:
        assert header is None
    else:
        assert header is not None
        scheme, _, value = header.partition(" ")
        assert (scheme, base64.b64decode(value).decode()) == ("Basic", expected)


@pytest.mark.parametrize(
    "url",
    [
        "ftp://ha",
        "ws://ha:8123",
        "homeassistant.local:8123",
        "http:///",
        "http://ha:port",
        "http://ha:0",
        "http://ha:65536",
        "http://[::1",
        # Nor with a password that the log would show part of, or the error printed at startup
        "u:hunter2@ha:8123",
        "http://u:hunter2@/",
        "http://u:hunter2@:8123",
        "http://u:hunter2#x@ha:8123",
        "http://u:hunter2/x@ha:8123",
        "http://u:hunter2?x@ha:8123",
        "http://u:12/hunter2@ha:8123",
        "http://u:/hunter2?x@ha:8123",
        "http://u:7/hunter2#x@ha:8123",
        "http://ha/u:hunter2#x@ha",
        "http://u%3Ax:hunter2@ha:8123",
        "http://u:hunter2[@ha:8123",
        "http://u:hunter2\u2100@ha:8123",
        "http://u:hunter2 x@ha:8123",
        'http://u:hunter2"x@ha:8123',
        "http://u:hunter2<x@ha:8123",
        "http://u:hunter2>x@ha:8123",
    ],
)
def test_hass_websocket_url_rejects_other_urls_without_quoting_them(url):
    for make in (hass_websocket_url, lambda url: HomeAssistantNames(TOKEN, url)):
        with pytest.raises(ValueError, match="Home Assistant URL must be") as exc_info:
            make(url)
        assert "hunter2" not in str(exc_info.value)


def test_parse_hass_names_ranks_exposed_names():
    assert parse_hass_names(EXPOSED_IDS, STATES, ENTRIES, DEVICES, AREAS, FLOORS) == EXPECTED_NAMES


def test_parse_hass_names_takes_turns_by_domain_and_puts_unavailable_entities_last():
    exposed_ids = sorted(
        ["light.a", "light.b", "light.c", "lock.front", "scene.movie", "sensor.known", "sensor.power", "switch.kettle"]
        + ["switch.gone"]
    )
    states = [
        {"entity_id": entity_id, "state": "on", "attributes": {"friendly_name": name}}
        for entity_id, name in [
            ("light.a", "Lamp A"),
            ("light.b", "Lamp B"),
            ("light.c", "Lamp C"),
            ("lock.front", "Front Door"),
            ("scene.movie", "Movie Time"),
            ("sensor.power", "Power"),
            ("sensor.known", "Lamp Power"),
            ("switch.kettle", "Kettle"),
        ]
    ]
    states.append({"entity_id": "switch.gone", "state": "unavailable", "attributes": {"friendly_name": "Old Plug"}})

    names = parse_hass_names(exposed_ids, states, {}, [], [], [])

    assert names == (
        # One of each domain, then the second of each, and so on
        ("Lamp A",),
        ("Front Door",),
        ("Movie Time",),
        ("Kettle",),
        ("Lamp B",),
        ("Lamp C",),
        # Other domains, whose first sensor is "Lamp Power" and so has the new word
        ("Lamp Power",),
        ("Power",),
        # Unavailable entities last, whatever their domain, so a prompt that runs out of room drops them first
        ("Old Plug",),
    )


def _entity_states(names):
    return [{"entity_id": entity_id, "state": "on", "attributes": {"friendly_name": name}} for entity_id, name in names]


def _parsed_names(names, entries=None, areas=(), **aliases):
    entries = {**{entity_id: {} for entity_id, _ in names}, **(entries or {})}
    for entity_id, alias in aliases.items():
        entries[entity_id.replace("__", ".")]["aliases"] = alias
    exposed_ids = [entity_id for entity_id, _ in names]
    parsed = parse_hass_names(exposed_ids, _entity_states(names), entries, [], list(areas), [])
    return [group[0] for group in parsed]


def test_parse_hass_names_puts_names_that_add_a_word_first():
    """Test names made of words the prompt already has come after those that add one, whatever their domains."""
    names = [
        ("light.a", "Kitchen Light"),
        ("light.b", "Kitchen Lamp"),
        ("light.c", "KITCHEN LIGHT"),
        ("light.d", "Living Room Lamp"),
        ("light.e", "Ecobee"),
        ("sensor.a", "Kitchen Lamp Ecobee"),
        ("sensor.b", "Attic"),
        ("sensor.c", "Boiler Power"),
        ("sensor.d", "Kitchen Humidity"),
        ("sensor.e", "Humidity Boiler"),
    ]
    areas = [{"area_id": "kitchen", "name": "Kitchen"}, {"area_id": "attic", "name": "Attic"}]

    assert _parsed_names(names, {"light.a": {"area_id": "kitchen"}}, areas) == [
        "Kitchen",
        # The first light is placed before this applies
        "Kitchen Light",
        "Kitchen Lamp",
        "Living Room Lamp",
        "Ecobee",
        # The sensors that add a word, before the light that adds none
        "Attic",
        "Boiler Power",
        "Kitchen Humidity",
        "KITCHEN LIGHT",
        # The area without an entity, then the sensors that add none
        "Attic",
        "Kitchen Lamp Ecobee",
        "Humidity Boiler",
    ]


def test_parse_hass_names_puts_a_new_word_of_any_domain_before_repeated_ones():
    """Test a home with more lights than fit does not keep out a vacuum, which has a word a model may not know."""
    names = [("light.a", "Kitchen Lamp"), ("light.b", "Bedroom Lamp"), ("light.c", "Bedroom Kitchen Lamp")]
    names += [("light.d", "Kitchen Bedroom Lamp"), ("vacuum.a", "Roborock")]
    assert _parsed_names(names) == [
        "Kitchen Lamp",
        "Bedroom Lamp",
        "Roborock",
        "Bedroom Kitchen Lamp",
        "Kitchen Bedroom Lamp",
    ]


def test_parse_hass_names_puts_the_new_words_of_the_command_domains_first():
    names = [("light.a", "Lamp"), ("light.b", "Govee"), ("sensor.a", "Aqara"), ("light.c", "Kasa")]
    assert _parsed_names(names) == ["Lamp", "Govee", "Kasa", "Aqara"]


def test_parse_hass_names_gives_the_domains_without_commands_turns_too():
    """Test a home with many sensors that each have a word of their own still gets its vacuum in early."""
    names = [(f"sensor.{letter}", f"Word{letter}") for letter in "abcdefghij"]
    names += [("vacuum.a", "Roborock"), ("vacuum.b", "Dreame")]
    assert _parsed_names(names)[:5] == ["Worda", "Roborock", "Wordb", "Dreame", "Wordc"]
    # Those that add no word take turns as well
    names = [("light.a", "One Two"), ("sensor.a", "One"), ("sensor.b", "Two"), ("vacuum.a", "Two One")]
    assert _parsed_names(names) == ["One Two", "One", "Two One", "Two"]


def test_parse_hass_names_gives_no_turn_among_new_words_to_a_name_without_one():
    """Test names that add no word, or look like a machine's, do not hold back the next one of their domain."""
    names = [(f"sensor.{number}", f"{word} Power") for number, word in enumerate(["Attic", "Boiler", "Cellar", "Den"])]
    names += [("vacuum.a", "vac_1"), ("vacuum.b", "Attic Power"), ("vacuum.c", "vac_2"), ("vacuum.d", "Roborock")]
    assert _parsed_names(names) == [
        "Attic Power",
        "Roborock",
        "Boiler Power",
        "Cellar Power",
        "Den Power",
        "Attic Power",
        "vac_1",
        "vac_2",
    ]
    names = [("light.a", "One"), ("light.b", "Two"), ("light.c", "Three"), ("lock.a", "Four")]
    names += [("lock.b", "One Four"), ("lock.c", "Four One"), ("lock.d", "Schlage")]
    assert _parsed_names(names) == ["One", "Four", "Two", "Schlage", "Three", "One Four", "Four One"]


@pytest.mark.parametrize(
    "name",
    [
        "Motion 2", "Motion3", "4Motion", "Mo5tion", "٣ Motion", "Motion ②", "123",
        # Serial numbers, on their own or after a symbol
        "0x00158d01 Motion", "12ab34 Motion", "Motion-abc123", "ABCDE1 Motion", "0x00158d0001a2b101",
    ],
)
def test_parse_hass_names_does_not_take_a_number_for_a_new_word(name):
    """Test numbered and serial-named sensors do not each go before the lights."""
    names = [("light.a", "Kitchen Lamp"), ("light.b", "Bedroom Lamp"), ("light.c", "Bedroom Kitchen Lamp")]
    names += [("sensor.a", "Motion 1"), ("sensor.b", name)]
    assert _parsed_names(names) == ["Kitchen Lamp", "Bedroom Lamp", "Motion 1", "Bedroom Kitchen Lamp", name]


@pytest.mark.parametrize(
    "name", ["Shelly1PM", "R2D2", "M5Stack", "2nd Motion", "Facade", "Decade Motion", "a1b2c Motion"]
)
def test_parse_hass_names_takes_the_letters_of_a_word_with_a_number_for_a_word(name):
    names = [("light.a", "Kitchen Lamp"), ("light.b", "Bedroom Lamp"), ("light.c", "Bedroom Kitchen Lamp")]
    names += [("sensor.a", "Motion 1"), ("sensor.b", name)]
    assert _parsed_names(names) == ["Kitchen Lamp", "Bedroom Lamp", "Motion 1", name, "Bedroom Kitchen Lamp"]


def test_parse_hass_names_takes_a_name_without_spaces_for_a_word_without_its_numbers():
    names = [("light.a", "Lamp"), ("light.b", "客厅2号灯"), ("light.c", "客厅3号灯"), ("light.d", "厨房灯")]
    names += [("sensor.a", "Ecobee")]
    assert _parsed_names(names) == ["Lamp", "客厅2号灯", "厨房灯", "Ecobee", "客厅3号灯"]


def test_parse_hass_names_does_not_count_the_words_of_unavailable_entities():
    states = _entity_states([("light.a", "Lamp"), ("light.c", "Lamp Lamp"), ("sensor.a", "Aqara")])
    states.append({"entity_id": "light.b", "state": "unavailable", "attributes": {"friendly_name": "Aqara Lamp"}})
    names = parse_hass_names(["light.a", "light.b", "light.c", "sensor.a"], states, {}, [], [], [])
    assert names == (("Lamp",), ("Aqara",), ("Lamp Lamp",), ("Aqara Lamp",))


def test_parse_hass_names_puts_machine_looking_names_after_the_known_ones_of_other_domains():
    names = [("light.a", "Lamp"), ("sensor.a", "foo_bar"), ("sensor.b", "Lamp")]
    names += [("update.a", "a|b"), ("update.b", "Lamp")]
    assert _parsed_names(names) == ["Lamp", "Lamp", "Lamp", "foo_bar", "a|b"]
    # Also when their domain has nothing else, and they take turns too
    names = [("light.a", "Lamp A"), ("sensor.a", "foo_bar"), ("sensor.b", "foo_baz")]
    names += [("update.a", "Lamp"), ("update.b", "A Lamp"), ("update.c", "a|b")]
    assert _parsed_names(names) == ["Lamp A", "Lamp", "A Lamp", "foo_bar", "a|b", "foo_baz"]


def test_parse_hass_names_counts_the_words_of_areas_and_aliases():
    names = [
        ("light.a", "Attic Lamp"),
        ("light.b", "Cellar"),
        ("light.c", "Front"),
        ("light.d", "Porch Lamp"),
        ("light.e", "Ecobee"),
    ]
    areas = [{"area_id": "cellar", "name": "Cellar"}]
    # Cellar is an area that holds an entity, and Porch an alias of the third light
    parsed = _parsed_names(names, {"light.b": {"area_id": "cellar"}}, areas, light__c=["Porch"])
    assert parsed == ["Cellar", "Attic Lamp", "Front", "Ecobee", "Cellar", "Porch Lamp"]


def test_parse_hass_names_gives_each_domain_a_turn_before_the_words_count():
    """Test a home with many lights that each have a word of their own still gets its locks and covers in."""
    names = [("cover.a", "Garage Door"), ("light.0", "Porch Lamp"), ("lock.a", "Front Door")]
    names += [(f"light.{letter}", f"Word{letter} Ceiling Light") for letter in "abcdefghij"]
    assert _parsed_names(names)[:3] == ["Garage Door", "Porch Lamp", "Front Door"]


def test_parse_hass_names_gives_the_other_entities_of_the_command_domains_turns_too():
    names = [("light.a", "Lamp A"), ("light.b", "Lamp B"), ("light.c", "Lamp C")]
    names += [("lock.a", "Door A"), ("lock.b", "Door B"), ("lock.c", "Door C")]
    # The first of each, then those that add a word (B, then C) in turn, then the rest in turn
    assert _parsed_names(names) == ["Lamp A", "Door A", "Lamp B", "Door C", "Lamp C", "Door B"]
    names = [("light.a", "One"), ("light.b", "Two"), ("light.c", "Three"), ("lock.a", "Four"), ("lock.b", "Five")]
    assert _parsed_names(names) == ["One", "Four", "Two", "Five", "Three"]


def test_parse_hass_names_gives_a_domain_its_turn_with_a_name_that_is_not_machine_looking():
    names = [
        ("scene.a", "example_scene_name"),
        ("scene.b", "Movie Night"),
        ("switch.a", "fan_power"),
        ("light.a", "X"),
    ]
    # The domain of the switch has no other name, so it gets its turn with that one
    assert _parsed_names(names) == ["Movie Night", "fan_power", "X", "example_scene_name"]


def test_parse_hass_names_puts_machine_looking_names_after_the_others_of_their_domains():
    names = [
        ("light.a", "Lamp"),
        ("light.b", "example_scene_name"),
        ("light.c", "XQ-ZB4500"),
        ("light.d", "Start {Remote}"),
        ("light.e", "Zone 101"),
        ("light.f", "QW-ZK47M-3B61"),
        ("light.g", "Aqara FP2"),
        ("light.h", "101房间灯"),
        ("light.i", "客厅灯[主]"),
        ("light.j", "100W Lamp"),
        ("light.k", "7:00AM Wake"),
        ("light.l", "Room101"),
        ("light.m", "Lamp"),
        ("sensor.a", "Power"),
        ("sensor.b", "Power"),
        ("sensor.c", "Boiler"),
        ("sensor.d", "Lamp 3"),
    ]
    assert _parsed_names(names, light__f=["Router"]) == [
        "Lamp",
        # A number of its own, fewer than 2 capitals or 3 digits in a word, other symbols, and a name with an alias
        "Zone 101",
        "QW-ZK47M-3B61",
        "Aqara FP2",
        "101房间灯",
        "客厅灯[主]",
        "100W Lamp",
        "7:00AM Wake",
        "Room101",
        # The sensors that add a word
        "Power",
        "Boiler",
        # Made of a word that is there, before the machine-looking ones
        "Lamp",
        "example_scene_name",
        "XQ-ZB4500",
        "Start {Remote}",
        # The sensors that add none: a number is not a word
        "Power",
        "Lamp 3",
    ]


@pytest.mark.parametrize(
    "name",
    [
        "Sony XQ-ZB4500", "a_b", "a{b", "a}b", "a|b", "a<b", "a>b", "a\\b", "AB123", "Z1234Y", "QX0001234567",
        "XQ-ZB4500",
    ],
)
def test_parse_hass_names_recognizes_machine_looking_names(name):
    assert _parsed_names([("light.a", "Lamp"), ("light.b", name), ("light.c", "Ecobee")]) == ["Lamp", "Ecobee", name]


@pytest.mark.parametrize(
    "name",
    ["AB12", "A123", "Ab123", "ab123", "WH-1000xm4", "1080p", "3000K", "Kitchen (left)", "a-b"],
)
def test_parse_hass_names_does_not_take_other_names_for_machine_looking(name):
    assert _parsed_names([("light.a", "Lamp"), ("light.b", name), ("light.c", "Ecobee")]) == ["Lamp", name, "Ecobee"]


def test_parse_hass_names_splits_words_at_symbols_and_not_at_joiners_or_emoji_selectors():
    # Split at a hyphen and an underscore, so the words are there already. An alias keeps the latter from being last
    names = [("light.a", "Kitchen Lamp"), ("light.b", "Kitchen-Lamp"), ("light.c", "Ecobee")]
    assert _parsed_names(names) == ["Kitchen Lamp", "Ecobee", "Kitchen-Lamp"]
    names = [("light.a", "Kitchen Lamp"), ("light.b", "kitchen_lamp"), ("light.c", "Ecobee")]
    assert _parsed_names(names, light__b=["Lamp"]) == ["Kitchen Lamp", "Ecobee", "kitchen_lamp"]
    # The selector of an emoji, with or without a space after it, and the joiner of two, are not words
    for emoji in ("❤\ufe0f ", "❤\ufe0f", "👨\u200d👩 "):
        names = [("light.a", "Kitchen Lamp"), ("light.b", f"{emoji}Kitchen"), ("light.c", "Ecobee")]
        assert _parsed_names(names) == ["Kitchen Lamp", "Ecobee", f"{emoji}Kitchen"]
    # The joiner keeps a Persian word whole, so its parts are not known words
    names = [("light.a", "می خواب"), ("light.b", "می"), ("light.c", "می\u200cخواب"), ("light.d", "Lamp")]
    assert _parsed_names(names) == ["می خواب", "می\u200cخواب", "Lamp", "می"]


def test_parse_hass_names_counts_the_words_of_a_machine_looking_name_only_when_it_is_placed_before():
    names = [("light.a", "Lamp"), ("light.b", "Sony XQ-ZB4500"), ("sensor.a", "Sony"), ("sensor.b", "Boiler")]
    assert _parsed_names(names) == ["Lamp", "Sony", "Boiler", "Sony XQ-ZB4500"]
    # The only light is placed first, so its words are there already
    assert _parsed_names(names[1:]) == ["Sony XQ-ZB4500", "Boiler", "Sony"]


def test_parse_hass_names_keeps_marks_in_words():
    """Test a Hindi word is not split at its vowel signs, which would make other words of its letters."""
    names = [("light.a", "पंखा"), ("light.b", "दरवाज़ा"), ("light.c", "पूजा"), ("light.d", "टीवी")]
    assert _parsed_names(names) == ["पंखा", "दरवाज़ा", "पूजा", "टीवी"]
    # A decomposed name is the same word as the composed one
    assert _parsed_names([("light.a", "Caf\u00e9"), ("light.b", "Cafe\u0301"), ("light.c", "Lamp")]) == [
        "Caf\u00e9",
        "Lamp",
        "Cafe\u0301",
    ]


def test_parse_hass_names_keeps_the_order_of_a_language_without_spaces():
    names = [("light.a", "厨房灯"), ("light.b", "客厅灯"), ("light.c", "厨房吊灯")]
    assert _parsed_names(names) == [name for _, name in names]


@pytest.mark.parametrize("child_area_id, area", [(None, "Kitchen"), ("attic", "Attic")])
def test_parse_hass_names_takes_the_area_of_a_parent_device(child_area_id, area):
    states = [{"entity_id": "light.lamp", "state": "on", "attributes": {"friendly_name": "Lamp"}}]
    devices = [
        {"id": "child", "area_id": child_area_id, "parent_device_id": "parent"},
        {"id": "parent", "area_id": "kitchen"},
        {"id": "orphan", "area_id": None, "parent_device_id": "gone"},
    ]
    areas = [{"area_id": "attic", "name": "Attic"}, {"area_id": "kitchen", "name": "Kitchen"}]

    names = parse_hass_names(["light.lamp"], states, {"light.lamp": {"device_id": "child"}}, devices, areas, [])

    # The area in use comes before the entity, and the other one after it
    assert names[:2] == ((area,), ("Lamp",))


def test_parse_hass_names_counts_a_floor_as_used_by_the_entities_of_its_areas():
    """Test a floor whose areas hold no exposed entity comes after the entities, with those areas."""
    states = _entity_states([("light.lamp", "Lamp")])
    areas = [
        {"area_id": "kitchen", "name": "Kitchen", "floor_id": "ground"},
        {"area_id": "attic", "name": "Attic", "floor_id": "top"},
    ]
    floors = [{"floor_id": "ground", "name": "Ground Floor"}, {"floor_id": "top", "name": "Top Floor"}]

    names = parse_hass_names(["light.lamp"], states, {"light.lamp": {"area_id": "kitchen"}}, [], areas, floors)

    assert names == (("Kitchen",), ("Ground Floor",), ("Lamp",), ("Attic",), ("Top Floor",))


def test_parse_hass_names_puts_aliases_in_a_stable_order():
    """Test aliases, which Home Assistant keeps as a set, follow the name in the same order every time."""
    states = _entity_states([("light.lamp", "Lamp")])
    shuffled = ["Zed", "alpha", "Mid", " ", "DESK", "Desk", "beta"]
    for aliases in (shuffled, list(reversed(shuffled))):
        names = parse_hass_names(["light.lamp"], states, {"light.lamp": {"aliases": aliases}}, [], [], [])
        # Aliases that differ only in case still have one order, DESK before Desk
        assert names == (("Lamp", "alpha", "beta", "DESK", "Desk", "Mid", "Zed"),)


def test_parse_hass_names_rejects_an_unexpected_reply():
    with pytest.raises(KeyError):
        parse_hass_names(EXPOSED_IDS, [{"attributes": {}}], ENTRIES, DEVICES, AREAS, FLOORS)


@pytest.mark.asyncio
async def test_reads_names_when_connected(fake_hass, watch, caplog):
    with caplog.at_level(logging.INFO, logger="wyoming_openai.home_assistant"):
        names = watch()
        assert names.names == ()
        await until(lambda: names.names == EXPECTED_NAMES)

    assert "Read 12 names from Home Assistant" in caplog.text
    subscribed = [command["event_type"] for command in fake_hass.commands if command["type"] == "subscribe_events"]
    assert subscribed == [
        "entity_registry_updated",
        "device_registry_updated",
        "area_registry_updated",
        "floor_registry_updated",
        "homeassistant_started",
    ]
    read = [command for command in fake_hass.commands if command["type"] != "subscribe_events"]
    assert [command["type"] for command in read] == list(RESULTS)
    assert read[2]["entity_ids"] == EXPOSED_IDS
    ids = [command["id"] for command in fake_hass.commands]
    assert ids == list(range(1, len(ids) + 1))


@pytest.mark.asyncio
async def test_skips_devices_when_every_entity_has_an_area(fake_hass, watch):
    fake_hass.results["config/entity_registry/get_entries"] = {"climate.ecobee": {"area_id": "living_room"}}

    names = watch()
    await until(lambda: names.names != ())

    assert "config/device_registry/list" not in [command["type"] for command in fake_hass.commands]


@pytest.mark.asyncio
async def test_reads_names_again_when_a_registry_changes(fake_hass, watch):
    names = watch()
    await until(lambda: names.names == EXPECTED_NAMES)

    fake_hass.results["config/area_registry/list"] = [{"area_id": "garage", "name": "Garage", "aliases": []}]
    fake_hass.results["config/floor_registry/list"] = []
    await fake_hass.change("area_registry_updated")

    await until(lambda: ("Garage",) in names.names)
    assert fake_hass.reads() == 2


@pytest.mark.asyncio
async def test_reads_names_again_when_home_assistant_finishes_starting(fake_hass, watch):
    """Test a read made while Home Assistant was starting is made again once it has, as no registry event reports
    the entities that come up meanwhile."""
    names = watch()
    await until(lambda: names.names == EXPECTED_NAMES)

    fake_hass.results["config/area_registry/list"] = [{"area_id": "garage", "name": "Garage", "aliases": []}]
    await fake_hass.change("homeassistant_started")

    await until(lambda: ("Garage",) in names.names)
    assert fake_hass.reads() == 2


@pytest.mark.asyncio
async def test_reads_names_from_a_home_assistant_without_floors(fake_hass, watch):
    """Test Home Assistant before 2024.4, which has no floor registry, gets every name but the floors'."""
    fake_hass.errors["config/floor_registry/list"] = {"code": "unknown_command", "message": "Unknown command."}

    names = watch()
    await until(lambda: names.names != ())

    floors = {("Ground Floor",), ("Upstairs",), ("Basement",)}
    assert names.names == tuple(group for group in EXPECTED_NAMES if group not in floors)
    assert fake_hass.logins == 1


def _update(event_type, *fields):
    return {"event_type": event_type, "data": {"action": "update", "changes": dict.fromkeys(fields)}}


@pytest.mark.parametrize(
    ("event", "changes_names"),
    [
        # An exposure to Assist, a rename, a move to another area
        (_update("entity_registry_updated", "options"), True),
        (_update("entity_registry_updated", "icon", "name"), True),
        (_update("device_registry_updated", "area_id"), True),
        (_update("device_registry_updated", "name_by_user"), True),
        # A device that becomes another's child takes its area
        (_update("device_registry_updated", "parent_device_id"), True),
        # Fields the names do not come from
        (_update("entity_registry_updated", "icon", "unit_of_measurement"), False),
        (_update("device_registry_updated", "sw_version"), False),
        # Any creation or removal, and any area or floor change
        ({"event_type": "entity_registry_updated", "data": {"action": "create", "entity_id": "light.new"}}, True),
        ({"event_type": "device_registry_updated", "data": {"action": "remove", "device_id": "dev1"}}, True),
        (_update("area_registry_updated", "icon"), True),
        (_update("floor_registry_updated", "level"), True),
        # The end of Home Assistant's startup, when the entities still loading at the read have come up
        ({"event_type": "homeassistant_started", "data": {}}, True),
        # An event of an unexpected shape is taken to change them
        ({"event_type": "entity_registry_updated", "data": {"action": "update"}}, True),
        ({"event_type": "entity_registry_updated"}, True),
    ],
)
def test_changes_names(event, changes_names):
    assert _changes_names(event) is changes_names


@pytest.mark.asyncio
async def test_reads_again_only_for_a_change_to_the_names(fake_hass, watch):
    names = watch()
    await until(lambda: names.names == EXPECTED_NAMES)

    await fake_hass.change("device_registry_updated", _update("", "sw_version")["data"])
    await asyncio.sleep(0.1)
    assert fake_hass.reads() == 1

    await fake_hass.change("entity_registry_updated", _update("", "options")["data"])
    await until(lambda: fake_hass.reads() == 2)


@pytest.mark.asyncio
async def test_reads_once_for_a_burst_of_changes(fake_hass, watch):
    names = watch(debounce_seconds=0.2)
    await until(lambda: names.names == EXPECTED_NAMES)

    for event_type in ("entity_registry_updated", "entity_registry_updated", "device_registry_updated"):
        await fake_hass.change(event_type)
    await until(lambda: fake_hass.reads() == 2)
    await asyncio.sleep(0.3)

    assert fake_hass.reads() == 2


@pytest.mark.asyncio
async def test_a_steady_stream_of_changes_cannot_put_off_the_read(fake_hass, watch):
    names = watch(debounce_seconds=0.2, max_wait_seconds=0.3)
    await until(lambda: names.names == EXPECTED_NAMES)

    # A change every 0.05 seconds never leaves the 0.2 seconds of quiet the debounce waits for
    for _ in range(30):
        await fake_hass.change("entity_registry_updated")
        await asyncio.sleep(0.05)

    assert fake_hass.reads() >= 3


@pytest.mark.asyncio
async def test_reads_again_without_a_change_every_refresh_seconds(fake_hass, watch):
    names = watch(refresh_seconds=0.05)
    await until(lambda: names.names == EXPECTED_NAMES)

    # Such as an entity that became unavailable, which no registry event reports
    fake_hass.results["get_states"] = [
        {**state, "state": "unavailable"} if state["entity_id"] == "climate.ecobee" else state for state in STATES
    ]

    await until(lambda: names.names[-1] == ("Ecobee", "Thermostat"))
    assert fake_hass.reads() >= 2


@pytest.mark.asyncio
async def test_reads_again_after_a_change_during_a_read(fake_hass, watch):
    hallway = {"friendly_name": "Hallway Thermostat"}
    renamed = [{**s, "attributes": hallway} if s["entity_id"] == "climate.ecobee" else s for s in STATES]

    async def change_during_the_first_read(message):
        # The states were already sent with the old name, so only another read can pick up the rename
        if message["type"] == "get_states" and fake_hass.reads() == 1:
            fake_hass.results["get_states"] = renamed
            await fake_hass.change("entity_registry_updated", _update("", "name")["data"])

    fake_hass.after_reply = change_during_the_first_read
    names = watch()

    await until(lambda: ("Hallway Thermostat", "Thermostat") in names.names)
    assert fake_hass.reads() == 2


@pytest.mark.asyncio
async def test_ignores_a_proxy_set_in_the_environment(fake_hass, watch, monkeypatch):
    # A proxy that is not there: reaching Home Assistant through it would fail
    for variable in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        monkeypatch.setenv(variable, "http://127.0.0.1:9")
    for variable in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(variable, raising=False)

    names = watch()

    await until(lambda: names.names == EXPECTED_NAMES)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "host", "port"),
    [
        ("http://ha", "ha", 80),
        ("https://ha.example.com", "ha.example.com", 443),
        ("https://ha.example.com:8123/ha", "ha.example.com", 8123),
        ("http://[::1]:8123", "::1", 8123),
    ],
)
async def test_connects_to_the_host_and_port_of_the_url(monkeypatch, url, host, port):
    calls = []

    def recording_connect(*args, **kwargs):
        calls.append(kwargs)
        raise OSError("Not connecting")

    monkeypatch.setattr(home_assistant_module, "connect", recording_connect)
    names = HomeAssistantNames(TOKEN, url)
    names.start()
    try:
        await until(lambda: calls)
    finally:
        await names.aclose()

    assert (calls[0]["host"], calls[0]["port"]) == (host, port)


@pytest.mark.asyncio
async def test_bounds_the_wait_for_home_assistant_to_close(fake_hass, watch, monkeypatch):
    calls = []
    real_connect = home_assistant_module.connect

    def recording_connect(*args, **kwargs):
        calls.append(kwargs)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(home_assistant_module, "connect", recording_connect)

    names = watch()
    await until(lambda: names.names == EXPECTED_NAMES)

    assert calls[0]["close_timeout"] == HASS_CLOSE_TIMEOUT
    assert calls[0]["proxy"] is None


@pytest.mark.asyncio
async def test_logs_the_first_read_of_every_connection(fake_hass, watch, caplog):
    for command_type in ("homeassistant/expose_entity/list", "config/area_registry/list", "config/floor_registry/list"):
        fake_hass.results[command_type] = {"exposed_entities": {}} if "expose" in command_type else []

    with caplog.at_level(logging.INFO, logger="wyoming_openai.home_assistant"):
        watch()
        # Nothing exposed is still a working connection, and worth seeing
        await until(lambda: "Read 0 names from Home Assistant" in caplog.text)
        await fake_hass.disconnect()
        await until(lambda: caplog.text.count("Read 0 names from Home Assistant") == 2)


@pytest.mark.asyncio
async def test_reconnects_and_keeps_the_names_while_disconnected(fake_hass, watch, caplog):
    names = watch(retry_seconds=0.2)
    await until(lambda: names.names == EXPECTED_NAMES)

    with caplog.at_level(logging.INFO, logger="wyoming_openai.home_assistant"):
        # Only what is logged from here on counts, whatever level the log had during the first read
        caplog.clear()
        await fake_hass.disconnect()
        await until(lambda: "No connection to Home Assistant" in caplog.text)
        assert names.names == EXPECTED_NAMES
        await until(lambda: caplog.text.count("Read 12 names from Home Assistant") == 1 and fake_hass.reads() == 2)

    assert "using the names read before, and connecting again in 0.2 seconds" in caplog.text
    assert fake_hass.reads() == 2


@pytest.mark.asyncio
async def test_warns_once_per_outage(fake_hass, watch, caplog):
    def outages():
        return [
            record.levelno
            for record in caplog.records
            if record.getMessage().startswith("No connection to Home Assistant")
        ]

    names = watch()
    await until(lambda: names.names == EXPECTED_NAMES)
    with caplog.at_level(logging.DEBUG, logger="wyoming_openai.home_assistant"):
        for _ in range(2):
            caplog.clear()
            fake_hass.errors["get_states"] = {"code": "unknown_error", "message": "Failed"}
            await fake_hass.disconnect()
            await until(lambda: len(outages()) >= 4)
            # A second outage is worth a warning again, and only its first failure is
            del fake_hass.errors["get_states"]
            await until(lambda: "Read 12 names from Home Assistant" in caplog.text)
            assert outages()[0] == logging.WARNING
            assert set(outages()[1:]) == {logging.DEBUG}


@pytest.mark.asyncio
async def test_does_not_follow_a_redirect_to_another_server(fake_hass, caplog):
    """It would be sent the access token, and the user name and password in the URL."""
    requests = []

    def redirect(connection, request):
        requests.append(request.headers["Authorization"])
        response = connection.respond(302, "")
        response.headers["Location"] = fake_hass.url.replace("http", "ws") + "/api/websocket"
        return response

    async with serve(fake_hass.handler, "127.0.0.1", 0, process_request=redirect) as server:
        names = HomeAssistantNames(TOKEN, f"http://user:p%2Fss@127.0.0.1:{_port(server)}", retry_seconds=10)
        with caplog.at_level(logging.WARNING, logger="wyoming_openai.home_assistant"):
            names.start()
            try:
                await until(lambda: "cannot follow cross-origin redirect" in caplog.text)
            finally:
                await names.aclose()

    assert requests == ["Basic " + base64.b64encode(b"user:p/ss").decode()]
    assert fake_hass.logins == 0


@pytest.mark.asyncio
async def test_stops_after_a_rejected_token(fake_hass, watch, caplog):
    with caplog.at_level(logging.DEBUG, logger="wyoming_openai.home_assistant"):
        names = watch(token="wrong")
        await until(lambda: "rejected the access token" in caplog.text)
        # Each attempt counts as a failed login, which Home Assistant can answer by banning the address
        await asyncio.sleep(0.1)

    assert fake_hass.logins == 1
    assert names.names == ()
    errors = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(errors) == 1
    assert "Home Assistant rejected the access token: Invalid access token or password" in errors[0]
    assert "Not connecting to Home Assistant at" in errors[0]
    assert "using no Home Assistant names" in errors[0]


@pytest.mark.asyncio
async def test_stops_after_a_token_that_is_not_an_administrators(fake_hass, watch, caplog):
    fake_hass.errors["homeassistant/expose_entity/list"] = {"code": "unauthorized", "message": "Unauthorized"}

    with caplog.at_level(logging.DEBUG, logger="wyoming_openai.home_assistant"):
        names = watch()
        await until(lambda: "must belong to a Home Assistant administrator" in caplog.text)
        # Home Assistant logs an error for each command it refuses
        await asyncio.sleep(0.1)

    assert fake_hass.logins == 1
    assert names.names == ()
    errors = [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]
    assert len(errors) == 1
    assert "Not connecting to Home Assistant at" in errors[0]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("command_type", "error", "message"),
    [
        ("get_states", {"code": "unknown_error", "message": "Boom"}, "get_states failed: Boom"),
        # A command only an optional read may be missing
        ("get_states", {"code": "unknown_command", "message": "Unknown command."}, "Unknown command."),
    ],
)
async def test_reports_a_failed_command(fake_hass, watch, caplog, command_type, error, message):
    fake_hass.errors[command_type] = error

    with caplog.at_level(logging.WARNING, logger="wyoming_openai.home_assistant"):
        names = watch()
        await until(lambda: message in caplog.text)

    assert names.names == ()


@pytest.mark.asyncio
async def test_reports_an_unexpected_reply(fake_hass, watch, caplog):
    fake_hass.results["config/area_registry/list"] = [{"name": "No id"}]

    with caplog.at_level(logging.WARNING, logger="wyoming_openai.home_assistant"):
        watch()
        await until(lambda: "KeyError: 'area_id'" in caplog.text)


@pytest.mark.asyncio
async def test_reports_a_server_that_does_not_answer(fake_hass, watch, caplog):
    fake_hass.stall = True

    with caplog.at_level(logging.WARNING, logger="wyoming_openai.home_assistant"):
        watch(request_timeout=0.05)
        # Of the commands, or of the opening handshake on a machine too busy to finish it in time
        await until(lambda: "TimeoutError" in caplog.text)


@pytest.mark.asyncio
async def test_reports_a_server_that_stops_answering_during_a_read(fake_hass, watch, caplog):
    """Test a read that Home Assistant does not finish ends the connection with a report, and does not wait forever."""
    fake_hass.stall = "get_states"

    with caplog.at_level(logging.WARNING, logger="wyoming_openai.home_assistant"):
        # Plenty of time to connect, log in and subscribe, on any machine; only the read has the short limit
        names = watch(request_timeout=10, read_timeout=0.3)
        await until(lambda: "TimeoutError" in caplog.text)

    assert names.names == ()
    # It had logged in and subscribed, so it was the read that timed out
    command_types = [command["type"] for command in fake_hass.commands]
    assert "homeassistant/expose_entity/list" in command_types
    assert "get_states" in command_types


@pytest.mark.asyncio
async def test_reads_a_reply_of_more_than_a_megabyte(fake_hass, watch):
    """Test the states of a large home, which pass the websocket library's default limit for a message, are read."""
    big = {"entity_id": "sensor.big", "state": "on", "attributes": {"note": "x" * 1_200_000}}
    fake_hass.results["get_states"] = [*STATES, big]

    names = watch()

    await until(lambda: names.names == EXPECTED_NAMES)


@pytest.mark.asyncio
async def test_reports_an_unreachable_server(caplog):
    async def close(websocket):
        await websocket.close()

    async with serve(close, "127.0.0.1", 0) as server:
        port = _port(server)
    names = HomeAssistantNames(TOKEN, f"http://127.0.0.1:{port}", retry_seconds=10)
    with caplog.at_level(logging.WARNING, logger="wyoming_openai.home_assistant"):
        names.start()
        try:
            await until(lambda: "No connection to Home Assistant" in caplog.text)
        finally:
            await names.aclose()


@pytest.mark.asyncio
async def test_close_ends_the_connection(fake_hass, watch):
    names = watch()
    await until(lambda: names.names == EXPECTED_NAMES)

    await names.aclose()

    await until(lambda: not fake_hass.connections)
