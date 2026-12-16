"""Minimal FIT encoder for building synthetic test fixtures.

fitdecode only reads FIT files, so the tests write their own: a handful of
messages (file_id, session, lap, record, workout, workout_step) encoded with
the field numbers, base types, scales and enum values of fitdecode's own
profile. Values are given in physical units (m, s, m/s, datetime, enum name);
the encoder applies scale/offset and resolves enum names, so a round trip
through ``parse_fit`` gives back what the test wrote.
"""

import datetime as dt
import struct
from pathlib import Path

import fitdecode.profile as profile

FIT_EPOCH = dt.datetime(1989, 12, 31, tzinfo=dt.timezone.utc)

_CRC_TABLE = (
    0x0000, 0xCC01, 0xD801, 0x1400, 0xF001, 0x3C00, 0x2800, 0xE401,
    0xA001, 0x6C00, 0x7800, 0xB401, 0x5000, 0x9C01, 0x8801, 0x4400,
)


def _crc(data: bytes, crc: int = 0) -> int:
    for byte in data:
        tmp = _CRC_TABLE[crc & 0xF]
        crc = (crc >> 4) & 0x0FFF
        crc = crc ^ tmp ^ _CRC_TABLE[byte & 0xF]
        tmp = _CRC_TABLE[crc & 0xF]
        crc = (crc >> 4) & 0x0FFF
        crc = crc ^ tmp ^ _CRC_TABLE[(byte >> 4) & 0xF]
    return crc


def _message_type(name: str):
    for num, mt in profile.MESSAGE_TYPES.items():
        if mt.name == name:
            return num, mt
    raise KeyError(name)


def _field(mt, name: str):
    for num, f in mt.fields.items():
        if f.name == name:
            return num, f
        for sf in f.subfields or []:
            if sf.name == name:
                return num, sf
    raise KeyError(f"{mt.name}.{name}")


def _base_type(field):
    t = field.type
    return t.base_type if hasattr(t, "base_type") else t


def _raw(field, value):
    """Physical value -> raw integer (or bytes for strings)."""
    t = field.type
    if isinstance(value, dt.datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=dt.timezone.utc)
        return int((value - FIT_EPOCH).total_seconds())
    if isinstance(value, str):
        enum = getattr(t, "enum", None)
        if enum:
            return next(k for k, v in enum.items() if v == value)
        return value.encode() + b"\x00"
    scale = getattr(field, "scale", None) or 1
    offset = getattr(field, "offset", None) or 0
    return int(round((value + offset) * scale))


class FitWriter:
    """Collect messages, then ``write(path)`` a valid FIT activity file."""

    def __init__(self):
        self._body = bytearray()
        self._keys = []   # every (message, field layout) seen, in order
        self._slots = {}  # local message number -> layout currently defined

    def add(self, message: str, **fields) -> None:
        gnum, mt = _message_type(message)
        layout, payload = [], bytearray()
        for name, value in fields.items():
            if value is None:
                continue
            fnum, f = _field(mt, name)
            base = _base_type(f)
            raw = _raw(f, value)
            if isinstance(raw, bytes):
                size = len(raw)
                payload += raw
            else:
                size = base.size
                payload += struct.pack("<" + base.fmt, raw)
            layout.append((fnum, size, base.identifier))

        key = (message, tuple(layout))
        if key not in self._keys:
            self._keys.append(key)
        local = self._keys.index(key) % 16
        if self._slots.get(local) != key:
            # (Re)define the local message type before its first data message.
            self._slots[local] = key
            header = bytes([0x40 | local, 0, 0]) + struct.pack("<HB", gnum, len(layout))
            self._body += header + b"".join(bytes(t) for t in layout)
        self._body += bytes([local]) + payload

    def write(self, path: Path) -> Path:
        body = bytes(self._body)
        header = struct.pack("<BBHI4s", 14, 0x20, 2132, len(body), b".FIT")
        header += struct.pack("<H", _crc(header))
        data = header + body
        Path(path).write_bytes(data + struct.pack("<H", _crc(data)))
        return Path(path)
