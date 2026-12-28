"""BluePilot (bp-full): settings the host publishes in CarControlSP.params."""
import capnp

_READER = capnp.lib.capnp._DynamicStructReader
_seen: list = [None, {}]  # the message read last, and its settings by key


def _is_on(value) -> bool:
  v = value.decode() if isinstance(value, (bytes, bytearray)) else str(value)
  return v.strip().lower() in ("1", "true")


def published_bool(CC_SP, key: str, defaults: dict[str, bool]) -> bool:
  """The published value of a bool setting, or its default (BP7's) from defaults when the host doesn't publish it."""
  if isinstance(CC_SP, _READER):
    # a message as it came can't change, so its list is walked once and kept until the next message: the car code reads
    # some six settings a frame of card's 100 Hz loop, and each read was a walk over every setting the host publishes
    if CC_SP is not _seen[0]:
      by_key: dict = {}
      for p in CC_SP.params:
        by_key.setdefault(p.key, p.value)  # a key's first entry, as the walk below takes it
      _seen[0], _seen[1] = CC_SP, by_key
    return _is_on(_seen[1][key]) if key in _seen[1] else defaults[key]
  for p in CC_SP.params:  # a host's own type, which can change between two reads: walked at every read
    if p.key == key:
      return _is_on(p.value)
  return defaults[key]
