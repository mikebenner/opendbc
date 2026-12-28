"""BluePilot: published_bool reads a setting from what the host published this frame (bluepilot/published.py)."""
import os
import tempfile
import unittest

import capnp

from opendbc.car import structs
from opendbc.sunnypilot.car.ford.bluepilot import published
from opendbc.sunnypilot.car.ford.bluepilot.published import published_bool

DEFAULTS = {"a": False, "b": True, "c": False}

# a message with the same params list as sunnypilot's CarControlSP, for reading it the way card hands it over
SCHEMA = """@0xd1e9f0a3b5c7e911;
struct Message {
  params @0 :List(Param);
  struct Param {
    key @0 :Text;
    value @1 :Data;
  }
}
"""


def load_schema():
  with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "published_test.capnp")
    with open(path, "w") as f:
      f.write(SCHEMA)
    return capnp.load(path)


class TestPublishedBool(unittest.TestCase):
  @classmethod
  def setUpClass(cls):
    cls.schema = load_schema()

  def message(self, pairs):
    msg = self.schema.Message.new_message()
    params = msg.init("params", len(pairs))
    for p, (key, value) in zip(params, pairs, strict=True):
      p.key, p.value = key, value
    return msg

  def host_type(self, pairs):
    return structs.CarControlSP(params=[structs.CarControlSP.Param(key=k, value=v) for k, v in pairs])

  def check(self, make):
    for value, on in ((b"1", True), (b"0", False), (b"true", True), (b" True ", True), (b"false", False), (b"", False), (b"2", False)):
      with self.subTest(value=value):
        self.assertEqual(published_bool(make([("a", value)]), "a", DEFAULTS), on)
    cc_sp = make([("a", b"1"), ("b", b"0")])
    self.assertTrue(published_bool(cc_sp, "a", DEFAULTS))
    self.assertFalse(published_bool(cc_sp, "b", DEFAULTS))
    self.assertFalse(published_bool(cc_sp, "c", DEFAULTS))  # not published: the default
    self.assertTrue(published_bool(make([]), "b", DEFAULTS))  # nothing published: the default
    self.assertTrue(published_bool(make([("a", b"1"), ("a", b"0")]), "a", DEFAULTS))  # a key twice: its first entry

  def test_host_type(self):
    self.check(self.host_type)

  def test_message_reader(self):
    self.check(lambda pairs: self.message(pairs).as_reader())

  def test_message_builder(self):
    self.check(self.message)

  def test_host_type_changed_between_reads(self):
    cc_sp = self.host_type([("a", b"0")])
    self.assertFalse(published_bool(cc_sp, "a", DEFAULTS))
    cc_sp.params[0].value = b"1"
    self.assertTrue(published_bool(cc_sp, "a", DEFAULTS))
    cc_sp.params = []
    self.assertFalse(published_bool(cc_sp, "a", DEFAULTS))

  def test_builder_changed_between_reads(self):
    msg = self.message([("a", b"0")])
    self.assertFalse(published_bool(msg, "a", DEFAULTS))
    msg.params[0].value = b"1"
    self.assertTrue(published_bool(msg, "a", DEFAULTS))

  def test_next_message_is_read_again(self):
    first, second = self.message([("a", b"1")]).as_reader(), self.message([("a", b"0"), ("c", b"1")]).as_reader()
    for _ in range(2):  # back and forth: each message gives its own values
      self.assertTrue(published_bool(first, "a", DEFAULTS))
      self.assertFalse(published_bool(first, "c", DEFAULTS))
      self.assertFalse(published_bool(second, "a", DEFAULTS))
      self.assertTrue(published_bool(second, "c", DEFAULTS))

  def test_message_reader_is_walked_once(self):
    reader = self.message([("a", b"1"), ("b", b"0")]).as_reader()
    self.assertTrue(published_bool(reader, "a", DEFAULTS))
    self.assertIs(published._seen[0], reader)
    kept = published._seen[1]
    for key in ("a", "b", "c"):
      published_bool(reader, key, DEFAULTS)
    self.assertIs(published._seen[1], kept)  # the same lookup served every read of this message


if __name__ == "__main__":
  unittest.main()
