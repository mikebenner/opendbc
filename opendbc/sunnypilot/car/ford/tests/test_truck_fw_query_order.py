"""Truck: not BluePilot's. When another brand's answers (or the VIN) already name a Ford, the start-up firmware
query asks Ford next and stops, whichever modules answered the presence check. No other brand's requests reach
the truck in between (Toyota's ask the engine for a diagnostic session)."""
import itertools
import unittest
from unittest import mock

from opendbc.car import fw_versions
from opendbc.car.vin import is_valid_vin

VIN = "1FMJU1HT0PEA00001"  # made up: an Expedition's maker, body code and model year
PRESENT = (0x7e8, 0x70e, 0x768, 0x76c, 0x738, 0x7cc, 0x7ce)  # engine, camera, ABS, radar, steering and two others


class TestTruckFwQueryOrder(unittest.TestCase):
  def asked(self, addrs) -> list[str]:
    order: list[str] = []

    def record(*args, query_brand: str = "", **kwargs):
      order.append(query_brand)
      return []

    with mock.patch.object(fw_versions, "get_fw_versions", record):
      fw_versions.get_fw_versions_ordered(lambda wait_for_one=False: [], lambda msgs: None, lambda obd: None, VIN,
                                          {(a, None, 1) for a in addrs})
    return order

  def test_the_vin_is_one_the_matcher_takes(self):
    self.assertTrue(is_valid_vin(VIN))
    _, matches = fw_versions.match_fw_to_car([], VIN, log=False)
    self.assertEqual(matches, {"FORD_EXPEDITION_MK4"})

  def test_ford_is_asked_second_and_last_for_every_set_of_modules(self):
    for n in range(1, len(PRESENT) + 1):
      for addrs in itertools.combinations(PRESENT, n):
        order = self.asked(addrs)
        with self.subTest(addrs=[hex(a) for a in addrs]):
          self.assertLessEqual(len(order), 2)
          self.assertEqual(len(order), len(set(order)))
          if "ford" in order:
            self.assertEqual(order[-1], "ford")
          self.assertNotIn("toyota", order[1:])

  def test_the_usual_start_asks_mazda_then_ford(self):
    self.assertEqual(self.asked(PRESENT[:5]), ["mazda", "ford"])


if __name__ == "__main__":
  unittest.main()
