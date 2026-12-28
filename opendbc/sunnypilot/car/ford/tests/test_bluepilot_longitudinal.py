"""BluePilot (bp-full): Ford highway following (sunnypilot/car/ford/bluepilot/longitudinal_ext.py)."""
import random
import unittest
from types import SimpleNamespace as NS

from opendbc.can import CANPacker, CANParser
from opendbc.car import Bus, gen_empty_fingerprint, structs
from opendbc.car.ford.fordcan import CanBus
from opendbc.car.ford.interface import CarInterface
from opendbc.car.ford.values import CAR, DBC, CarControllerParams
from opendbc.sunnypilot.car.ford.bluepilot.longitudinal_ext import LongitudinalExt

MPH = 0.44704


def cc_sp(lead=None, **params):
  lead_ns = NS(**{"status": lead is not None, "dRel": 0.0, "vRel": 0.0, "vLead": 0.0, "aLeadK": 0.0, **(lead or {})})
  return NS(leadOne=lead_ns, params=[NS(key=k, value=v) for k, v in params.items()])


def cs(mph, gas=False, brake=False):
  return NS(out=NS(vEgo=mph * MPH, gasPressed=gas, brakePressed=brake))


ACTIVE = NS(longActive=True)


class TestLongitudinalExt(unittest.TestCase):
  def setUp(self):
    self.ext = LongitudinalExt()

  def run_at(self, mph, op_accel, op_gas, lead=None, pitch=0.0, frames=1, **params):
    for _ in range(frames):
      out = self.ext.update(ACTIVE, cc_sp(lead, **params), cs(mph), op_accel, op_gas, pitch)
    return out

  def test_below_50_mph_is_upstream_accel(self):
    accel, gas, brake, precharge = self.run_at(40, -1.0, CarControllerParams.INACTIVE_GAS)
    self.assertEqual(accel, -1.0)
    self.assertTrue(brake and precharge)

  def test_speed_deadband(self):
    self.run_at(51, 0.5, 0.5)
    self.assertTrue(self.ext.bp_speed_allow)
    self.run_at(47, 0.5, 0.5)
    self.assertTrue(self.ext.bp_speed_allow)  # stays on until below 45
    self.run_at(44, 0.5, 0.5)
    self.assertFalse(self.ext.bp_speed_allow)

  def test_gaining_close_cuts_gas(self):
    lead = dict(dRel=30.0, vRel=-2.0, vLead=28.0)  # 1.2 s at 55 mph, closing
    accel, gas, _, _ = self.run_at(55, 0.3, 0.3, lead)
    self.assertEqual(gas, 0.0)

  def test_gaining_gas_cut_ends_at_1_5_s(self):
    # 55 mph = 24.5872 m/s: 35.65 m is 1.45 s, 36.8808 m exactly 1.5 s, 38.11 m 1.55 s
    self.assertEqual(36.8808 / cs(55).out.vEgo, 1.5)  # else the exact-boundary case goes soft
    for d_rel, expected_gas in ((35.65, 0.0), (36.8808, 0.3), (38.11, 0.3)):
      with self.subTest(d_rel=d_rel):
        self.ext = LongitudinalExt()
        _, gas, _, _ = self.run_at(55, 0.3, 0.3, dict(dRel=d_rel, vRel=-2.0, vLead=28.0))
        self.assertEqual(gas, expected_gas)

  def test_gaining_starts_below_minus_0_1(self):
    # 1.2 s gap: gaining cuts gas to 0, pacing caps it at 0.2
    for v_rel, expected_gas in ((-0.15, 0.0), (-0.1, 0.2)):
      with self.subTest(v_rel=v_rel):
        self.ext = LongitudinalExt()
        _, gas, _, _ = self.run_at(55, 0.3, 0.3, dict(dRel=30.0, vRel=v_rel, vLead=28.0))
        self.assertAlmostEqual(gas, expected_gas)

  def test_pacing_ends_at_plus_0_1(self):
    # 1.2 s gap: pacing caps gas at 0.2, a trailing lead lets it through
    for v_rel, expected_gas in ((0.1, 0.2), (0.15, 0.3)):
      with self.subTest(v_rel=v_rel):
        self.ext = LongitudinalExt()
        _, gas, _, _ = self.run_at(55, 0.3, 0.3, dict(dRel=30.0, vRel=v_rel, vLead=28.0))
        self.assertAlmostEqual(gas, expected_gas)

  def test_pacing_caps_gas(self):
    lead = dict(dRel=50.0, vRel=0.0, vLead=25.0)
    _, gas, _, _ = self.run_at(55, 1.0, 1.0, lead)
    self.assertAlmostEqual(gas, 0.2)

  def test_pacing_downhill_gas_not_below_zero(self):
    # a 5 % downhill (-0.5 m/s^2 from the slope) takes the pacing cap 0.2 + slope below the floor of 0
    lead = dict(dRel=50.0, vRel=0.0, vLead=25.0)
    _, gas, brake, _ = self.run_at(55, 0.3, 0.3, lead, pitch=-0.5)
    self.assertFalse(brake)
    self.assertEqual(gas, 0.0)

  def test_pacing_uphill_cap_rises(self):
    lead = dict(dRel=50.0, vRel=0.0, vLead=25.0)
    _, gas, _, _ = self.run_at(55, 1.0, 1.0, lead, pitch=0.5)
    self.assertAlmostEqual(gas, 0.7)

  def test_slow_lead_is_upstream(self):
    lead = dict(dRel=50.0, vRel=0.0, vLead=15.0)  # lead under 40 mph
    _, gas, _, _ = self.run_at(55, 1.0, 1.0, lead)
    self.assertEqual(gas, 1.0)

  def test_braking_ramps_in(self):
    lead = dict(dRel=60.0, vRel=-1.0, vLead=24.0)  # far, slow closing: rate limit applies
    accel, _, _, _ = self.run_at(55, -1.0, CarControllerParams.INACTIVE_GAS, lead)
    self.assertAlmostEqual(accel, -0.002)

  def test_braking_ramp_starts_at_zero(self):
    # a wound-up positive request doesn't delay the start of braking
    lead = dict(dRel=60.0, vRel=-1.0, vLead=24.0)
    self.run_at(55, 1.4, 1.4, lead)
    accel, _, _, _ = self.run_at(55, -1.0, CarControllerParams.INACTIVE_GAS, lead)
    self.assertAlmostEqual(accel, -0.002)

  def test_fast_closing_skips_ramp(self):
    # 55 mph, 30 m behind a lead 3 m/s slower: matching its speed by the 0.8 s gap takes about -0.5 m/s^2
    lead = dict(dRel=30.0, vRel=-3.0, vLead=21.6)
    accel, _, brake, _ = self.run_at(55, -1.0, CarControllerParams.INACTIVE_GAS, lead)
    self.assertEqual(accel, -1.0)
    self.assertTrue(brake)

  def test_braking_lead_skips_ramp(self):
    # pacing a lead that brakes at -0.6 m/s^2: coasting can't keep up
    lead = dict(dRel=35.0, vRel=0.0, vLead=24.6, aLeadK=-0.6)
    accel, _, _, _ = self.run_at(55, -0.8, CarControllerParams.INACTIVE_GAS, lead)
    self.assertEqual(accel, -0.8)

  def test_slow_closing_keeps_ramp(self):
    # a lead 1 m/s slower, 35 m ahead: coasting is enough, the ramp stays
    lead = dict(dRel=35.0, vRel=-1.0, vLead=23.6, aLeadK=-0.1)
    accel, _, _, _ = self.run_at(55, -0.5, CarControllerParams.INACTIVE_GAS, lead)
    self.assertAlmostEqual(accel, -0.002)

  def test_no_lead_holds_accel(self):
    # BP7 behavior, ported as-is (#16 follow-up)
    accel, _, brake, _ = self.run_at(55, -1.0, CarControllerParams.INACTIVE_GAS, frames=3)
    self.assertEqual(accel, 0.0)
    self.assertFalse(brake)

  def test_disabled_is_upstream_accel(self):
    lead = dict(dRel=30.0, vRel=-2.0, vLead=28.0)
    accel, gas, _, _ = self.run_at(55, 0.3, 0.3, lead, disable_BP_long_UI=b"1")
    self.assertEqual((accel, gas), (0.3, 0.3))

  def test_downhill_compensation_off(self):
    # -0.1 accel on a downhill: with compensation the pitch pushes it into braking; without, it doesn't
    _, _, brake, _ = self.run_at(40, -0.1, CarControllerParams.INACTIVE_GAS, pitch=-0.5)
    self.assertTrue(brake)
    self.ext = LongitudinalExt()
    _, _, brake, _ = self.run_at(40, -0.1, CarControllerParams.INACTIVE_GAS, pitch=-0.5, disable_downhill_comp_UI=b"1")
    self.assertFalse(brake)

  def test_downhill_compensation_off_holds_a_brake_that_is_on(self):
    def run(accel, pitch, gas=CarControllerParams.INACTIVE_GAS):
      return self.run_at(40, accel, gas, pitch=pitch, disable_downhill_comp_UI=b"1")
    self.assertFalse(run(-0.1, -0.5)[2])         # the slope alone still does not start the brake
    self.assertTrue(run(-0.2, -0.5)[2])          # a request for braking does
    self.assertTrue(run(-0.05, -0.5)[2])         # the request eases: on the downhill the brake holds
    _, gas, brake, precharge = run(0.3, -0.5, gas=0.3)
    self.assertTrue(brake and precharge)         # also at a request the slope more than covers,
    self.assertEqual(gas, CarControllerParams.INACTIVE_GAS)  # and with no gas against it
    self.assertFalse(run(0.45, -0.5, gas=0.45)[2])  # until request and slope together pass the release value
    self.assertFalse(run(-0.1, -0.5)[2])         # and it does not come back by itself
    self.assertTrue(run(-0.2, -0.02)[2])         # a slight downgrade: held a little longer than on the level
    self.assertTrue(run(-0.05, -0.02)[2])
    self.assertFalse(run(-0.03, -0.02)[2])

  def test_downhill_compensation_off_level_and_uphill_release_on_the_request(self):
    off = {"disable_downhill_comp_UI": b"1"}
    for pitch, on, held, released in ((0.0, -0.2, -0.1, -0.05), (0.1, -0.3, -0.2, -0.15)):
      with self.subTest(pitch=pitch):
        self.ext = LongitudinalExt()
        for accel, flag in ((on, True), (held, True), (released, False)):
          self.assertEqual(self.run_at(40, accel, CarControllerParams.INACTIVE_GAS, pitch=pitch, **off)[2], flag)

  def test_brake_flag_against_the_rule_before_the_hold(self):
    # The rule before, written out: on below -0.14, off above -0.06, on request plus slope; with compensation off a
    # downhill's slope is left out. Over mixed histories: compensation on gives that flag exactly; compensation off
    # gives it or more, and more only on a downhill.
    rng, held = random.Random(7), 0
    for trial in range(200):
      setting = b"1" if trial % 2 else b"0"
      ext, before = LongitudinalExt(), False
      accel = pitch = 0.
      for i in range(300):
        if i == 0 or rng.random() < 0.05:
          pitch = rng.choice((-0.6, -0.3, -0.12, -0.02, 0.0, 0.0, 0.05, 0.3))
        if i == 0 or rng.random() < 0.3:
          accel = round(rng.uniform(-0.4, 0.4), 2)
        active = rng.random() > 0.01
        value = accel + (0. if setting == b"1" and pitch < 0 else pitch)
        before = False if value > -0.06 or not active else True if value < -0.14 else before
        got = self.ext_update(ext, active, setting, accel, pitch)
        if setting == b"0":
          self.assertEqual(got, before, (trial, i))
        else:
          self.assertTrue(got or not before, (trial, i))
          if got and not before:
            held += 1
            self.assertLess(pitch, 0., (trial, i))
            self.assertLessEqual(accel + pitch, -0.06, (trial, i))
    self.assertGreater(held, 1000)

  @staticmethod
  def ext_update(ext, active, setting, accel, pitch):
    params = cc_sp(disable_downhill_comp_UI=setting, disable_BP_long_UI=b"1")
    return ext.update(NS(longActive=active), params, cs(40), accel, CarControllerParams.INACTIVE_GAS, pitch)[2]

  def test_a_hold_ends_where_the_downhill_ends(self):
    off = {"disable_downhill_comp_UI": b"1"}
    # held past the request's own release value: on level road the request alone decides again, as it always did
    self.run_at(40, -0.2, CarControllerParams.INACTIVE_GAS, pitch=-0.5, frames=3, **off)
    self.assertTrue(self.run_at(40, -0.05, CarControllerParams.INACTIVE_GAS, pitch=-0.5, **off)[2])
    self.assertFalse(self.run_at(40, -0.10, CarControllerParams.INACTIVE_GAS, pitch=0.0, **off)[2])
    self.assertFalse(self.run_at(40, -0.10, CarControllerParams.INACTIVE_GAS, pitch=-0.5, **off)[2])  # and it does not return
    # a brake the request never let go of stays on as the road levels, also as it always did
    self.ext = LongitudinalExt()
    self.run_at(40, -0.2, CarControllerParams.INACTIVE_GAS, pitch=-0.5, frames=3, **off)
    self.assertTrue(self.run_at(40, -0.10, CarControllerParams.INACTIVE_GAS, pitch=-0.5, **off)[2])
    self.assertTrue(self.run_at(40, -0.10, CarControllerParams.INACTIVE_GAS, pitch=0.0, frames=100, **off)[2])
    self.assertFalse(self.run_at(40, -0.05, CarControllerParams.INACTIVE_GAS, pitch=0.0, **off)[2])

  def test_bp_long_handing_back_does_not_start_a_brake_on_a_downhill(self):
    # BP longitudinal sends its own flag above 50 mph behind a lead over 40 mph. While it does, the flag it replaces
    # must not hold against the slope unseen and come on as BP longitudinal lets go (the lead drops under 40 mph).
    sent = []
    for i in range(220):
      v_lead = 18.15 - 0.002 * i
      lead = {"dRel": 125 - 0.1 * i, "vRel": v_lead - 23., "vLead": v_lead}
      accel = min(0.03, -0.2 + 0.01 * max(i - 42, 0))
      out = self.ext.update(ACTIVE, cc_sp(lead, disable_downhill_comp_UI=b"1"), cs(23 / MPH), accel, accel, -0.12)
      sent.append((out[2], out[3], out[1]))
    self.assertGreater(18.15 - 0.002 * 219, 0.)
    self.assertLess((18.15 - 0.002 * 136) / MPH, 40.)   # handed back within the run
    self.assertFalse(any(brake or precharge for brake, precharge, _ in sent))
    self.assertEqual(sent[-1][2], 0.03)

  def test_a_hold_does_not_outlive_bp_long_taking_over(self):
    # A hold that began properly (lead under 40 mph: the planner's flag is sent), the request easing into the band
    # between the on and release values, then BP longitudinal sending its own flag (off) for two seconds: when it
    # hands back, the brake must not return without the request asking for it.
    for band, bp_precharge in ((-0.10, False), (-0.13, True)):
      with self.subTest(band=band):
        self.ext, sent = LongitudinalExt(), []
        for i in range(350):
          v_lead = 18 - 0.002 * abs(i - 200)
          lead = {"dRel": 140 - 0.1 * i, "vRel": v_lead - 23., "vLead": v_lead}
          accel = -0.20 if i < 40 else -0.03 if i < 90 else band
          out = self.ext.update(ACTIVE, cc_sp(lead, disable_downhill_comp_UI=b"1"), cs(23 / MPH), accel, accel, -0.12)
          sent.append((v_lead / MPH > 40., out[2], out[3]))
        own = [i for i, (bp, _, _) in enumerate(sent) if not bp]
        theirs = [i for i, (bp, _, _) in enumerate(sent) if bp]
        self.assertGreater(len(theirs), 100)
        self.assertTrue(all(sent[i][1] for i in own if 2 < i < theirs[0]))        # held on the downhill before
        self.assertFalse(any(sent[i][1] for i in theirs))                         # BP longitudinal: no brake flag
        self.assertEqual(any(sent[i][2] for i in theirs), bp_precharge)
        self.assertFalse(any(sent[i][1] for i in own if i > theirs[-1]))          # and none when it hands back

  def test_bp_long_handing_back_keeps_a_brake_that_was_being_sent(self):
    off = {"disable_downhill_comp_UI": b"1"}
    lead = {"dRel": 60., "vRel": -3., "vLead": 24.}
    for _ in range(200):  # BP longitudinal ramps the brake in and sends it
      out = self.ext.update(ACTIVE, cc_sp(lead, **off), cs(27 / MPH), -1.0, CarControllerParams.INACTIVE_GAS, -0.5)
    self.assertTrue(out[2])
    slow = {"dRel": 60., "vRel": -10., "vLead": 17.}  # the lead under 40 mph: back to the planner's flag
    out = self.ext.update(ACTIVE, cc_sp(slow, **off), cs(27 / MPH), -1.0, CarControllerParams.INACTIVE_GAS, -0.5)
    self.assertTrue(out[2])
    out = self.ext.update(ACTIVE, cc_sp(slow, **off), cs(27 / MPH), -0.05, CarControllerParams.INACTIVE_GAS, -0.5)
    self.assertTrue(out[2])  # and it holds against the downhill from there

  def test_brake_flag_ends_with_long_control(self):
    off = {"disable_downhill_comp_UI": b"1"}
    self.assertTrue(self.run_at(40, -0.2, CarControllerParams.INACTIVE_GAS, pitch=-0.5, **off)[2])
    out = self.ext.update(NS(longActive=False), cc_sp(**off), cs(40), 0.0, CarControllerParams.INACTIVE_GAS, -0.5)
    self.assertFalse(out[2])
    self.assertFalse(self.run_at(40, -0.1, CarControllerParams.INACTIVE_GAS, pitch=-0.5, **off)[2])

  def test_no_gas_while_braking(self):
    _, gas, brake, _ = self.run_at(40, -1.0, 0.4)
    self.assertTrue(brake)
    self.assertEqual(gas, CarControllerParams.INACTIVE_GAS)


class TestCameraAebTorqueCut(unittest.TestCase):
  """Under openpilot longitudinal the camera's ACCDATA never reaches the car: the camera's AEB engine-torque cut
  (CmbbEngTqMn_B_Rq) is copied into openpilot's ACCDATA, as the camera's AEB brake request (ACCDATA_2) reaches the ABS."""
  CARS = (CAR.FORD_F_150_MK14, CAR.FORD_EXPLORER_MK6, CAR.FORD_MAVERICK_MK1)

  def _sent_bits(self, car, camera_bits):
    """openpilot's CmbbEngTqMn_B_Rq in each ACCDATA it sends while the camera sends each of camera_bits for 0.1 s."""
    fingerprint = gen_empty_fingerprint()
    fingerprint[0][0x5A] = 8  # Gear_Shift_by_Wire_FD1: an automatic
    CP = CarInterface.get_params(car, fingerprint, [], True, False, False)
    self.assertTrue(CP.openpilotLongitudinalControl)
    CI = CarInterface(CP, structs.CarParamsSP())
    packer = CANPacker(DBC[car][Bus.pt])
    can = CanBus(CP)
    CC = structs.CarControl(enabled=True, longActive=True).as_reader()
    sent, frame = [], 0
    for bit in camera_bits:
      for _ in range(10):
        frame += 1
        t = frame * 10_000_000
        msgs = [] if bit is None else [packer.make_can_msg("ACCDATA", can.camera, {"CmbbEngTqMn_B_Rq": bit})]
        CI.update([(t, msgs)])
        _, sends = CI.apply(CC, structs.CarControlSP(), t)
        for addr, dat, bus in sends:
          if addr == 0x186 and bus == can.main:
            parser = CANParser(DBC[car][Bus.pt], [("ACCDATA", float('nan'))], can.main)
            parser.update([(t, [(addr, dat, bus)])])
            sent.append((bit, parser.vl["ACCDATA"]["CmbbEngTqMn_B_Rq"]))
    return sent

  def test_stale_cut_expires_and_recovers(self):
    # Ten missing 50 Hz messages. The last fresh request was at 0.20 s.
    sent = self._sent_bits(CAR.FORD_F_150_MK14, (0, 1, None, None, None, 1))
    self.assertEqual([out for _, out in sent[10:]], [1] * 10 + [0] * 5 + [1] * 5)

  def test_passed_on(self):
    for car in self.CARS:
      with self.subTest(car=str(car)):
        # the first 0.1 s registers the camera's message; after it, each ACCDATA carries the camera's bit
        sent = self._sent_bits(car, (0, 0, 1, 1, 0))[5:]  # 5 ACCDATA a 0.1 s
        self.assertTrue(any(bit for bit, _ in sent))
        for bit, out in sent:
          self.assertEqual(out, bit)


if __name__ == '__main__':
  unittest.main()
