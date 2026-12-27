"""BluePilot: regen coasting in sunnypilot/car/ford/bluepilot/longitudinal_ext.py and its gates."""
import unittest
from types import SimpleNamespace as NS

from opendbc.car import structs

from opendbc.car.ford.values import CarControllerParams
from opendbc.sunnypilot.car.ford.bluepilot.carstate_ext import (FORD_FLAG_BP_CHARGING_DATA, FORD_FLAG_BP_HEV_CLUSTER_DATA)
from opendbc.sunnypilot.car.ford.bluepilot.interfaces_ext import apply_regen_safety_param
from opendbc.sunnypilot.car.ford.bluepilot.longitudinal_ext import (BRAKE_REGEN, BRAKE_STOCK, LongitudinalExt, REGEN_PLAN_FLOOR,
                                                                    RegenShortfallMonitor, regen_decel, regen_floor,
                                                                    regen_request, regen_thresholds)
from opendbc.sunnypilot.car.ford.bluepilot.values_bp import FORD_REGEN_MASS_KG, REGEN_MIN_GAS, FordSafetyFlagsBP

INACTIVE = CarControllerParams.INACTIVE_GAS
MIN_GAS = CarControllerParams.MIN_GAS


def make(flags=FORD_FLAG_BP_HEV_CLUSTER_DATA, deep=False, car='FORD_MUSTANG_MACH_E_MK1'):
  CP = NS(flags=flags, carFingerprint=car)
  CP_SP = NS(safetyParam=FordSafetyFlagsBP.REGEN_BLEND if deep else 0)
  return LongitudinalExt(CP, CP_SP)


def step(ext, accel, gas, regen=True, v=15.0, limit_kw=None, a_ego=0.0, stopping=False, pitch=0.0, **params):
  cc_sp = NS(leadOne=NS(status=False, dRel=0.0, vRel=0.0, vLead=0.0),
             params=[NS(key="BPLongRegenBlend", value="1" if regen else "0")] + [NS(key=k, value=v_) for k, v_ in params.items()])
  cs = NS(out=NS(vEgo=v, aEgo=a_ego, gasPressed=False, brakePressed=False), bp=NS(regen_power_limit_kw=limit_kw))
  return ext.update(NS(longActive=True), cc_sp, cs, accel, gas, pitch, stopping)


class TestRegenHandsBack(unittest.TestCase):
  def test_regen_ending_does_not_start_a_brake_on_a_downhill(self):
    # Regen coasting sends its own flag. With downhill compensation off, the flag it replaces must not hold against
    # the slope unseen and come on when regen ends (under 3 m/s).
    for deep in (False, True):
      with self.subTest(deep=deep):
        ext, sent = make(deep=deep), []
        off = {"disable_downhill_comp_UI": "1", "disable_BP_long_UI": "1"}
        for i in range(151):
          v, accel = (3.24 - 0.004 * i, -0.2) if i < 50 else (3.04 - 0.0004 * (i - 50), -0.02)
          out = step(ext, accel, accel, v=v, pitch=-0.12, **off)
          sent.append((out[2], out[3], out[1]))
        self.assertFalse(any(brake or precharge for brake, precharge, _ in sent))
        self.assertAlmostEqual(sent[-1][2], -0.02)   # regen has ended: the planner's request goes out as gas

  def test_a_hold_does_not_outlive_regen_taking_over(self):
    # Under 3 m/s the planner's flag is sent and holds on the downhill; the request eases into the band between the
    # on and release values; regen coasting takes over above 3 m/s and sends no brake; back under 3 m/s the brake
    # must not return without the request asking for it.
    for deep in (False, True):
      with self.subTest(deep=deep):
        ext, sent = make(deep=deep), []
        off = {"disable_downhill_comp_UI": "1", "disable_BP_long_UI": "1"}
        for i in range(235):
          v = 2.9 if i < 15 else 2.9 + 0.0015 * (i - 15) if i < 65 else 2.975 + 0.001 * (i - 65) if i < 135 else 3.045 - 0.001 * (i - 135)
          accel = -0.20 if i < 15 else 0.03 if i < 65 else -0.10
          out = step(ext, accel, accel, v=v, pitch=-0.12, **off)
          sent.append((v > 3.0, out[2]))
        regen = [i for i, (r, _) in enumerate(sent) if r]
        self.assertGreater(len(regen), 50)
        self.assertTrue(all(b for i, (r, b) in enumerate(sent) if not r and i < regen[0]))   # held before regen
        self.assertFalse(any(sent[i][1] for i in regen))
        self.assertFalse(any(b for i, (r, b) in enumerate(sent) if i > regen[-1]))            # none when it hands back


class TestRegenMath(unittest.TestCase):
  def test_request_calibration_and_inverse(self):
    self.assertEqual(regen_request(-0.2), -0.2)
    self.assertAlmostEqual(regen_request(-1.0), -1.35)
    self.assertAlmostEqual(regen_request(REGEN_PLAN_FLOOR), REGEN_MIN_GAS)
    for d in (-0.1, -0.5, -1.0, REGEN_PLAN_FLOOR):
      self.assertAlmostEqual(regen_decel(regen_request(d)), d)

  def test_floor_follows_the_pack_limit(self):
    self.assertEqual(regen_floor(-1.0, None, 25.0, 2300.), -1.0)
    self.assertEqual(regen_floor(-1.0, 100.0, 25.0, 2300.), -1.0)
    self.assertAlmostEqual(regen_floor(-1.0, 20.0, 25.0, 2300.), -0.95 * 20000 / (2300 * 25.0))
    self.assertEqual(regen_floor(-1.0, 0.0, 25.0, 2300.), 0.0)

  def test_thresholds_move_in_when_the_pack_limits_regen(self):
    self.assertEqual(regen_thresholds(-0.5, -0.5), BRAKE_REGEN)
    t = regen_thresholds(-0.2, -0.5)
    self.assertGreater(t.on, BRAKE_REGEN.on)
    self.assertLessEqual(t.on, BRAKE_STOCK.on)

  def test_shortfall_needs_a_sustained_gap(self):
    m = RegenShortfallMonitor()
    fired = [m.update(-1.0, 0.0) for _ in range(300)]
    self.assertFalse(fired[m.HOLD_FRAMES - 2])
    self.assertTrue(fired[-1])
    m.reset(0.0)
    self.assertFalse(any(m.update(-1.0, -1.0) for _ in range(300)))  # delivered: no shortfall


class TestRegenGates(unittest.TestCase):
  def test_regen_off_is_the_old_behavior(self):
    ext = make()
    _, gas, brake, _ = step(ext, -0.1, -0.1, regen=False)
    self.assertEqual((gas, brake), (-0.1, False))  # within the stock floor and brake threshold: as before
    _, gas, brake, _ = step(ext, -0.3, -0.3, regen=False)
    self.assertEqual((gas, brake), (INACTIVE, True))  # the brake flag excludes propulsion, as before
    self.assertEqual(ext.accel_pred, INACTIVE)  # AccPrpl_A_Pred stays -5.0 unless regen mirrors it
    _, gas, _, _ = step(ext, -0.8, -0.8, regen=False)
    self.assertEqual(gas, INACTIVE)  # below the floor: propulsion off, the brake carries it

  def test_ice_never_regens(self):
    ext = make(flags=0)
    _, gas, _, _ = step(ext, -0.8, -0.8)
    self.assertEqual(gas, INACTIVE)  # the toggle does nothing without hybrid/EV data
    self.assertEqual(ext.accel_pred, INACTIVE)

  def test_shallow_regen_on_a_hybrid_stops_at_the_stock_floor(self):
    ext = make()
    accel, gas, brake, _ = step(ext, -0.3, -0.3)
    self.assertEqual((gas, brake), (-0.3, False))
    self.assertEqual(ext.accel_pred, -0.3)
    for _ in range(3):
      accel, gas, brake, _ = step(ext, -1.0, -1.0)
    self.assertTrue(brake and gas == INACTIVE)  # past the -0.5 floor: friction brakes

  def test_a_hybrid_brakes_earlier_than_an_ev(self):
    hybrid = make(car='FORD_F_150_MK14')
    for accel, expected in ((-0.28, False), (-0.32, True), (-0.20, True), (-0.10, False)):  # on below -0.30, off above -0.15
      _, _, brake, _ = step(hybrid, accel, accel)
      self.assertEqual(brake, expected, accel)
    for car in ('FORD_F_150_LIGHTNING_MK1', 'FORD_MUSTANG_MACH_E_MK1', 'FORD_MUSTANG_MACH_E_MK1_5'):
      _, gas, brake, _ = step(make(car=car), -0.5, -0.5)
      self.assertEqual((gas, brake), (-0.5, False), car)

  def test_deep_regen_needs_the_init_flag(self):
    accel, gas, brake, _ = step(make(deep=True), -1.0, -1.0)
    self.assertFalse(brake)
    self.assertAlmostEqual(gas, regen_request(-1.0))
    accel, gas, brake, _ = step(make(deep=False), -1.0, -1.0)
    self.assertTrue(brake)

  def test_low_speed_and_stopping_are_not_regen(self):
    _, _, brake, _ = step(make(deep=True), -1.0, -1.0, v=2.0)
    self.assertTrue(brake)
    _, _, brake, _ = step(make(deep=True), -1.0, -1.0, stopping=True)
    self.assertTrue(brake)

  def test_a_full_pack_pushes_decel_to_the_friction_brakes(self):
    _, gas, brake, _ = step(make(deep=True), -0.8, -0.8, limit_kw=5.0)
    self.assertTrue(brake and gas == INACTIVE)

  def test_mass_table_covers_both_mach_e_generations(self):
    self.assertEqual(FORD_REGEN_MASS_KG['FORD_MUSTANG_MACH_E_MK1'], FORD_REGEN_MASS_KG['FORD_MUSTANG_MACH_E_MK1_5'])

  def test_the_panda_bit_needs_a_bev_with_a_pack_limit_and_the_toggle(self):
    for flags, toggle, expected in ((FORD_FLAG_BP_CHARGING_DATA, "1", True), (FORD_FLAG_BP_CHARGING_DATA, "0", False),
                                    (FORD_FLAG_BP_HEV_CLUSTER_DATA, "1", False), (0, "1", False)):
      CP_SP = structs.CarParamsSP()
      apply_regen_safety_param(structs.CarParams(brand="ford", flags=flags), CP_SP, {"BPLongRegenBlend": toggle})
      self.assertEqual(bool(CP_SP.safetyParam & FordSafetyFlagsBP.REGEN_BLEND), expected, (flags, toggle))
    CP_SP = structs.CarParamsSP()
    apply_regen_safety_param(structs.CarParams(brand="toyota", flags=FORD_FLAG_BP_CHARGING_DATA), CP_SP, {"BPLongRegenBlend": "1"})
    self.assertEqual(CP_SP.safetyParam, 0)


if __name__ == "__main__":
  unittest.main()
