import unittest
import numpy as np
from pv_bess_physics import Plant, Battery, BatteryState, pv_ac_kw, minute_ramp_excess, terminal_energy_adjustment_ac_kwh

class PhysicsTests(unittest.TestCase):
    def test_pv_limits(self):
        v = pv_ac_kw(np.array([0., 100., 800., 1200., 2000.]))
        self.assertEqual(v[0], 0.)
        self.assertTrue(np.all(np.diff(v) >= -1e-7))
        self.assertTrue(np.all((v >= 0.) & (v <= 1000.)))
    def test_charge_and_discharge(self):
        s = BatteryState()
        a = s.step(900., 400.)
        self.assertAlmostEqual(a["grid_kw"], 400.)
        self.assertGreater(a["charge_kw"], 0.)
        self.assertEqual(a["discharge_kw"], 0.)
        b = s.step(0., 400.)
        self.assertGreater(b["discharge_kw"], 0.)
        self.assertEqual(b["charge_kw"], 0.)
    def test_soc_limits_and_no_grid_charge(self):
        s = BatteryState()
        for _ in range(200):
            s.step(1000., 0.)
        self.assertLessEqual(s.soc, .8 + 1e-8)
        for _ in range(300):
            s.step(0., 1000.)
        self.assertGreaterEqual(s.soc, .2 - 1e-8)
        x = s.step(0., 0.)
        self.assertEqual(x["charge_kw"], 0.)
    def test_energy_accounting(self):
        s = BatteryState()
        e0 = s.energy_kwh
        s.step(500., 0., 1./60.)
        self.assertGreater(s.energy_kwh, e0)
        self.assertTrue(np.isfinite(terminal_energy_adjustment_ac_kwh(s)))
    def test_ramp(self):
        np.testing.assert_allclose(minute_ramp_excess([0, 4, 20], 10), [0, 6])
    def test_invalid(self):
        with self.assertRaises(ValueError):
            BatteryState().step(float("nan"), 0)
        with self.assertRaises(ValueError):
            pv_ac_kw([float("nan")])

if __name__ == "__main__":
    unittest.main()
