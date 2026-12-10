import unittest

from stormlab_sim import SimulationRequest, run_simulation


class StormLabSimulationTests(unittest.TestCase):
    def test_grid_dimensions_and_simulation_label(self):
        result = run_simulation(SimulationRequest(seed=123, grid_width=40, grid_height=20))
        self.assertTrue(result["simulation_only"])
        self.assertEqual(len(result["environment"]["cape_jkg"]), 20)
        self.assertEqual(len(result["environment"]["cape_jkg"][0]), 40)
        self.assertEqual(len(result["radar"]["reflectivity_dbz"]), 20)

    def test_same_seed_replays_environment_but_not_event_identity(self):
        a = run_simulation(SimulationRequest(seed=9876, grid_width=40, grid_height=20))
        b = run_simulation(SimulationRequest(seed=9876, grid_width=40, grid_height=20))
        self.assertEqual(a["environment"], b["environment"])
        self.assertEqual(a["radar"], b["radar"])
        self.assertNotEqual(a["run_id"], b["run_id"])
        if a["storms"] and b["storms"]:
            self.assertNotEqual(a["storms"][0]["event_id"], b["storms"][0]["event_id"])

    def test_scenario_presets_return_valid_fields(self):
        for scenario in ("spring_supercell", "high_shear_low_cape", "cap_bust", "squall_line", "dryline", "quiet_day"):
            result = run_simulation(SimulationRequest(scenario=scenario, seed=2026, grid_width=40, grid_height=20))
            self.assertEqual(result["scenario"], scenario)
            self.assertIn("cold_front", result["boundaries"])
            self.assertIn("warm_front", result["boundaries"])
            self.assertIn("dryline", result["boundaries"])
            for storm in result["storms"]:
                self.assertIn(storm["mode"], ("supercell", "organized multicell", "pulse / multicell"))
                self.assertGreaterEqual(storm["reflectivity_dbz"], 10)
                self.assertLessEqual(storm["reflectivity_dbz"], 75)


if __name__ == "__main__":
    unittest.main()
