import argparse
import unittest
from types import SimpleNamespace

from scripts.rsl_rl.cli_args import add_rsl_rl_args, update_rsl_rl_cfg


class TestRunSelection(unittest.TestCase):
    def setUp(self):
        self.parser = argparse.ArgumentParser()
        self.parser.add_argument("--task", default="Unitree-G1-Play")
        add_rsl_rl_args(self.parser)
        self.cfg = SimpleNamespace(experiment_name="preset", logger="tensorboard", resume=True)

    def apply(self, *args):
        return update_rsl_rl_cfg(self.cfg, self.parser.parse_args(args))

    def test_omitting_resume_keeps_configured_value(self):
        cfg = self.apply("--run_name", "trial")
        self.assertTrue(cfg.resume)
        self.assertEqual(cfg.experiment_name, "preset")
        self.assertEqual(cfg.run_name, "trial")

    def test_select_run_under_requested_experiment(self):
        self.cfg.resume = False
        cfg = self.apply("--experiment_name", "alternate", "--resume", "--load_run", "run_1",
                         "--checkpoint", "model_80.pt")
        self.assertEqual(cfg.experiment_name, "alternate")
        self.assertTrue(cfg.resume)
        self.assertEqual(cfg.load_run, "run_1")
        self.assertEqual(cfg.load_checkpoint, "model_80.pt")

    def test_task_name_fallback_only_without_an_experiment(self):
        self.cfg.experiment_name = ""
        self.assertEqual(self.apply().experiment_name, "unitree_g1")
        self.cfg.experiment_name = ""
        self.assertEqual(self.apply("--experiment_name", "walk").experiment_name, "walk")
