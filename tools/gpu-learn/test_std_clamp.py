"""CPU-only unit tests for policy-noise bounds, health stops, and exam logging."""

import json
import math
import os
import sys
import tempfile
import unittest

import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
LEARN = os.path.join(os.path.dirname(HERE), "learn")
sys.path.insert(0, HERE)
sys.path.insert(1, LEARN)

import cat_train  # noqa: E402
import exam_watch  # noqa: E402
from train import ActorCritic, ENT_COEF, LOG_STD_MAX, LOG_STD_MIN, entropy_coef, sample_action  # noqa: E402


class TestStdClamp(unittest.TestCase):
    def test_std_bounded_over_2000_fake_updates(self):
        torch.manual_seed(0)
        no, na, batch = 32, 24, 16
        net = ActorCritic(no, na)
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        start_std = float(net.std().mean().item())
        max_std = math.exp(LOG_STD_MAX)
        min_std = math.exp(LOG_STD_MIN)

        obs = torch.randn(batch, no)
        for step in range(2000):
            with torch.no_grad():
                d_old = net.dist(obs)
                act, _ = sample_action(d_old)
                old_logp = d_old.log_prob(act).sum(-1)
            adv = torch.randn(batch)
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)

            d = net.dist(obs)
            logp = d.log_prob(act).sum(-1)
            ratio = torch.exp(logp - old_logp)
            pg = -torch.min(ratio * adv, ratio.clamp(0.8, 1.2) * adv).mean()
            ent_c = entropy_coef(float(net.std().mean().item()), start_std)
            # Also add an adversarial upward push on log_std in the second half to stress the hard bound.
            extra_push = -0.1 * d.entropy().sum(-1).mean() if step >= 1000 else 0.0
            loss = pg - ent_c * d.entropy().sum(-1).mean() + extra_push

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            net.clamp_log_std()

            cur_std = net.std().detach()
            self.assertLessEqual(float(net.log_std.detach().max()), LOG_STD_MAX + 1e-7)
            self.assertGreaterEqual(float(net.log_std.detach().min()), LOG_STD_MIN - 1e-7)
            self.assertLessEqual(float(cur_std.max()), max_std + 1e-6)
            self.assertGreaterEqual(float(cur_std.min()), min_std - 1e-6)
            self.assertLessEqual(float(net.dist(obs).stddev.detach().max()), max_std + 1e-6)

    def test_log_prob_is_of_the_raw_sample_and_env_gets_the_clamped_copy(self):
        torch.manual_seed(1)
        net = ActorCritic(16, 12)
        with torch.no_grad():
            net.actor[-1].bias.fill_(0.95)  # a mean near the bound: many samples past it
        obs = torch.randn(256, 16)
        d = net.dist(obs)
        act, act_env = sample_action(d)
        self.assertGreater(float((act.abs() > 1.0).float().mean()), 0.1)
        self.assertLessEqual(float(act_env.abs().max()), 1.0)
        self.assertTrue(torch.equal(act_env, act.clamp(-1.0, 1.0)))
        inside = act.abs() <= 1.0
        self.assertTrue(torch.equal(act[inside], act_env[inside]))

    def test_entropy_coef_stops_above_start(self):
        self.assertEqual(entropy_coef(0.15, 0.20), ENT_COEF)
        self.assertEqual(entropy_coef(0.20, 0.20), ENT_COEF)
        self.assertEqual(entropy_coef(0.2001, 0.20), 0.0)
        self.assertEqual(entropy_coef(0.50, 0.20), 0.0)

    def test_health_stop_conditions(self):
        # Healthy case
        self.assertIsNone(cat_train.check_health(0.30, 0.20, now=1000.0, last_best_t=500.0))

        # 1. Mean std > 2x start
        reason = cat_train.check_health(0.41, 0.20, now=1000.0, last_best_t=900.0)
        self.assertIsNotNone(reason)
        self.assertIn("2x start", reason)

        # 2. best.pt unchanged for >= 1 h
        reason = cat_train.check_health(0.20, 0.20, now=4600.0, last_best_t=1000.0, stale_best_h=1.0)
        self.assertIsNotNone(reason)
        self.assertIn("best.pt unchanged", reason)

        # 3. Two consecutive identical exam results
        base_exam = {
            "items": 5, "gait_error": 0.12, "falls": 2, "speed": 0.38,
            "duty": {"LF": 0.6, "RF": 0.6, "LH": 0.6, "RH": 0.6},
            "touchdown_phase": {"LF": 0.25, "RF": 0.75, "LH": 0.0, "RH": 0.5},
            "heading_deg": 3.2, "sideways_m": 0.11,
        }
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "exam.jsonl")
            # Different consecutive results -> healthy
            with open(p, "w") as f:
                f.write(json.dumps({"it": 100, **base_exam}) + "\n")
                f.write(json.dumps({"it": 200, **{**base_exam, "speed": 0.40}}) + "\n")
            self.assertIsNone(cat_train.check_health(0.20, 0.20, now=100.0, last_best_t=100.0, exam_jsonl=p))

            # Identical consecutive results (even with an error line in between and different it/std)
            with open(p, "a") as f:
                f.write(json.dumps({"it": 250, "error": "exam printed no summary"}) + "\n")
                f.write(json.dumps({"it": 300, **{**base_exam, "speed": 0.40, "std_mean": 0.25}}) + "\n")
            reason = cat_train.check_health(0.20, 0.20, now=100.0, last_best_t=100.0, exam_jsonl=p)
            self.assertIsNotNone(reason)
            self.assertIn("two consecutive identical exam results", reason)

    def test_exam_watch_metrics_and_hourly_line(self):
        net = ActorCritic(8, 4)
        with torch.no_grad():
            net.log_std.copy_(torch.log(torch.tensor([0.1, 0.2, 0.3, 0.4])))
        sm, sx = exam_watch.ckpt_std({"net": net.state_dict()})
        self.assertAlmostEqual(sm, 0.25, places=4)
        self.assertAlmostEqual(sx, 0.40, places=4)

        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "train.jsonl"), "w") as f:
                f.write(json.dumps({
                    "it": 100, "ep_ret": 42.5,
                    "track": {"imit_pose": 0.7123, "imit_paw": 0.6543},
                }) + "\n")
                f.write(json.dumps({
                    "it": 200, "ep_ret": 55.25,
                    "track": {"imit_pose": 0.8012, "imit_paw": 0.7777},
                }) + "\n")
            tm = exam_watch.train_metrics(td, target_it=150)
            self.assertEqual(tm["ep_ret"], 42.5)
            self.assertEqual(tm["imit_pose"], 0.7123)
            self.assertEqual(tm["imit_paw"], 0.6543)

            line = exam_watch.train_metrics_line({"std_mean": sm, "std_max": sx, **tm})
            self.assertIn("std 0.2500/0.4000", line)
            self.assertIn("ep_ret 42.50", line)
            self.assertIn("imit pose/paw 0.7123/0.6543", line)


class TestRunScore(unittest.TestCase):
    def test_speed_score_is_the_default_and_pays_speed(self):
        import numpy as np
        L, S, R = np.array([600.0, 600.0]), np.array([0.4, 0.0]), np.array([500.0, 700.0])
        self.assertAlmostEqual(cat_train.run_score(L, S, R, 1 / 60), 5.0)

    def test_ret_score_follows_return_not_speed(self):
        import numpy as np
        L = np.array([600.0, 600.0])
        walker = cat_train.run_score(L, np.array([0.4, 0.4]), np.array([400.0, 400.0]), 1 / 60, "ret")
        stopper = cat_train.run_score(L, np.array([0.4, 0.0]), np.array([500.0, 700.0]), 1 / 60, "ret")
        self.assertAlmostEqual(stopper, 600.0)
        self.assertGreater(stopper, walker)  # learning to stop raises the ret score (the speed score falls)


if __name__ == "__main__":
    unittest.main()
