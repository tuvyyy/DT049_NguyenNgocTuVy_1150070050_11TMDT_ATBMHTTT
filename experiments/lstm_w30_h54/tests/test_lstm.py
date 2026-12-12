import copy
import logging
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lstm_evaluation as evaluation
import train_lstm as training
from experiment_inputs import DEVICE, protected_hashes, settings
from gru_dataset import SessionWindowDataset
from gru_inference import score_gru
from lstm_model import OneStepLSTM

torch.set_num_threads(4)


def fixture(rows=87):
    values = np.random.default_rng(19).normal(size=(rows, 79)).astype(np.float32)
    return values


class TestLSTMArchitecture(unittest.TestCase):
    def test_shapes_and_parameter_budget(self):
        model = OneStepLSTM()
        windows = torch.zeros(2, 30, 79)
        states, (h_n, c_n) = model.lstm(windows)
        self.assertEqual(tuple(states.shape), (2, 30, 54))
        self.assertEqual(tuple(h_n.shape), (1, 2, 54))
        self.assertEqual(tuple(c_n.shape), (1, 2, 54))
        torch.testing.assert_close(model(windows), model.fc(h_n[-1]), atol=0, rtol=0)
        self.assertEqual(tuple(model(windows).shape), (2, 79))
        self.assertEqual(sum(p.numel() for p in model.lstm.parameters()), 29160)
        self.assertEqual(sum(p.numel() for p in model.fc.parameters()), 4345)
        self.assertEqual(model.count_parameters(), 33505)
        with self.assertRaises(RuntimeError):
            model(torch.zeros(2, 30, 78))

    def test_forward_backward_and_adam(self):
        torch.manual_seed(42)
        model = OneStepLSTM()
        optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.00001)
        before = model.fc.weight.detach().clone()
        loss = torch.nn.MSELoss()(model(torch.randn(2, 30, 79)), torch.randn(2, 79))
        loss.backward()
        self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()))
        optimizer.step()
        self.assertFalse(torch.equal(before, model.fc.weight))

    def test_window_size_stride_and_file_boundaries(self):
        first, second = fixture(34), fixture(40) + 10
        ds = SessionWindowDataset([first, second], window_size=30, stride=5)
        self.assertEqual(ds.indices, [(0, 0), (1, 0), (1, 5)])
        x, y = ds[2]
        np.testing.assert_array_equal(x.numpy(), second[5:35])
        np.testing.assert_array_equal(y.numpy(), second[35])


class TestFrozenProtocol(unittest.TestCase):
    def test_train3_gate_rejects_test_session_before_checkpoint_load(self):
        cfg = settings()
        with self.assertRaisesRegex(ValueError, "only train3"):
            training.calibrate(Path("unused"), 42, ("test1", fixture()), cfg, {})

    def test_evaluator_reuses_official_matcher_and_preserves_strict_threshold(self):
        time = np.datetime64("2020-01-01") + np.arange(80).astype("timedelta64[s]")
        attack = np.zeros(80, dtype=np.int8)
        attack[35:40] = 1
        labels = [attack, attack, attack*0, attack*0]
        scores = np.array([0.2]*50, dtype=np.float32)
        scores[0] = 1.0
        scores[5:8] = 2
        scores[9] = 2
        with patch.object(evaluation.official, "match_events_one_to_one",
                          wraps=evaluation.official.match_events_one_to_one) as matcher:
            result = evaluation.score_session("test1", "lstm_seed42", scores, time, labels, 1.)
        self.assertEqual(matcher.call_count, 1)
        self.assertEqual(result.metrics["tp_events"], 1)
        self.assertEqual(result.metrics["event_level_fp"], 1)
        self.assertEqual(result.metrics["normal_fa_events"], 0)
        self.assertEqual(result.delays, [0.])

    def test_sensitivity_mask_breaks_normal_runs_without_moving_event_indices(self):
        time = np.datetime64("2020-01-01") + np.arange(80).astype("timedelta64[s]")
        attack = np.zeros(80, dtype=np.int8)
        attack[42:47] = 1
        scores = np.full(50, 2., dtype=np.float32)
        keep = np.ones(50, dtype=bool)
        keep[4] = False
        labels = [attack, attack, attack*0, attack*0]
        result = evaluation.score_session("test1", "lstm_seed42", scores, time, labels, 1., keep)
        self.assertEqual(result.metrics["scored_transitions"], 49)
        self.assertEqual(result.metrics["normal_fa_events"], 3)
        self.assertEqual(result.events["test1_atk_01"]["delay_seconds"], 0.)

    def test_one_epoch_checkpoint_calibration_and_evaluation(self):
        before = protected_hashes()
        cfg = settings()
        cfg["training"]["max_epochs"] = 1
        values = fixture()
        logger = logging.getLogger("fixture")
        with tempfile.TemporaryDirectory(prefix="dt049-lstm-fixture-") as directory:
            out = Path(directory)
            record = training.train_seed(out, 42, [values[:66], values[3:]], values, cfg,
                                         {"fixture": True, "seed": 42}, logger)
            path = out / record["checkpoint"]
            first, checkpoint, _ = training.checkpoint_model(path)
            second, _, _ = training.checkpoint_model(path)
            self.assertEqual(checkpoint["epoch"], 1)
            self.assertEqual(record["stop_epoch"], 1)
            first_scores = score_gru(values, first, DEVICE)
            np.testing.assert_array_equal(first_scores, score_gru(values, second, DEVICE))
            frozen = training.calibrate(out, 42, ("train3", values), cfg, record)
            self.assertEqual(frozen["calibration_session"], "train3")
            self.assertEqual(frozen["calibration_points"], len(values)-30)
            scores = np.load(out / frozen["score_path"], allow_pickle=False)
            self.assertEqual(frozen["threshold"], float(np.quantile(scores, .999, method="linear")))
            time = np.datetime64("2020-01-01") + np.arange(len(values)).astype("timedelta64[s]")
            attack = np.zeros(len(values), dtype=np.int8)
            attack[45:55] = 1
            result = evaluation.score_session("fixture", "lstm_seed42", first_scores, time,
                                              [attack, attack, attack*0, attack*0], frozen["threshold"])
            self.assertEqual(result.metrics["scored_transitions"], len(values)-30)
            self.assertEqual(result.metrics["evaluable_attacks"], 1)
        self.assertEqual(before, protected_hashes())

    def test_resume_restores_epoch_state_and_refuses_a_different_fingerprint(self):
        cfg = settings()
        cfg["training"]["max_epochs"] = 2
        values = fixture(56)
        logger = logging.getLogger("resume-fixture")
        fingerprint = {"fixture": True, "seed": 42}
        with tempfile.TemporaryDirectory(prefix="dt049-resume-fixture-") as directory:
            interrupted = Path(directory) / "interrupted"
            continuous = Path(directory) / "continuous"
            with patch.object(training, "write_rows", side_effect=InterruptedError("fixture only")):
                with self.assertRaises(InterruptedError):
                    training.train_seed(interrupted, 42, [values, values], values, cfg, fingerprint, logger)
            with self.assertRaisesRegex(RuntimeError, "different"):
                training.train_seed(interrupted, 42, [values, values], values, cfg,
                                    {"fixture": False}, logger, resume=True)
            resumed = training.train_seed(interrupted, 42, [values, values], values, cfg,
                                          fingerprint, logger, resume=True)
            direct = training.train_seed(continuous, 42, [values, values], values, cfg, fingerprint, logger)
            self.assertEqual(resumed["best_val_rmse_s5"], direct["best_val_rmse_s5"])
            self.assertEqual(resumed["stop_epoch"], direct["stop_epoch"])
            first, _, _ = training.checkpoint_model(interrupted / resumed["checkpoint"])
            second, _, _ = training.checkpoint_model(continuous / direct["checkpoint"])
            for a, b in zip(first.parameters(), second.parameters()):
                torch.testing.assert_close(a, b, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()

