"""CPU checks for BOAT fine-tuning with tiny cached activations."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch import nn
from torch.nn import functional as F

from .training import NOISE, metrics, noisy_labels, train


class TestFineTuning(unittest.TestCase):
    def test_full_vocabulary_and_choice_scores(self):
        ids = torch.tensor([4, 1, 5, 3])
        scores = torch.tensor([[5.0, 1.0, 0.0, 0.0, 4.0, 0.0], [0.0, 3.0, 0.0, 0.0, 0.0, 0.0]])
        target = ids[:2]
        result = metrics(scores, target, ids)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertEqual(result["choice_accuracy"], 1.0)
        self.assertAlmostEqual(result["nll"], F.cross_entropy(scores, target).item())

    def test_noise_is_repeatable_and_leaves_clean_source_intact(self):
        labels = torch.arange(256) % 4
        noisy, source = noisy_labels(labels, seed=7)
        torch.testing.assert_close((noisy, source), noisy_labels(labels, seed=7))
        clean = source == NOISE.index(0.0)
        self.assertTrue(clean.any())
        torch.testing.assert_close(noisy[clean], labels[clean])
        self.assertTrue((noisy != labels).any())

    def test_bilevel_updates(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            ids = torch.tensor([10, 6, 9, 4])
            splits = {
                name: (torch.randn(n, 12).half(), torch.randn(n, 8), torch.arange(n) % 4)
                for name, n in (("train", 64), ("meta", 32), ("val", 16))
            }
            frozen = {"norm": nn.LayerNorm(8), "head": nn.Linear(8, 13, bias=False)}
            params = [p for m in frozen.values() for p in m.requires_grad_(False).parameters()]
            original = [p.clone() for p in params]
            for method in ("uniform", "pooled", "RAD", "NS", "CG"):
                with self.subTest(method=method):
                    adapter, history = train(
                        method,
                        splits,
                        frozen,
                        ids,
                        Path(tmp) / method,
                        steps=4,
                        seed=42,
                        rank=2,
                        batch_size=32,
                    )
                    self.assertGreater(adapter[1].weight.norm().item(), 0.0)
                    weights = history[-1]["weights"]
                    self.assertAlmostEqual(sum(weights), 1.0, places=6)
                    self.assertEqual(max(weights) == min(weights), method in ("uniform", "pooled"))
                    x, residual, labels = splits["val"]
                    scores = frozen["head"](frozen["norm"](residual + adapter(x.float())))
                    expected = F.cross_entropy(scores, ids[labels]).item()
                    self.assertAlmostEqual(history[-1]["nll"], expected, places=6)
                    torch.testing.assert_close(params, original, rtol=0, atol=0)
                    self.assertTrue(all(p.grad is None for p in params))
