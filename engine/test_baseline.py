"""在仓库根目录执行 python -m unittest -v engine.test_baseline。"""

import unittest
from pathlib import Path

import torch

from reference.decoder_only import DecoderOnlyTransformer, ModelConfig
from reference.decoder_only import generate as reference_generate
from reference.train import sample

from .generate import generate, generate_text, load_checkpoint
from .model import Decoder


ROOT = Path(__file__).resolve().parents[1]


class DecoderTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        config = ModelConfig(vocab_size=37, hidden_size=24, num_heads=3,
                             num_layers=2, intermediate_size=48, max_seq_len=12)
        self.reference = DecoderOnlyTransformer(config).eval()
        self.model = Decoder(config).eval()
        self.model.load_state_dict(self.reference.state_dict(), strict=True)
        self.ids = torch.tensor([[2, 4, 6]])

    def test_logits(self):
        for length in (1, 5, 12):
            with self.subTest(length=length):
                ids = torch.randint(37, (2, length))
                expected = self.reference(ids)
                torch.testing.assert_close(self.model(ids), expected, atol=1e-6, rtol=1e-5)
                torch.testing.assert_close(self.model(ids, last_only=True), expected[:, -1:],
                                           atol=1e-6, rtol=1e-5)

    def test_causal_attention(self):
        extended = torch.tensor([[2, 4, 6, 9, 10]])
        torch.testing.assert_close(self.model(self.ids), self.model(extended)[:, :3])

    def test_greedy_matches_reference(self):
        expected = reference_generate(self.reference, self.ids, 7, eos_token_id=None, use_cache=False)
        actual = generate(self.model, self.ids, max_new_tokens=7)
        self.assertTrue(torch.equal(actual, expected))

    def test_stop_conditions(self):
        eos = self.reference(self.ids)[0, -1].argmax().item()
        output = generate(self.model, self.ids, eos_token_id=eos)
        self.assertEqual(output.tolist(), [[2, 4, 6, eos]])
        self.assertEqual(generate(self.model, self.ids, max_new_tokens=0).tolist(), [[2, 4, 6]])
        full = generate(self.model, self.ids, max_new_tokens=100)
        self.assertEqual(full.size(1), 12)
        self.assertTrue(torch.equal(generate(self.model, full), full))

    def test_sampling(self):
        options = dict(temperature=0.8, seed=7, banned_ids=(0, 2), max_new_tokens=8)
        first = generate(self.model, self.ids, **options)
        second = generate(self.model, self.ids, **options)
        self.assertTrue(torch.equal(first, second))
        self.assertTrue(set(first[0, 3:].tolist()).isdisjoint({0, 2}))

    def test_invalid_input(self):
        for ids in (self.ids.float(), self.ids[0], self.ids[:, :0], self.ids[:0],
                    self.ids.repeat(1, 5), self.ids.repeat(2, 1)):
            with self.subTest(shape=ids.shape, dtype=ids.dtype), self.assertRaises(ValueError):
                generate(self.model, ids)
        for kwargs in (dict(max_new_tokens=-1), dict(temperature=float("nan")),
                       dict(temperature=-1), dict(banned_ids=tuple(range(37)))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                generate(self.model, self.ids, **kwargs)


class CheckpointTests(unittest.TestCase):
    @torch.inference_mode()
    def check_checkpoint(self, dataset: str, prompt: str):
        path = ROOT / "runs" / dataset / "best.pt"
        device = torch.device("cpu")
        model, tokenizer = load_checkpoint(path, device)
        reference = DecoderOnlyTransformer(model.config).eval()
        reference.load_state_dict(model.state_dict(), strict=True)
        reference.tokenizer = tokenizer
        ids = torch.tensor([tokenizer.encode(prompt)], dtype=torch.long)
        torch.testing.assert_close(model(ids), reference(ids), atol=1e-4, rtol=1e-4)
        expected = sample(reference, prompt, device, 8, temperature=0, use_cache=False)
        self.assertEqual(generate_text(model, tokenizer, prompt, max_new_tokens=8), expected["text"])

    def test_shakespeare(self):
        self.check_checkpoint("tinyshakespeare", "ROMEO:")

    def test_poetry(self):
        self.check_checkpoint("tang-poetry", "春")
