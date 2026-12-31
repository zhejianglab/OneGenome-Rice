"""Checkpoint-free CPU numerical test against an actual tiny Mixtral model."""
import os
os.environ.setdefault('USE_TF', '0')
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'lib'))
from attention_kernel import AttentionExtractor


class NucleotideTokenizer:
    model_max_length = 128
    def __call__(self, sequences, **kwargs):
        if isinstance(sequences, str): sequences = [sequences]
        lookup = {'A': 0, 'C': 1, 'G': 2, 'T': 3, 'N': 4}
        return {'input_ids': torch.tensor([[lookup[x] for x in s] for s in sequences], dtype=torch.long)}


class ModelEagerReferenceTests(unittest.TestCase):
    def test_projection_hooks_rope_and_band_match_actual_mixtral_eager(self):
        from transformers import MixtralConfig, MixtralForCausalLM
        torch.manual_seed(41)
        config = MixtralConfig(vocab_size=8, hidden_size=16, intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
            num_local_experts=2, num_experts_per_tok=1, max_position_embeddings=128,
            rope_theta=10000, sliding_window=None, attention_dropout=0.0)
        config._attn_implementation = 'eager'
        model = MixtralForCausalLM(config).eval()
        tokenizer = NucleotideTokenizer()
        sequences = ['ACGTNACGTACGT', 'TTGCAGGCAACGT']
        with torch.no_grad():
            output = model(**tokenizer(sequences), output_attentions=True, use_cache=False)
        probabilities = output.attentions[-2].float()
        positions = torch.arange(len(sequences[0]))
        delta = positions[:, None] - positions[None, :]
        band = (delta >= 0) & (delta <= 4)
        expected = (probabilities * band[None, None]).sum(dim=2).mean(dim=1).numpy()
        extractor = AttentionExtractor(model, tokenizer, 'cpu', -2)
        try:
            observed = np.stack(extractor.score_batch(sequences, 4, True, 3))
            np.testing.assert_allclose(observed, expected, rtol=2e-6, atol=2e-6)
        finally:
            extractor.close()

if __name__ == '__main__': unittest.main()
