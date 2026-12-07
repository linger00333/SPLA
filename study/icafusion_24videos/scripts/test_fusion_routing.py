"""Regression checks for cross-attention routing and fusion interpolation."""
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.common import CrossAttention, CrossTransformerBlock, TransformerFusionBlock


def identity_projections(module):
    with torch.no_grad():
        for layer in module.modules():
            if isinstance(layer, nn.Linear):
                layer.weight.copy_(torch.eye(layer.out_features, layer.in_features))
                layer.bias.zero_()


def reference_context(attention, rgb, ir):
    rgb, ir = attention.LN1(rgb), attention.LN2(ir)

    def heads(project, x):
        return project(x).reshape(x.shape[0], x.shape[1], attention.h, attention.d_k).transpose(1, 2)

    contexts = []
    for query, key, value, output, target, source in (
        (attention.que_proj_vis, attention.key_proj_ir, attention.val_proj_ir, attention.out_proj_vis, rgb, ir),
        (attention.que_proj_ir, attention.key_proj_vis, attention.val_proj_vis, attention.out_proj_ir, ir, rgb),
    ):
        context = F.scaled_dot_product_attention(heads(query, target), heads(key, source),
                                                heads(value, source), dropout_p=0.0)
        contexts.append(output(context.transpose(1, 2).reshape_as(target)))
    return contexts


class FusionRoutingTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(4)
        torch.manual_seed(31)
        self.rgb, self.ir = torch.randn(2, 6, 8), torch.randn(2, 6, 8)

    def attention(self):
        module = CrossAttention(8, 8, 8, h=2, attn_pdrop=0.0, resid_pdrop=0.0).eval()
        identity_projections(module)
        return module

    def test_context_matches_query_modality(self):
        attention = self.attention()
        actual = attention([self.rgb, self.ir])
        expected = reference_context(attention, self.rgb, self.ir)
        for result, reference in zip(actual, expected):
            torch.testing.assert_close(result, reference, rtol=1e-5, atol=1e-6)

    def test_output_positions_follow_their_own_query(self):
        attention = self.attention()
        permutation = torch.tensor([2, 0, 5, 1, 3, 4])
        original = attention([self.rgb, self.ir])
        rgb_permuted = attention([self.rgb[:, permutation], self.ir])
        ir_permuted = attention([self.rgb, self.ir[:, permutation]])
        self.assertGreater((original[0] - original[0][:, permutation]).abs().max().item(), 0.01)
        torch.testing.assert_close(rgb_permuted[0], original[0][:, permutation])
        torch.testing.assert_close(rgb_permuted[1], original[1])
        torch.testing.assert_close(ir_permuted[1], original[1][:, permutation])
        torch.testing.assert_close(ir_permuted[0], original[0])

    def test_residual_receives_context_at_its_query_positions(self):
        block = CrossTransformerBlock(8, 8, 8, 2, 4, 0.0, 0.0).eval()
        identity_projections(block.crossatt)
        with torch.no_grad():
            block.coefficient6.bias.zero_()
            block.coefficient8.bias.zero_()
        contexts = reference_context(block.crossatt, self.rgb, self.ir)
        result = block([self.rgb, self.ir])
        torch.testing.assert_close(result[0], self.rgb + contexts[0], rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(result[1], self.ir + contexts[1], rtol=1e-5, atol=1e-6)

    def test_interpolation_does_not_depend_on_outer_training_flag(self):
        block = TransformerFusionBlock(8, 3, 4, h=2, attn_pdrop=0.0, resid_pdrop=0.0).eval()
        inputs = [torch.randn(2, 8, 12, 16), torch.randn(2, 8, 12, 16)]
        with torch.no_grad():
            evaluation = block(inputs)
            # Keep child BN/dropout in eval; isolate only the outer interpolation choice.
            block.training = True
            training_interpolation = block(inputs)
        torch.testing.assert_close(evaluation, training_interpolation, rtol=0.0, atol=0.0)

    def test_strict_cuda_backward_is_finite(self):
        if not torch.cuda.is_available():
            self.skipTest('CUDA is not available')
        previous = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            block = TransformerFusionBlock(8, 3, 4, h=2, attn_pdrop=0.0, resid_pdrop=0.0).cuda().train()
            inputs = [torch.randn(2, 8, 12, 16, device='cuda', requires_grad=True) for _ in range(2)]
            result = block(inputs)
            self.assertEqual(result.shape, inputs[0].shape)
            result.square().mean().backward()
            for tensor in inputs:
                self.assertTrue(torch.isfinite(tensor.grad).all())
                self.assertGreater(tensor.grad.abs().sum().item(), 0)
        finally:
            torch.use_deterministic_algorithms(previous, warn_only=warn_only)


if __name__ == '__main__':
    unittest.main(verbosity=2)
