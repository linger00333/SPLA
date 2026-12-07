"""Optimizer coverage regression checks; no training run is started."""
import contextlib
import io
import sys
import unittest
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from models.yolo_test import Model
from train import optimizer_parameter_groups


class OptimizerGroupsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)

    def assert_coverage(self, model, groups):
        counts = Counter(id(p) for group in groups for p in group)
        missing = [name for name, p in model.named_parameters() if p.requires_grad and id(p) not in counts]
        self.assertEqual(missing, [], 'Trainable parameters missing from optimizer')
        self.assertTrue(all(count == 1 for count in counts.values()), 'Duplicate optimizer parameters')
        self.assertEqual(set(counts), {id(p) for p in model.parameters() if p.requires_grad})

    def test_both_fusion_models_cover_all_parameters(self):
        for suffix in ('', '_PSFTDC'):
            with self.subTest(variant=suffix or 'baseline'):
                cfg = ROOT / f'models/transformer/yolov5s_Transfusion_AntiUAV{suffix}.yaml'
                with cfg.open(encoding='utf-8') as stream:
                    definition = yaml.safe_load(stream)
                with contextlib.redirect_stdout(io.StringIO()):
                    model = Model(definition)
                groups = optimizer_parameter_groups(model)
                self.assert_coverage(model, groups)
                recovered = [(name, p) for name, p in model.named_parameters()
                             if '.pos_emb_' in name or name.endswith(('.w1', '.w2'))]
                self.assertEqual(len(recovered), 18)
                self.assertEqual(sum(p.numel() for _, p in recovered), 335884)
                no_decay = {id(p) for p in groups[0]}
                self.assertTrue(all(id(p) in no_decay for _, p in recovered))

    def test_existing_decay_and_bias_groups_are_preserved(self):
        model = nn.Sequential(nn.Conv2d(3, 8, 3), nn.BatchNorm2d(8), nn.LayerNorm(8), nn.Linear(8, 2))
        groups = optimizer_parameter_groups(model)
        self.assert_coverage(model, groups)
        self.assertEqual({id(p) for p in groups[0]}, {id(model[1].weight)})
        self.assertEqual({id(p) for p in groups[1]},
                         {id(model[0].weight), id(model[2].weight), id(model[3].weight)})
        self.assertEqual({id(p) for p in groups[2]}, {id(layer.bias) for layer in model})

    def test_arbitrarily_named_parameters_are_included(self):
        model = nn.Module()
        model.temperature = nn.Parameter(torch.ones(1))
        self.assert_coverage(model, optimizer_parameter_groups(model))

    def test_frozen_parameters_are_excluded(self):
        model = nn.Linear(4, 2)
        model.weight.requires_grad_(False)
        self.assert_coverage(model, optimizer_parameter_groups(model))

    def test_shared_parameters_are_included_once(self):
        model = nn.Module()
        model.first = nn.Linear(4, 4)
        model.second = nn.Linear(4, 4)
        model.second.weight = model.first.weight
        self.assert_coverage(model, optimizer_parameter_groups(model))


if __name__ == '__main__':
    unittest.main(verbosity=2)
