"""Bounded PSF-TDC checks; run from the project root, without full training."""
import contextlib
import io
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def read_yaml(path):
    with (ROOT / path).open(encoding='utf-8') as stream:
        return yaml.safe_load(stream)


class PSFTDCSmoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.manual_seed(2026)
        cls.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
        cls.checkpoint = torch.load(ROOT / 'weights/yolov5s-v6.0.pt',
                                    map_location='cpu', weights_only=False)
        print(f'Smoke device: {cls.device}', flush=True)

    def test_zero_init_and_learnable_branch(self):
        from models.common import Conv, PSF_TDC_Conv
        from train import optimizer_parameter_groups

        base = Conv(8, 16, 3, 2).to(self.device)
        module = PSF_TDC_Conv(8, 16, 3, 2).to(self.device)
        module.load_state_dict(base.state_dict(), strict=False)
        x = torch.randn(2, 8, 32, 32, device=self.device)
        base.eval()
        module.eval()
        self.assertTrue(torch.equal(base(x), module(x)))
        weights = module.psf_tdc.psf_conv.weight.detach()
        torch.testing.assert_close(weights.sum((1, 2, 3)), torch.ones(8, device=self.device))
        torch.testing.assert_close(weights, weights.flip((-1, -2)))

        groups = optimizer_parameter_groups(module)
        ids = [id(p) for group in groups for p in group]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(set(ids), {id(p) for p in module.parameters()})
        optimizer = torch.optim.SGD([{'params': group} for group in groups], lr=0.01)
        module.train()
        module(x).square().mean().backward()
        self.assertGreater(module.alpha.grad.abs().item(), 0)
        optimizer.step()
        self.assertNotEqual(module.alpha.item(), 0)
        optimizer.zero_grad(set_to_none=True)
        module(x).square().mean().backward()
        for name, parameter in module.psf_tdc.named_parameters():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            self.assertGreater(parameter.grad.abs().sum().item(), 0, name)

    def test_configs_preserve_baseline_layers(self):
        for original, modified, indices in (
            ('models/yolov5s_AntiUAV_single.yaml', 'models/yolov5s_AntiUAV_single_PSFTDC.yaml', (1, 3)),
            ('models/transformer/yolov5s_Transfusion_AntiUAV.yaml',
             'models/transformer/yolov5s_Transfusion_AntiUAV_PSFTDC.yaml', (11, 13)),
        ):
            expected = read_yaml(original)
            for index in indices:
                expected['backbone'][index][2] = 'PSF_TDC_Conv'
            self.assertEqual(expected, read_yaml(modified))

    def check_model(self, fusion, psftdc=True):
        from models.common import PSF_TDC_Conv
        from models.experimental import attempt_load
        from models.single import SingleModalModel
        from models.yolo_test import Model
        from train import optimizer_parameter_groups
        from utils.datasets import create_dataloader_rgb_ir
        from utils.loss import ComputeLoss
        from utils.pretrained import load_yolov5s_pretrained
        from utils.torch_utils import intersect_dicts
        from types import SimpleNamespace

        config = ('models/transformer/yolov5s_Transfusion_AntiUAV' if fusion
                  else 'models/yolov5s_AntiUAV_single')
        factory = Model if fusion else SingleModalModel
        with contextlib.redirect_stdout(io.StringIO()):
            base = factory(read_yaml(config + '.yaml')).to(self.device)
            model = factory(read_yaml(config + ('_PSFTDC' if psftdc else '') + '.yaml')).to(self.device)
        indices = ((11, 13) if fusion else (1, 3)) if psftdc else ()
        self.assertEqual(len(model.model), 38 if fusion else 25)
        self.assertEqual([i for i, layer in enumerate(model.model) if isinstance(layer, PSF_TDC_Conv)], list(indices))
        extra = sum(p.numel() for p in model.parameters()) - sum(p.numel() for p in base.parameters())
        print(f'{"fusion" if fusion else "ir"}: extra parameters={extra}', flush=True)

        if fusion:
            report = load_yolov5s_pretrained(model, self.checkpoint)
            self.assertTrue(report['exact_tensor_equality_verified'])
            self.assertEqual(report['mapped_tensors'], 540)
            # Omitting an ordinary BN tensor must still fail strict coverage.
            bn = self.checkpoint['model'].model[1].bn
            saved = bn.running_mean
            try:
                bn.running_mean = None
                with self.assertRaisesRegex(ValueError, 'Backbone/neck tensors missing'):
                    load_yolov5s_pretrained(model, self.checkpoint)
            finally:
                bn.running_mean = saved
        else:
            source = self.checkpoint['model'].float().state_dict()
            mapped = intersect_dicts(source, model.state_dict(), exclude=['anchor'])
            required = {key for key in model.state_dict() if int(key.split('.')[1]) < 24
                        and '.psf_tdc.' not in key and not key.endswith('.alpha')}
            self.assertTrue(required.issubset(mapped))
            model.load_state_dict(mapped, strict=False)
            self.assertTrue(all(torch.equal(model.state_dict()[key].cpu(), value) for key, value in mapped.items()))
            print(f'ir: pretrained tensors={len(mapped)}', flush=True)

        base.load_state_dict({key: value for key, value in model.state_dict().items()
                              if key in base.state_dict()}, strict=True)
        base.eval()
        model.eval()
        x = torch.rand(1, 3, 640, 640, device=self.device)
        with torch.no_grad():
            self.assertTrue(torch.equal(base(x, x)[0], model(x, x)[0]))
        del base

        # Use two real paired images and the existing label/letterbox pipeline.
        data = read_yaml('data/multispectral/anti_uav_24videos' + ('' if fusion else '_ir') + '.yaml')
        hyp = read_yaml('data/hyp.scratch.yaml')
        with tempfile.TemporaryDirectory(prefix='psftdc-smoke-') as temporary:
            root = Path(temporary)
            paths = sorted(Path(data['train_rgb']).glob('*.jpg'))
            selected = [p for p in paths if (Path(data['path']) / ('labels' if fusion else 'labels_ir')
                                            / 'train' / (p.stem + '.txt')).read_text().strip()][:2]
            self.assertEqual(len(selected), 2)
            rgb_list, ir_list = root / 'rgb.txt', root / 'ir.txt'
            rgb_list.write_text('\n'.join(p.as_posix() for p in selected), encoding='utf-8')
            ir_list.write_text('\n'.join((Path(data['train_ir']) / p.name).as_posix() for p in selected), encoding='utf-8')
            options = SimpleNamespace(single_cls=False, modality='fusion' if fusion else 'ir')
            loader, _ = create_dataloader_rgb_ir(str(rgb_list), str(ir_list), 640, 2, 32,
                                                options, hyp=hyp, workers=0)
            images, targets, _, _ = next(iter(loader))
            self.assertGreater(len(targets), 0)
            images = images.to(self.device).float() / 255
            targets = targets.to(self.device)
            model.hyp, model.gr = hyp, 1.0
            loss_fn = ComputeLoss(model)
            groups = optimizer_parameter_groups(model)
            grouped = [id(p) for group in groups for p in group]
            self.assertEqual(len(grouped), len(set(grouped)))
            self.assertEqual(set(grouped), {id(p) for p in model.parameters() if p.requires_grad})
            recovered = {name: parameter for name, parameter in model.named_parameters()
                         if '.pos_emb_' in name or name.endswith(('.w1', '.w2'))}
            self.assertEqual(len(recovered), 18 if fusion else 0)
            initial = {name: parameter.detach().clone() for name, parameter in recovered.items()}
            optimizer = torch.optim.SGD([{'params': group} for group in groups], lr=0.001)
            model.train()
            for step in range(2):
                optimizer.zero_grad(set_to_none=True)
                predictions = model(images[:, :3], images[:, 3:])
                loss, _ = loss_fn(predictions, targets)
                self.assertTrue(torch.isfinite(loss).all())
                loss.backward()
                for name, parameter in recovered.items():
                    self.assertIsNotNone(parameter.grad, name)
                    self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                    self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
                for index in indices:
                    layer = model.model[index]
                    self.assertTrue(torch.isfinite(layer.alpha.grad).all())
                    if step == 1:
                        for name, parameter in layer.psf_tdc.named_parameters():
                            self.assertIsNotNone(parameter.grad, name)
                            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                optimizer.step()
                print(f'{options.modality}: real batch step={step + 1}, loss={loss.item():.6f}', flush=True)
            self.assertTrue(all(model.model[i].alpha.item() != 0 for i in indices))
            for name, parameter in recovered.items():
                self.assertFalse(torch.equal(initial[name], parameter.detach()), name)
            if fusion:
                print(f'fusion: all {len(recovered)} formerly omitted tensors updated', flush=True)

            model.eval()
            with torch.no_grad():
                before_result = model(images[:, :3], images[:, 3:])
                before = before_result[0]
            checkpoint = root / 'smoke.pt'
            torch.save({'model': deepcopy(model).cpu()}, checkpoint)
            with contextlib.redirect_stdout(io.StringIO()):
                reloaded = attempt_load(str(checkpoint), map_location=self.device)
            self.assertTrue(all(hasattr(reloaded.model[i], 'bn') for i in indices))
            with torch.no_grad():
                after_result = reloaded(images[:, :3], images[:, 3:])
                after = after_result[0]
            print(f'{options.modality}: reload max delta={(before - after).abs().max().item():.6g}, '
                  f'head deltas={[(a-b).abs().max().item() for a, b in zip(before_result[-1], after_result[-1])]}', flush=True)
            torch.testing.assert_close(before, after, rtol=1e-4, atol=1e-3)
            self.assertTrue(torch.isfinite(after).all())

    def test_ir_model(self):
        self.check_model(fusion=False)

    def test_fusion_model(self):
        self.check_model(fusion=True)

    def test_fusion_baseline_model(self):
        self.check_model(fusion=True, psftdc=False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
