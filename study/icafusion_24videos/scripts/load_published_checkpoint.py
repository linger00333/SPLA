"""Load only tensor data and explicit model metadata from a published baseline."""
import argparse
import json
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from models.single import SingleModalModel


def load_model(weights):
    weights = Path(weights)
    metadata = json.loads(weights.with_suffix('.json').read_text(encoding='utf-8'))
    if metadata['architecture'] != 'SingleModalModel':
        raise ValueError('Only the published single-modality baseline is supported')
    model = SingleModalModel(metadata['model_yaml'])
    model.load_state_dict(load_file(str(weights)), strict=True)
    model.names = metadata['names']
    model.nc = metadata['nc']
    model.stride = torch.tensor(metadata['stride'])
    model.model[-1].stride = model.stride
    return model.eval()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--export-pt', type=Path)
    args = parser.parse_args()
    model = load_model(args.weights)
    print('Loaded', args.weights, 'classes=', model.names)
    if args.export_pt:
        args.export_pt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({'model': model, 'optimizer': None, 'epoch': -1}, args.export_pt)
        print('Wrote a local trusted checkpoint for the legacy train/test interface:', args.export_pt)
