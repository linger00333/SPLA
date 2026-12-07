"""Point the three dataset configurations at an existing prepared dataset."""
import argparse
from pathlib import Path
import yaml

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset-root', type=Path, required=True)
    args = parser.parse_args()
    root = args.dataset_root.resolve()
    for folder in ('visible', 'infrared', 'labels', 'labels_ir'):
        for split in ('train', 'val', 'test'):
            if not (root / folder / split).is_dir():
                raise FileNotFoundError(root / folder / split)
    destination = Path(__file__).resolve().parents[1] / 'data/multispectral'
    destination.mkdir(parents=True, exist_ok=True)
    for modality, suffix in (('fusion', ''), ('rgb', '_rgb'), ('ir', '_ir')):
        config = {'modality': modality, 'path': root.as_posix(), 'nc': 1, 'names': ['uav']}
        for split in ('train', 'val', 'test'):
            config[split + '_rgb'] = (root / ('infrared' if modality == 'ir' else 'visible') / split).as_posix()
            config[split + '_ir'] = (root / ('visible' if modality == 'rgb' else 'infrared') / split).as_posix()
        path = destination / ('anti_uav_24videos' + suffix + '.yaml')
        path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
        print(path)
