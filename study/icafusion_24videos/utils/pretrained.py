"""Explicit transfer from single-stream YOLOv5s v6.0 to ICAFusion-s."""


def map_yolov5s_state(source, target):
    mapped, counts = {}, {'rgb_backbone': 0, 'ir_backbone': 0, 'neck': 0}
    for key, value in source.items():
        fields = key.split('.')
        if len(fields) < 3 or fields[0] != 'model' or not fields[1].isdigit():
            continue
        layer, suffix = int(fields[1]), '.'.join(fields[2:])
        if layer < 10:
            destinations = [(layer, 'rgb_backbone'), (layer + 10, 'ir_backbone')]
        elif layer < 24:
            destinations = [(layer + 13, 'neck')]
        else:
            continue  # COCO Detect (80 classes) is not the UAV Detect (1 class).
        for index, section in destinations:
            dest = f'model.{index}.{suffix}'
            if dest in target and target[dest].shape == value.shape:
                mapped[dest] = value
                counts[section] += 1
    return mapped, {'mapped_tensors': len(mapped), 'target_tensors': len(target), **counts}


def load_yolov5s_pretrained(model, checkpoint):
    import torch
    source_model = checkpoint['model']
    if getattr(source_model, 'nc', None) != 80 or len(source_model.model) != 25:
        raise ValueError('Expected official single-stream COCO YOLOv5s v6.0 checkpoint')
    source = source_model.float().state_dict()
    mapped, report = map_yolov5s_state(source, model.state_dict())
    if not all(report[section] for section in ('rgb_backbone', 'ir_backbone', 'neck')):
        raise ValueError(f'Incomplete pretrained mapping: {report}')
    # Both complete backbones and the compatible neck must be initialized.
    required = {key for key in model.state_dict()
                if (int(key.split('.')[1]) < 20 or 23 <= int(key.split('.')[1]) < 37)
                and '.psf_tdc.' not in key and not key.endswith('.alpha')}
    if not required.issubset(mapped):
        raise ValueError(f'Backbone/neck tensors missing: {sorted(required - mapped.keys())}')
    model.load_state_dict(mapped, strict=False)
    actual = model.state_dict()
    if not all(torch.equal(actual[key], value.to(actual[key].device)) for key, value in mapped.items()):
        raise RuntimeError('Loaded parameters differ from pretrained tensors')
    report['exact_tensor_equality_verified'] = True
    report['random_initialization'] = ['fusion layers 20-22', 'single-class Detect layer 37']
    return report
