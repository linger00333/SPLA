"""Build a reproducible, recording-disjoint Anti-UAV paired detection subset."""
import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO.parents[1] / 'anti_uav_24videos'
COUNTS = {'train': (16, 120), 'val': (4, 120), 'test': (4, 120)}


def yolo_label(rect, exists, width, height):
    if not exists:
        return ''
    if len(rect) != 4 or not np.isfinite(rect).all():
        raise ValueError(f'Invalid present box: {rect}')
    x, y, w, h = map(float, rect)
    x1, y1 = max(0., x), max(0., y)
    x2, y2 = min(float(width), x+w), min(float(height), y+h)
    if x2 <= x1 or y2 <= y1:
        raise ValueError(f'Invalid present box: {rect}')
    return f'0 {(x1+x2)/2/width:.8f} {(y1+y2)/2/height:.8f} {(x2-x1)/width:.8f} {(y2-y1)/height:.8f}\n'


def select_sequences(source, seed):
    metadata = {s: json.loads((source/'label_new'/f'{s}.json').read_text()) for s in COUNTS}
    # Retry deterministically if greedy allocation consumes a group needed by train.
    for attempt in range(1000):
        rng, used, selected = random.Random(seed + attempt), set(), []
        for split in ('test', 'val', 'train'):
            nseq, _ = COUNTS[split]
            candidates = sorted(p for p in (source/split).iterdir() if p.is_dir())
            rng.shuffle(candidates)
            for phase in ('day', 'night'):
                picked = 0
                for seq in candidates:
                    tags = metadata[split][seq.name]
                    category = 'night' if 'LI' in tags else 'day'
                    group = '_'.join(seq.name.split('_')[:3])
                    if category == phase and group not in used:
                        selected.append({'split':split, 'sequence':seq.name, 'source_group':group,
                                         'phase':phase, 'attributes':tags})
                        used.add(group)
                        picked += 1
                    if picked == nseq // 2:
                        break
                if picked != nseq // 2:
                    break
            if len([r for r in selected if r['split']==split]) != nseq:
                break
        if len(selected) == sum(v[0] for v in COUNTS.values()):
            return sorted(selected, key=lambda r: (list(COUNTS).index(r['split']), r['phase'], r['sequence']))
    raise ValueError('Cannot satisfy recording-disjoint day/night quotas')


def read_frame(cap, index):
    if not cap.set(cv2.CAP_PROP_POS_FRAMES, int(index)):
        raise RuntimeError(f'Cannot seek to frame {index}')
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f'Cannot decode frame {index}')
    return frame


def prepare(source, output, seed=2026):
    if (output/'manifest.json').exists() or (output/'visible').exists():
        raise FileExistsError('Output already contains a dataset; choose a fresh output directory')
    output.mkdir(parents=True,exist_ok=True)
    selected=select_sequences(source,seed)
    manifest,excluded=[],[]
    for split in COUNTS:
        for modality in ('visible','infrared','labels','labels_ir'):
            (output/modality/split).mkdir(parents=True,exist_ok=True)
    for row in selected:
        split,name=row['split'],row['sequence']
        seq=source/split/name
        annotations=[json.loads((seq/f'{m}.json').read_text()) for m in ('visible','infrared')]
        caps=[cv2.VideoCapture(str(seq/f'{m}.mp4')) for m in ('visible','infrared')]
        lengths=[len(a['gt_rect']) for a in annotations]+[len(a['exist']) for a in annotations]+[int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps]
        if len(set(lengths)) != 1:
            raise ValueError(f'Frame count mismatch {seq}: {lengths}')
        shapes=[(int(c.get(cv2.CAP_PROP_FRAME_WIDTH)),int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))) for c in caps]
        valid=[]
        for i in range(lengths[0]):
            try:
                for ann,(w,h) in zip(annotations,shapes):
                    yolo_label(ann['gt_rect'][i],ann['exist'][i],w,h)
            except ValueError:
                excluded.append({'sequence':name,'frame':i,'reason':'present_with_invalid_box'})
            else:
                valid.append(i)
        nframes=COUNTS[split][1]
        if len(valid)<nframes:
            raise ValueError(f'Insufficient valid frames {seq}')
        indices=[valid[i] for i in np.linspace(0,len(valid)-1,nframes,dtype=int)]
        for index in indices:
            stem=f'{name}_{index:06d}'
            for mi,(modality,cap,ann) in enumerate(zip(('visible','infrared'),caps,annotations)):
                frame=read_frame(cap,index)
                h,w=frame.shape[:2]
                encoded_ok,encoded=cv2.imencode('.jpg',frame)
                if not encoded_ok:
                    raise RuntimeError('JPEG encoding failed')
                encoded.tofile(str(output/modality/split/f'{stem}.jpg'))
                label=yolo_label(ann['gt_rect'][index],ann['exist'][index],w,h)
                (output/('labels' if mi==0 else 'labels_ir')/split/f'{stem}.txt').write_text(label)
            manifest.append({**row,'frame_zero_based':index,'shapes':shapes,
                             'visible_exist':annotations[0]['exist'][index],
                             'infrared_exist':annotations[1]['exist'][index]})
        for cap in caps:
            cap.release()
        print(f'{split} {name}: {nframes} pairs',flush=True)
    config={'path':output.resolve().as_posix(),'nc':1,'names':['uav']}
    for split in COUNTS:
        for modality,key in [('visible','rgb'),('infrared','ir')]:
            config[f'{split}_{key}']=(output/modality/split).resolve().as_posix()
    (output/'manifest.json').write_text(json.dumps({'seed':seed,'excluded':excluded,'sequences':selected,'samples':manifest},indent=2),encoding='utf-8')
    (REPO/'data/multispectral/anti_uav_24videos.yaml').write_text(yaml.safe_dump(config,allow_unicode=True),encoding='utf-8')
    print({s:sum(r['split']==s for r in manifest) for s in COUNTS})


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output',type=Path,default=DEFAULT_OUTPUT)
    p.add_argument('--seed',type=int,default=2026)
    a=p.parse_args()
    prepare(a.source,a.output,a.seed)
