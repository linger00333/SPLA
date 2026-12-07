"""Audit train/val GT provenance, pixel sizes and 10 paired RGB/IR previews."""
import argparse, csv, json, random
from functools import lru_cache
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw


def labels(path):
    rows = [list(map(float, line.split())) for line in path.read_text().splitlines() if line.strip()]
    a = np.array(rows, dtype=float).reshape(-1, 5)
    if len(a) and (not np.isfinite(a).all() or (a[:, 3:] <= 0).any()):
        raise ValueError(f'Invalid labels: {path}')
    return a[:, 1:]


@lru_cache(None)
def annotation(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def expected(ann, index, w, h):
    if not ann['exist'][index]:
        return np.empty((0, 4))
    x,y,bw,bh = ann['gt_rect'][index]
    x1,y1,x2,y2 = max(0,x),max(0,y),min(w,x+bw),min(h,y+bh)
    return np.array([[(x1+x2)/2/w,(y1+y2)/2/h,(x2-x1)/w,(y2-y1)/h]])


def stats(rows):
    a = np.array(rows).reshape(-1, 2)
    if not len(a):
        return {'count':0}
    return {'count':len(a), 'width_height_min':a.min(0).tolist(),
            'width_height_mean':a.mean(0).tolist(),
            'width_height_percentiles':{str(p):np.percentile(a,p,axis=0).tolist() for p in [10,25,50,75,90,95,99]},
            'width_height_max':a.max(0).tolist(),
            'both_width_height_lt16_count':int(((a[:,0]<16)&(a[:,1]<16)).sum()),
            'both_width_height_lt16_percent':float(((a[:,0]<16)&(a[:,1]<16)).mean()*100),
            'area_lt256_percent':float((a.prod(1)<256).mean()*100)}


def box(draw, b, color):
    cx,cy,w,h = b*np.array([640,360,640,360])
    draw.rectangle((cx-w/2,cy-h/2,cx+w/2,cy+h/2),outline=color,width=2)


def main(args):
    root, source = args.data.resolve(), args.source.resolve()
    manifest = json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {'data':str(root),'source':str(source),'seed':args.seed,
               'reference_modality':'RGB if labels match original visible.json',
               'small_definition':'width < 16 AND height < 16; strict threshold; denominator=positive boxes',
               'input_scale':'640x360 content, then letterbox; padding does not change box width/height',
               'splits':{}}
    candidates, csvrows = [], []
    for split in ['train','val']:
        records = [r for r in manifest['samples'] if r['split']==split]
        sizes = {k:[] for k in ['RGB_original','IR_original','RGB_input640','IR_input640']}
        checked, mismatches = {'RGB':0,'IR':0}, []
        for r in records:
            stem = f"{r['sequence']}_{r['frame_zero_based']:06d}"
            pair = {}
            for mode, imagefolder, labelfolder, rawname in [('RGB','visible','labels','visible'),('IR','infrared','labels_ir','infrared')]:
                path = root/imagefolder/split/f'{stem}.jpg'
                with Image.open(path) as im:
                    w,h = im.size
                b = labels(root/labelfolder/split/f'{stem}.txt')
                ann = annotation(str(source/split/r['sequence']/f'{rawname}.json'))
                gt = expected(ann,r['frame_zero_based'],w,h)
                checked[mode] += 1
                if b.shape != gt.shape or not np.allclose(b,gt,atol=1e-7,rtol=0):
                    mismatches.append(f'{mode}/{stem}')
                for bb in b:
                    wh = np.round(bb[2:]*[w,h], 4)  # remove 8-decimal YOLO quantization at integer-pixel boundaries
                    wh640 = wh*np.array([640/w,360/h])
                    sizes[f'{mode}_original'].append(wh)
                    sizes[f'{mode}_input640'].append(wh640)
                    csvrows.append([split,stem,mode,*wh,*wh640])
                pair[mode] = {'path':path,'boxes':b}
            if len(pair['RGB']['boxes'])==len(pair['IR']['boxes'])==1:
                delta = (pair['IR']['boxes'][0,:2]-pair['RGB']['boxes'][0,:2])*[640,360]
                candidates.append({**r,'stem':stem,'pair':pair,'dx':float(delta[0]),'dy':float(delta[1]),'distance':float(np.linalg.norm(delta))})
        summary['splits'][split] = {'image_pairs':len(records),'provenance_checked':checked,
            'provenance_mismatches':mismatches, 'statistics':{k:stats(v) for k,v in sizes.items()}}
    summary['reference_modality'] = 'RGB: labels matches visible.json; labels_ir matches infrared.json' if not any(s['provenance_mismatches'] for s in summary['splits'].values()) else 'UNCONFIRMED: inspect provenance_mismatches'
    rng, selected = random.Random(args.seed), []
    for split in ['train','val']:
        pool = [c for c in candidates if c['split']==split]
        rng.shuffle(pool)
        seen = set()
        for c in pool:
            if c['sequence'] not in seen:
                selected.append(c)
                seen.add(c['sequence'])
            if len(seen)==min(5,len({x['sequence'] for x in pool})):
                break
        while sum(c['split']==split for c in selected)<5:
            extra = next(c for c in pool if c['stem'] not in {x['stem'] for x in selected})
            selected.append(extra)
    sheet = Image.new('RGB',(1280,10*210+30),'white')
    d = ImageDraw.Draw(sheet)
    d.text((5,5),'RGB GT=green | IR GT=magenta | center offsets at 640x360 input content scale | zoom shares ONE crop',fill='black')
    previews=[]
    for i,c in enumerate(selected):
        images=[]
        for mode,color in [('RGB','lime'),('IR','magenta')]:
            with Image.open(c['pair'][mode]['path']) as im:
                image=im.convert('RGB').resize((640,360))
            box(ImageDraw.Draw(image),c['pair'][mode]['boxes'][0],color)
            images.append(image)
        overlay=Image.blend(*images,0.5)
        for mode,color in [('RGB','lime'),('IR','magenta')]:
            box(ImageDraw.Draw(overlay),c['pair'][mode]['boxes'][0],color)
        bs=np.stack([c['pair'][m]['boxes'][0] for m in ['RGB','IR']])*[640,360,640,360]
        low=(bs[:,:2]-bs[:,2:]/2).min(0)-20
        high=(bs[:,:2]+bs[:,2:]/2).max(0)+20
        cx,cy=(low+high)/2
        cw=min(640,max(120,high[0]-low[0],(high[1]-low[1])*16/9))
        ch=min(360,cw*9/16)
        x1=min(max(0,cx-cw/2),640-cw); y1=min(max(0,cy-ch/2),360-ch)
        zoom=overlay.crop((int(x1),int(y1),int(x1+cw),int(y1+ch)))
        y=30+i*210
        d.text((4,y),f"{i+1:02d} {c['split']} {c['stem']} dx={c['dx']:.1f} dy={c['dy']:.1f} distance={c['distance']:.1f}px",fill='black')
        for j,(im,title) in enumerate(zip([*images,overlay,zoom],['RGB','IR resized as loader','50% overlay','shared-region zoom'])):
            sheet.paste(im.resize((320,180)),(j*320,y+27))
            d.text((j*320+4,y+14),title,fill='black')
        previews.append({k:c[k] for k in ['split','sequence','stem','phase','dx','dy','distance']})
    summary['sampled_pairs']=previews
    summary['offset_warning']='Offsets compare independent GT centers after current resizing, not a calibrated global image registration error. Zoom is the same region, never separately re-centered.'
    sheet.save(args.output/'pairs10.jpg',quality=95)
    with (args.output/'box_sizes.csv').open('w',newline='',encoding='utf-8-sig') as f:
        writer=csv.writer(f); writer.writerow(['split','frame','modality','width_original_px','height_original_px','width_input640_px','height_input640_px']); writer.writerows(csvrows)
    for split in ['train','val']:
        a=np.array([[c['dx'],c['dy'],c['distance']] for c in candidates if c['split']==split])
        summary['splits'][split]['paired_positive_offset640']={'count':len(a),'median_dx_dy_distance':np.median(a,0).tolist(),'p90_distance':float(np.percentile(a[:,2],90))}
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output',type=Path,default=Path('runs/data_audit'))
    p.add_argument('--seed',type=int,default=2026)
    main(p.parse_args())
