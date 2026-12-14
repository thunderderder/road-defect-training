"""Deterministic train-only tiles, with parent identity and conservative edge labels."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import shutil

import tools as t
from checkpoint_support import atomic_json

RECIPE = {'tile_size': 1024, 'overlap': 0.2, 'min_visible_area': 0.25,
          'min_side_px': 2, 'max_positive_per_parent': 2, 'negative_parent_modulus': 4,
          'seed': 20261210, 'encoding': 'lossless_png'}


def starts(length, size, overlap):
    if length <= 0 or size <= 0 or not 0 <= overlap < 1:
        raise ValueError('Invalid tile geometry')
    if length <= size:
        return [0]
    step = max(1, int(round(size * (1 - overlap))))
    return sorted(set([*range(0, length - size + 1, step), length - size]))


def windows(width, height, size=1024, overlap=0.2):
    return [(x, y, min(x+size, width), min(y+size, height))
            for y in starts(height, size, overlap) for x in starts(width, size, overlap)]


def read_boxes(text, width, height):
    boxes = []
    for index, line in enumerate(text.splitlines()):
        values = line.split()
        if len(values) != 5:
            raise ValueError('Invalid YOLO label')
        cid = int(values[0]); cx, cy, w, h = map(float, values[1:])
        if not 0 <= cid < 4 or not (0 < w <= 1 and 0 < h <= 1):
            raise ValueError('Invalid class or box size')
        box = [(cx-w/2)*width, (cy-h/2)*height, (cx+w/2)*width, (cy+h/2)*height]
        if min(box) < -0.01 or box[2] > width+0.01 or box[3] > height+0.01:
            raise ValueError('Box outside parent image')
        boxes.append({'index': index, 'class_id': cid, 'bbox': box})
    return boxes


def clip_labels(boxes, window, min_visible=0.25, min_side=2):
    """Reject the entire tile if any intersecting target would become unlabelled."""
    x, y, right, bottom = window
    clipped = []
    for box in boxes:
        a, b, c, d = box['bbox']
        left, top, end_x, end_y = max(a, x), max(b, y), min(c, right), min(d, bottom)
        w, h = end_x-left, end_y-top
        if w <= 0 or h <= 0:
            continue
        ratio = w*h/((c-a)*(d-b))
        if ratio < min_visible or min(w, h) < min_side:
            return None, {'reason': 'small_partial_target', 'box_index': box['index'],
                          'visible_bbox_area_ratio': ratio, 'clipped_width': w, 'clipped_height': h}
        clipped.append({'parent_box_index': box['index'], 'class_id': box['class_id'],
                        'bbox': [left-x, top-y, end_x-x, end_y-y], 'visible_bbox_area_ratio': ratio})
    return clipped, None


def yolo_text(boxes, width, height):
    lines = []
    for box in boxes:
        x, y, r, b = box['bbox']
        lines.append(f"{box['class_id']} {(x+r)/2/width:.10f} {(y+b)/2/height:.10f} {(r-x)/width:.10f} {(b-y)/height:.10f}")
    return '\n'.join(lines)+('\n' if lines else '')


def rank(parent, window):
    return hashlib.sha256(f"{RECIPE['seed']}:{parent}:{window}".encode()).hexdigest()


def link_or_check(source, target, digest):
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            os.link(source, target)
        except OSError:
            shutil.copy2(source, target)
    if t.sha(target) != digest:
        raise ValueError('Existing derived reference differs: '+str(target))


def prepare(parent, output):
    from PIL import Image, ImageChops
    import yaml
    parent, output = Path(parent).resolve(), Path(output).resolve()
    summary = t.verify_dataset(parent)
    if output == parent or parent in output.parents or output in parent.parents:
        raise ValueError('Use a disjoint output directory')
    records = t.read(parent/'manifest.json')
    groups = defaultdict(set)
    for row in records:
        groups[row.get('component_id', row['image_sha256'])].add(row['split'])
        if row['split'] == 'train' and row.get('reserved_test'):
            raise ValueError('Reserved test parent in training')
    if any(len(sides) != 1 for sides in groups.values()):
        raise ValueError('Parent component crosses splits')
    frozen = {'parent': str(parent), 'parent_checksums_sha256': t.sha(parent/'checksums.json'), 'recipe': RECIPE}
    state_path = output/'preparation.json'
    if output.exists():
        if not state_path.exists() or t.read(state_path)['inputs'] != frozen:
            raise ValueError('Existing output has different or unknown inputs')
        if (output/'checksums.json').is_file():
            return t.verify_dataset(output)
    output.mkdir(parents=True, exist_ok=True)
    atomic_json(state_path, {'status': 'building', 'inputs': frozen})
    files, manifest, rejection_counts = {}, [], Counter()
    counts, box_counts, selected = Counter(), defaultdict(Counter), Counter()
    decisions = (output/'tile_decisions.jsonl').open('w', encoding='utf8')
    try:
        for number, row in enumerate(records):
            side = row['split']; source = parent/row['image']; parent_id = row['image_sha256']
            reference = dict(row, variant='full', parent_image_sha256=parent_id, parent_split=side,
                             parent_image=row['image'], parent_label=row['label'])
            link_or_check(source, output/row['image'], parent_id)
            link_or_check(parent/row['label'], output/row['label'], t.sha(parent/row['label']))
            files[row['image']] = parent_id; files[row['label']] = t.sha(parent/row['label'])
            manifest.append(reference); counts[side] += 1; selected['full_'+side] += 1
            text = (parent/row['label']).read_text(encoding='ascii')
            boxes = read_boxes(text, row['width'], row['height'])
            box_counts[side].update(t.NAMES[box['class_id']] for box in boxes)
            if side != 'train':
                continue
            candidates = []
            for window in windows(row['width'], row['height']):
                if window == (0, 0, row['width'], row['height']):
                    continue
                clipped, error = clip_labels(boxes, window)
                if error:
                    rejection_counts[error['reason']] += 1
                    decisions.write(json.dumps({'parent': parent_id, 'window': window, 'status': 'rejected', **error})+'\n')
                else:
                    candidates.append((window, clipped))
            positives = sorted((c for c in candidates if c[1]), key=lambda c: rank(parent_id, c[0]))[:2]
            negatives = sorted((c for c in candidates if not c[1]), key=lambda c: rank(parent_id, c[0]))
            chosen = positives + (negatives[:1] if int(parent_id, 16) % 4 == 0 else [])
            chosen_windows = {item[0] for item in chosen}
            for window, clipped in candidates:
                if window not in chosen_windows:
                    decisions.write(json.dumps({'parent': parent_id, 'window': window, 'status': 'not_sampled'})+'\n')
            if chosen:
                with Image.open(source) as raw:
                    rgb = raw.convert('RGB')
                for window, clipped in chosen:
                    x, y, r, b = window; stem = parent_id+f'_tile_{x}_{y}_{r}_{b}'
                    image_name, label_name = f'images/train/{stem}.png', f'labels/train/{stem}.txt'
                    crop = rgb.crop(window); image_path = output/image_name
                    if image_path.exists():
                        with Image.open(image_path) as existing:
                            if existing.size != crop.size or ImageChops.difference(existing.convert('RGB'), crop).getbbox():
                                raise ValueError('Interrupted tile differs from recipe: '+str(image_path))
                    else:
                        temporary = image_path.with_suffix('.png.tmp')
                        crop.save(temporary, format='PNG', compress_level=3)
                        os.replace(temporary, image_path)
                    label_text = yolo_text(clipped, r-x, b-y)
                    label_path = output/label_name
                    if label_path.exists() and label_path.read_text(encoding='ascii') != label_text:
                        raise ValueError('Interrupted tile label differs')
                    label_path.write_text(label_text, encoding='ascii')
                    digest = t.sha(image_path)
                    files[image_name] = digest; files[label_name] = t.sha(label_path)
                    manifest.append(reference | {'variant': 'tile', 'image': image_name, 'label': label_name,
                        'image_sha256': digest, 'width': r-x, 'height': b-y, 'crop_xyxy': list(window),
                        'derived_boxes': clipped})
                    counts['train'] += 1; selected['positive_tiles' if clipped else 'background_tiles'] += 1
                    box_counts['train'].update(t.NAMES[box['class_id']] for box in clipped)
                    decisions.write(json.dumps({'parent': parent_id, 'window': window, 'status': 'selected', 'boxes': clipped})+'\n')
            if number % 100 == 0:
                print(f'Prepared parents {number+1}/{len(records)}; selected tiles {selected["positive_tiles"]+selected["background_tiles"]}', flush=True)
    finally:
        decisions.close()
    if t.sha(parent/'checksums.json') != frozen['parent_checksums_sha256']:
        raise ValueError('Parent metadata changed')
    t.verify_dataset(parent)
    result = dict(summary, images=dict(counts), boxes={s: dict(c) for s, c in box_counts.items()},
                  status='unaudited_train_tiles_with_parent_holdouts', formal_ready=False,
                  tile_recipe=RECIPE, parent_dataset=str(parent), parent_checksums_sha256=frozen['parent_checksums_sha256'],
                  derived_counts=dict(selected), rejected_tiles=dict(rejection_counts), test_evaluation_allowed=False)
    atomic_json(output/'manifest.json', manifest)
    atomic_json(output/'summary.json', result)
    (output/'data.yaml').write_text(yaml.safe_dump({'path': output.as_posix(), 'train': 'images/train',
        'val': 'images/val', 'test': 'images/test', 'names': t.NAMES}), encoding='utf8')
    atomic_json(state_path, {'status': 'completed', 'inputs': frozen})
    for name in ('manifest.json', 'summary.json', 'data.yaml', 'preparation.json', 'tile_decisions.jsonl'):
        files[name] = t.sha(output/name)
    atomic_json(output/'checksums.json', files)
    t.verify_dataset(output)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(prepare(args.parent, args.output), ensure_ascii=False))
