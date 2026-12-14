"""Publish a new dataset only from an explicit, complete human audit export."""
import argparse
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
import os
import shutil

import tools as t


def validate_human_audit(manifest, audit, digest):
    if audit.get('format') != 'road-round2-human-audit-v1' or audit.get('dataset_checksums_sha256') != digest:
        raise ValueError('Human audit belongs to a different dataset version')
    if not str(audit.get('reviewer', '')).strip():
        raise ValueError('Actual human reviewer is required')
    answers = audit.get('records', {})
    if set(answers) != {row['sample_id'] for row in manifest}:
        raise ValueError('Every candidate needs an explicit human audit decision')
    selected, excluded, groups = [], [], defaultdict(set)
    for row in manifest:
        answer = answers[row['sample_id']]
        if answer.get('image') != row['image'] or answer.get('image_sha256') != row['image_sha256']:
            raise ValueError('Stale image identity/hash in human audit')
        if not answer.get('reviewed_at'):
            raise ValueError('Unreviewed candidate remains; do not auto-approve')
        if answer.get('exclude_image') is True:
            if not str(answer.get('notes', '')).strip() or answer.get('approved_image') is True:
                raise ValueError('Exclusion requires a reason and cannot also approve image quality')
            excluded.append(row['sample_id'])
            continue
        if answer.get('approved_image') is not True or answer.get('group_reviewed') is not True or not str(answer.get('group_id', '')).strip():
            raise ValueError('Image quality and location grouping need human confirmation')
        groups[answer['group_id']].add(row['split'])
        selected.append(deepcopy(row) | {'approved': True, 'group_reviewed': True,
                                      'group_id': answer['group_id'], 'human_audit': deepcopy(answer)})
    if any(len(sides) != 1 for sides in groups.values()):
        raise ValueError('Human location group crosses train/val/test; reissue split before training')
    if set(row['split'] for row in selected) != {'train', 'val', 'test'}:
        raise ValueError('Human exclusions left an empty split')
    return selected, excluded


def finalize(args):
    import yaml
    source, out = args.candidate.resolve(), args.output.resolve()
    if out.exists() or out == source or source in out.parents or out in source.parents:
        raise ValueError('New output must be disjoint and must not exist')
    t.verify_dataset(source)
    manifest = t.read(source/'manifest.json')
    audit_digest = t.sha(args.human_audit)
    selected, excluded = validate_human_audit(manifest, t.read(args.human_audit), t.sha(source/'checksums.json'))
    boxes = defaultdict(Counter)
    for row in selected:
        for line in (source/row['label']).read_text(encoding='ascii').splitlines():
            boxes[row['split']][t.NAMES[int(line.split()[0])]] += 1
    if not boxes['train'] or not boxes['val']:
        raise ValueError('Train and validation must both contain positive boxes')
    out.mkdir(parents=True)
    checks = {}
    for row in selected:
        for name in (row['image'], row['label']):
            target = out/name
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.link(source/name, target)
            except OSError:
                shutil.copy2(source/name, target)
            checks[name] = t.sha(target)
    shutil.copy2(args.human_audit, out/'human_audit.json')
    assert t.sha(out/'human_audit.json') == audit_digest
    summary = t.read(source/'summary.json') | {
        'formal_ready': True, 'status': 'human_audited_for_training_not_vehicle_acceptance',
        'images': dict(Counter(row['split'] for row in selected)),
        'boxes': {side: dict(value) for side, value in boxes.items()},
        'selected_origins': dict(Counter(row['origin'] for row in selected)),
        'missing_classes': {side: [name for name in t.NAMES if not boxes[side][name]] for side in ('train', 'val', 'test')},
        'groups': len({row['group_id'] for row in selected}),
        'human_excluded': excluded, 'audit_sha256': audit_digest, 'test_evaluation_allowed': True,
        'warnings': ['Historical platform data does not establish vehicle-camera acceptance.',
                     'Historical checkpoint exposure cannot be undone by removing current data.',
                     'Review per-class support; rare validation/test classes have high uncertainty.'],
        'candidate_checksums_sha256': t.sha(source/'checksums.json')}
    t.write(out/'manifest.json', selected)
    t.write(out/'summary.json', summary)
    (out/'data.yaml').write_text(yaml.safe_dump({'path': out.as_posix(), 'train': 'images/train', 'val': 'images/val', 'test': 'images/test', 'names': t.NAMES}), encoding='utf8')
    for name in ('manifest.json', 'summary.json', 'data.yaml', 'human_audit.json'):
        checks[name] = t.sha(out/name)
    t.write(out/'checksums.json', checks)
    print(str(out), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', required=True, type=Path)
    parser.add_argument('--human-audit', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    finalize(parser.parse_args())
