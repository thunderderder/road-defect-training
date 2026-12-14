"""One entry point for the portable developer kit. Only verification needs no dependencies."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SRC = HERE / '源码'
ROOT = HERE.parent
DATA = ROOT / '01_训练数据'
BASE = DATA / '整图'
WEIGHTS = ROOT / '03_训练结果' / '模型权重'
WORK = SRC / 'work'
sys.path.insert(0, str(SRC))
import tools as t
from finalize_round2_dataset import finalize

PROFILES = {
    'E1': ('round1_best.pt', 640),
    'E2': ('round1_best.pt', 1280),
    'E3': ('crack_pothole_manhole_200.pt', 1280),
    'E4': ('crack_pothole_manhole_200.pt', 1280),
}


def verify():
    checks = {}
    for name, digest in t.read(SRC/'assets.json').items():
        path = ROOT / name
        if not path.is_file() or t.sha(path) != digest:
            raise ValueError(f'请在仓库根目录解压匹配版本的网盘文件 {name}')
        checks.update(t.read(path))
    for name, digest in checks.items():
        if t.sha(t.safe_image(ROOT, name)) != digest:
            raise ValueError(f'文件已变化，需重新核对来源 {name}')
    for folder in [BASE, DATA/'E4切片']:
        for key in ['images', 'labels']:
            actual = {p.relative_to(ROOT).as_posix() for p in (folder/key).glob('*/*') if p.is_file()}
            prefix = (folder/key).relative_to(ROOT).as_posix()+'/'
            if actual != {name for name in checks if name.startswith(prefix)}:
                raise ValueError(f'数据目录出现额外文件 {folder/key}')
    rows = t.read(BASE/'manifest.json')
    review = [{k:r[k] for k in ('sample_id','image','image_sha256','split','origin','component_id','original_name','width','height')} | {'boxes':r['native_annotation']['boxes']} for r in rows]
    payload = json.dumps({'hash':t.sha(BASE/'checksums.json'),'rows':review},ensure_ascii=False).replace('<',r'\u003c')
    template = (SRC/'quality.html').read_text(encoding='utf8')
    (DATA/'训练前质检.html').write_text(template.replace('/*DATA*/{}',payload),encoding='utf8')
    print(f'交付文件 SHA256 一致，共 {len(checks)} 项。此检查不代替人工质检。')


def attach_tiles(parent, output):
    """Attach only frozen training crops whose unchanged parent passed quality review."""
    summary = t.verify_dataset(parent)
    base_hash = t.sha(BASE / 'checksums.json')
    if summary.get('candidate_checksums_sha256') != base_hash:
        raise ValueError('E4 切片只适用于本包整图的质检发布版本')
    t.full_training_scope(summary)
    tiles = DATA / 'E4切片'
    selected = {r['image']: r for r in t.read(parent/'manifest.json')}
    rows = list(selected.values())
    files = {}
    output.mkdir(parents=True, exist_ok=False)

    def copy(source, name):
        src = t.safe_image(source, name)
        dst = output/name
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copyfile(src, dst)
        files[name] = t.sha(dst)

    for row in rows:
        for key in ['image','label']:
            copy(parent, row[key])
    counts = Counter(summary['boxes']['train'])
    for item in t.read(tiles/'manifest.json'):
        row = selected.get(item['parent_image'])
        if row is None:
            continue
        if (row['split'] != 'train' or item['split'] != 'train' or
                row['image_sha256'] != item['parent_image_sha256'] or
                files[row['image']] != row['image_sha256'] or
                files[row['label']] != t.sha(BASE/row['label'])):
            raise ValueError('切片来源或划分异常')
        for key in ['image','label']:
            copy(tiles, item[key])
        counts.update(t.NAMES[b['class_id']] for b in item['derived_boxes'])
        rows.append(row | item)
    summary['images']['train'] += len(rows) - len(selected)
    summary['boxes']['train'] = dict(counts)
    summary['training_tiles'] = len(rows) - len(selected)
    summary['reviewed_parent_sha256'] = t.sha(parent/'checksums.json')
    summary['test_evaluation_allowed'] = False
    copy(parent, 'human_audit.json')
    t.write(output/'manifest.json', rows)
    t.write(output/'summary.json', summary)
    for name in ['manifest.json','summary.json']:
        files[name] = t.sha(output/name)
    t.write(output/'checksums.json', files)
    t.verify_dataset(output)
    return output


def run(*args):
    subprocess.run([sys.executable, str(SRC/'tools.py'), *map(str,args)], cwd=SRC, check=True)


def main():
    p = argparse.ArgumentParser(description='第二轮四类目标检测 · 开发入口')
    p.add_argument('action', choices=['check','publish','train','evaluate'])
    p.add_argument('--audit', type=Path, help='开发质检页导出的 JSON')
    p.add_argument('--model', choices=PROFILES, default='E4')
    p.add_argument('--name', default='v1', help='新训练编号，只允许字母、数字、横线和下划线')
    p.add_argument('--batch', type=int, default=4)
    p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    if not args.name or not all(c.isalnum() or c in '-_' for c in args.name):
        p.error('训练编号无效')
    if args.action == 'publish' and not args.audit:
        p.error('需指定 --audit')
    if args.batch < 1 or args.workers < 0:
        p.error('batch 或 workers 无效')
    verify()
    if args.action == 'check':
        return
    initial, size = PROFILES[args.model]
    if args.action == 'evaluate':
        run('evaluate','--dataset',BASE,'--weights',WEIGHTS/(args.model+'.pt'),
            '--split','val','--device',0,'--imgsz',size,'--batch',args.batch,'--no-plots')
        return
    parent = WORK/('approved_'+args.name)
    if args.action == 'publish':
        finalize(argparse.Namespace(candidate=BASE, output=parent, human_audit=args.audit))
        return
    if not parent.exists():
        p.error('该编号尚未完成开发质检发布，请先执行 publish')
    summary = t.verify_dataset(parent)
    t.full_training_scope(summary)
    if summary.get('candidate_checksums_sha256') != t.sha(BASE/'checksums.json'):
        p.error('质检发布版本与本包不符')
    exp = WORK/(args.model+'_'+args.name)
    if exp.exists():
        p.error('已存在同编号结果，请勿覆盖')
    if args.model == 'E4':
        parent = attach_tiles(parent, WORK/('mixed_'+args.name))
    run('train','--dataset',parent,'--profile','rtx4080','--weights',HERE/'初始权重'/initial,
        '--imgsz',size,'--batch',args.batch,'--workers',args.workers,'--device',0,
        '--run-dir',exp,'--resumable')
    run('evaluate','--dataset',parent,'--weights',exp/'fit/weights/best.pt',
        '--split','val','--device',0,'--imgsz',size,'--batch',args.batch,'--no-plots')


if __name__ == '__main__':
    main()
