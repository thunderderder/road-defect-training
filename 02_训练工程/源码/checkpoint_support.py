"""Atomic rolling checkpoints and conservative resume validation."""
from pathlib import Path
import json
import os
import shutil
import time


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf8')
    os.replace(temporary, path)


def save_resume_checkpoint(trainer):
    """Runs after Ultralytics finishes writing a completed epoch checkpoint."""
    last = Path(trainer.last)
    latest, previous = last.with_name('last_complete.pt'), last.with_name('previous_complete.pt')
    if latest.exists():
        temporary = previous.with_suffix('.tmp')
        shutil.copy2(latest, temporary)
        os.replace(temporary, previous)
    temporary = latest.with_suffix('.tmp')
    shutil.copy2(last, temporary)
    os.replace(temporary, latest)
    atomic_json(last.parent/'resume_state.json', {'last_completed_epoch': int(trainer.epoch)+1,
                'latest': str(latest), 'previous': str(previous) if previous.exists() else None,
                'updated_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                'granularity': 'completed_epoch_optimizer_scaler_ema; unfinished epoch is repeated'})


def select_resume_checkpoint(weights):
    import torch
    candidates, errors = [], []
    for name in ('last_complete.pt', 'previous_complete.pt', 'last.pt', 'best.pt'):
        path = Path(weights)/name
        if not path.is_file():
            continue
        try:
            checkpoint = torch.load(path, map_location='cpu', weights_only=False)
            if checkpoint.get('optimizer') is None or checkpoint.get('epoch', -1) < 0:
                raise ValueError('Stripped/completed checkpoint has no resumable optimizer state')
            candidates.append((int(checkpoint['epoch']), name != 'last.pt', path))
        except Exception as exc:
            errors.append({'file': str(path), 'error': str(exc)})
    if not candidates:
        raise ValueError('No valid completed-epoch checkpoint: '+str(errors))
    return max(candidates, key=lambda entry: entry[:2])[2], errors
