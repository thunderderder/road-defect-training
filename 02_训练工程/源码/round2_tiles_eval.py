"""Full-image AP from native full pass plus all overlapping tile predictions.

Pins the installed 8.4.38 validator API; no test option and no new dependencies.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import time

import tools as t
from checkpoint_support import atomic_json
from round2_tiles import windows, RECIPE


def tile_to_batch(boxes, window, ratio_pad):
    """Crop-local xyxy -> original -> the native validator's letterbox space."""
    result = boxes.clone()
    result[:, [0, 2]] += window[0]
    result[:, [1, 3]] += window[1]
    # load_image rounds the resized width and height independently. Preserve
    # both actual ratios when projecting into the validator's target space.
    (gain_y, gain_x), pad = ratio_pad
    result[:, [0, 2]] = result[:, [0, 2]] * gain_x + pad[0]
    result[:, [1, 3]] = result[:, [1, 3]] * gain_y + pad[1]
    return result


def evaluate(dataset, weights, output, tile_size=1024, overlap=0.2):
    import cv2
    import torch
    from torchvision.ops import batched_nms
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.models.yolo.detect.predict import DetectionPredictor
    from ultralytics.utils import nms, ops
    import yaml
    if importlib.metadata.version('ultralytics') != '8.4.38':
        raise ValueError('Validate the custom validator against the installed version first')
    dataset, weights, output = Path(dataset).resolve(), Path(weights).resolve(), Path(output).resolve()
    summary = t.verify_dataset(dataset)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
    if output.exists():
        raise ValueError('Evaluation output already exists')
    output.mkdir(parents=True)
    torch.set_num_threads(2)
    report = {'status': 'running', 'split': 'val', 'test_used': False, 'formal_ready': summary['formal_ready'],
        'weights': str(weights), 'weights_sha256': t.sha(weights), 'dataset': str(dataset),
        'dataset_checksums_sha256': t.sha(dataset/'checksums.json'), 'code_sha256': t.sha(__file__),
        'protocol': {'imgsz': 1280, 'batch': 4, 'device': '0', 'half': False, 'conf': 0.001,
            'iou': 0.7, 'global_class_aware_nms_iou': 0.7, 'max_det': 300, 'tile_size': tile_size,
            'overlap': overlap, 'full_image_pass': True, 'tile_rect': False, 'multi_label': True,
            'coordinates': 'tiles projected into native full-image validator space before AP'},
        'ultralytics': importlib.metadata.version('ultralytics'), 'torch': torch.__version__,
        'gpu': torch.cuda.get_device_name(0), 'metric_note': 'AP-selected P/R, not deployment-threshold P/R; speed includes additional views, not vehicle end-to-end speed.'}
    atomic_json(output/'evaluation.json', report)
    runtime = output/'data.runtime.yaml'
    runtime.write_text(yaml.safe_dump({'path': dataset.as_posix(), 'train': 'images/train',
        'val': 'images/val', 'names': t.NAMES}), encoding='utf8')
    model, tile_model = YOLO(str(weights)), YOLO(str(weights))
    if list(model.names.values()) != t.NAMES:
        raise ValueError('Four-class checkpoint required')
    t.check_finite_model(model, fp16_finite=False)

    class MultiLabelPredictor(DetectionPredictor):
        def postprocess(self, preds, img, orig_imgs, **kwargs):
            predictions = nms.non_max_suppression(preds, self.args.conf, self.args.iou,
                multi_label=True, max_det=self.args.max_det, nc=0, end2end=False)
            return self.construct_results(predictions, img, orig_imgs)

    counts = {'images': 0, 'tile_views': 0, 'full_views': 0, 'predictions_before_global_nms': 0,
              'predictions_after_global_nms': 0, 'tile_seconds': 0.0}
    predictions_file = (output/'predictions.jsonl').open('w', encoding='utf8')

    class TiledValidator(DetectionValidator):
        def update_metrics(self, preds, batch):
            for si, pred in enumerate(preds):
                path = batch['im_file'][si]
                image = cv2.imread(str(path))
                if image is None:
                    raise ValueError('Cannot decode '+str(path))
                height, width = image.shape[:2]
                positions = [w for w in windows(width, height, tile_size, overlap) if w != (0, 0, width, height)]
                boxes, scores, classes = [pred['bboxes']], [pred['conf']], [pred['cls']]
                start = time.monotonic()
                for offset in range(0, len(positions), 4):
                    positions_batch = positions[offset:offset+4]
                    views = [image[y:b, x:r].copy() for x, y, r, b in positions_batch]
                    results = tile_model.predict(views, predictor=MultiLabelPredictor, imgsz=1280,
                        batch=4, device='0', half=False, conf=0.001, iou=0.7, max_det=300,
                        rect=False, verbose=False, save=False, stream=False)
                    for result, window in zip(results, positions_batch):
                        boxes.append(tile_to_batch(result.boxes.xyxy.to(pred['bboxes'].device), window, batch['ratio_pad'][si]))
                        scores.append(result.boxes.conf.to(pred['conf'].device))
                        classes.append(result.boxes.cls.to(pred['cls'].device))
                torch.cuda.synchronize()
                counts['tile_seconds'] += time.monotonic()-start
                boxes, scores, classes = torch.cat(boxes), torch.cat(scores), torch.cat(classes)
                keep = batched_nms(boxes, scores, classes, 0.7)[:300] if positions else torch.arange(len(scores), device=scores.device)
                preds[si] = {'bboxes': boxes[keep], 'conf': scores[keep], 'cls': classes[keep],
                             'extra': boxes.new_zeros((len(keep), 0))}
                counts['images'] += 1; counts['full_views'] += 1; counts['tile_views'] += len(positions)
                counts['predictions_before_global_nms'] += len(scores)
                counts['predictions_after_global_nms'] += len(keep)
                original_boxes = ops.scale_boxes(batch['img'].shape[2:], boxes[keep].clone(),
                    batch['ori_shape'][si], ratio_pad=batch['ratio_pad'][si])
                predictions_file.write(json.dumps({'image': Path(path).name, 'width': width, 'height': height,
                    'tile_views': len(positions), 'boxes_xyxy': original_boxes.cpu().tolist(),
                    'confidence': scores[keep].cpu().tolist(), 'class_id': classes[keep].int().cpu().tolist()})+'\n')
            super().update_metrics(preds, batch)

    start = time.monotonic()
    try:
        metrics = model.val(validator=TiledValidator, data=str(runtime), project=str(output), name='validation',
            split='val', imgsz=1280, batch=4, device='0', half=False, conf=0.001, iou=0.7,
            max_det=300, plots=False, workers=0, verbose=False)
        report.update(status='completed', metrics={k: float(v) for k, v in metrics.results_dict.items()},
            per_class=[{'class_id': int(cid), 'class_name': t.NAMES[int(cid)],
                'precision_reported': float(metrics.box.p[i]), 'recall_reported': float(metrics.box.r[i]),
                'AP50': float(metrics.box.ap50[i]), 'AP50_95': float(metrics.box.ap[i])}
                for i, cid in enumerate(metrics.box.ap_class_index)])
    except BaseException as exc:
        report.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=str(exc))
        raise
    finally:
        predictions_file.close()
        report.update(seconds=round(time.monotonic()-start, 3), counts=counts)
        report['wall_ms_per_image'] = report['seconds']*1000/counts['images'] if counts['images'] else None
        atomic_json(output/'evaluation.json', report)
    print(json.dumps({'evaluation': str(output/'evaluation.json'), 'status': report['status']}), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('dataset', 'weights', 'output'):
        parser.add_argument('--'+key, type=Path, required=True)
    parser.add_argument('--tile-size', type=int, default=RECIPE['tile_size'])
    parser.add_argument('--overlap', type=float, default=RECIPE['overlap'])
    args = parser.parse_args()
    evaluate(args.dataset, args.weights, args.output, args.tile_size, args.overlap)
