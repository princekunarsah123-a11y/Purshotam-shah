import cv2
import numpy as np
import os
import time
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist

DATASET_FOLDER = r"C:\Users\motis\Desktop\test"
OUTPUT_FOLDER  = r"C:\Users\motis\Desktop\test\results"
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')


def detect_with_otsu(gray_image):
    blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary


def detect_with_fixed(gray_image, threshold=30):
    blurred = cv2.GaussianBlur(gray_image, (5, 5), 0)
    _, binary = cv2.threshold(blurred, threshold, 255, cv2.THRESH_BINARY)
    return binary


def find_debris(binary_image):
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if not (2 <= area <= 150):
            continue
        x, y, w, h = cv2.boundingRect(contour)
        aspect_ratio = w / max(h, 1)
        if not (0.2 <= aspect_ratio <= 5.0):
            continue
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        if hull_area <= 0:
            continue
        solidity = area / hull_area
        if solidity < 0.5:
            continue
        M = cv2.moments(contour)
        if M['m00'] == 0:
            continue
        cx = M['m10'] / M['m00']
        cy = M['m01'] / M['m00']
        detections.append({'cx': cx, 'cy': cy, 'bbox': (x, y, w, h), 'area': area})
    return detections


def run_detection(image_path, method='otsu'):
    image = cv2.imread(image_path)
    if image is None:
        return [], None, None, 0
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    t_start = time.perf_counter()
    if method == 'otsu':
        binary = detect_with_otsu(gray)
    else:
        binary = detect_with_fixed(gray)
    detections = find_debris(binary)
    latency_ms = (time.perf_counter() - t_start) * 1000
    annotated = image.copy()
    for det in detections:
        x, y, w, h = det['bbox']
        cv2.rectangle(annotated, (x, y), (x+w, y+h), (0, 255, 0), 2)
        cv2.circle(annotated, (int(det['cx']), int(det['cy'])), 3, (0, 0, 255), -1)
        cv2.putText(annotated, f"A:{det['area']:.0f}", (x, y-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
    return detections, binary, annotated, latency_ms


def compute_iou(boxA, boxB):
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0]+boxA[2], boxB[0]+boxB[2])
    yB = min(boxA[1]+boxA[3], boxB[1]+boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = boxA[2] * boxA[3]
    areaB = boxB[2] * boxB[3]
    return inter / (areaA + areaB - inter)


def calculate_metrics(pred_detections, gt_boxes, iou_threshold=0.4):
    pred_boxes = [d['bbox'] for d in pred_detections]
    if len(gt_boxes) == 0 and len(pred_boxes) == 0:
        return {'tp': 0, 'fp': 0, 'fn': 0, 'precision': 1.0, 'recall': 1.0, 'f1': 1.0, 'mean_iou': 1.0}
    if len(gt_boxes) == 0:
        return {'tp': 0, 'fp': len(pred_boxes), 'fn': 0, 'precision': 0.0, 'recall': 1.0, 'f1': 0.0, 'mean_iou': 0.0}
    if len(pred_boxes) == 0:
        return {'tp': 0, 'fp': 0, 'fn': len(gt_boxes), 'precision': 1.0, 'recall': 0.0, 'f1': 0.0, 'mean_iou': 0.0}
    matched_gt = set()
    tp = 0
    iou_scores = []
    for pb in pred_boxes:
        best_iou = 0.0
        best_gt_i = -1
        for gi, gb in enumerate(gt_boxes):
            if gi in matched_gt:
                continue
            iou = compute_iou(pb, gb)
            if iou > best_iou:
                best_iou = iou
                best_gt_i = gi
        if best_iou >= iou_threshold and best_gt_i >= 0:
            tp += 1
            matched_gt.add(best_gt_i)
            iou_scores.append(best_iou)
    fp = len(pred_boxes) - tp
    fn = len(gt_boxes) - tp
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    mean_iou = float(np.mean(iou_scores)) if iou_scores else 0.0
    return {'tp': tp, 'fp': fp, 'fn': fn, 'precision': precision,
            'recall': recall, 'f1': f1, 'mean_iou': mean_iou}


def save_comparison_chart(results_otsu, results_fixed, output_path):
    metrics = ['Precision', 'Recall', 'F1-Score', 'Mean IoU']

    def agg(results):
        tp = sum(r['tp'] for r in results)
        fp = sum(r['fp'] for r in results)
        fn = sum(r['fn'] for r in results)
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        miou = np.mean([r['mean_iou'] for r in results])
        return [p, r, f1, miou]

    vals_otsu = agg(results_otsu)
    vals_fixed = agg(results_fixed)
    x = np.arange(len(metrics))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, vals_fixed, width, label='Baseline (Fixed T=30)', color='#CC4444', alpha=0.85)
    bars2 = ax.bar(x + width/2, vals_otsu,  width, label='Proposed (Otsu Adaptive)', color='#2266AA', alpha=0.85)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title('Detection Performance: Proposed Method vs Baseline', fontsize=13, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics, fontsize=11)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    for bar in bars1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.01, f'{h:.3f}', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.01, f'{h:.3f}', ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_counts_chart(detection_counts, output_path):
    image_names = [os.path.basename(f) for f in detection_counts.keys()]
    counts = list(detection_counts.values())
    short_names = [n[:12] + '...' if len(n) > 12 else n for n in image_names]
    fig, ax = plt.subplots(figsize=(max(12, len(counts)*0.4), 5))
    ax.bar(range(len(counts)), counts, color='#2266AA', alpha=0.85)
    ax.set_xlabel('Image', fontsize=11)
    ax.set_ylabel('Debris Detected', fontsize=11)
    ax.set_title('Debris Count Per Image', fontsize=13, fontweight='bold')
    ax.set_xticks(range(len(counts)))
    ax.set_xticklabels(short_names, rotation=90, fontsize=7)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_latency_chart(latencies_otsu, latencies_fixed, output_path):
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(latencies_fixed, color='#CC4444', alpha=0.7, label='Fixed Threshold', linewidth=1)
    ax.plot(latencies_otsu,  color='#2266AA', alpha=0.9, label='Otsu Adaptive',   linewidth=1.5)
    ax.axhline(np.mean(latencies_otsu), color='#2266AA', linestyle='--', linewidth=1,
               label=f'Otsu Mean: {np.mean(latencies_otsu):.1f} ms')
    ax.set_xlabel('Image Index', fontsize=11)
    ax.set_ylabel('Processing Time (ms)', fontsize=11)
    ax.set_title('Per-Frame Processing Latency', fontsize=13, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()


def save_report(summary, output_path):
    lines = [
        "=" * 65,
        "  SPACE DEBRIS DETECTION - FULL VERIFICATION REPORT",
        "=" * 65,
        "",
        f"  Total images processed   : {summary['total_images']}",
        f"  Total debris detected    : {summary['total_detections']}",
        f"  Mean latency (ms/frame)  : {summary['mean_latency_ms']:.2f}",
        f"  Max  latency (ms/frame)  : {summary['max_latency_ms']:.2f}",
        f"  Min  latency (ms/frame)  : {summary['min_latency_ms']:.2f}",
        "",
        "-" * 65,
        "  PROPOSED METHOD (Otsu Adaptive Thresholding)",
        "-" * 65,
        f"  Precision  : {summary['otsu_precision']:.4f}",
        f"  Recall     : {summary['otsu_recall']:.4f}",
        f"  F1-Score   : {summary['otsu_f1']:.4f}",
        f"  Mean IoU   : {summary['otsu_mean_iou']:.4f}",
        "",
        "-" * 65,
        "  BASELINE METHOD (Fixed Threshold T=30)",
        "-" * 65,
        f"  Precision  : {summary['fixed_precision']:.4f}",
        f"  Recall     : {summary['fixed_recall']:.4f}",
        f"  F1-Score   : {summary['fixed_f1']:.4f}",
        f"  Mean IoU   : {summary['fixed_mean_iou']:.4f}",
        "",
        "-" * 65,
        "  IMPROVEMENT (Proposed vs Baseline)",
        "-" * 65,
        f"  Precision gain : +{summary['otsu_precision'] - summary['fixed_precision']:.4f}",
        f"  Recall gain    : +{summary['otsu_recall']    - summary['fixed_recall']:.4f}",
        f"  F1 gain        : +{summary['otsu_f1']        - summary['fixed_f1']:.4f}",
        f"  IoU gain       : +{summary['otsu_mean_iou']  - summary['fixed_mean_iou']:.4f}",
        "",
        "=" * 65,
    ]
    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))
    print('\n'.join(lines))


def main():
    print("\n" + "=" * 65)
    print("   SPACE DEBRIS - FULL DATASET VERIFICATION")
    print("=" * 65)

    if not os.path.exists(DATASET_FOLDER):
        print(f"\n  ERROR: Folder not found -> {DATASET_FOLDER}")
        return

    all_image_paths = sorted([
        os.path.join(DATASET_FOLDER, fn)
        for fn in os.listdir(DATASET_FOLDER)
        if fn.lower().endswith(IMAGE_EXTENSIONS)
    ])

    if len(all_image_paths) == 0:
        print(f"\n  ERROR: No images found in {DATASET_FOLDER}")
        return

    print(f"\n  Found {len(all_image_paths)} images")
    print(f"  Saving results to: {OUTPUT_FOLDER}\n")

    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    results_img_folder = os.path.join(OUTPUT_FOLDER, "result_images")
    os.makedirs(results_img_folder, exist_ok=True)

    results_otsu  = []
    results_fixed = []
    latencies_otsu  = []
    latencies_fixed = []
    detection_counts = {}

    for i, img_path in enumerate(all_image_paths):
        filename = os.path.basename(img_path)

        dets_otsu,  binary_otsu,  annotated_otsu,  lat_otsu  = run_detection(img_path, method='otsu')
        dets_fixed, binary_fixed, annotated_fixed, lat_fixed = run_detection(img_path, method='fixed')

        latencies_otsu.append(lat_otsu)
        latencies_fixed.append(lat_fixed)
        detection_counts[img_path] = len(dets_otsu)

        m_otsu  = calculate_metrics(dets_otsu,  [])
        m_fixed = calculate_metrics(dets_fixed, [])
        m_otsu['latency_ms']  = lat_otsu
        m_fixed['latency_ms'] = lat_fixed
        results_otsu.append(m_otsu)
        results_fixed.append(m_fixed)

        save_name = f"{i+1:04d}_{os.path.splitext(filename)[0]}_result.jpg"
        save_path = os.path.join(results_img_folder, save_name)
        if annotated_otsu is not None:
            cv2.imwrite(save_path, annotated_otsu)

        if (i + 1) % 10 == 0 or (i + 1) == len(all_image_paths):
            print(f"  [{i+1:4d}/{len(all_image_paths)}]  {filename:<30}  "
                  f"Debris: {len(dets_otsu):3d}   Latency: {lat_otsu:.1f}ms")

    print(f"\n  All {len(all_image_paths)} images processed!\n")

    def agg_metrics(results_list):
        tp   = sum(r['tp'] for r in results_list)
        fp   = sum(r['fp'] for r in results_list)
        fn   = sum(r['fn'] for r in results_list)
        prec = tp / max(tp + fp, 1)
        rec  = tp / max(tp + fn, 1)
        f1   = 2 * prec * rec / max(prec + rec, 1e-9)
        miou = float(np.mean([r['mean_iou'] for r in results_list]))
        return prec, rec, f1, miou

    op, or_, of1, oiou = agg_metrics(results_otsu)
    fp_, fr, ff1, fiou = agg_metrics(results_fixed)

    summary = {
        'total_images'      : len(all_image_paths),
        'total_detections'  : sum(detection_counts.values()),
        'mean_latency_ms'   : float(np.mean(latencies_otsu)),
        'max_latency_ms'    : float(np.max(latencies_otsu)),
        'min_latency_ms'    : float(np.min(latencies_otsu)),
        'otsu_precision'    : op,
        'otsu_recall'       : or_,
        'otsu_f1'           : of1,
        'otsu_mean_iou'     : oiou,
        'fixed_precision'   : fp_,
        'fixed_recall'      : fr,
        'fixed_f1'          : ff1,
        'fixed_mean_iou'    : fiou,
    }

    print("  Saving reports and charts...")

    save_report(summary, os.path.join(OUTPUT_FOLDER, "verification_report.txt"))

    with open(os.path.join(OUTPUT_FOLDER, "summary.json"), 'w') as f:
        json.dump(summary, f, indent=2)

    save_comparison_chart(results_otsu, results_fixed,
                          os.path.join(OUTPUT_FOLDER, "chart_comparison.png"))
    save_counts_chart(detection_counts,
                      os.path.join(OUTPUT_FOLDER, "chart_detection_counts.png"))
    save_latency_chart(latencies_otsu, latencies_fixed,
                       os.path.join(OUTPUT_FOLDER, "chart_latency.png"))

    print(f"\n  Results saved to: {OUTPUT_FOLDER}")
    print("=" * 65 + "\n")

    try:
        os.startfile(OUTPUT_FOLDER)
    except Exception:
        pass


if __name__ == '__main__':
    main()
