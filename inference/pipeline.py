import json
from pathlib import Path
import joblib
import numpy as np
import cv2
from scipy import ndimage as ndi
import torch
import torchxrayvision as xrv
import torchvision

ZONE_NAMES = ["R_upper", "R_middle", "R_lower", "L_upper", "L_middle", "L_lower"]
DEFAULT_LABELS = ["Atelectasis", "Effusion", "Pneumothorax", "Pneumonia", "Consolidation"]
STEP, SIZE, K = 8, 16, 100
CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
SIFT = cv2.SIFT_create()

def load_artifacts(model_path, meta_path):
    bundle = joblib.load(model_path)
    if isinstance(bundle, dict):
        models = bundle.get("models", bundle.get("models_sift", bundle.get("classifiers")))
        centers = bundle.get("visual_word_centres", bundle.get("centers", bundle.get("cluster_centers")))
        labels = bundle.get("labels", DEFAULT_LABELS)
        step = bundle.get("STEP", bundle.get("step", STEP))
        size = bundle.get("SIZE", bundle.get("size", SIZE))
        k = bundle.get("K", bundle.get("k", K))
    else:
        raise ValueError("Unexpected model artifact format: expected a dictionary.")

    if models is None or centers is None:
        raise KeyError("Model artifact must contain the trained classifiers and visual-word centres.")
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        labels = meta.get("labels", labels)
        step = meta.get("STEP", meta.get("step", step))
        size = meta.get("SIZE", meta.get("size", size))
        k = meta.get("K", meta.get("k", k))
    centers = np.asarray(centers, dtype=np.float32)
    if centers.shape[0] != int(k):
        raise ValueError(f"Expected {k} visual-word centres, found {centers.shape}.")
    if len(models) != len(labels):
        raise ValueError(f"Classifier count ({len(models)}) does not match label count ({len(labels)}).")
    return {"models": models, "centers": centers, "labels": list(labels),
            "STEP": int(step), "SIZE": int(size), "K": int(k)}

def get_transform():
    return torchvision.transforms.Compose([
        xrv.datasets.XRayCenterCrop(),
        xrv.datasets.XRayResizer(512)
    ])

def preprocess(path):
    raw = xrv.utils.load_image(str(path))
    standardized = get_transform()(raw)[0]
    gray = np.clip((standardized + 1024) / 2048 * 255, 0, 255).astype(np.uint8)
    clahe = CLAHE.apply(gray)
    return standardized, gray, clahe

def clean_mask(mask):
    mask = ndi.binary_closing(mask, iterations=3)
    mask = ndi.binary_opening(mask, iterations=2)
    mask = ndi.binary_fill_holes(mask)
    lab, n = ndi.label(mask)
    if n == 0:
        return mask.astype(bool)
    sizes = ndi.sum(mask, lab, range(1, n + 1))
    return lab == (1 + np.argmax(sizes))

def make_zones(lung_mask):
    ys = np.where(lung_mask.any(axis=1))[0]
    if len(ys) == 0:
        return None
    y0, y1 = ys.min(), ys.max() + 1
    edges = np.linspace(y0, y1, 4).round().astype(int)
    zones = []
    for a, b in zip(edges[:-1], edges[1:]):
        z = np.zeros_like(lung_mask, dtype=bool)
        z[a:b] = lung_mask[a:b]
        zones.append(z)
    return zones

def get_six_zones(left, right):
    left, right = clean_mask(left), clean_mask(right)
    zl, zr = make_zones(left), make_zones(right)
    if zl is None or zr is None:
        raise RuntimeError("PSPNet did not produce usable masks for both lungs.")
    return dict(zip(ZONE_NAMES, zr + zl))

def make_labelmap(zones):
    labelmap = np.zeros((512, 512), dtype=np.uint8)
    for i, name in enumerate(ZONE_NAMES, start=1):
        labelmap[zones[name]] = i
    return labelmap

def root_sift(desc):
    desc = desc / (desc.sum(axis=1, keepdims=True) + 1e-7)
    return np.sqrt(desc).astype(np.float32)

def encode_features(clahe_img, labelmap, artifacts):
    step, size, k = artifacts["STEP"], artifacts["SIZE"], artifacts["K"]
    ys, xs = np.where(labelmap[::step, ::step] > 0)
    keypoints = [cv2.KeyPoint(float(x * step), float(y * step), float(size), 0.0)
                 for y, x in zip(ys, xs)]
    keypoints, desc = SIFT.compute(clahe_img, keypoints)
    if desc is None or len(keypoints) == 0:
        raise RuntimeError("No SIFT descriptors were found inside the segmented lung regions.")

    zone_ids = np.array([labelmap[int(kp.pt[1]), int(kp.pt[0])] for kp in keypoints])
    desc = root_sift(desc.astype(np.float32))
    centers = artifacts["centers"]
    c2 = np.sum(centers * centers, axis=1)
    words = np.argmin(c2[None, :] - 2.0 * (desc @ centers.T), axis=1)

    hist = np.zeros((6, k), dtype=np.float32)
    counts = np.zeros(6, dtype=np.int32)
    for zone in range(1, 7):
        w = words[zone_ids == zone]
        counts[zone - 1] = len(w)
        if len(w):
            hist[zone - 1] = np.bincount(w, minlength=k) / len(w)
    feature = np.sqrt(hist).reshape(-1)
    return feature, hist, counts, keypoints

def run_pipeline(path, artifacts, seg_model, device):
    standardized, gray, clahe_img = preprocess(path)
    with torch.no_grad():
        output = seg_model(torch.from_numpy(standardized)[None].to(device))
    probabilities = torch.sigmoid(output)[0].cpu().numpy()
    left = probabilities[seg_model.targets.index("Left Lung")] > 0.5
    right = probabilities[seg_model.targets.index("Right Lung")] > 0.5

    zones = get_six_zones(left, right)
    labelmap = make_labelmap(zones)
    feature, hist, counts, keypoints = encode_features(clahe_img, labelmap, artifacts)

    scores = np.array([float(m.decision_function(feature.reshape(1, -1))[0])
                       for m in artifacts["models"]])
    predictions = scores >= 0

    seg_overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    seg_overlay[left] = (0.55 * seg_overlay[left] + 0.45 * np.array([0, 255, 0])).astype(np.uint8)
    seg_overlay[right] = (0.55 * seg_overlay[right] + 0.45 * np.array([0, 120, 255])).astype(np.uint8)

    zone_overlay = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    zone_colors = [(255,80,80),(255,160,80),(255,230,80),(80,160,255),(80,220,160),(180,120,255)]
    for idx, name in enumerate(ZONE_NAMES):
        mask = zones[name]
        zone_overlay[mask] = (0.55 * zone_overlay[mask] + 0.45 * np.array(zone_colors[idx])).astype(np.uint8)

    keypoint_image = cv2.cvtColor(clahe_img, cv2.COLOR_GRAY2BGR)
    keypoint_image = cv2.drawKeypoints(keypoint_image, keypoints, None,
                                       color=(0, 255, 0),
                                       flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    keypoint_image = cv2.cvtColor(keypoint_image, cv2.COLOR_BGR2RGB)

    return {
        "gray": gray, "clahe": clahe_img, "left_mask": left.astype(np.uint8) * 255,
        "right_mask": right.astype(np.uint8) * 255, "seg_overlay": seg_overlay,
        "zone_overlay": zone_overlay, "keypoint_image": keypoint_image,
        "histograms": hist, "features": feature, "descriptor_count": int(counts.sum()),
        "labels": artifacts["labels"], "scores": scores, "predictions": predictions,
        "zone_names": ZONE_NAMES
    }
