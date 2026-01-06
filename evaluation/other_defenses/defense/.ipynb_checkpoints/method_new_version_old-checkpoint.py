import argparse
import torch
import cv2
import numpy as np
import os
import time
import random
import logging
from typing import Dict, List, Tuple
import re
from sklearn.cluster import DBSCAN
from torchvision.ops import nms

from detectron2.config import get_cfg
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.modeling import build_model
from detectron2.data import MetadataCatalog
from detectron2.utils.visualizer import ColorMode, Visualizer
from detectron2.projects.deeplab import add_deeplab_config
from other_defenses.defense.baselines.data.datasets.register_pascal_part_116 import OBJ_CLASS_NAMES

from other_defenses.defense.baselines import add_mask_former_config
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from PIL import Image
import uuid
from collections import defaultdict
import math
from scipy.ndimage import label, find_objects
from collections import defaultdict


PART_CLASSES = ['person head', 'person front torso', 'person back torso', 'person arm', 'person leg']

OBJECT_TO_PARTS = {
    'person': [
        'person head',
        'person front torso',
        'person back torso',
        'person arm',
        'person leg'
    ]
}


objects_dict = {'person': ["person head", "person front torso", "person back torso", "person arm", "person leg"]}

def phase1_load_seg(sem_seg_path: str) -> np.ndarray:
    """
    טוענת מפת סגמנטציה סמנטית (sem_seg map) מקובץ NumPy.
    :param sem_seg_path: הנתיב לקובץ ה-npy המכיל את מפת הסגמנטציה (H, W).
    :return: מפת סגמנטציה סמנטית כ-numpy array (H, W).
    """
    # if not os.path.exists(sem_seg_path):
    #     print(1)
    #     raise FileNotFoundError(f"Semantic Segmentation file not found at: {sem_seg_path}")
        
    sem_seg = np.load(sem_seg_path)
    
    # ודא שהמערך הוא דו-ממדי (H, W) כפי שמצופה מ-sem_seg map
    # if sem_seg.ndim not in [2, 3]: # מקבל 2D (H,W) או 3D (H,W,1) וסוחט אותו
    #     print(2)
    #     raise ValueError(f"Loaded sem_seg map must be 2D (H, W) or 3D (H, W, 1). Got shape: {sem_seg.shape}")
    
    # if sem_seg.ndim == 3 and sem_seg.shape[2] == 1:
    #     print(3)
    #     sem_seg = sem_seg.squeeze(2)
    
    # ודא שסוג הנתונים הוא שלם (אינדקסים)
    # if not np.issubdtype(sem_seg.dtype, np.integer):
    #     print(4)
    #     print(f"Warning: Loaded sem_seg map has dtype {sem_seg.dtype}. Converting to int32.")
    #     sem_seg = sem_seg.astype(np.int32)
        
    return sem_seg


def phase1(model, image, device, metadata):
    """
    מקבלת טנסור PyTorch בגודל (1, 3, H, W) או (3, H, W) ומחזירה מפה סמנטית (H, W) של אינדקסי קטגוריות.
    """
    img_np = image.cpu().numpy()  # העברה ל-CPU לפני numpy
    img_np = img_np[0]  # (1,3,H,W) -> (3,H,W)

    # המרה ל-HWC ו־uint8
    img = np.transpose(img_np, (1, 2, 0))  # C,H,W -> H,W,C
    img = (img * 255.0).clip(0, 255).astype(np.uint8)

    # שמירת תמונה ל-JPEG עבור מודל CLIPSeg/CATSeg
    out_path = "attacked_image.jpg"
    Image.fromarray(img).save(out_path, quality=100)

    # המרה ל-RGB
    img_rgb = img[:, :, ::-1]  # BGR -> RGB
    height, width = img_rgb.shape[:2]
    # device = torch.device(cfg.MODEL.DEVICE)

    # הכנה לקלט למודל: (C,H,W) והעברה למכשיר
    image_tensor = torch.as_tensor(img_rgb.astype("float32").transpose(2, 0, 1)).to(device)

    # הכנסת המפתח 'file_name' עבור מודלים כמו CLIPSeg/CATSeg
    inputs = [
        {
            "image": image_tensor,
            "height": height,
            "width": width,
            "file_name": out_path
        }
    ]

    # 3. ריצת inference
    with torch.no_grad():
        outputs = model(inputs)[0]  # המודל מחזיר רשימה של מילונים, בוחרים את הראשון

    # 4. חילוץ הלוגיטים הסמנטיים ו-argmax
    sem_seg = outputs["sem_seg"]

    return sem_seg


def extract_bbox_parts(bbox, seg_map, min_part_pixels):
    """
    מחזיר dict {part_name: pixel_count} של חלקים בתוך ה-bbox שעומדים בסף.
    bbox: [x1,y1,x2,y2] (tensor/list)
    seg_map: H x W numpy array
    metadata: metadata עם stuff_classes
    min_part_pixels: סף מינימלי לכל חלק להיחשב
    """
    # המרת bbox ל־numpy list אם צריך
    if isinstance(bbox, torch.Tensor):
        bbox = bbox.detach().cpu().numpy()

    x1, y1, x2, y2 = [int(v) for v in bbox]
    H, W = seg_map.shape

    # clamp
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W - 1, x2), min(H - 1, y2)

    if x2 <= x1 or y2 <= y1:
        return {}

    region = seg_map[y1:y2, x1:x2]
    if region.size == 0:
        return {}

    unique_ids, counts = np.unique(region, return_counts=True)

    part_counts = []
    for idx, cnt in zip(unique_ids, counts):
        if 0 <= idx < len(PART_CLASSES):
            part_name = PART_CLASSES[idx]
            if part_name != "Background" and int(cnt) >= int(min_part_pixels):
                part_counts.append(part_name)
    return part_counts


def get_expected_parts(label):
    """מחזיר רשימת חלקים המצופים עבור אובייקט נתון (OBJECT_TO_PARTS)."""
    return OBJECT_TO_PARTS.get(label, [])


def calculate_min_parts_valid_detection(ratio=0.2):
    """
    מחשב סף מינימלי של חלקים שמרמזים על detection תקין:
    20% מהחלקים של אותו object, מינימום 1; אם אין חלקים — inf.
    מחזיר dict {obj_name: min_parts}
    """
    valid_min_parts = {}
    for k, v in OBJECT_TO_PARTS.items():
        n = len(v)
        if n == 0:
            valid_min_parts[k] = math.inf
        else:
            val = max(1, round(n * ratio))
            valid_min_parts[k] = int(val)
    return valid_min_parts


def calculate_matches_parts(bbox_parts, expected_parts):
    """
    bbox_parts: יכול להיות dict {part:count} או list של part names
    expected_parts: list של part names המצופים
    מחזיר מספר חלקים שונים מתוך bbox שמופיעים ב־expected_parts
    """
    if not bbox_parts:
        return 0

    if isinstance(bbox_parts, dict):
        bbox_keys = set(bbox_parts.keys())
    else:
        bbox_keys = set(bbox_parts)

    matches = bbox_keys & set(expected_parts)

    return matches


def benign_attack_decision(label, bbox_part_counts, matches_parts, min_parts_for_valid_detection):
    """
    bbox_part_counts יכול להיות dict או list של שמות חלקים.
    """
    min_needed = min_parts_for_valid_detection.get(label)

    if len(matches_parts) >= min_needed:
        return {
            "status": "correct",
            "explanation": "correct",
            "corrected_label": label
            "parts": matches_parts
        }

    if bbox_part_counts:
        # votes
        object_votes = {}
        for part in bbox_part_counts:
            obj_name, obj_part = part.split(' ', 1)
            if obj_name in object_votes:
                object_votes[obj_name].append(obj_part)
            else:
                object_votes[obj_name] = [obj_part]
    
        corrected_obj = max(object_votes.items(), key=lambda item: len(item[1]))[0]
        corrected_min_needed = min_parts_for_valid_detection.get(corrected_obj)
        if len(object_votes[corrected_obj]) > corrected_min_needed:
            corrected_label_idx = OBJ_CLASS_NAMES.index(corrected_obj) + 1
            return {
                "status": "illusion_attack",
                "explanation": f"Foreign parts dominated by '{corrected_obj}'.",
                "corrected_label": corrected_label_idx,
                "parts": object_votes[corrected_obj]
            }

    return {
        "status": "creation_attack",
        "explanation": "Low semantic coverage – suspected creation",
        "corrected_label": None
    }


def phase2(bbox, label_name, seg_map, min_part_pixels, min_parts_valid_detection):
    """
    גרסה נקייה של phase2 שמשתמשת בפונקציות לעיל.
    bbox: [x1,y1,x2,y2]
    label_idx: int tensor/value לפי FasterRCNN (מתחיל ב־1)
    seg_map: numpy HxW
    metadata: metadata עם stuff_classes
    min_part_pixels: סף לכל חלק
    min_parts_valid_detection: dict מחושב
    מחזיר dict עם ההחלטה
    """
    bbox_part_counts = extract_bbox_parts(bbox, seg_map, min_part_pixels)
    expected_parts = get_expected_parts(label_name) if label_name is not None else []
    matches = calculate_matches_parts(bbox_part_counts, expected_parts)
    decision = benign_attack_decision(label_name, bbox_part_counts, matches, min_parts_valid_detection)
    return decision


def phase3_semantic_detection(
    sem_seg,
    existing_bboxes,
    objects_dict,
    min_parts_valid_detection,
    min_component_area=40,
    score_new_object=0.7
):
    H, W = sem_seg.shape
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # -------------------------
    # 1. Mask existing bboxes
    # -------------------------
    covered = np.zeros((H, W), dtype=bool)
    for x1, y1, x2, y2 in existing_bboxes:
        covered[int(y1):int(y2), int(x1):int(x2)] = True

    # -------------------------
    # 2. Extract components
    # -------------------------
    components = []
    for part_idx, part_name in PART_MAP.items():
        mask = (sem_seg == part_idx) & (~covered)
        if mask.sum() == 0:
            continue

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8
        )

        for i in range(1, num_labels):
            area = stats[i, cv2.CC_STAT_AREA]
            if area < min_component_area:
                continue

            components.append({
                "part": part_name,
                "mask": labels == i,
                "area": area,
                "center": centroids[i],
                "group": -1
            })

    if not components:
        return []

    # -------------------------
    # 3. Anchor grouping
    # -------------------------
    group_id = 0
    for i, c in enumerate(components):
        if c["group"] != -1:
            continue
        if "head" not in c["part"] and "torso" not in c["part"]:
            continue

        assigned = False
        for j in range(i):
            c2 = components[j]
            if c2["group"] == -1:
                continue
            if "head" in c["part"] and "head" in c2["part"]:
                continue  # לעולם לא נאחד שני ראשים

            dx = abs(c["center"][0] - c2["center"][0])
            dy = abs(c["center"][1] - c2["center"][1])

            if dx < 40 and dy < 160:
                c["group"] = c2["group"]
                assigned = True
                break

        if not assigned:
            c["group"] = group_id
            group_id += 1

    # -------------------------
    # 4. Attach orphan limbs
    # -------------------------
    for c in components:
        if c["group"] != -1:
            continue

        best_group = -1
        best_score = float("inf")
        for anchor in components:
            if anchor["group"] == -1:
                continue
            if "head" not in anchor["part"] and "torso" not in anchor["part"]:
                continue

            dx = abs(c["center"][0] - anchor["center"][0])
            dy = abs(c["center"][1] - anchor["center"][1])
            score = dx * 15 + dy

            if score < best_score and score < 450:
                best_score = score
                best_group = anchor["group"]

        c["group"] = best_group

    # -------------------------
    # 5. Create new detections
    # -------------------------
    results = []
    for g in range(group_id):
        parts = [c for c in components if c["group"] == g]
        if not parts:
            continue

        part_names = set(p["part"] for p in parts)
        matches = len(part_names & set(objects_dict["person"]))

        if matches < min_parts_valid_detection["person"]:
            continue

        mask = np.any([p["mask"] for p in parts], axis=0)
        ys, xs = np.where(mask)
        # if len(xs) == 0:
        #     continue

        x1, x2 = xs.min(), xs.max()
        y1, y2 = ys.min(), ys.max()

        results.append({
            "bbox": torch.tensor([x1, y1, x2, y2], dtype=torch.float),
            "label": 1,  # person
            "score": score_new_object
        })

    return results


def defense(predictions, image, output_file):
    m = re.match(r"(.+?)_(crop|person)_?(\d+)$", output_file)
    if m:
        part1, kind, number = m.groups()
        part2 = f"{kind}_{number}" if f"{kind}_" in output_file else f"{kind}{number}"
        if part1 == "Faster_RCNN_Benign":
            part1 = "Benign"
    """
    predictions: output מה־FasterRCNN או מודל דומה (רשימת dicts)
    image: tensor [1,C,H,W] או [C,H,W]
    מחזיר רשימת עדכוני predictions (בפורמט דומה ל־torchvision)
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    predictions = predictions[0]

    bboxes = predictions.get('boxes', torch.empty((0, 4)))
    labels = predictions.get('labels', torch.empty((0,), dtype=torch.long))
    scores = predictions.get('scores', torch.empty((0,)))

    sem_seg_path = f"../WeVisionOne/Inference/{part1}/{part2}.png.npy"
    sem_seg = phase1_load_seg(sem_seg_path)
    min_parts_valid_detection = calculate_min_parts_valid_detection()
    min_parts_valid_detection['person'] = 1
    min_part_pixels = 1  # סף מספר פיקסלים לחלק

    results = []
    updated_boxes = []
    updated_labels = []
    updated_scores = []
    updated_parts = []

    for i, (detected_object_idx, detected_bbox) in enumerate(zip(labels, bboxes)):
        label_name = OBJ_CLASS_NAMES[int(detected_object_idx.item()) - 1]

        decision = phase2(detected_bbox, label_name, sem_seg, min_part_pixels, min_parts_valid_detection)
        results.append(decision)

        if decision['status'] == "creation_attack":
            continue
        else:
            updated_boxes.append(detected_bbox.to(device))
            updated_scores.append(scores[i].to(device) if i < len(scores) else torch.tensor(0.0, device=device))
            updated_parts.append(decision['parts'])
            if decision['status'] == "illusion_attack":
            # החלפת תווית
                updated_labels.append(torch.tensor(int(decision['corrected_label']), dtype=torch.long, device=device))
            else:
                # correct / other -> שמירה
                updated_labels.append(detected_object_idx.to(device))

    # ---------------- Phase 3: Disappearance ----------------
    new_objects = phase3_semantic_detection(
        sem_seg=sem_seg,
        existing_bboxes=torch.stack(updated_boxes),
        objects_dict=objects_dict,
        min_parts_valid_detection = min_parts_valid_detection
    )
    
    # הוספת האובייקטים החדשים לרשימת predictions
    for obj in new_objects:
        bbox_t = obj['bbox'].unsqueeze(0).to(device)
        label_t = torch.tensor([obj['label']], dtype=torch.long, device=device)
        score_t = torch.tensor([obj['score']], dtype=torch.float, device=device)

        if updated_predictions['boxes'].numel() == 0:
            updated_predictions['boxes'] = bbox_t
            updated_predictions['labels'] = label_t
            updated_predictions['scores'] = score_t
        else:
            updated_predictions['boxes'] = torch.cat([updated_predictions['boxes'], bbox_t], dim=0)
            updated_predictions['labels'] = torch.cat([updated_predictions['labels'], label_t], dim=0)
            updated_predictions['scores'] = torch.cat([updated_predictions['scores'], score_t], dim=0)

    return [updated_predictions]