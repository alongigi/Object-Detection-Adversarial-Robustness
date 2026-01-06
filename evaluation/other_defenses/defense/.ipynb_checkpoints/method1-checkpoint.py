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

from detectron2.config import get_cfg
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.modeling import build_model
from detectron2.data import MetadataCatalog
from detectron2.utils.visualizer import ColorMode, Visualizer
from detectron2.projects.deeplab import add_deeplab_config
from other_defenses.defense.baselines.data.datasets.register_pascal_part_116 import OBJ_CLASS_NAMES, CLASS_NAMES

from other_defenses.defense.baselines import add_mask_former_config
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from PIL import Image
import uuid
from collections import defaultdict
import math
from scipy.ndimage import label, find_objects
from collections import defaultdict

# config paths (שמור/עדכן לפי מבנה הפרוייקט שלך)
#config_file = "other_defenses/defense/configs/zero_shot/catseg_voc.yaml"
config_file = "other_defenses/defense/configs/zero_shot/clipseg_voc.yaml"
#weights = "other_defenses/defense/weigths/Pascal-Part-116/catseg_r101_voc.pth"
# weights = "other_defenses/defense/weigths/Pascal-Part-116/clipseg_ft_VA_L_F_voc.pth"
weights = "other_defenses/defense/weigths/Pascal-Part-116/clipseg_ft_VA_L_F_D_voc.pth"
DATASET_NAME_TO_REGISTER = "pascal_part_116_sem_seg_val"


# PASCAL_PART_CLASSES = ["dog head", "dog body", "dog leg", "dog tail", "cat head", "cat body", "cat leg", "cat tail", "horse head", "horse body", "horse leg", "horse tail", "cow head", "cow body", "cow leg", "cow tail", "sheep head", "sheep body", "sheep leg", "sheep tail", "bird wing", "bird leg", "bird head", "bird body", "person face", "person torso", "person arm", "person leg", "bottle body", "bottle cap", "aeroplane body", "aeroplane wing", "aeroplane engine", "aeroplane tail", "diningtable top", "diningtable leg", "chair seat", "chair backrest", "chair leg", "chair armrest", "bicycle frame", "bicycle wheel", "bicycle seat", "bicycle handlebar", "motorbike wheel", "motorbike seat", "motorbike handlebar", "motorbike engine", "motorbike light", "car wheel", "car light", "car mirror", "car license plate", "car door", "car window", "car roof", "car hood", "car trunk", "bus wheel", "bus light", "bus mirror", "bus license plate", "bus door", "bus window", "bus roof", "sofa backrest", "sofa seat", "sofa armrest", "sofa legs", "pottedplant pot", "pottedplant plant", "train head", "train light", "train roof", "train coach", "tvmonitor screen", "tvmonitor frame"]

# PASCAL_PART_CLASSES = ["dog head", "dog body", "dog leg", "dog tail", "cat head", "cat body", "cat leg", "cat tail", "horse head", "horse body", "horse leg", "horse tail", "cow head", "cow body", "cow leg", "cow tail", "sheep head", "sheep body", "sheep leg", "sheep tail", "bird wing", "bird leg", "bird head", "bird body", "person face", "person torso", "person arm", "person leg", "bottle body", "bottle cap", "aeroplane body", "aeroplane wing", "aeroplane engine", "aeroplane tail", "diningtable top", "diningtable leg", "chair seat", "chair backrest", "chair leg", "chair armrest", "bicycle frame", "bicycle wheel", "bicycle seat", "bicycle handlebar", "motorbike wheel", "motorbike seat", "motorbike handlebar", "motorbike engine", "motorbike light", "car wheel", "car light", "car mirror", "car license plate", "car door", "car window", "car roof", "car hood", "car trunk", "car front", "car side", "car back", "bus wheel", "bus light", "bus mirror", "bus license plate", "bus door", "bus window", "bus roof", "bus front", "bus side", "bus back", "sofa backrest", "sofa seat", "sofa armrest", "sofa legs", "train head", "train light", "train roof", "train coach"]

PASCAL_PART_CLASSES = ['person hair', 'person face', 'person back', 'person torso', 'person arm', 'person leg']
CLASSES = PASCAL_PART_CLASSES
# Ensure deterministic colors for visualization
def get_predefined_colors(num_classes: int) -> List[Tuple[int, int, int]]:
    """יוצר צבעים רנדומליים לויזואליזציה."""
    random.seed(42)
    return [(random.randint(0, 255), random.randint(0, 255), random.randint(0, 255)) for _ in range(num_classes)]

OBJECT_TO_PARTS = {
    'person': [
        'person hair',
        'person face',
        'person back',
        'person torso',
        'person arm',
        'person leg'
    ]
}

# OBJECT_TO_PARTS = {
#     'aeroplane': [
#         'aeroplane body',
#         'aeroplane wing',
#         'aeroplane engine',
#         'aeroplane tail'
#     ],
#     'bicycle': [
#         'bicycle frame',
#         'bicycle wheel',
#         'bicycle seat',
#         'bicycle handlebar'
#     ],
#     'bird': [
#         'bird wing',
#         'bird leg',
#         'bird head',
#         'bird body'
#     ],
#     'boat': [],
#     'bottle': [
#         'bottle body',
#         'bottle cap'
#     ],
#     'bus': [
#         'bus wheel',
#         'bus light',
#         'bus mirror',
#         'bus license plate',
#         'bus door',
#         'bus window',
#         'bus roof',
#         'bus front',
#         'bus side',
#         'bus back'
#     ],
#     'car': [
#         'car wheel',
#         'car light',
#         'car mirror',
#         'car license plate',
#         'car door',
#         'car window',
#         'car roof',
#         'car hood',
#         'car trunk',
#         'car front',
#         'car side',
#         'car back'
#     ],
#     'cat': [
#         'cat head',
#         'cat body',
#         'cat leg',
#         'cat tail'
#     ],
#     'chair': [
#         'chair seat',
#         'chair backrest',
#         'chair leg',
#         'chair armrest'
#     ],
#     'cow': [
#         'cow head',
#         'cow body',
#         'cow leg',
#         'cow tail'
#     ],
#     'diningtable': [
#         'diningtable top',
#         'diningtable leg'
#     ],
#     'dog': [
#         'dog head',
#         'dog body',
#         'dog leg',
#         'dog tail'
#     ],
#     'horse': [
#         'horse head',
#         'horse body',
#         'horse leg',
#         'horse tail'
#     ],
#     'motorbike': [
#         'motorbike wheel',
#         'motorbike seat',
#         'motorbike handlebar',
#         'motorbike engine',
#         'motorbike light'
#     ],
#     'person': [
#         'person face',
#         'person torso',
#         'person arm',
#         'person leg'
#     ],
#     # 'pottedplant': [
#     #     'pottedplant pot',
#     #     'pottedplant plant'
#     # ],
#     'sheep': [
#         'sheep head',
#         'sheep body',
#         'sheep leg',
#         'sheep tail'
#     ],
#     'sofa': [
#         'sofa backrest',
#         'sofa seat',
#         'sofa armrest',
#         'sofa legs'
#     ],
#     'train': [
#         'train head',
#         'train light',
#         'train roof',
#         'train coach'
#     ],
#     # 'tvmonitor': [
#     #     'tvmonitor screen',
#     #     'tvmonitor frame'
#     # ]
# }


# בניית מילון של object->parts (אם לא בנוי במקום אחר)
# objects_dict = {}
# for name in CLASS_NAMES:
#     if "'s " in name:
#         obj, part = name.split("'s ", 1)
#         objects_dict.setdefault(obj, []).append(name)

objects_dict = {'person': ["person hear", "person face", "person back", "person torso", "person arm", "person leg"]}

def get_part_metadata(dataset_name: str) -> Dict:
    """מושב מטאדאטה של dataset רשום."""
    return MetadataCatalog.get(dataset_name)


def keep_only_person_parts(sem_seg, class_names):
    """מסנן מפת סמנטית ומשאיר רק חלקי 'person'."""
    person_part_indices = [
        i for i, name in enumerate(class_names)
        if name.startswith("person's ")
    ]
    mask = np.isin(sem_seg, person_part_indices)
    sem_seg_filtered = np.where(mask, sem_seg, 0)
    return sem_seg_filtered

def phase1_load_seg(sem_seg_path: str) -> np.ndarray:
    """
    טוענת מפת סגמנטציה סמנטית (sem_seg map) מקובץ NumPy.
    :param sem_seg_path: הנתיב לקובץ ה-npy המכיל את מפת הסגמנטציה (H, W).
    :return: מפת סגמנטציה סמנטית כ-numpy array (H, W).
    """
    if not os.path.exists(sem_seg_path):
        raise FileNotFoundError(f"Semantic Segmentation file not found at: {sem_seg_path}")
        
    sem_seg = np.load(sem_seg_path)
    
    # ודא שהמערך הוא דו-ממדי (H, W) כפי שמצופה מ-sem_seg map
    if sem_seg.ndim not in [2, 3]: # מקבל 2D (H,W) או 3D (H,W,1) וסוחט אותו
        raise ValueError(f"Loaded sem_seg map must be 2D (H, W) or 3D (H, W, 1). Got shape: {sem_seg.shape}")
    
    if sem_seg.ndim == 3 and sem_seg.shape[2] == 1:
        sem_seg = sem_seg.squeeze(2)
    
    # ודא שסוג הנתונים הוא שלם (אינדקסים)
    if not np.issubdtype(sem_seg.dtype, np.integer):
        print(f"Warning: Loaded sem_seg map has dtype {sem_seg.dtype}. Converting to int32.")
        sem_seg = sem_seg.astype(np.int32)
        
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
        if 0 <= idx < len(PASCAL_PART_CLASSES):
            part_name = PASCAL_PART_CLASSES[idx]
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

    return len(matches)


def benign_attack_decision(label, bbox_part_counts, matches_parts, min_parts_for_valid_detection):
    """
    bbox_part_counts יכול להיות dict או list של שמות חלקים.
    """
    min_needed = min_parts_for_valid_detection.get(label)

    if matches_parts >= min_needed:
        return {
            "status": "correct",
            "explanation": label,
            "similarity": float(matches_parts),
            "corrected_label": None
        }

    # votes
    object_votes = defaultdict(int)
    for part in bbox_part_counts:
        obj_name = part.split()[0]
        object_votes[obj_name] += 1
    
    if not object_votes:
        return {
            "status": "creation_attack",
            "explanation": "Low semantic coverage – suspected creation",
            "similarity": 0.0,
            "corrected_label": None
        }

    corrected_obj = max(object_votes, key=object_votes.get)
    corrected_expected = OBJECT_TO_PARTS.get(corrected_obj, [])
    corrected_matches = sum(1 for p in bbox_part_counts if p in corrected_expected)

    # print(min_parts_for_valid_detection)
    # print(corrected_obj)
    corrected_min_needed = min_parts_for_valid_detection.get(corrected_obj)
    if corrected_matches >= corrected_min_needed:
        # try:
        corrected_label_idx = OBJ_CLASS_NAMES.index(corrected_obj) + 1
        # except ValueError:
        #     corrected_label_idx = None
        total_votes = sum(object_votes.values())
        percent = (object_votes[corrected_obj] / total_votes) if total_votes > 0 else 0.0
        return {
            "status": "illusion_attack",
            "explanation": f"Foreign parts dominated by '{corrected_obj}' ({percent*100:.1f}%).",
            "similarity": 0.0,
            "corrected_label": corrected_label_idx
        }

    return {
        "status": "creation_attack",
        "explanation": "Low semantic coverage – suspected creation",
        "similarity": 0.0,
        "corrected_label": None
    }



def phase2(bbox, label_idx, seg_map, min_part_pixels, min_parts_valid_detection):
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
    if isinstance(label_idx, torch.Tensor):
        label_idx = int(label_idx.item())
        
    label_name = OBJ_CLASS_NAMES[label_idx - 1]

    classes_without_parts = ["boat", "pottedplant", "tvmonitor"]

    if label_name in classes_without_parts:
        return {
            "status": "correct",
            "explanation": label_name,
            "similarity": 1.0,
            "corrected_label": None
        }

    bbox_part_counts = extract_bbox_parts(bbox, seg_map, min_part_pixels)
    expected_parts = get_expected_parts(label_name) if label_name is not None else []
    matches = calculate_matches_parts(bbox_part_counts, expected_parts)
    decision = benign_attack_decision(label_name, bbox_part_counts, matches, min_parts_valid_detection)
    return decision


def phase3_expand_bboxes(
    sem_seg, existing_bboxes, existing_labels, objects_dict,
    min_part_ratio=0.1, max_expand_pixels=None
):
    """
    הרחבת bboxes קיימים לפי פיקסלים מחוץ להם עם הגבלת מקסימום פיקסלים להרחבה.
    max_expand_pixels: None או int (מקסימום פיקסלים להרחבה בכל צד)
    """
    H, W = sem_seg.shape
    # stuff_classes = metadata.stuff_classes

    expanded_bboxes = []

    for bbox, label_idx in zip(existing_bboxes, existing_labels):
        try:
            obj_name = OBJ_CLASS_NAMES[int(label_idx.item()) - 1]
        except Exception:
            expanded_bboxes.append(bbox)
            continue

        if obj_name not in objects_dict:
            expanded_bboxes.append(bbox)
            continue

        parts = objects_dict[obj_name]
        part_mask = np.zeros((H, W), dtype=bool)
        for part in parts:
            if part not in PASCAL_PART_CLASSES:
                continue
            part_idx = CLASSES.index(part)
            part_mask |= (sem_seg == part_idx)

        # המסיכה של bbox הקיים
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(W - 1, x2), min(H - 1, y2)
        bbox_mask = np.zeros((H, W), dtype=bool)
        bbox_mask[y1:y2, x1:x2] = True

        # מצא פיקסלים של האובייקט שמחוץ ל-bbox
        outside_mask = part_mask & (~bbox_mask)
        outside_count = np.sum(outside_mask)
        total_count = np.sum(part_mask)

        if total_count > 0:# and (outside_count / total_count) >= min_part_ratio:
            ys, xs = np.where(part_mask)
            new_x1, new_y1 = xs.min(), ys.min()
            new_x2, new_y2 = xs.max() + 1, ys.max() + 1

            # הגבלת הרחבה לפי max_expand_pixels
            if max_expand_pixels is not None:
                new_x1 = max(x1 - max_expand_pixels, new_x1)
                new_y1 = max(y1 - max_expand_pixels, new_y1)
                new_x2 = min(x2 + max_expand_pixels, new_x2)
                new_y2 = min(y2 + max_expand_pixels, new_y2)

            expanded_bboxes.append(torch.tensor([new_x1, new_y1, new_x2, new_y2], dtype=torch.float, device=bbox.device))
        else:
            expanded_bboxes.append(bbox)

    return torch.stack(expanded_bboxes) if expanded_bboxes else existing_bboxes

import torch
import numpy as np
from sklearn.cluster import DBSCAN
from torchvision.ops import nms

def phase3_semantic_detection(
    sem_seg, 
    existing_bboxes, 
    objects_dict, 
    min_parts_valid_detection,
    eps=30, # מרחק מקסימלי בין פיקסלים באותו אשכול
    min_samples=10,
    score_new_object=0.8
):
    H, W = sem_seg.shape
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # 1. מסיכת אזורים שכבר מכוסים על ידי הגילויים הקיימים
    mask_existing = np.zeros((H, W), dtype=bool)
    if isinstance(existing_bboxes, torch.Tensor) and existing_bboxes.numel() > 0:
        for bbox in existing_bboxes.detach().cpu().numpy():
            x1, y1, x2, y2 = map(int, bbox)
            mask_existing[max(0, y1):min(H, y2), max(0, x1):min(W, x2)] = True

    obj_name = "person"
    parts = objects_dict[obj_name]
    
    # 2. חילוץ פיקסלים רלוונטיים שלא כוסו
    obj_mask = np.zeros((H, W), dtype=bool)
    for part in parts:
        if part in PASCAL_PART_CLASSES:
            part_idx = PASCAL_PART_CLASSES.index(part)
            obj_mask |= (sem_seg == part_idx)
    
    uncovered_pixels = np.argwhere(obj_mask & (~mask_existing))
    
    if len(uncovered_pixels) < 50: # סף מינימלי של פיקסלים להתחלת עבודה
        return []

    # 3. Clustering באמצעות DBSCAN - הפרדה בין דמויות קרובות
    # אנחנו מבצעים דגימה (Downsampling) כדי להאיץ את החישוב
    downsample_factor = 5
    sampled_pixels = uncovered_pixels[::downsample_factor]
    
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(sampled_pixels)
    labels = clustering.labels_
    
    candidate_boxes = []
    candidate_scores = []

    for cluster_id in set(labels):
        if cluster_id == -1: continue # רעש
        
        # חילוץ הפיקסלים של האשכול הנוכחי
        cluster_mask = sampled_pixels[labels == cluster_id]
        y1, x1 = cluster_mask.min(axis=0)
        y2, x2 = cluster_mask.max(axis=0)
        
        # הרחבה קלה חזרה בגלל ה-downsampling
        x1, y1 = max(0, x1 - 5), max(0, y1 - 5)
        x2, y2 = min(W, x2 + 5), min(H, y2 + 5)

        # 4. ולידציה סמנטית וטיפול בהסתרה (Occlusion)
        bbox_parts = extract_bbox_parts([x1, y1, x2, y2], sem_seg, min_part_pixels=5)
        matches = calculate_matches_parts(bbox_parts, parts)
        
        # לוגיקת Occlusion: 
        # אם יש לפחות 2 חלקים, או חלק אחד משמעותי מאוד (כמו פנים או טורסו)
        is_occluded_person = ("person face" in bbox_parts or "person torso" in bbox_parts)
        min_needed = min_parts_valid_detection.get(obj_name, 2)
        
        if matches >= min_needed:# or (matches >= 1 and is_occluded_person):
            # חישוב Score דינמי לפי רמת הכיסוי הסמנטי
            coverage_score = min(1.0, matches / len(parts) + 0.4)
            final_score = score_new_object * coverage_score
            
            # בדיקת Aspect Ratio בסיסית למניעת רעש קיצוני
            bw, bh = (x2 - x1), (y2 - y1)
            if bh > 10 and bw > 10 and 0.15 < (bh/bw) < 6.0:
                candidate_boxes.append([x1, y1, x2, y2])
                candidate_scores.append(final_score)

    if not candidate_boxes:
        return []

    # 5. NMS למניעת כפילויות
    boxes_t = torch.tensor(candidate_boxes, dtype=torch.float, device=device)
    scores_t = torch.tensor(candidate_scores, dtype=torch.float, device=device)
    keep = nms(boxes_t, scores_t, iou_threshold=0.3)

    return [{"bbox": boxes_t[i].cpu(), "label": 1, "score": candidate_scores[i]} for i in keep]
    
# from scipy.ndimage import binary_dilation, binary_fill_holes

# from torchvision.ops import nms
# from scipy.ndimage import binary_dilation, binary_fill_holes

# def phase3_semantic_detection(
#     sem_seg, existing_bboxes, objects_dict,
#     min_parts_valid_detection, min_part_pixels=60, # העליתי מעט את הסף למניעת רעש
#     score_new_object=0.8, nms_threshold=0.2 # NMS קשוח יותר למחלקה בודדת
# ):
#     H, W = sem_seg.shape
#     device = "cuda" if torch.cuda.is_available() else "cpu"
    
#     # 1. יצירת מסיכת אזורים תפוסים
#     mask_existing = np.zeros((H, W), dtype=bool)
#     if isinstance(existing_bboxes, torch.Tensor) and existing_bboxes.numel() > 0:
#         for bbox in existing_bboxes.detach().cpu().numpy():
#             x1, y1, x2, y2 = map(int, bbox)
#             x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
#             mask_existing[y1:y2, x1:x2] = True

#     candidate_boxes = []
#     candidate_scores = []

#     # מכיוון שיש רק קלאס אחד, ניקח אותו ישירות מהמילון
#     obj_name = list(objects_dict.keys())[0] 
#     parts = objects_dict[obj_name]

#     # 2. חילוץ מסיכת חלקים לא מכוסים
#     obj_mask = np.zeros((H, W), dtype=bool)
#     for part in parts:
#         if part in PASCAL_PART_CLASSES:
#             part_idx = PASCAL_PART_CLASSES.index(part)
#             obj_mask |= (sem_seg == part_idx)

#     uncovered_mask = obj_mask & (~mask_existing)
    
#     # 3. ניקוי מורפולוגי מקדים (Erosion) להסרת פיקסלים בודדים (רעש)
#     # זה קריטי כשיש רק קלאס אחד כדי למנוע זיהוי של "לכלוך" בתמונה
#     from scipy.ndimage import binary_erosion
#     uncovered_mask = binary_erosion(uncovered_mask, structure=np.ones((3,3)))
#     uncovered_mask = binary_dilation(uncovered_mask, structure=np.ones((3,3))) # חזרה לגודל מקורי

#     # חיבור רכיבים
#     structure = np.ones((25, 25)) # חיבור רכיבים קרובים
#     dilated_mask = binary_dilation(uncovered_mask, structure=structure)
#     labeled_mask, num_features = label(dilated_mask)
#     slices = find_objects(labeled_mask)

#     if slices:
#         for s in slices:
#             if s is None: continue
            
#             # בידוד הפיקסלים המקוריים של הרכיב הנוכחי
#             component_mask = (labeled_mask[s] > 0) & uncovered_mask[s]
#             if np.sum(component_mask) < min_part_pixels:
#                 continue
            
#             # חישוב BBox מדויק
#             ys, xs = np.where(component_mask)
#             x1, y1 = xs.min() + s[1].start, ys.min() + s[0].start
#             x2, y2 = xs.max() + s[1].start, ys.max() + s[0].start

#             # ולידציה סמנטית
#             bbox_part_counts = extract_bbox_parts([x1, y1, x2, y2], sem_seg, min_part_pixels=5)
#             matches = calculate_matches_parts(bbox_part_counts, parts)
            
#             # בדיקה: האם יש לפחות 2 חלקי גוף שונים? (למשל גם יד וגם טורסו)
#             if matches >= min_parts_valid_detection.get(obj_name, 2):
#                 # בדיקת Aspect Ratio - האם התיבה נראית כמו אדם? 
#                 # אדם בדרך כלל גבוה מרחב (או הפוך אם הוא שוכב), אבל לא קטן וסימטרי מדי
#                 bw = x2 - x1
#                 bh = y2 - y1
#                 aspect_ratio = bh / bw if bw > 0 else 0
                
#                 # סינון תיבות לא הגיוניות (למשל פס דק מאוד או ריבוע מושלם קטנטן)
#                 if 0.2 < aspect_ratio < 5.0:
#                     candidate_boxes.append([x1, y1, x2, y2])
#                     candidate_scores.append(score_new_object)

#     if not candidate_boxes:
#         return []

#     # 4. NMS סופי
#     boxes_t = torch.tensor(candidate_boxes, dtype=torch.float, device=device)
#     scores_t = torch.tensor(candidate_scores, dtype=torch.float, device=device)
#     keep = nms(boxes_t, scores_t, nms_threshold)

#     return [{"bbox": boxes_t[i].cpu(), "label": 1, "score": candidate_scores[i]} for i in keep]

# def phase3_semantic_detection(
#     sem_seg, existing_bboxes, objects_dict,
#     min_parts_valid_detection, min_part_pixels=40, 
#     score_new_object=0.8, nms_threshold=0.3
# ):
#     """
#     Phase3 משופר: כולל איחוד רכיבים, סינון צפיפות ו-NMS למניעת כפילויות.
#     """
#     H, W = sem_seg.shape
#     device = "cuda" if torch.cuda.is_available() else "cpu"
#     mask_existing = np.zeros((H, W), dtype=bool)

#     # 1. מיפוי אזורים קיימים (כדי לא לייצר תיבה איפה שכבר יש זיהוי)
#     if isinstance(existing_bboxes, torch.Tensor) and existing_bboxes.numel() > 0:
#         existing_iter = existing_bboxes.detach().cpu().numpy()
#         for bbox in existing_iter:
#             x1, y1, x2, y2 = map(int, bbox)
#             x1, y1 = max(0, x1), max(0, y1)
#             x2, y2 = min(W, x2), min(H, y2)
#             mask_existing[y1:y2, x1:x2] = True

#     candidate_boxes = []
#     candidate_labels = []
#     candidate_scores = []

#     # 2. מעבר על אובייקטים (למשל 'person')
#     for obj_name, parts in objects_dict.items():
#         obj_mask = np.zeros((H, W), dtype=bool)
#         for part in parts:
#             if part in PASCAL_PART_CLASSES:
#                 part_idx = PASCAL_PART_CLASSES.index(part)
#                 obj_mask |= (sem_seg == part_idx)

#         uncovered_mask = obj_mask & (~mask_existing)
#         if np.sum(uncovered_mask) < min_part_pixels:
#             continue

#         # חיבור חלקי גוף קרובים (למשל יד וראש) שההתקפה "ניתקה" ביניהם
#         structure = np.ones((20, 20)) 
#         dilated_mask = binary_dilation(uncovered_mask, structure=structure)
#         labeled_mask, num_features = label(dilated_mask)
#         slices = find_objects(labeled_mask)

#         for s in slices:
#             if s is None: continue
            
#             # מציאת ה-bbox המדויק על בסיס הפיקסלים המקוריים (לא המורחבים)
#             # זה מונע מהתיבה להיות גדולה מדי בגלל ה-Dilation
#             component_mask = (labeled_mask[s] > 0) & uncovered_mask[s]
#             if np.sum(component_mask) < min_part_pixels:
#                 continue
                
#             ys, xs = np.where(component_mask)
#             # קואורדינטות גלובליות
#             x1, y1 = xs.min() + s[1].start, ys.min() + s[0].start
#             x2, y2 = xs.max() + s[1].start, ys.max() + s[0].start
            
#             # בדיקת לוגיקה סמנטית (האם יש מספיק חלקי גוף שונים?)
#             bbox_part_counts = extract_bbox_parts([x1, y1, x2, y2], sem_seg, min_part_pixels=5)
#             matches = calculate_matches_parts(bbox_part_counts, get_expected_parts(obj_name))
#             decision = benign_attack_decision(obj_name, bbox_part_counts, matches, min_parts_valid_detection)

#             if decision['status'] == "correct":
#                 # בדיקת צפיפות למניעת תיבות ריקות מדי
#                 bbox_area = (x2 - x1) * (y2 - y1)
#                 if bbox_area > 0 and (np.sum(component_mask) / bbox_area) > 0.08:
#                     candidate_boxes.append([x1, y1, x2, y2])
#                     candidate_labels.append(OBJ_CLASS_NAMES.index(obj_name) + 1)
#                     candidate_scores.append(score_new_object)

#     if not candidate_boxes:
#         return []

#     # 3. הפעלת NMS לניקוי כפילויות
#     boxes_t = torch.tensor(candidate_boxes, dtype=torch.float, device=device)
#     scores_t = torch.tensor(candidate_scores, dtype=torch.float, device=device)
#     keep = nms(boxes_t, scores_t, nms_threshold)

#     # 4. החזרת התוצאות המסוננות
#     final_new_objects = []
#     for idx in keep:
#         final_new_objects.append({
#             "bbox": boxes_t[idx].cpu(),
#             "label": candidate_labels[idx],
#             "score": candidate_scores[idx]
#         })

#     return final_new_objects
    
# def phase3_semantic_detection(
#     sem_seg, existing_bboxes, objects_dict,
#     min_parts_valid_detection, min_part_pixels=40, score_new_object=0.8
# ):
#     """
#     Phase3 מעודכן: זיהוי 'disappearance' באמצעות בדיקה של החלקים שמופיעים.
#     - sem_seg: HxW numpy array
#     - existing_bboxes: Tensor Nx4 או רשימה
#     - metadata: metadata עם stuff_classes
#     - objects_dict: dict {object_name: [part_names]}
#     - min_parts_valid_detection: dict {object_name: min_parts} כמו ב-phase2
#     - min_part_pixels: סף מינימלי לכל חלק
#     - score_new_object: score שיוצמד לאובייקט חדש
#     """
#     H, W = sem_seg.shape
#     mask_existing = np.zeros((H, W), dtype=bool)

#     # מסיכת אזורים שכבר בתוך bboxes קיימים
#     if isinstance(existing_bboxes, torch.Tensor):
#         existing_iter = existing_bboxes.detach().cpu()
#     else:
#         existing_iter = existing_bboxes

#     try:
#         for bbox in existing_iter:
#             if isinstance(bbox, torch.Tensor):
#                 bbox = bbox.detach().cpu().numpy()
#             x1, y1, x2, y2 = [int(v) for v in bbox]
#             x1, y1 = max(0, x1), max(0, y1)
#             x2, y2 = min(W - 1, x2), min(H - 1, y2)
#             y2 = max(y2, y1 + 1)
#             x2 = max(x2, x1 + 1)
#             mask_existing[y1:y2, x1:x2] = True
#     except Exception:
#         pass

#     #stuff_classes = metadata.stuff_classes
#     new_objects = []

#     # עבור כל אובייקט, בנה מסיכה של חלקיו מחוץ ל-bboxes קיימים
#     for obj_name, parts in objects_dict.items():
#         obj_mask = np.zeros((H, W), dtype=bool)
#         for part in parts:
#             if part not in PASCAL_PART_CLASSES:
#                 continue
#             part_idx = CLASSES.index(part)
#             obj_mask |= (sem_seg == part_idx)

#         obj_mask &= ~mask_existing
#         total_pixels = int(np.sum(obj_mask))
#         if total_pixels == 0:
#             continue

#         # חישוב bbox לכל connected component
#         labeled_mask, num_features = label(obj_mask)
#         slices = find_objects(labeled_mask)
#         if not slices:
#             continue

#         for s in slices:
#             if s is None:
#                 continue
#             y1, x1 = s[0].start, s[1].start
#             y2, x2 = s[0].stop, s[1].stop
#             if y2 <= y1 or x2 <= x1:
#                 continue

#             region_mask = labeled_mask[s] > 0
#             # ספירת הפיקסלים לכל part בתוך region
#             bbox_part_counts = extract_bbox_parts([x1, y1, x2, y2], sem_seg, min_part_pixels)

#             expected_parts = get_expected_parts(obj_name)
#             matches = calculate_matches_parts(bbox_part_counts, expected_parts)

#             # החלטה לפי phase2 logic
#             decision = benign_attack_decision(obj_name, bbox_part_counts, matches, min_parts_valid_detection)
#             # print(decision['status'])

#             if decision['status'] == "correct":
#                 # צור detection חדש
#                 new_objects.append({
#                     "bbox": torch.tensor([x1, y1, x2, y2], dtype=torch.float),
#                     "label": OBJ_CLASS_NAMES.index(obj_name) + 1 if obj_name in OBJ_CLASS_NAMES else 0,
#                     "score": score_new_object
#                 })
#             # creation/illusion לא יוצרים כאן detection חדש
#     return new_objects


# def phase3(sem_seg, existing_bboxes, objects_dict, min_part_ratio=0.4, score_new_object=0.8):
#     """
#     זיהוי 'disappearance' — יצירת detections חדשים מתוך מפה סמנטית
#     sem_seg: HxW numpy של אינדקסים
#     existing_bboxes: יכול להיות list/tensor של [x1,y1,x2,y2]
#     metadata: metadata עם stuff_classes
#     objects_dict: dict של object->parts
#     min_part_ratio: אחוז מינימלי של פיקסלים מתוך כל התמונה ליצירת אובייקט חדש
#     score_new_object: score שיוצמד לאובייקט החדש
#     """
#     H, W = sem_seg.shape
#     mask_existing = np.zeros((H, W), dtype=bool)

#     # צור מסיכת אזורי bboxes קיימים
#     if isinstance(existing_bboxes, torch.Tensor):
#         existing_iter = existing_bboxes.detach().cpu()
#     else:
#         existing_iter = existing_bboxes

#     # אם existing_iter הוא Tensor צריך לעבור על שורותיו; אם רשימה - פשוט על הפריטים
#     try:
#         for bbox in existing_iter:
#             # bbox יכול להיות tensor או numpy array או list
#             if isinstance(bbox, torch.Tensor):
#                 bbox = bbox.detach().cpu().numpy()
#             x1, y1, x2, y2 = [int(v) for v in bbox]
#             x1, y1 = max(0, x1), max(0, y1)
#             x2, y2 = min(W - 1, x2), min(H - 1, y2)
#             y2 = max(y2, y1 + 1)
#             x2 = max(x2, x1 + 1)
#             mask_existing[y1:y2, x1:x2] = True
#     except Exception:
#         # אם לא ניתן לאיטרציה, פשוט התעלם
#         pass

#     # stuff_classes = metadata.stuff_classes
#     new_objects = []

#     # עבור כל אובייקט, בנה מסיכה של חלקיו (מחוץ לבדיקת bboxes קיימים)
#     for obj_name, parts in objects_dict.items():
#         obj_mask = np.zeros((H, W), dtype=bool)
#         for part in parts:
#             if part not in PASCAL_PART_CLASSES:
#                 continue
#             part_idx = CLASSES.index(part)
#             obj_mask |= (sem_seg == part_idx)

#         # הסר אזורים שכבר בתוך bboxes קיימים
#         obj_mask &= ~mask_existing

#         total_pixels = int(np.sum(obj_mask))
#         total_area = H * W
#         pixel_ratio = (total_pixels / total_area) if total_area > 0 else 0.0

#         if pixel_ratio >= min_part_ratio and total_pixels > 0:
#             labeled_mask, num_features = label(obj_mask)
#             slices = find_objects(labeled_mask)
#             if not slices:
#                 continue

#             for s in slices:
#                 if s is None:
#                     continue
#                 y1, x1 = s[0].start, s[1].start
#                 y2, x2 = s[0].stop, s[1].stop
#                 if y2 <= y1 or x2 <= x1:
#                     continue
#                 bbox_area = (y2 - y1) * (x2 - x1)
#                 region_pixels = np.sum(labeled_mask[s] > 0)
#                 region_ratio = region_pixels / total_pixels if total_pixels > 0 else 0.0
#                 if region_ratio >= min_part_ratio:
#                     new_objects.append({
#                         "bbox": torch.tensor([x1, y1, x2, y2], dtype=torch.float),
#                         "label": OBJ_CLASS_NAMES.index(obj_name) + 1 if obj_name in OBJ_CLASS_NAMES else 0,
#                         "score": score_new_object
#                     })
#     return new_objects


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

    # if isinstance(predictions, (list, tuple)):
    predictions = predictions[0]

    bboxes = predictions.get('boxes', torch.empty((0, 4)))
    labels = predictions.get('labels', torch.empty((0,), dtype=torch.long))
    scores = predictions.get('scores', torch.empty((0,)))

    metadata = get_part_metadata(DATASET_NAME_TO_REGISTER)
    # sem_seg = phase1(model, image, device, metadata)   # HxW numpy
    sem_seg_path = f"../WeVisionOne/Inference/{part1}/{part2}.png.npy"
    sem_seg = phase1_load_seg(sem_seg_path)
    min_parts_valid_detection = calculate_min_parts_valid_detection()
    min_parts_valid_detection['person'] = 2
    min_part_pixels = 1  # סף מספר פיקסלים לחלק

    results = []
    updated_boxes = []
    updated_labels = []
    updated_scores = []

    # print(labels)

    for i, (detected_object_idx, detected_bbox) in enumerate(zip(labels, bboxes)):
        detected_object_name = None
        try:
            detected_object_name = OBJ_CLASS_NAMES[int(detected_object_idx.item()) - 1]
        except Exception:
            detected_object_name = None

        # print(detected_object_name)

        decision = phase2(detected_bbox, detected_object_idx, sem_seg, min_part_pixels, min_parts_valid_detection)
        results.append(decision)

        if decision['status'] == "creation_attack":
            continue
        elif decision['status'] == "illusion_attack":
            # החלפת תווית
            if decision['corrected_label'] is not None:
                updated_boxes.append(detected_bbox.to(device))
                updated_labels.append(torch.tensor(int(decision['corrected_label']), dtype=torch.long, device=device))
                updated_scores.append(scores[i].to(device) if i < len(scores) else torch.tensor(0.0, device=device))
            else:
                # אין תוצאת תיקון — השאר כמו שהוא
                updated_boxes.append(detected_bbox.to(device))
                updated_labels.append(detected_object_idx.to(device))
                updated_scores.append(scores[i].to(device) if i < len(scores) else torch.tensor(0.0, device=device))
        else:
            # correct / other -> שמירה
            updated_boxes.append(detected_bbox.to(device))
            updated_labels.append(detected_object_idx.to(device))
            updated_scores.append(scores[i].to(device) if i < len(scores) else torch.tensor(0.0, device=device))

    # ארגון updated_predictions בטנסורים — תומך ברשימה ריקה
    if updated_boxes:
        updated_predictions = {
            'boxes': torch.stack(updated_boxes),
            'labels': torch.stack(updated_labels),
            'scores': torch.stack(updated_scores)
        }
    else:
        updated_predictions = {
            'boxes': torch.empty((0, 4), device=device),
            'labels': torch.empty((0,), dtype=torch.long, device=device),
            'scores': torch.empty((0,), device=device)
        }

    if updated_boxes:
        updated_boxes = phase3_expand_bboxes(
            sem_seg=sem_seg,
            existing_bboxes=torch.stack(updated_boxes),
            existing_labels=torch.stack(updated_labels),
            objects_dict=objects_dict,
            min_part_ratio=0.2,
            max_expand_pixels=40  # מקסימום 30 פיקסלים להרחבה בכל צד
        )

    # ---------------- Phase 3: Disappearance ----------------
    min_parts_valid_detection = calculate_min_parts_valid_detection(0.4)
    min_parts_valid_detection['person'] = 2
    new_objects = phase3_semantic_detection(
        sem_seg=sem_seg,
        existing_bboxes=updated_predictions['boxes'],
        objects_dict=objects_dict,
        min_parts_valid_detection = min_parts_valid_detection
        # min_part_ratio=0.15,
        # score_new_object=0.9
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
