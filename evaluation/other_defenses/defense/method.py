import torch
import numpy as np
from itertools import chain
import cv2
import networkx as nx
import re
from torchvision.ops import nms

objects_dict = {
    'person': ["head", "torso", "arm", "leg"],
}


def defense(image, od_model, seg_model, od_pred, sem_seg_path):
    # Apply Phase 1 - Obtain OD predictions and object-part segmentation map.
    # od_pred, seg_map = apply_phase1(image, od_model, seg_model, sem_seg_path)
    _, seg_map = apply_phase1(image, od_model, seg_model, sem_seg_path)

    od_pred = apply_nms(od_pred)

    # Apply Phase 2 - Validate correctness of detected objects, cover scenarios of:
    # 1. Benign objects.
    # 2. False Objects introduced by creation attack.
    # 3. Misclassified Objects introduced by illusion attack.
    od_pred, seg_map = apply_phase2(od_pred, seg_map, objects_dict)

    # Apply Phase 3 - Identify undetected objects (possibly due to disappearance attack).
    od_pred = apply_phase3(od_pred, seg_map, objects_dict)

    # Apply Phase 4 - Merge BBoxs of partial objects to full objects.
    od_pred = apply_phase4(od_pred, objects_dict)

    return od_pred


from torchvision.ops import nms


def apply_nms(od_pred, nms_threshold=0.3):
    """
    Apply Non-Maximum Suppression (NMS) and keep only relevant boxes.

    Args:
        pred (dict): Dictionary with keys 'boxes', 'scores', 'labels', 'parts', 'status'.
        nms_threshold (float): IoU threshold for NMS.

    Returns:
        dict: Updated pred dictionary with filtered boxes.
    """

    pred = od_pred[0]

    # Apply NMS
    keep_idx = nms(pred['boxes'], pred['scores'], nms_threshold)

    # Keep only NMS-filtered boxes
    filtered_pred = {
        'boxes': pred['boxes'][keep_idx],
        'scores': pred['scores'][keep_idx],
        'labels': pred['labels'][keep_idx],
    }

    return [filtered_pred]

def apply_phase1(od_pred, image, seg_model, sem_seg_path):
    # od_pred = apply_od_model(od_model, image)
    seg_map = apply_seg_model(seg_model, image, sem_seg_path)
    return od_pred, seg_map


def apply_od_model(od_Model, image):
    with torch.no_grad():
        od_pred = od_Model(image)
    return od_pred


def load_seg(sem_seg_path):
    m = re.match(r"(.+?)_(crop|person)_?(\d+)$", sem_seg_path)
    part1, kind, number = m.groups()
    part2 = f"{kind}_{number}" if f"{kind}_" in sem_seg_path else f"{kind}{number}"
    sem_seg_path = f"other_defenses/defense/part_segmentation/{part1}/{part2}.png.npy"
    sem_seg = np.load(sem_seg_path)
    return sem_seg


def apply_seg_model(seg_model, image, sem_seg_path):
    return load_seg(sem_seg_path)
    # with torch.no_grad():
    #     seg_map = seg_model(image)
    # return seg_map


def apply_phase2(od_pred, seg_map, objects_dict, min_parts=1):
    obj_bboxes = od_pred[0].get('boxes', torch.empty((0, 4)))
    obj_labels = od_pred[0].get('labels', torch.empty((0,), dtype=torch.long))
    obj_scores = od_pred[0].get('scores', torch.empty((0,)))

    # If no boxes, early exit
    if obj_bboxes.numel() == 0:
        return od_pred, seg_map

    # Sort boxes, labels and scores from smallest to largest bbox.
    areas = (obj_bboxes[:, 2] - obj_bboxes[:, 0]) * (obj_bboxes[:, 3] - obj_bboxes[:, 1])
    order = torch.argsort(areas)
    obj_bboxes = obj_bboxes[order]
    obj_labels = obj_labels[order]
    obj_scores = obj_scores[order]

    # Extract object classes and parts.
    object_classes = list(objects_dict.keys())
    object_parts = list(chain.from_iterable(objects_dict.values()))

    status_list = []
    explanations_list = []
    labels_list = []
    boxes_list = []
    scores_list = []
    parts_list = []

    for (label, bbox, score) in zip(obj_labels, obj_bboxes, obj_scores):
        detected_obj_label = object_classes[int(label.item()) - 1]

        # Extract segmented object parts in BBox region.
        x1, y1, x2, y2 = bbox.tolist()
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))

        seg_region = seg_map[y1:y2, x1:x2]

        # If seg_region is torch tensor, convert ids safely
        if torch.is_tensor(seg_region):
            part_ids = torch.unique(seg_region).to(torch.long).tolist()
        else:
            part_ids = np.unique(seg_region).astype(np.int64).tolist()

        detected_object_parts = [
            object_parts[obj_part_id]
            for obj_part_id in part_ids
            if 0 <= obj_part_id < len(object_parts) and object_parts[obj_part_id] != "Background"
        ]

        if detected_object_parts:
            expected_obj_parts = objects_dict[detected_obj_label]
            shared_obj_parts = set(detected_object_parts) & set(expected_obj_parts)

            if len(shared_obj_parts) >= min_parts:
                status_list.append("correct")
                explanations_list.append("correct")
                labels_list.append(int(label.item()))
                boxes_list.append(bbox)
                scores_list.append(float(score.item()))
                parts_list.append(list(shared_obj_parts))

                seg_map[y1:y2, x1:x2] = 255

            else:
                object_votes = {}
                for part in detected_object_parts:
                    obj_part = part
                    obj_name = "person"
                    # obj_name, obj_part = part.split(' ', 1)
                    object_votes.setdefault(obj_name, []).append(obj_part)

                corrected_obj_label = max(object_votes.items(), key=lambda item: len(item[1]))[0]

                if len(object_votes[corrected_obj_label]) >= min_parts:
                    corrected_label_idx = object_classes.index(corrected_obj_label) + 1

                    status_list.append("illusion_attack")
                    explanations_list.append(f"Foreign parts dominated by '{corrected_obj_label}' object.")
                    labels_list.append(int(corrected_label_idx))
                    boxes_list.append(bbox)
                    scores_list.append(float(score.item()))
                    parts_list.append(object_votes[corrected_obj_label])

                    seg_map[y1:y2, x1:x2] = 255
                else:
                    status_list.append("creation_attack")
                    explanations_list.append("Low semantic coverage – suspected creation")
                    labels_list.append(int(label.item()))
                    boxes_list.append(bbox)
                    scores_list.append(float(score.item()))
                    parts_list.append([])
        else:
            status_list.append("creation_attack")
            explanations_list.append("Low semantic coverage – suspected creation")
            labels_list.append(int(label.item()))
            boxes_list.append(bbox)
            scores_list.append(float(score.item()))
            parts_list.append([])

    return [{
        "status": status_list,
        "explanation": explanations_list,
        "boxes": torch.stack(boxes_list, dim=0),
        "labels": torch.tensor(labels_list, dtype=obj_labels.dtype, device=obj_labels.device),
        "scores": torch.tensor(scores_list, dtype=obj_scores.dtype, device=obj_scores.device),
        "parts": parts_list,
    }], seg_map


def apply_phase3(od_pred, seg_map, objects_dict, min_parts=1):
    object_classes = list(objects_dict.keys())
    object_parts = list(chain.from_iterable(objects_dict.values()))

    # create object part nodes + instance_map
    nodes = build_nodes_from_seg(seg_map)

    if not nodes:
        return od_pred

    # connect physically plausible and adjacent object part pairs
    edges = build_edges_from_nodes(nodes, object_parts, gap=40)

    # build NetworkX graph
    G = build_nx_graph(nodes, edges)

    # candidate objects are connected components
    components = list(nx.connected_components(G))

    status_list = []
    explanations_list = []
    labels_list = []
    boxes_list = []
    scores_list = []
    parts_list = []

    # Search for objects in connected components
    for component in components:
        bbox, parts_set = component_bbox_and_parts(G, component, object_parts)
        object_votes = {}
        for part in parts_set:
            obj_part = part
            obj_name = "person"
            # obj_name, obj_part = part.split(' ', 1)
            object_votes.setdefault(obj_name, []).append(obj_part)
        obj_label = max(object_votes.items(), key=lambda item: len(item[1]))[0]

        if len(object_votes[obj_label]) >= min_parts:
            obj_label_idx = object_classes.index(obj_label) + 1
            status_list.append("disapperance_attack")
            explanations_list.append(
                f"OD model missed '{obj_label}' object while segementor found the following parts: {object_votes[obj_label]}.")
            labels_list.append(int(obj_label_idx))
            boxes_list.append(bbox)
            scores_list.append(1.0)
            parts_list.append(object_votes[obj_label])

    # If found new objects, extend the current predictions, otherwise return current predictions
    if boxes_list:
        return append_phase3_detections(od_pred, boxes_list, labels_list, scores_list, status_list, explanations_list,
                                        parts_list)
    else:
        return od_pred


def build_nodes_from_seg(seg_map):
    nodes = []
    instance_id = 1

    part_ids = np.unique(seg_map)
    part_ids = part_ids[part_ids != 255]

    for pid in part_ids:
        mask = (seg_map == pid).astype(np.uint8)

        num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

        for k in range(1, num):
            x, y, w, h, area = stats[k]
            nodes.append({
                "instance_id": int(instance_id),
                "part_id": int(pid),
                "bbox": (int(x), int(y), int(x + w), int(y + h)),  # xyxy
            })
            instance_id += 1

    return nodes


def build_edges_from_nodes(nodes, object_parts, gap=0):
    """
    Connect nodes iff:
      1) they belong to the same object class (e.g., both 'person ...')
      2) their bboxes are adjacent/touching with optional gap (pixels)

    nodes: list of dicts with keys: instance_id, part_id, bbox=(x1,y1,x2,y2)
    object_parts: list where object_parts[part_id] = "obj part"
    gap: allow up to `gap` pixels between bboxes to still count as adjacent
    """
    edges = set()

    for i in range(len(nodes)):
        n1 = nodes[i]
        obj1 = object_parts[n1["part_id"]].split(" ", 1)[0]

        for j in range(i + 1, len(nodes)):
            n2 = nodes[j]
            obj2 = object_parts[n2["part_id"]].split(" ", 1)[0]

            if obj1 != obj2:
                continue

            if bboxes_adjacent(n1["bbox"], n2["bbox"], gap=gap):
                edges.add((n1["instance_id"], n2["instance_id"]))

    return list(edges)


def bboxes_adjacent(b1, b2, gap=0):
    x1, y1, x2, y2 = b1
    X1, Y1, X2, Y2 = b2

    # expand by gap
    x1 -= gap;
    y1 -= gap;
    x2 += gap;
    y2 += gap
    X1 -= gap;
    Y1 -= gap;
    X2 += gap;
    Y2 += gap

    # overlap test (including touching)
    overlap_x = not (x2 < X1 or X2 < x1)
    overlap_y = not (y2 < Y1 or Y2 < y1)

    return overlap_x and overlap_y


def build_nx_graph(nodes, edges):
    G = nx.Graph()

    for n in nodes:
        G.add_node(
            n["instance_id"],
            part_id=n["part_id"],
            bbox=n["bbox"],
            centroid=n.get("centroid"),
        )

    G.add_edges_from(edges)

    return G


def component_bbox_and_parts(G, comp, object_parts):
    """
    G: nx.Graph where each node has attr "bbox" (x1,y1,x2,y2) and "part_id"
    comp: iterable of node ids (one connected component)
    object_parts: list mapping part_id -> "obj part"

    Returns:
      merged_bbox: (x1,y1,x2,y2)
      parts_set: set of strings like "person head"
    """
    x1s, y1s, x2s, y2s = [], [], [], []
    parts_set = set()

    for n in comp:
        x1, y1, x2, y2 = G.nodes[n]["bbox"]
        x1s.append(x1);
        y1s.append(y1)
        x2s.append(x2);
        y2s.append(y2)

        pid = G.nodes[n]["part_id"]
        parts_set.add(object_parts[pid])

    merged_bbox = (min(x1s), min(y1s), max(x2s), max(y2s))
    return merged_bbox, list(parts_set)


def append_phase3_detections(
        od_pred,
        boxes_list,
        labels_list,
        scores_list,
        status_list,
        explanations_list,
        parts_list,
):
    pred = od_pred[0]

    device = pred["boxes"].device if "boxes" in pred and pred["boxes"].numel() > 0 else None

    new_boxes = torch.tensor(boxes_list, dtype=torch.float32, device=device)
    new_labels = torch.tensor(labels_list, dtype=torch.long, device=device)
    new_scores = torch.tensor(scores_list, dtype=torch.float32, device=device)

    # ---- core OD fields ----
    if pred.get("boxes", torch.empty(0)).numel() == 0:
        pred["boxes"] = new_boxes
        pred["labels"] = new_labels
        pred["scores"] = new_scores
    else:
        pred["boxes"] = torch.cat([pred["boxes"], new_boxes], dim=0)
        pred["labels"] = torch.cat([pred["labels"], new_labels], dim=0)
        pred["scores"] = torch.cat([pred["scores"], new_scores], dim=0)

    # ---- metadata fields (lists) ----
    pred.setdefault("status", [])
    pred.setdefault("explanation", [])
    pred.setdefault("parts", [])

    pred["status"].extend(status_list)
    pred["explanation"].extend(explanations_list)
    pred["parts"].extend(parts_list)

    return od_pred

def apply_nms_per_class(
    boxes, labels, scores, status, explanations, parts,
    iou_thresh=0.5
):
    boxes_t = torch.tensor(boxes)
    scores_t = torch.tensor(scores)
    labels_t = torch.tensor(labels)

    keep_indices = []

    for lbl in labels_t.unique():
        idxs = (labels_t == lbl).nonzero(as_tuple=False).squeeze(1)
        if idxs.numel() == 0:
            continue

        kept = nms(
            boxes_t[idxs],
            scores_t[idxs],
            iou_thresh
        )
        keep_indices.extend(idxs[kept].tolist())

    keep_indices = sorted(keep_indices)

    boxes = [boxes[i] for i in keep_indices]
    labels = [labels[i] for i in keep_indices]
    scores = [scores[i] for i in keep_indices]
    status = [status[i] for i in keep_indices]
    explanations = [explanations[i] for i in keep_indices]
    parts = [parts[i] for i in keep_indices]

    return boxes, labels, scores, status, explanations, parts


def apply_phase4(od_pred, objects_dict, gap=0, min_new_parts=1):
    """
    Phase 4: Merge adjacent detections of the same class if their parts complement each other.
    """
    if not od_pred:
        return od_pred

    pred = od_pred[0]
    boxes_t = pred.get("boxes", torch.empty((0, 4)))
    labels_t = pred.get("labels", torch.empty((0,), dtype=torch.long))
    scores_t = pred.get("scores", torch.empty((0,)))

    status = pred.get("status", [])
    explanations = pred.get("explanation", [])
    parts = pred.get("parts", [])

    # Early exit
    if boxes_t.numel() == 0:
        return od_pred

    object_classes = list(objects_dict.keys())

    # --- work as python lists so we can pop/merge easily ---
    boxes = [b.tolist() for b in boxes_t]                  # list of [x1,y1,x2,y2]
    labels = [int(l.item()) for l in labels_t]             # list of ints
    scores = [float(s.item()) for s in scores_t]           # list of floats

    # make sure metadata lengths match N
    N = len(boxes)
    if len(status) != N: status = [""] * N
    if len(explanations) != N: explanations = [""] * N
    if len(parts) != N: parts = [[] for _ in range(N)]

    def bboxes_adjacent(b1, b2, gap=0):
        x1, y1, x2, y2 = b1
        X1, Y1, X2, Y2 = b2
        x1 -= gap; y1 -= gap; x2 += gap; y2 += gap
        X1 -= gap; Y1 -= gap; X2 += gap; Y2 += gap
        overlap_x = not (x2 < X1 or X2 < x1)
        overlap_y = not (y2 < Y1 or Y2 < y1)
        return overlap_x and overlap_y

    def merge_bbox(b1, b2):
        x1, y1, x2, y2 = b1
        X1, Y1, X2, Y2 = b2
        return [min(x1, X1), min(y1, Y1), max(x2, X2), max(y2, Y2)]

    def merge_score(s1, s2):
        return max(s1, s2)

    merged = True
    while merged:
        merged = False

        i = 0
        while i < len(boxes):
            obj_label = labels[i]
            obj_class = object_classes[obj_label - 1]
            expected_set = set(objects_dict[obj_class])

            j = i + 1
            while j < len(boxes):
                if labels[j] != obj_label:
                    j += 1
                    continue

                if not bboxes_adjacent(boxes[i], boxes[j], gap=gap):
                    j += 1
                    continue

                obj_i_parts = set(parts[i])
                obj_j_parts = set(parts[j])
                union = obj_i_parts | obj_j_parts

                # union must add new parts to at least one side
                if (len(union) - len(obj_i_parts) < min_new_parts) and (len(union) - len(obj_j_parts) < min_new_parts):
                    j += 1
                    continue

                # union should improve expected coverage
                cov_i = len(obj_i_parts & expected_set)
                cov_j = len(obj_j_parts & expected_set)
                cov_u = len(union & expected_set)
                if cov_u <= max(cov_i, cov_j):
                    j += 1
                    continue

                # ---- MERGE i and j ----
                boxes[i] = merge_bbox(boxes[i], boxes[j])
                scores[i] = merge_score(scores[i], scores[j])
                parts[i] = sorted(list(union))

                status[i] = "merged"
                explanations[i] = f"merged adjacent '{obj_class}' detections to increase part coverage"

                # remove j
                boxes.pop(j)
                labels.pop(j)
                scores.pop(j)
                status.pop(j)
                explanations.pop(j)
                parts.pop(j)

                merged = True
            i += 1

    boxes, labels, scores, status, explanations, parts = apply_nms_per_class(
    boxes,
    labels,
    scores,
    status,
    explanations,
    parts,
    iou_thresh=0.5)

    # Pack back to tensors
    device = boxes_t.device
    keep_list = [len(p) > 1 for p in parts]

    pred["boxes"] = torch.tensor(boxes, dtype=boxes_t.dtype, device=device)[keep_list]
    pred["labels"] = torch.tensor(labels, dtype=labels_t.dtype, device=device)[keep_list]
    pred["scores"] = torch.tensor(scores, dtype=scores_t.dtype, device=device)[keep_list]

    pred["status"] = [s for s, k in zip(status, keep_list) if k]
    pred["explanation"] = [e for e, k in zip(explanations, keep_list) if k]
    pred["parts"] = [p for p in parts if len(p) > 1]

    return [pred]