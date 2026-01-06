import os
import numpy as np
import torch
import torchvision.transforms as transforms

from os import listdir
from PIL import Image
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from tqdm import tqdm
from lightning_fabric.utilities.seed import seed_everything
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor


# Import Baseline Defenses
from other_defenses.SegmentAndComplete_main.apply_SAC import apply_SAC
# from other_defenses.DIFFender.apply_DIFFender import apply_DIFFender
from other_defenses.NAPGaurd.apply_NAPGuard import apply_NAPGuard
from other_defenses.NutNet.apply_NutNet import apply_NutNet
from other_defenses.PAD_master.apply_PAD import apply_PAD
from other_defenses.ObjectSeeker_main.apply_ObjectSeeker import apply_ObjectSeeker
from other_defenses.defense.method import defense

from pathlib import Path


def set_all_seed(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    seed_everything(seed)

def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return device

def load_image(image_path, file_type):
    """
    Load an image from the given path, convert it to RGB if it's grayscale, and return it as a PyTorch tensor.

    Args:
        image_path (str): The path to the image file.
        file_type (str): The file type.

    Returns:
        torch.Tensor: The image as a PyTorch tensor.
    """
    if file_type == 'npy':
        image = np.load(image_path) / 255.0
    else:
        image = Image.open(image_path)
    image_tensor = transforms.ToTensor()(image).unsqueeze(0)
    if image_tensor.shape[1]==1:
        image_tensor = torch.stack([image_tensor.squeeze(0)] * 3,dim=1)
    return image_tensor.to(get_device(), torch.float)

def convert_to_coco_format(image_id, prediction):
    """
    Convert object detection predictions to COCO format.

    Args:
        image_id (int): The ID of the image.
        boxes (torch.Tensor): Predicted bounding boxes.
        scores (torch.Tensor): Confidence scores.
        labels (torch.Tensor): Predicted labels.

    Returns:
        list: List of COCO-formatted predictions.
    """
    boxes, scores, labels = prediction[0]['boxes'], prediction[0]['scores'],prediction[0]['labels']
    coco_predictions = []
    for box, score, label in zip(boxes, scores, labels):
        # if label == 15:
        #     label = 1
        if label !=1:
            continue
        if score >= 0.5:
            pred = {
                'image_id': image_id,
                'category_id': int(label),
                'bbox': [box[0].item(), box[1].item(),
                         (box[2].item() - box[0].item()),
                         (box[3].item() - box[1].item())],
                'score': score.item()
            }
            coco_predictions.append(pred)
    return coco_predictions

def get_image_predictions(defense_method, image, image_id, output_file):
    """
    Get object detection predictions for a given image using a defense method.

    Args:
        defense_method (callable): The defense method to be applied to the input image.
        image (torch.Tensor): The input image as a PyTorch tensor.
        image_id (int): The ID of the image.

    Returns:
        list: List of COCO-formatted predictions.
    """
    prediction = apply_defense_and_predict(image, defense_method, output_file)
    coco_predictions = convert_to_coco_format(image_id, prediction)
    return coco_predictions

def apply_defense_and_predict(image, defense_method, output_file):
    """
    Apply a defense method to an input image and obtain object detection predictions.

    Args:
        image (torch.Tensor): The input image as a PyTorch tensor.
        defense_method (callable): The defense method to be applied to the input image.

    Returns:
        dict: Object detection predictions.
    """
    # print(defense_method)
    if defense_method in (apply_ours, apply_ObjectSeeker):
        prediction = defense_method(image, detection_model, output_file)
    else:
        defended_image = defense_method(image)
        with torch.no_grad():
            prediction = detection_model(defended_image)
    return prediction

def undefended(image):
    return image

def seg_model():
    pass

def apply_ours(image, detection_model, output_file, score_threshold=0.7):
    #TODO
    benign_prediction = detection_model(image)
    pred = benign_prediction[0]
    scores = pred['scores']
    labels = pred['labels']
    keep = (scores > score_threshold) & (labels == 1)
    filtered_pred = [{
        'boxes': pred['boxes'][keep],
        'labels': torch.ones_like(pred['labels'][keep]),# * 15,
        'scores': pred['scores'][keep]
    }]
    x = defense(image, detection_model, seg_model, filtered_pred, output_file)
    if isinstance(x, list):
        x = x[0]
    final_x = [{
        'boxes': x['boxes'],
        'labels': torch.ones_like(x['labels']),
        'scores': x['scores']
    }]
    return final_x

# def apply_ours(image, detection_model, output_file, score_threshold=0.5):
#     #TODO
#     benign_prediction = detection_model(image)
#     pred = benign_prediction[0]
#     scores = pred['scores']
#     labels = pred['labels']
#     keep = (scores > score_threshold) & (labels == 1)
#     filtered_pred = [{
#         'boxes': pred['boxes'][keep],
#         # 'labels': pred['labels'][keep],
#         'labels': torch.ones_like(pred['labels'][keep]) * 15,
#         'scores': pred['scores'][keep]
#     }]
#     x = defense(filtered_pred, image, output_file)
#     x = x[0]
#     final_x = [{
#         'boxes': x['boxes'],
#         # 'labels': pred['labels'][keep],
#         'labels': torch.ones_like(x['labels']),
#         'scores': x['scores']
#     }]
#     return final_x

def evaluate_results(coco, annotations, results, metric_type='bbox'):
    coco_eval = COCOeval(coco.loadRes(annotations), coco.loadRes(results), metric_type)
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()
    return coco_eval.stats[1]

def eval(images_path, annotations_path, type):
    coco = COCO(annotations_path)
    undefended_results = []
    PAD_results = []
    SAC_results = []
    DIFFender_results = []
    NutNet_results = []
    NAPGuard_results = []
    ObjectSeeker_results = []
    ours_results = []
    ids = []
    with torch.no_grad():
        for file_name in tqdm(listdir(images_path), desc=f"Processing images"):
            image_path = os.path.join(images_path, file_name)
            p = Path(image_path)
            output_file = f"{p.parent.parent.name}_{p.parent.name}_{p.stem}"
            if "bike" in output_file:
                continue
            file_parts = file_name.split('.')
            # image_id = int(file_parts[0])
            image_id = file_parts[0]
            ids.append(image_id)
            file_type = file_parts[1]

            image = load_image(image_path, file_type)

            clean_predictions = get_image_predictions(undefended, image.clone(), image_id, output_file)
            undefended_results.extend(clean_predictions)

            # SAC_predictions = get_image_predictions(apply_SAC, image.clone(), image_id)
            # SAC_results.extend(SAC_predictions)
            
            # PAD_predictions = get_image_predictions(apply_PAD, image.clone(), image_id)
            # PAD_results.extend(PAD_predictions)
            
            # DIFFender_predictions = get_image_predictions(apply_DIFFender, image.clone(), image_id)
            # DIFFender_results.extend(DIFFender_predictions)
            
            # NutNet_predictions = get_image_predictions(apply_NutNet, image.clone(), image_id)
            # NutNet_results.extend(NutNet_predictions)
            
            # NAPGuard_predictions = get_image_predictions(apply_NAPGuard, image.clone(), image_id)
            # NAPGuard_results.extend(NAPGuard_predictions)
            
            # ObjectSeeker_predictions = get_image_predictions(apply_ObjectSeeker, image.clone(), image_id)
            # ObjectSeeker_results.extend(ObjectSeeker_predictions)
            
            ours_predictions = get_image_predictions(apply_ours, image.clone(), image_id, output_file)
            ours_results.extend(ours_predictions)
            del image

    ann_ids = coco.getAnnIds(imgIds=ids)
    anns = coco.loadAnns(ann_ids)

    # COCO evaluation
    results_dict = {
        'Undefended': undefended_results,
        # 'SAC': SAC_results,
        # 'PAD': PAD_results,
        # 'DIFFender': DIFFender_results,
        # 'NutNet': NutNet_results,
        # 'NAPGuard': NAPGuard_results,
        # 'ObjectSeeker': ObjectSeeker_results
        'Ours': ours_results,
    }

    # Evaluate and store mAP for each result
    map_results = {name: evaluate_results(coco, anns, results) for name, results in results_dict.items()}

    # Print the mAP results
    print(f"{type} mAP:")
    for name, map_value in map_results.items():
        print(f"{name}_map = {map_value}")
    return results_dict, ids


import torch
import torchvision

def compute_ap_per_image(gt_boxes, pred_boxes, pred_scores, iou_threshold=0.5):
    """
    Compute AP@0.5 for a single image.

    gt_boxes: Tensor [N, 4] in xyxy format
    pred_boxes: Tensor [M, 4] in xyxy format
    pred_scores: Tensor [M]
    """

    if len(gt_boxes) == 0:
        return 0.0
    if len(pred_boxes) == 0:
        return 0.0

    # IoU matrix (M x N)
    ious = torchvision.ops.box_iou(pred_boxes, gt_boxes)

    # Sort predictions by confidence descending
    sorted_indices = torch.argsort(pred_scores, descending=True)

    matched_gt = set()
    tp = 0

    for idx in sorted_indices:
        pred_idx = idx.item()
        iou_row = ious[pred_idx]

        max_iou, matched_gt_idx = torch.max(iou_row, dim=0)

        if max_iou >= iou_threshold and matched_gt_idx.item() not in matched_gt:
            tp += 1
            matched_gt.add(matched_gt_idx.item())

    fp = len(pred_boxes) - tp

    precision = tp / (tp + fp + 1e-9)

    return precision


from collections import defaultdict

def compute_per_image_precision(coco, ours_results, all_image_ids):
    grouped = defaultdict(list)
    for r in ours_results:
        grouped[r["image_id"]].append(r)

    per_image_precision = {}

    for image_id in all_image_ids:
        preds = grouped.get(image_id, [])

        ann_ids = coco.getAnnIds(imgIds=[image_id], catIds=[1])
        gt_anns = coco.loadAnns(ann_ids)

        gt_boxes = []
        for a in gt_anns:
            x, y, w, h = a["bbox"]
            gt_boxes.append([x, y, x+w, y+h])

        gt_boxes = torch.tensor(gt_boxes, dtype=torch.float32)

        pred_boxes, pred_scores = [], []
        for p in preds:
            x, y, w, h = p["bbox"]
            pred_boxes.append([x, y, x+w, y+h])
            pred_scores.append(p["score"])

        if len(pred_boxes) == 0:
            precision = 0.0
        else:
            precision = compute_ap_per_image(
                gt_boxes,
                torch.tensor(pred_boxes, dtype=torch.float32),
                torch.tensor(pred_scores, dtype=torch.float32)
            )

        per_image_precision[image_id] = precision

    return per_image_precision



if __name__ == "__main__":
    set_all_seed(123)
    torch.cuda.empty_cache()
    device = get_device()

    # Define detection model
    faster_rcnn = fasterrcnn_resnet50_fpn(weights=None)  # Disable default weights
    in_features = faster_rcnn.roi_heads.box_predictor.cls_score.in_features
    num_classes = 21
    faster_rcnn = fasterrcnn_resnet50_fpn(weights="DEFAULT")  # Disable default weights)
    detection_model = faster_rcnn.eval().to(device)

    # Define benign and adversarial image paths
    benign_images_path = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Benign"
    adversarial_images_path1 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/Natural/P1"
    adversarial_images_path2 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/Natural/P2"
    adversarial_images_path3 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/Natural/P3"
    adversarial_images_path4 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/Natural/P4"
    adversarial_images_path5 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/Natural/P5"
    adversarial_images_path6 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/Natural/P6"

    adversarial_images_path7 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/Printable/CLS"
    adversarial_images_path8 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/Printable/CLS_DET"
    adversarial_images_path9 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/Printable/OBJ"
    adversarial_images_path10 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/Printable/OBJ_UPPER"

    adversarial_images_path11 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/TSEA/baseline-1"
    adversarial_images_path12 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/TSEA/baseline-2"
    adversarial_images_path13 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/TSEA/baseline-3"
    adversarial_images_path14 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/TSEA/combine-1"
    adversarial_images_path15 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/TSEA/combine-2"
    adversarial_images_path16 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/TSEA/combine-3"
    adversarial_images_path17 = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/Adversarial/TSEA/faster_rcnn-combine"


    # Define ground truth annotations
    # annotations_path = "/dt/shabtaia/dt-toshiba/INRIA/Faster_RCNN/rescaled_test_anno.json"
    annotations_path = "annotations_string_ids.json"

    # # Adversarial Evaluation
    eval(benign_images_path, annotations_path, "Benign")
    eval(adversarial_images_path1, annotations_path, "Natural/P1")
    eval(adversarial_images_path2, annotations_path, "Natural/P2")
    eval(adversarial_images_path3, annotations_path, "Natural/P3")
    eval(adversarial_images_path4, annotations_path, "Natural/P4")
    eval(adversarial_images_path5, annotations_path, "Natural/P5")
    eval(adversarial_images_path6, annotations_path, "Natural/P6")

    eval(adversarial_images_path7, annotations_path, "Printable/CLS")
    eval(adversarial_images_path8, annotations_path, "Printable/CLS_DET")
    eval(adversarial_images_path9, annotations_path, "Printable/OBJ")
    eval(adversarial_images_path10, annotations_path, "Printable/OBJ_UPPER")

    eval(adversarial_images_path11, annotations_path, "TSEA/baseline-1")
    eval(adversarial_images_path12, annotations_path, "TSEA/baseline-2")
    eval(adversarial_images_path13, annotations_path, "TSEA/baseline-3")
    eval(adversarial_images_path14, annotations_path, "TSEA/combine-1")
    eval(adversarial_images_path15, annotations_path, "TSEA/combine-2")
    eval(adversarial_images_path16, annotations_path, "TSEA/combine-3")
    eval(adversarial_images_path17, annotations_path, "TSEA/faster_rcnn-combine")