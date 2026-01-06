import os
import torch
from detectron2.config import get_cfg
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import MetadataCatalog
from detectron2.engine import default_setup
from detectron2.projects.deeplab import add_deeplab_config
from baselines import add_mask_former_config
from baselines.clipseg import CLIPSeg # נשמר למרות שלא נראה בקוד המקורי, מניח שהוא נחוץ
from PIL import Image, ImageDraw, ImageFont 
import torch.nn.functional as F
import numpy as np
import argparse 
import cv2 

# ==============================================================================
# רשימת המחלקות המלאה (PascalPart116)
# ==============================================================================
PASCAL_PART_CLASSES = [
    'aeroplane body', 'aeroplane stern', 'aeroplane wing', 'aeroplane tail', 'aeroplane engine', 'aeroplane wheel', 
    'bicycle wheel', 'bicycle saddle', 'bicycle handlebar', 'bicycle chainwheel', 'bicycle headlight', 
    'bird wing', 'bird tail', 'bird head', 'bird eye', 'bird beak', 'bird torso', 'bird neck', 'bird leg', 'bird foot', 
    'bottle body', 'bottle cap', 
    'bus wheel', 'bus headlight', 'bus front', 'bus side', 'bus back', 'bus roof', 'bus mirror', 'bus license plate', 'bus door', 'bus window', 
    'car wheel', 'car headlight', 'car front', 'car side', 'car back', 'car roof', 'car mirror', 'car license plate', 'car door', 'car window', 
    'cat tail', 'cat head', 'cat eye', 'cat torso', 'cat neck', 'cat leg', 'cat nose', 'cat paw', 'cat ear', 
    'cow tail', 'cow head', 'cow eye', 'cow torso', 'cow neck', 'cow leg', 'cow ear', 'cow muzzle', 'cow horn', 
    'dog tail', 'dog head', 'dog eye', 'dog torso', 'dog neck', 'dog leg', 'dog nose', 'dog paw', 'dog ear', 'dog muzzle', 
    'horse tail', 'horse head', 'horse eye', 'horse torso', 'horse neck', 'horse leg', 'horse ear', 'horse muzzle', 'horse hoof', 
    'motorbike wheel', 'motorbike saddle', 'motorbike handlebar', 'motorbike headlight', 
    'person head', 'person eye', 'person torso', 'person neck', 'person leg', 'person foot', 'person nose', 'person ear', 'person eyebrow', 'person mouth', 'person hair', 'person lower arm', 'person upper arm', 'person hand', 
    'pottedplant pot', 'pottedplant plant', 
    'sheep tail', 'sheep head', 'sheep eye', 'sheep torso', 'sheep neck', 'sheep leg', 'sheep ear', 'sheep muzzle', 'sheep horn', 
    'train headlight', 'train head', 'train front', 'train side', 'train back', 'train roof', 'train coach', 
    'tvmonitor screen'
]


# ==============================================================================
# פונקציות עזר (palette, draw_labels_on_map, Trainer, setup)
# ==============================================================================
def create_pascal_palette(num_colors=256):
    def bitget(byteval, idx):
        return (byteval & (1 << idx)) != 0

    palette = []
    for i in range(num_colors):
        r = g = b = 0
        c = i
        for j in range(8):
            r = r | (bitget(c, 0) << 7 - j)
            g = g | (bitget(c, 1) << 7 - j)
            b = b | (bitget(c, 2) << 7 - j)
            c = c >> 3
        palette += [r, g, b]
    
    while len(palette) < 768:
        palette.append(0)
        
    return palette

def draw_labels_on_map(image_map_p_mode, sem_seg_map_np, class_names_list, background_idx):
    image_map_rgb = image_map_p_mode.convert("RGB")
    draw = ImageDraw.Draw(image_map_rgb)
    
    try:
        font = ImageFont.truetype("arial.ttf", 10)
    except IOError:
        font = ImageFont.load_default()
        print("Warning: Failed to load arial.ttf. Using default font.")

    
    full_class_names = class_names_list + ["Background"]
    unique_labels = np.unique(sem_seg_map_np)
    
    for label_id in unique_labels:
        if label_id == background_idx:
            continue 

        class_name = full_class_names[label_id]
        mask = (sem_seg_map_np == label_id).astype(np.uint8)
        
        if np.sum(mask) > 100: 
            
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                M = cv2.moments(largest_contour)

                if M["m00"] != 0:
                    cX = int(M["m10"] / M["m00"])
                    cY = int(M["m01"] / M["m00"])

                    text_width = draw.textlength(class_name, font=font)
                    
                    try:
                        bbox = font.getmask(class_name).getbbox()
                        text_height = bbox[3] - bbox[1] 
                    except Exception:
                        text_height = 12 

                    
                    if cX > 0 and cY > 0 and cX + text_width < image_map_rgb.width and cY + text_height < image_map_rgb.height:
                        x_pos = cX - (text_width / 2)
                        y_pos = cY - (text_height / 2)
                        
                        draw.text((x_pos, y_pos), class_name, fill=(255, 255, 255), font=font) 

    return image_map_rgb

class Trainer:
    @classmethod
    def build_model(cls, cfg):
        """בניית המודל ישירות מהקונפיגורציה."""
        from detectron2.modeling import build_model
        return build_model(cfg)

def setup(args):
    """טעינת והגדרת הקונפיגורציה."""
    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_mask_former_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    default_setup(cfg, args)
    return cfg

# ==============================================================================
# פונקציית האינפרנס (העיקר ששונתה)
# ==============================================================================
def run_single_inference(cfg, image_path, weights_path, clipseg_threshold=0.5):
    """
    מריץ אינפרנס על תמונה אחת.
    :param cfg: אובייקט הקונפיגורציה של Detectron2.
    :param image_path: נתיב לקובץ התמונה.
    :param weights_path: נתיב לקובץ משקולות המודל.
    :param clipseg_threshold: סף לסגמנטציה.
    :return: (sem_seg_map_np, class_names)
    """
    # 1. בניית וטעינת המודל (יש לטעון מחדש עבור כל נתיב משקולות שונה)
    model = Trainer.build_model(cfg)
    DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
        weights_path, resume=False
    )
    model.eval()
    device = model.device

    # 2. הכנת נתוני המודל (שמות המחלקות)
    try:
        test_dataset_name = cfg.DATASETS.TEST[0]
        metadata = MetadataCatalog.get(test_dataset_name)
        class_texts = metadata.stuff_classes
    except AttributeError:
        # שימוש ברשימה המוגדרת מראש במקרה של כשל
        class_texts = PASCAL_PART_CLASSES

    # 3. טעינת התמונה
    image = Image.open(image_path).convert("RGB")
    original_size = (image.size[1], image.size[0]) # (H, W)

    # 4. הכנת טקסטים לבדיקה
    test_text_encoding = model.clipseg_processor.tokenizer(
        [part.replace('\'s', '') for part in class_texts], 
        return_tensors="pt", 
        padding="max_length"
    ).to(device) # **חשוב: להעביר את הטקסט ל-device**
    
    # 5. הרצת האינפרנס
    with torch.no_grad():
        logits = model.clipseg_segmentation(
            model.clipseg_model,
            [image], 
            test_text_encoding,
            device,
        )

        # 6. הגדלת קנה מידה של הלוגיטים
        # logits[:, :-1, :, :] - מניחים שהלוגיט האחרון הוא הרקע או שאינו נחוץ, משאיר רק את המחלקות.
        upscaled_logits = F.interpolate(
            logits[:, :-1, :, :],   
            size=original_size,
            mode="bilinear",
            align_corners=False
        )
        clipseg_preds = torch.sigmoid(upscaled_logits).squeeze(0) # (n_classes, H, W)
        
    # 7. עיבוד ואיחוד התוצאות עם הסף המוגדר
    
    background_logit = torch.full(
        (1, original_size[0], original_size[1]), 
        clipseg_threshold, 
        device=device
    )
    
    # חיבור הלוגיטים של המחלקות עם הלוגיט של הרקע
    preds_with_bg = torch.cat([clipseg_preds, background_logit], dim=0) # (n_classes + 1, H, W)
    
    # מציאת האינדקס של הערך המקסימלי (המחלק הנבחר)
    sem_seg_map = torch.argmax(preds_with_bg, dim=0) # (H, W)
    
    class_names_clean = [c.replace("'s", "") for c in class_texts]
    
    # הדפסת התוצאה
    print(f"Inference complete for: {image_path}")
    print(f"Threshold used: {clipseg_threshold}")
    print(f"Output shape: {sem_seg_map.shape}")
    print(f"Segmentation map class texts (including implicit background at index {len(class_names_clean)}):")
    print(class_names_clean + ["Background"])
    
    return sem_seg_map.cpu().numpy(), class_names_clean

# ==============================================================================
# פונקציה לשמירת התוצאה
# ==============================================================================
def save_segmentation_output(sem_seg_result, class_names, image_path, output_dir, threshold):
    """
    יוצר ושומר את מפת הסגמנטציה הצבעונית עם כיתוב.
    """
    
    # 1. יצירת מפת צבע בסיסית (P-mode)
    result_image_p_mode = Image.fromarray(sem_seg_result.astype(np.uint8), mode='P')
    palette = create_pascal_palette()
    result_image_p_mode.putpalette(palette)

    # 2. הוספת הכיתובים
    background_index = len(class_names) 
    final_image = draw_labels_on_map(
        result_image_p_mode, 
        sem_seg_result, 
        class_names, 
        background_index
    )

    # 3. יצירת שם קובץ פלט
    image_filename = os.path.basename(image_path)
    base_name = os.path.splitext(image_filename)[0]
    output_filename = f"{base_name}_thr{int(threshold*100)}_labeled_sem_seg.png"
    output_path = os.path.join(output_dir, output_filename)
    
    # 4. שמירה
    os.makedirs(output_dir, exist_ok=True) # לוודא שספריית הפלט קיימת
    final_image.save(output_path, format='PNG')
    
    # 🔑 הדפסת הנתיב המוחלט כדי לוודא היכן הקובץ נשמר
    print(f"Color segmentation map with labels saved to: {os.path.abspath(output_path)}")
    return output_path

# ==============================================================================
# לוגיקת הרצה ראשית (עבור שימוש ישיר מהקומנד ליין)
# ==============================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-file", default="", metavar="FILE", help="path to config file")
    parser.add_argument("--image-path", required=True, help="Path to the input image for inference.")
    parser.add_argument("--weights-path", required=True, help="Path to the model weights.")
    parser.add_argument("--threshold", type=float, default=0.001, help="Segmentation threshold for background competition.")
    parser.add_argument(
        "opts",
        help="Modify config options using the command-line",
        default=None,
        nargs=argparse.REMAINDER,
    )

    args = parser.parse_args()

    # הגדרות ברירת מחדל כמו שהיו בקוד המקורי
    # נניח שאתה מריץ עם הפרמטרים הנכונים מבחוץ (כפי שציינת בתיאור)
    # אלא אם כן אתה רוצה שזה יהיה קשיח בתוך ה-main, מומלץ להישאר עם ה-args
    # args.config_file = "configs/few_shot/clipseg_voc.yaml"
    # args.opts = ["OUTPUT_DIR", "output/inference_single_image"]
    
    # אם לא הוגדר OUTPUT_DIR ב-opts, נוסיף ברירת מחדל
    if not any("OUTPUT_DIR" in opt for opt in args.opts):
        args.opts.extend(["OUTPUT_DIR", "output/inference_single_image"])


    cfg = setup(args)
    
    # הרצת האינפרנס
    sem_seg_result, class_names = run_single_inference(
        cfg, 
        args.image_path, 
        args.weights_path, 
        clipseg_threshold=args.threshold
    )
    
    # שמירת הפלט
    save_segmentation_output(
        sem_seg_result, 
        class_names, 
        args.image_path, 
        cfg.OUTPUT_DIR, 
        args.threshold
    )