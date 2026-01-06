import argparse
import os
import sys
import logging
import torch
import numpy as np
from PIL import Image
from detectron2.config import get_cfg
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import MetadataCatalog
from detectron2.projects.deeplab import add_deeplab_config
from detectron2.utils.logger import setup_logger

# ייבוא פונקציות הקונפיגורציה מהקוד הקיים שלך
# יש לוודא שהנתיבים האלה נגישים:
from baselines import add_mask_former_config 
from train_net import setup as original_setup # שימוש בפונקציית ה-setup הקיימת
from baselines.clipseg import CLIPSeg # ייבוא ישיר של המודל שלך

# קונפיגורציית לוגר
logger = logging.getLogger("detectron2")
logger.setLevel(logging.INFO)

# --- פונקציית עזר להמרת טנסור למסכה ---
def save_semantic_mask(sem_seg_preds, output_path, ignore_label=255):
    """
    ממיר טנסור סגמנטציה סמנטית (אינדקסים) לתמונה ושומר אותה.
    הערה: קווי הגבול של המסכה יהיו אקראיים, שכן זהו לא Visualizer מלא.
    """
    # sem_seg_preds הוא טנסור (H, W) של אינדקסים
    if isinstance(sem_seg_preds, torch.Tensor):
        sem_seg_preds = sem_seg_preds.cpu().numpy()
        
    # החלפת ערך ה-ignore label בצבע הרקע (0) או ערך אחר לצורך הדמיה
    sem_seg_preds[sem_seg_preds == ignore_label] = 0
    
    # שינוי סוג הנתונים ל-uint8 ליצירת תמונה
    mask_image = Image.fromarray(sem_seg_preds.astype(np.uint8))
    
    # שימוש במפת צבעים (Palette) אם יש צורך ביותר מ-255 מחלקות
    # לטובת הדוגמה נשמור כ-Grayscale (מחלקות 0..N)
    
    # נשמור בנתיב המבוקש
    mask_image.save(output_path)
    logger.info(f"Semantic segmentation mask saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Inference script for CLIPSeg model on a single image.")
    parser.add_argument("--config-file", required=True, metavar="FILE", help="path to config file")
    parser.add_argument("--image-path", required=True, help="Path to the input image for inference.")
    parser.add_argument("--weights", required=True, help="Path to the model weights (.pth file).")
    parser.add_argument("--output-dir", default="output/inference_single_image", help="Directory to save the results.")
    parser.add_argument(
        "opts",
        help="Modify config options using the command-line",
        default=None,
        nargs=argparse.REMAINDER,
    )
    args = parser.parse_args()
    
    os.makedirs(args.output_dir, exist_ok=True)
    setup_logger(output=args.output_dir, name="mask_former") # הגדרת לוגר עבור המודול

    logger.info("Arguments: " + str(args))
    
    # 1. טעינת הקונפיגורציה
    cfg = get_cfg()
    add_deeplab_config(cfg) # נדרש ל-poly LR, כנראה לא קריטי ל-Inference
    add_mask_former_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    # דריסת משקלים ו-OUTPUT_DIR מהארגומנטים
    cfg.MODEL.WEIGHTS = args.weights
    cfg.OUTPUT_DIR = args.output_dir
    cfg.freeze()

    # 2. בניית המודל וטעינת המשקלים
    # --- התיקון מתחיל כאן ---
    # CLIPSeg.from_config מחזיר מילון עם הארגומנטים לבנאי, לא את המודל עצמו.
    model_config_dict = CLIPSeg.from_config(cfg)
    model = CLIPSeg(**model_config_dict) # יצירת אובייקט המודל באמצעות פריסת המילון
    
    model.to(model.device) # העברת המודל ל-GPU או CPU כפי שמוגדר בתוך CLIPSeg
    # --- התיקון מסתיים כאן ---
    
    logger.info(f"Loading weights from: {cfg.MODEL.WEIGHTS}")
    DetectionCheckpointer(model).load(cfg.MODEL.WEIGHTS)
    model.eval()

    # 3. הכנת הקלט: יצירת batched_inputs מדומה
    # ה-inference של CLIPSeg (ב-baselines/clipseg.py) מצפה ל:
    # [{ "file_name": <path>, "sem_seg": <tensor> }]
    
    # חשוב: אנו משתמשים ב-"file_name" כי ה-CLIPSeg.inference שלך משתמש ב-Image.open(file_name)
    # במצב רגיל של Detectron2, הקלט הוא tensor "image", אך אנו עוקפים זאת כאן.
    
    # ניצור טנסור sem_seg מדומה כדי למנוע קריסה בשורות:
    # sem_seg_tensor = batched_inputs[0]["sem_seg"] 
    # זה קריטי אם לא ביצעת את תיקון "שלב 2" שהצעתי קודם!
    
    # אם לא תיקנת את CLIPSeg.inference, הפתרון היחיד הוא לתת tensor דמה:
    dummy_sem_seg = torch.zeros((100, 100), dtype=torch.long) + MetadataCatalog.get(cfg.DATASETS.TEST[0]).ignore_label
    
    batched_inputs = [
        {
            "file_name": args.image_path,
            "sem_seg": dummy_sem_seg, 
        }
    ]
    
    # 4. הרצת Inference
    logger.info(f"Starting inference on {args.image_path}")
    with torch.no_grad():
        # הקריאה הזו מחזירה רשימה של Dict: [{"sem_seg": preds (n_classes, H, W)}]
        results = model(batched_inputs) 
    
    # 5. עיבוד התוצאה
    if not results or "sem_seg" not in results[0]:
        logger.error("Inference failed: Model did not return expected segmentation mask.")
        return

    # הטנסור sem_seg_logits הוא בגודל (n_classes, H, W), והוא כולל את ציון הרקע
    sem_seg_logits = results[0]["sem_seg"] 
    
    # המרת ה-logits למסכת אינדקסים סמנטיים (argmax)
    # נשתמש ב-argmax כדי למצוא את המחלקה בעלת הציון הגבוה ביותר לכל פיקסל
    # (ה-argmax מתבצע על ציר המחלקות)
    sem_seg_preds = torch.argmax(sem_seg_logits, dim=0) # (H, W)

    # 6. שמירת המסכה
    output_filename = os.path.basename(args.image_path).replace('.', '_mask.')
    output_path = os.path.join(args.output_dir, output_filename)
    
    # משיגים את ערך ה-ignore_label מה-Metadata
    ignore_label = MetadataCatalog.get(cfg.DATASETS.TEST[0]).ignore_label
    
    save_semantic_mask(sem_seg_preds, output_path, ignore_label)
    
    # (אופציונלי) ניתן להציג את תוצאות המחלקות שזוהו
    part_class_names = MetadataCatalog.get(cfg.DATASETS.TEST[0]).stuff_classes
    detected_classes = torch.unique(sem_seg_preds)
    detected_classes = detected_classes[detected_classes != ignore_label]
    
    detected_part_names = [part_class_names[i] for i in detected_classes.cpu().numpy() if i < len(part_class_names)]
    print("detected_part_names")
    print(detected_part_names)
    logger.info(f"Successfully detected parts: {detected_part_names}")


if __name__ == "__main__":
    main()
