import argparse
import os
# ייבוא הפונקציות הנדרשות מקובץ single_inference.py
from single_inference1 import setup, run_single_inference, save_segmentation_output 
# ניתן לייבא גם את PASCAL_PART_CLASSES אם תרצה להשתמש בה מחוץ לפונקציות

def main_run(image_path_to_process, config_path, weights_path, output_folder, threshold=0.001):
    """
    פונקציה ראשית שמריצה את האינפרנס ושומרת את הפלט באופן מודולרי.
    """
    
    # 1. הגדרת הארגומנטים עבור setup()
    class MockArgs:
        def __init__(self, config_file, opts):
            self.config_file = config_file
            self.opts = opts
            
    # הגדרת אובייקט ארגומנטים מדומה 
    mock_args = MockArgs(
        config_file=config_path, 
        opts=["OUTPUT_DIR", output_folder] 
    )

    # 2. טעינת הקונפיגורציה
    cfg = setup(mock_args)
    
    # 3. הרצת האינפרנס
    # כאן אתה מקבל את המפה ואת שמות המחלקות
    sem_seg_map, class_names = run_single_inference(
        cfg, 
        image_path_to_process, 
        weights_path, 
        clipseg_threshold=threshold
    )
    
    print("-" * 30)
    print(f"Segmentation Map (numpy array) shape: {sem_seg_map.shape}")
    print(f"Number of classes (excluding background): {len(class_names)}")
    print("-" * 30)
    
    # 4. שמירת תמונת הפלט
    output_path = save_segmentation_output(
        sem_seg_map, 
        class_names, 
        image_path_to_process, 
        cfg.OUTPUT_DIR, 
        threshold
    )
    
    print(f"Final output saved to: {output_path}")
    
    return sem_seg_map, class_names

if __name__ == "__main__":
    # הפרמטרים שהיו בשימוש בדוגמה שלך:
    CONFIG_FILE = "configs/few_shot/clipseg_voc.yaml"
    IMAGE_PATH = "datasets/PascalPart116/images/test/2008_003577.jpg"
    WEIGHTS_PATH = "weigths/Pascal-Part-116/clipseg_ft_VA_L_F_D_voc.pth"
    OUTPUT_DIR = "output/inference_single_image"
    THRESHOLD = 0.001

    sem_map, classes = main_run(
        image_path_to_process=IMAGE_PATH,
        config_path=CONFIG_FILE,
        weights_path=WEIGHTS_PATH,
        output_folder=OUTPUT_DIR,
        threshold=THRESHOLD
    )
    print(classes)
    
    # כעת ניתן להשתמש ב-sem_map (מערך numpy) וב-classes (רשימת מחרוזות) לכל צורך אחר.
    # לדוגמה, שמירה בפורמט שונה, עיבוד נוסף וכו'.