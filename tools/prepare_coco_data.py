import os
import cv2
import json
import datetime
from sklearn.model_selection import train_test_split

def create_coco_annotations(data_path, train_ratio=0.9):
    images_path = os.path.join(data_path, "images")
    masks_path = os.path.join(data_path, "masks")
    output_path = os.path.join(data_path, "annotations")

    if not os.path.exists(output_path):
        os.makedirs(output_path)

    info_block = {
        "year": datetime.date.today().year, "version": "1.0",
        "description": "Polyp Detection Dataset (COCO format)",
        "contributor": "Your Project Team", "url": "No URL",
        "date_created": datetime.datetime.utcnow().isoformat(' ')
    }
    category_info = {"supercategory": "polyp", "id": 1, "name": "polyp"}
    all_image_files = sorted([f for f in os.listdir(images_path) if f.endswith(".png")])
    train_files, val_files = train_test_split(all_image_files, train_size=train_ratio, random_state=42)

    for split_name, file_list in [("train", train_files), ("val", val_files)]:
        coco_output = {
            "info": info_block, "licenses": [], "images": [],
            "annotations": [], "categories": [category_info]
        }
        image_id_counter = 1
        annotation_id_counter = 1

        for image_filename in file_list:
            base_name = os.path.splitext(image_filename)[0]
            mask_filepath = os.path.join(masks_path, f"{base_name}.tif")
            if not os.path.exists(mask_filepath): continue

            mask = cv2.imread(mask_filepath, cv2.IMREAD_GRAYSCALE)
            if mask is None: continue
            
            height, width = mask.shape
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours: continue
            
            # --- THIS IS THE CORRECTED LINE ---
            # Now the JSON will store "images/1.png" instead of just "1.png"
            image_info = {
                "id": image_id_counter,
                "file_name": os.path.join("..", "images", image_filename),
                "height": height, "width": width,
            }
            coco_output["images"].append(image_info)
            
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                annotation_info = {
                    "id": annotation_id_counter, "image_id": image_id_counter,
                    "category_id": 1, "bbox": [float(x), float(y), float(w), float(h)],
                    "area": float(w * h), "iscrowd": 0, "segmentation": [],
                }
                coco_output["annotations"].append(annotation_info)
                annotation_id_counter += 1
            image_id_counter += 1

        output_json_path = os.path.join(output_path, f"{split_name}_annotations.json")
        with open(output_json_path, "w") as f:
            json.dump(coco_output, f, indent=4)
        print(f"Successfully created {split_name} annotation file at: {output_json_path}")

if __name__ == "__main__":
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(project_root, "data")
    create_coco_annotations(data_dir)