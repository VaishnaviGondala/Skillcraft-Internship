import os
import shutil

# Paths
RAW_DATASET_PATH = "archive/leapGestRecog"
PROCESSED_PATH = "processed_dataset"

# Folder name to class name mapping
class_map = {
    "01_palm": "palm",
    "02_i": "i",
    "03_fist": "fist",
    "04_fist_moved": "fist_moved",
    "05_thumb": "thumb",
    "06_index": "index",
    "07_ok": "ok",
    "08_palm_moved": "palm_moved",
    "09_c": "c",
    "10_down": "down"
}

# Step 1: Create class folders in processed_dataset
for gesture_name in class_map.values():
    os.makedirs(os.path.join(PROCESSED_PATH, gesture_name), exist_ok=True)

# Step 2: Copy images from raw folders to processed folders
for user_folder in os.listdir(RAW_DATASET_PATH):
    user_path = os.path.join(RAW_DATASET_PATH, user_folder)

    if os.path.isdir(user_path):
        for gesture_folder in os.listdir(user_path):
            gesture_path = os.path.join(user_path, gesture_folder)
            label = class_map.get(gesture_folder)

            if label:
                for image_file in os.listdir(gesture_path):
                    src = os.path.join(gesture_path, image_file)
                    dst = os.path.join(PROCESSED_PATH, label, f"{user_folder}_{image_file}")
                    shutil.copyfile(src, dst)

print("✅ Dataset successfully processed and organized into class folders.")
