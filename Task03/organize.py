import os
import shutil

# Paths
# Change the base path to point to the inner 'train' folder
base_path = "train/train" 
cat_folder = os.path.join("train", "cats")
dog_folder = os.path.join("train", "dogs")

# Create destination folders if they don't exist
try:
    os.makedirs(cat_folder, exist_ok=True)
    os.makedirs(dog_folder, exist_ok=True)
    print("Destination folders 'cats' and 'dogs' are ready.")
except OSError as e:
    print(f"Error creating directories: {e}")
    exit()

# Separate the files
print(f"Starting to separate files from: {base_path}")
moved_count = 0
try:
    for filename in os.listdir(base_path):
        src_path = os.path.join(base_path, filename)

        # Check if the item is a file before trying to move it
        if os.path.isfile(src_path):
            if "cat" in filename.lower():
                dest_path = os.path.join(cat_folder, filename)
                shutil.move(src_path, dest_path)
                moved_count += 1
                print(f"Moved {filename} to {cat_folder}")
            elif "dog" in filename.lower():
                dest_path = os.path.join(dog_folder, filename)
                shutil.move(src_path, dest_path)
                moved_count += 1
                print(f"Moved {filename} to {dog_folder}")
        else:
            print(f"Skipping directory: {filename}")

except Exception as e:
    print(f"\nAn error occurred during file movement: {e}")

print(f"\nSeparation process complete. Total files moved: {moved_count} ✅")