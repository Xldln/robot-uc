import os
from PIL import Image


def main(image_path):
    for folder_name in sorted(os.listdir(image_path)):
        folder_path = os.path.join(image_path, folder_name)
        if not os.path.isdir(folder_path):
            continue

        for fname in os.listdir(folder_path):
            if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
                continue

            img_path = os.path.join(folder_path, fname)
            img = Image.open(img_path).convert("RGB")
            w, h = img.size
            cutoff = int(h * 0.25)

            if cutoff > 0:
                pixels = img.load()
                for y in range(cutoff):
                    for x in range(w):
                        pixels[x, y] = (0, 0, 0)

            img.save(img_path)
            print(f"Processed: {img_path}")


if __name__ == "__main__":
    image_path = "train_data/task_pencilbag_supple/image_train"
    main(image_path)
