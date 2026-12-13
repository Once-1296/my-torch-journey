from PIL import Image
from rembg import remove
import io

from config import RAW_DIR, PROCESSED_DIR, CLASSES, IMAGE_SIZE

def make_clean_pixel_art(image_path, save_path):
    # 1. Read the image and strip the background
    with open(image_path, 'rb') as i:
        input_data = i.read()
    
    # rembg removes the background and makes it transparent
    subject_only = remove(input_data)
    img = Image.open(io.BytesIO(subject_only)).convert("RGBA")
    
    # 2. Paste the flower onto a solid black background
    # (Black is great because it becomes pure 0s in PyTorch tensors)
    background = Image.new("RGBA", img.size, (0, 0, 0, 255))
    img = Image.alpha_composite(background, img).convert("RGB")
    
    # 3. Crop to a perfect square (center crop)
    width, height = img.size
    min_dim = min(width, height)
    left = (width - min_dim) / 2
    top = (height - min_dim) / 2
    img = img.crop((left, top, left + min_dim, top + min_dim))
    
    # 4. Shrink to IMAGE_SIZE using NEAREST (keeps the chunky pixel look)
    img_small = img.resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.NEAREST)
    
    # 5. Quantize to 16 colors to get that retro vibe
    img_pixel = img_small.quantize(colors=16).convert("RGB")
    
    img_pixel.save(save_path)


def main():
    for class_name in CLASSES:
        raw_dir = RAW_DIR / class_name
        processed_dir = PROCESSED_DIR / class_name
        processed_dir.mkdir(parents=True, exist_ok=True)

        files = sorted(raw_dir.glob("*.jpg"))
        for n, img_file in enumerate(files, 1):
            save_path = processed_dir / (img_file.stem + ".png")
            if save_path.exists():  # resumable: skip already processed images
                continue
            make_clean_pixel_art(img_file, save_path)
            if n % 100 == 0:
                print(f"{class_name}: {n}/{len(files)}")


if __name__ == "__main__":
    main()
