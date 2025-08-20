import cv2
import numpy as np
import os

def preprocess_image(image_path, target_size=(128, 128)):
    """Universal preprocessing for both training and prediction"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        print(f"Failed to load: {image_path}")
        return None
    
    # Noise reduction and thresholding
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = cv2.adaptiveThreshold(img, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                cv2.THRESH_BINARY_INV, 11, 2)
    
    # Resize and normalize
    img = cv2.resize(img, target_size)
    return img / 255.0  # Normalize to [0,1]

def process_dataset():
    """Batch process all raw images"""
    conditions = ['parkinsons', 'dysgraphia']
    categories = ['healthy', 'affected']
    
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    RAW_DATA_DIR = os.path.join(BASE_DIR, '..', 'data', 'raw')
    PROCESSED_DATA_DIR = os.path.join(BASE_DIR, '..', 'data', 'processed')

    for condition in conditions:
        print(f"\n Processing condition: {condition}")
        
        for category in categories:
            input_dir = os.path.join(RAW_DATA_DIR, condition, category)
            output_dir = os.path.join(PROCESSED_DATA_DIR, condition, category)
            
            if not os.path.exists(input_dir):
                print(f" Input directory does not exist: {input_dir}")
                continue
            
            os.makedirs(output_dir, exist_ok=True)
            file_list = os.listdir(input_dir)
            print(f" Found {len(file_list)} files in {input_dir}")
            
            count = 0
            for filename in file_list:
                if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img_path = os.path.join(input_dir, filename)
                    processed = preprocess_image(img_path)
                    
                    if processed is not None:
                        save_path = os.path.join(output_dir, filename)
                        cv2.imwrite(save_path, (processed * 255).astype(np.uint8))
                        print(f" Saved: {save_path}")
                        count += 1
            print(f" Done: {count} images processed for {condition}/{category}")

if __name__ == "__main__":
    process_dataset()