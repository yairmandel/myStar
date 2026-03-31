import cv2
import numpy as np
import tensorflow as tf
from pathlib import Path
from starnet_model import StarNet

# Global model cache to avoid reloading heavy weights
_STARNET_MODEL = None

def get_starnet_model():
    global _STARNET_MODEL
    if _STARNET_MODEL is None:
        print("Initializing StarNet model...")
        # Window size 256 is usually faster/less memory intensive than 512 for inference
        model = StarNet(mode='RGB', window_size=256, stride=128)
        
        # We need to construct the model network
        model.G = model._generator(m=64)
        
        weights_path = Path("weights_G_RGB.h5")
        if not weights_path.exists():
            raise FileNotFoundError("StarNet weights not found. Please run download_starnet_weights.py or download manually.")
            
        print(f"Loading weights from {weights_path}...")
        try:
            model.G.load_weights(str(weights_path))
        except Exception as e:
            print(f"Failed to load weights: {e}")
            raise
            
        _STARNET_MODEL = model
    return _STARNET_MODEL

def predict_starnet(model, image):
    """
    Runs the StarNet generator on the image to get the starless version.
    Adapted from StarNet.transform to work in-memory.
    """
    # Preprocess: normalize to 0-1 and float32
    img_float = image.astype(np.float32) / 255.0
    
    # Pad to match window/stride
    h, w, c = img_float.shape
    window_size = model.window_size
    stride = model.stride
    
    # Calculate padding
    pad_h = (stride - (h % stride)) % stride
    pad_w = (stride - (w % stride)) % stride
    
    # We might need extra padding to fit window size at edges
    # Simple tiling strategy:
    # (Simplified for brevity: standard Starnet tiling is complex, we will implement a basic sliding window)
    
    # Let's use the author's tiling logic logic roughly
    # But for simplicity in this "agent" context, resizing to nearest multiple might be safer if image is large
    # Or just pad:
    
    img_padded = np.pad(img_float, ((0, pad_h), (0, pad_w), (0, 0)), mode='reflect')
    ph, pw, _ = img_padded.shape
    
    output = np.zeros_like(img_padded)
    input_batch = []
    coords = []
    
    # Sliding window
    for y in range(0, ph - window_size + 1, stride):
        for x in range(0, pw - window_size + 1, stride):
            patch = img_padded[y:y+window_size, x:x+window_size, :]
            input_batch.append(patch)
            coords.append((y, x))
            
    # Batch prediction
    if not input_batch:
        # Image smaller than window?
        return np.zeros_like(image)
        
    input_batch = np.array(input_batch)
    # Predict in chunks to save GPU/CPU RAM
    batch_size = 4
    results = []
    for i in range(0, len(input_batch), batch_size):
        batch = input_batch[i:i+batch_size]
        # StarNet expects -1 to 1 input?
        # In train(): x = x * 2 - 1. Yes.
        res = model.G(batch * 2 - 1)
        # Output is -1 to 1?
        # Generator top layer: output = input - rectified.
        # It seems it returns 0-1 if input is 0-1?
        # Let's look at train loop: target is 0-1.
        # But wait, lines 364 in starnet_v1_TF2_local.py:
        # tile = (self.G(tile)[0] + 1) / 2
        # So G outputs -1 to 1.
        results.append((res.numpy() + 1) / 2)
        
    results = np.concatenate(results)
    
    # Stitch back
    # Simple stitch (overwrite) - StarNet implementation does advanced blending but this is a start
    mask_count = np.zeros_like(output)
    
    for (y, x), patch in zip(coords, results):
        # We should use only the center part to avoid edge artifacts if possible
        # But regular stitching is okay for Star detection (we care about stars, not perfect background)
        output[y:y+window_size, x:x+window_size] += patch
        mask_count[y:y+window_size, x:x+window_size] += 1
        
    # Average overlaps
    mask_count[mask_count == 0] = 1
    output /= mask_count
    
    # Crop back to original size
    starless = output[:h, :w, :]
    return starless

def find_stars_starnet(image_path):
    print("Running StarNet classification...")
    model = get_starnet_model()
    
    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # 1. Get Starless Image
    starless = predict_starnet(model, img)
    
    # 2. Get Matches (Star Mask) = Original - Starless
    # Ensure types match
    original_norm = img.astype(np.float32) / 255.0
    star_mask = original_norm - starless
    
    # Clip negative values
    star_mask = np.clip(star_mask, 0, 1)
    
    # Convert to grayscale for detection
    star_mask_gray = np.mean(star_mask, axis=2)
    
    # 3. Detect Stars in the Mask
    # Thresholding: Real stars will be bright in the mask
    # This removes the nebula/background effectively
    threshold = 0.1 # Adjust based on sensitivity
    _, binary_map = cv2.threshold(star_mask_gray, threshold, 1.0, cv2.THRESH_BINARY)
    binary_map = (binary_map * 255).astype(np.uint8)
    
    # Find centroids
    contours, _ = cv2.findContours(binary_map, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    star_coords = []
    result_img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR) # Back to BGR for opencv saving
    
    for cnt in contours:
        M = cv2.moments(cnt)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            star_coords.append((cX, cY))
            
            # Draw blue circle for StarNet
            cv2.circle(result_img, (cX, cY), 8, (255, 0, 0), 1)
            
    print(f"StarNet Detected {len(star_coords)} stars.")
    return result_img, star_coords
