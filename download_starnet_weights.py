import urllib.request
import zipfile
import os
from pathlib import Path
import sys

def progress_hook(count, block_size, total_size):
    percent = int(count * block_size * 100 / total_size)
    sys.stdout.write(f"\rDownloading... {percent}%")
    sys.stdout.flush()

def download_weights():
    # URL found in nekitmm/starnet README ("Update 2" or original)
    # Using original as it's more standard, or Update 2 if better.
    # README has: [here](https://www.dropbox.com/s/lcgn5gvnxpo27s5/starnet_weights2.zip?dl=0) for Update 2
    # And [LINK](https://www.dropbox.com/s/atcs42ox4n99w96/starnet_weights.zip?dl=0) for original.
    
    # starnet_v1_TF2.py expects 'starnet_weights_G_RGB.h5'. 
    # Usually 'starnet_weights.zip' contains this.
    # Update: The original link gave .ckpt files. The code wants .h5.
    # Trying the 'Update' link from README.
    url = "https://www.dropbox.com/s/lcgn5gvnxpo27s5/starnet_weights2.zip?dl=1" # dl=1 forces download
    
    filename = "starnet_weights.zip"
    
    if Path("starnet_weights_G_RGB.h5").exists():
        print("Weights already exist. Skipping download.")
        return

    print(f"Downloading StarNet weights from {url}...")
    try:
        urllib.request.urlretrieve(url, filename, reporthook=progress_hook)
        print("\nDownload complete. Extracting...")
        
        with zipfile.ZipFile(filename, 'r') as zip_ref:
            zip_ref.extractall(".")
            
        print("Extraction complete.")
        
        # Cleanup
        os.remove(filename)
        
    except Exception as e:
        print(f"\nError downloading weights: {e}")
        print("Please download manually from: " + url)
        print("And unzip it in this folder.")

if __name__ == "__main__":
    download_weights()
