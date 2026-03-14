import requests
import os

def download_image(url, filename):
    print(f"Downloading {filename}...")
    try:
        response = requests.get(url, headers={'User-Agent': 'Mozilla/5.0'}, timeout=10)
        response.raise_for_status()
        with open(filename, 'wb') as f:
            f.write(response.content)
        print(f"Successfully downloaded {filename}")
        return True
    except Exception as e:
        print(f"Failed to download {url}: {e}")
        return False

if __name__ == '__main__':
    # A sample image with Korean text
    # Using a reliable image from a different source
    korean_img_url = "https://raw.githubusercontent.com/JaidedAI/EasyOCR/master/examples/korean.png"
    
    os.makedirs("test_images", exist_ok=True)
    
    download_image(korean_img_url, "test_images/korean_sample.png")
