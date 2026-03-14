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
    # Obama images
    obama1_url = "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama.jpg"
    obama2_url = "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/obama2.jpg"
    
    # Biden image
    biden_url = "https://raw.githubusercontent.com/ageitgey/face_recognition/master/examples/biden.jpg"
    
    os.makedirs("test_images", exist_ok=True)
    
    download_image(obama1_url, "test_images/obama1.jpg")
    download_image(obama2_url, "test_images/obama2.jpg")
    download_image(biden_url, "test_images/biden.jpg")
