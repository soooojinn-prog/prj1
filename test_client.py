import requests
import json
import os
import urllib.request
from PIL import Image

def ensure_test_images():
    images = ["test_image.jpg", "test_face1.jpg", "test_face2.jpg"]
    # For a simple mock we just create dummy colored images if they don't exist
    for img in images:
        if not os.path.exists(img):
            im = Image.new("RGB", (300, 300), color=(73, 109, 137))
            im.save(img)
            print(f"Created dummy image {img}")
    return images

def test_endpoints():
    base_url = "http://127.0.0.1:8000/api"
    ensure_test_images()

    print("-------------------------------------------------")
    print("1. Testing Check CUDA Endpoint")
    r1 = requests.get(f"{base_url}/check_cuda")
    print("Status:", r1.status_code)
    try:
        print("Response:", json.dumps(r1.json(), indent=2))
    except:
         print(r1.text)
    
    print("\n-------------------------------------------------")
    print("2. Testing Object Detection Endpoint")
    with open("test_image.jpg", "rb") as f:
        r2 = requests.post(f"{base_url}/detect", files={"file": f})
    print("Status:", r2.status_code)
    try:
         print("Response:", json.dumps(r2.json(), indent=2))
    except:
         print(r2.text)

    print("\n-------------------------------------------------")
    print("3. Testing Face Recognition Endpoint")
    with open("test_face1.jpg", "rb") as f1, open("test_face2.jpg", "rb") as f2:
        r3 = requests.post(f"{base_url}/recognize_face", 
                           files={"file1": f1, "file2": f2},
                           data={"threshold": 0.7})
    print("Status:", r3.status_code)
    try:
         print("Response:", json.dumps(r3.json(), indent=2))
    except:
         print(r3.text)

    print("\n-------------------------------------------------")
    print("4. Testing OCR Endpoint")
    with open("test_image.jpg", "rb") as f:
        r4 = requests.post(f"{base_url}/ocr", files={"file": f})
    print("Status:", r4.status_code)
    try:
         print("Response:", json.dumps(r4.json(), indent=2))
    except:
         print(r4.text)

    print("\n-------------------------------------------------")
    print("5. Testing Pose Estimation Endpoint")
    with open("test_image.jpg", "rb") as f:
        r5 = requests.post(f"{base_url}/estimate_pose", files={"file": f})
    print("Status:", r5.status_code)
    try:
         print("Response:", json.dumps(r5.json(), indent=2))
    except:
         print(r5.text)

    print("\n-------------------------------------------------")
    print("6. Testing Image Classification Endpoint")
    with open("test_image.jpg", "rb") as f:
        r6 = requests.post(f"{base_url}/classify", files={"file": f})
    print("Status:", r6.status_code)
    try:
         print("Response:", json.dumps(r6.json(), indent=2))
    except:
         print(r6.text)

if __name__ == "__main__":
    print("Testing API Server Endpoints...")
    test_endpoints()
