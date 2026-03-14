import argparse
import urllib.request
import os

try:
    from ultralytics import YOLO
except ImportError:
    print("Error: ultralytics package not found. Please install it using 'pip install ultralytics'")
    exit(1)

def main():
    parser = argparse.ArgumentParser(description="Test lightweight pose estimation model (YOLO11n-pose)")
    parser.add_argument("--image", type=str, default="", help="Path to input image. If not provided, a default image will be used.")
    args = parser.parse_args()

    image_path = args.image

    if not image_path:
        print("No image provided. Downloading a default image...")
        default_url = "https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/assets/bus.jpg"
        image_path = "default_pose_image.jpg"
        if not os.path.exists(image_path):
            print(f"Downloading from {default_url}...")
            try:
                urllib.request.urlretrieve(default_url, image_path)
                print(f"Downloaded default image to {image_path}")
            except Exception as e:
                print(f"Failed to download image: {e}")
                return
        else:
            print(f"Using existing default image: {image_path}")
    
    if not os.path.exists(image_path):
        print(f"Error: Image not found at {image_path}")
        return

    print("Loading lightweight YOLO11n-pose model (yolo11n-pose.pt)...")
    # Load the model. It will automatically download the weights if not found locally.
    model = YOLO("yolo11n-pose.pt")

    print(f"Running pose estimation on {image_path}...")
    # Run inference
    results = model(image_path)

    # Process and save results
    if len(results) > 0:
        result = results[0]
        output_path = "output_pose_estimation.jpg"
        # Save the drawn image 
        result.save(filename=output_path)
        print(f"Success! Visualization saved to {output_path}")
    else:
        print("No results found.")

if __name__ == "__main__":
    main()
