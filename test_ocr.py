import argparse
import easyocr
import cv2
import numpy as np
from PIL import ImageFont, ImageDraw, Image

def draw_boxes_and_text(image_path, results, output_path):
    # Load image using OpenCV
    img = cv2.imread(image_path)
    
    # Convert OpenCV BGR format to RGB for Pillow
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Convert to Pillow Image for robust text drawing (especially for fonts like Korean)
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    
    # Try to load Malgun Gothic font (Windows default Korean font)
    # Fallback to default if not found (might cause text rendering issues for Hangul)
    try:
        font_size = 20
        font = ImageFont.truetype("malgun.ttf", font_size)
    except IOError:
        print("Warning: malgun.ttf not found. Korean characters may not render properly.")
        font = ImageFont.load_default()

    for (bbox, text, prob) in results:
        # EasyOCR returns bbox as a list of 4 points: [top-left, top-right, bottom-right, bottom-left]
        (tl, tr, br, bl) = bbox
        
        # Convert coordinates to integers
        tl = (int(tl[0]), int(tl[1]))
        br = (int(br[0]), int(br[1]))
        
        # Draw bounding box (using OpenCV on the original image or PIL ImageDraw)
        # Here we draw on PIL Image
        draw.rectangle([tl, br], outline="green", width=2)
        
        # Determine text position (slightly above the top-left corner)
        text_position = (tl[0], tl[1] - 25 if tl[1] - 25 > 0 else tl[1])
        
        # Draw the text with probability
        display_text = f"{text} ({prob:.2f})"
        
        # Use a background rectangle for text readability
        try:
            # For newer Pillow versions
            bbox_text = draw.textbbox(text_position, display_text, font=font)
        except AttributeError:
            # Fallback for older Pillow
             text_width, text_height = draw.textsize(display_text, font=font)
             bbox_text = (text_position[0], text_position[1], text_position[0] + text_width, text_position[1] + text_height)
             
        draw.rectangle(bbox_text, fill="black")
        draw.text(text_position, display_text, font=font, fill="yellow")

    # Convert back to BGR for OpenCV saving
    result_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    
    # Save image
    cv2.imwrite(output_path, result_img)
    print(f"Result image saved to: {output_path}")


def main(image_path, output_path):
    print(f"Initializing EasyOCR reader (Languages: Korean, English)...")
    # Initialize the reader. It will automatically download models if not present.
    # gpu=True will use CUDA if available
    reader = easyocr.Reader(['ko', 'en'], gpu=True)
    
    print(f"Reading text from: {image_path}")
    # Read text from image
    results = reader.readtext(image_path)
    
    if not results:
         print("No text found in the image.")
         return
         
    print("\n--- OCR Results ---")
    for (bbox, text, prob) in results:
        print(f"Detected: '{text}' (Confidence: {prob:.4f})")
        
    print(f"\nVisualizing results and saving to {output_path}...")
    draw_boxes_and_text(image_path, results, output_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test OCR using EasyOCR (Korean/English)")
    parser.add_argument('--img', type=str, required=True, help="Path to the input image")
    parser.add_argument('--out', type=str, default='ocr_result.jpg', help="Path to save the output visualization image (default: ocr_result.jpg)")
    
    args = parser.parse_args()
    
    main(args.img, args.out)
