import argparse
import torch
import torch.nn.functional as F
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image

def get_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')

def load_image(image_path):
    try:
        img = Image.open(image_path).convert('RGB')
        return img
    except Exception as e:
        print(f"Error loading image {image_path}: {e}")
        return None

def extract_face(mtcnn, img):
    # Detect face and return cropped image tensor
    face = mtcnn(img)
    return face

def get_embedding(resnet, face_tensor):
    # Add batch dimension since resnet expects batch
    face_tensor = face_tensor.unsqueeze(0)
    # Get embedding
    embeddings = resnet(face_tensor)
    return embeddings

def compare_faces(img1_path, img2_path, threshold=0.7):
    device = get_device()
    print(f"Using device: {device}")

    # Initialize MTCNN for face detection
    mtcnn = MTCNN(keep_all=False, device=device)
    
    # Initialize InceptionResnetV1 for face recognition
    # Pre-trained on VGGFace2
    resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

    print(f"Loading images: {img1_path}, {img2_path}")
    img1 = load_image(img1_path)
    img2 = load_image(img2_path)

    if img1 is None or img2 is None:
        return

    print("Detecting faces...")
    face1 = extract_face(mtcnn, img1)
    face2 = extract_face(mtcnn, img2)

    if face1 is None:
        print(f"No face detected in {img1_path}")
        return
    if face2 is None:
        print(f"No face detected in {img2_path}")
        return

    print("Calculating embeddings...")
    with torch.no_grad():
        emb1 = get_embedding(resnet, face1.to(device))
        emb2 = get_embedding(resnet, face2.to(device))

    # Calculate Cosine Similarity
    similarity = F.cosine_similarity(emb1, emb2).item()
    print(f"\n--- Similarity Score: {similarity:.4f} ---")
    
    is_same_person = similarity >= threshold
    
    if is_same_person:
        print(f"Result: Same Person (Threshold: {threshold})")
    else:
        print(f"Result: Different People (Threshold: {threshold})")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test face recognition between two images")
    parser.add_argument('--img1', type=str, required=True, help="Path to the first image")
    parser.add_argument('--img2', type=str, required=True, help="Path to the second image")
    parser.add_argument('--threshold', type=float, default=0.7, help="Similarity threshold (default: 0.7)")

    args = parser.parse_args()

    compare_faces(args.img1, args.img2, args.threshold)
