from contextlib import asynccontextmanager
import io
import torch
import torchvision
import torchvision.transforms as T
import torch.nn.functional as F
import base64
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse
from fastapi.templating import Jinja2Templates
from PIL import Image, ImageDraw, ImageFont

# ---------------------------------------------------------
# 모델 전역 변수 초기화
# ---------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# 1. Object Detection (SSDLite-MobileNetV3)
detection_model = None
DETECT_CONFIDENCE_THRESHOLD = 0.5
COCO_CLASSES = [
    "__background__", "person", "bicycle", "car", "motorcycle", "airplane", "bus",
    "train", "truck", "boat", "traffic light", "fire hydrant", "N/A", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "N/A", "backpack", "umbrella", "N/A",
    "N/A", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
    "surfboard", "tennis racket", "bottle", "N/A", "wine glass", "cup", "fork",
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
    "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "N/A", "dining table", "N/A", "N/A", "toilet", "N/A",
    "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
    "oven", "toaster", "sink", "refrigerator", "N/A", "book", "clock", "vase",
    "scissors", "teddy bear", "hair drier", "toothbrush",
]

# 2. Face Recognition
mtcnn = None
resnet = None

# 3. OCR (EasyOCR)
ocr_reader = None

# 4. Pose Estimation (YOLO11n-pose)
pose_model = None

# 5. Image Classification (MobileNetV2)
classification_model = None
classification_weights = None
imagenet_labels = None

def load_imagenet_labels():
    try:
        import urllib.request
        import json
        url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
        response = urllib.request.urlopen(url, timeout=5)
        return json.loads(response.read().decode())
    except Exception:
        return None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global detection_model, mtcnn, resnet, ocr_reader, pose_model, classification_model, classification_weights, imagenet_labels
    print("Loading models into VRAM... (This might take a while)")

    # 1. Detection
    try:
        from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
        weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        detection_model = ssdlite320_mobilenet_v3_large(weights=weights).to(device)
        detection_model.eval()
        print("  - Detection model loaded.")
    except Exception as e:
        print(f"Error loading detection model: {e}")

    # 2. Face Recognition
    try:
        from facenet_pytorch import MTCNN, InceptionResnetV1
        mtcnn = MTCNN(keep_all=False, device=device)
        resnet = InceptionResnetV1(pretrained='vggface2').eval().to(device)
        print("  - Face Recognition models loaded.")
    except Exception as e:
        print(f"Error loading face recognition model: {e}")

    # 3. OCR
    try:
        import easyocr
        # gpu=True if device has cuda
        ocr_reader = easyocr.Reader(['ko', 'en'], gpu=(device.type == 'cuda'))
        print("  - OCR model loaded.")
    except Exception as e:
         print(f"Error loading OCR model: {e}")

    # 4. Pose Estimation
    try:
        from ultralytics import YOLO
        pose_model = YOLO("yolo11n-pose.pt")
        # YOLO ultralytics handles device implicitly mostly, but you can pass device to inference
        print("  - Pose Estimation model loaded.")
    except Exception as e:
         print(f"Error loading Pose Estimation model: {e}")
         
    # 5. Classification
    try:
        import torchvision.models as models
        classification_weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
        classification_model = models.mobilenet_v2(weights=classification_weights).to(device)
        classification_model.eval()
        imagenet_labels = load_imagenet_labels()
        print("  - Classification model loaded.")
    except Exception as e:
        print(f"Error loading Classification model: {e}")

    print("All models loaded successfully!")
    yield
    print("Cleaning up resources...")
    # Clean up can be added here if necessary

from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(lifespan=lifespan, title="Deep Learning Integration API")

templates = Jinja2Templates(directory="templates")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

def load_image_from_bytes(file_bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {e}")

# ---------------------------------------------------------
# API Endpoints
# ---------------------------------------------------------

@app.get("/api/check_cuda")
async def api_check_cuda():
    data = {
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda if torch.cuda.is_available() else None,
        "cudnn_enabled": torch.backends.cudnn.enabled
    }
    if torch.cuda.is_available():
        data.update({
            "gpu_count": torch.cuda.device_count(),
            "gpu_name": torch.cuda.get_device_name(0),
            "gpu_memory_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
        })
    return JSONResponse(content=data)

@app.post("/api/detect")
async def api_detect(file: UploadFile = File(...)):
    if detection_model is None:
        raise HTTPException(status_code=500, detail="Detection model not loaded")
    
    img_bytes = await file.read()
    image = load_image_from_bytes(img_bytes)
    
    transform = T.Compose([T.ToTensor()])
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        predictions = detection_model(input_tensor)
        
    pred = predictions[0]
    boxes = pred["boxes"].cpu()
    labels = pred["labels"].cpu()
    scores = pred["scores"].cpu()
    
    mask = scores >= DETECT_CONFIDENCE_THRESHOLD
    boxes = boxes[mask]
    labels = labels[mask]
    scores = scores[mask]
    
    results = []
    for i in range(len(boxes)):
        box = boxes[i].tolist()
        label_id = labels[i].item()
        score = scores[i].item()
        class_name = COCO_CLASSES[label_id] if label_id < len(COCO_CLASSES) else f"class_{label_id}"
        results.append({
            "class_name": class_name,
            "confidence": float(score),
            "bbox": [float(c) for c in box] # x1, y1, x2, y2
        })
        
    return JSONResponse(content={"results": results})

@app.get("/ui/detect")
async def ui_detect_get(request: Request):
    return templates.TemplateResponse("detect.html", {"request": request, "result_image_b64": None, "detections": None})

@app.post("/ui/detect")
async def ui_detect_post(request: Request, file: UploadFile = File(...)):
    if detection_model is None:
        raise HTTPException(status_code=500, detail="Detection model not loaded")
        
    img_bytes = await file.read()
    image = load_image_from_bytes(img_bytes)
    
    transform = T.Compose([T.ToTensor()])
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        predictions = detection_model(input_tensor)
        
    pred = predictions[0]
    boxes = pred["boxes"].cpu()
    labels = pred["labels"].cpu()
    scores = pred["scores"].cpu()
    
    mask = scores >= DETECT_CONFIDENCE_THRESHOLD
    boxes = boxes[mask]
    labels = labels[mask]
    scores = scores[mask]
    
    results = []
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except:
        font = ImageFont.load_default()
        
    for i in range(len(boxes)):
        box = boxes[i].tolist()
        label_id = labels[i].item()
        score = scores[i].item()
        class_name = COCO_CLASSES[label_id] if label_id < len(COCO_CLASSES) else f"class_{label_id}"
        
        x1, y1, x2, y2 = box
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
        
        text = f"{class_name} {score:.2f}"
        
        # Use simple text rendering
        draw.text((x1 + 4, max(0, y1 - 24)), text, fill="red", font=font)
        
        results.append({
            "class_name": class_name,
            "confidence": float(score),
            "bbox": [float(c) for c in box]
        })
        
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    
    return templates.TemplateResponse("detect.html", {
        "request": request,
        "result_image_b64": img_str,
        "detections": results
    })

@app.post("/api/recognize_face")
async def api_recognize_face(
    file1: UploadFile = File(...), 
    file2: UploadFile = File(...),
    threshold: float = Form(0.7)
):
    if mtcnn is None or resnet is None:
        raise HTTPException(status_code=500, detail="Face recognition model not loaded")
        
    img_bytes1 = await file1.read()
    img_bytes2 = await file2.read()
    
    image1 = load_image_from_bytes(img_bytes1)
    image2 = load_image_from_bytes(img_bytes2)
    
    face1 = mtcnn(image1)
    face2 = mtcnn(image2)
    
    if face1 is None or face2 is None:
         return JSONResponse(content={
             "error": "Could not detect faces in one or both images.",
             "face1_detected": face1 is not None,
             "face2_detected": face2 is not None
         }, status_code=400)
         
    with torch.no_grad():
        emb1 = resnet(face1.unsqueeze(0).to(device))
        emb2 = resnet(face2.unsqueeze(0).to(device))
        
    similarity = F.cosine_similarity(emb1, emb2).item()
    is_same_person = similarity >= threshold
    
    return JSONResponse(content={
        "similarity": float(similarity),
        "is_same_person": is_same_person,
        "threshold": threshold
    })

@app.post("/api/ocr")
async def api_ocr(file: UploadFile = File(...)):
    if ocr_reader is None:
        raise HTTPException(status_code=500, detail="OCR model not loaded")
        
    img_bytes = await file.read()
    
    # EasyOCR can take image bytes directly if converted appropriately, 
    # but for safety let's save to a temp buffer and pass bytes.
    # Actually wait, readtext accepts byte string too
    results = ocr_reader.readtext(img_bytes)
    
    parsed_results = []
    for (bbox, text, prob) in results:
        parsed_results.append({
            "text": text,
            "confidence": float(prob),
            "bbox": [[int(pt[0]), int(pt[1])] for pt in bbox]
        })
        
    return JSONResponse(content={"results": parsed_results})

@app.post("/api/estimate_pose")
async def api_estimate_pose(file: UploadFile = File(...)):
    if pose_model is None:
         raise HTTPException(status_code=500, detail="Pose estimation model not loaded")
         
    img_bytes = await file.read()
    image = load_image_from_bytes(img_bytes)
    
    # Ultralytics model can take PIL image
    results = pose_model(image, device=0 if device.type == 'cuda' else 'cpu')
    
    res_json = []
    if len(results) > 0:
        result = results[0]
        if result.keypoints is not None:
             # keypoints.data shape: (num_persons, 17, 3) where 3 is (x, y, conf)
             kpts = result.keypoints.data.cpu().numpy().tolist()
             for person_kpts in kpts:
                 res_json.append({
                     "keypoints": [{"x": p[0], "y": p[1], "confidence": p[2]} for p in person_kpts]
                 })
                 
    return JSONResponse(content={"results": res_json})

@app.post("/api/classify")
async def api_classify(file: UploadFile = File(...)):
    if classification_model is None or classification_weights is None:
         raise HTTPException(status_code=500, detail="Classification model not loaded")
         
    img_bytes = await file.read()
    image = load_image_from_bytes(img_bytes)
    
    transform = classification_weights.transforms()
    input_tensor = transform(image).unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = classification_model(input_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        top_k = torch.topk(probabilities, 5)
        
    results = []
    for i in range(5):
        idx = top_k.indices[i].item()
        prob = top_k.values[i].item()
        label = imagenet_labels[idx] if imagenet_labels else f"class_{idx}"
        results.append({
            "class_id": idx,
            "label": label,
            "probability": float(prob)
        })
        
    return JSONResponse(content={"results": results})

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
