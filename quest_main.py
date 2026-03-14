from contextlib import asynccontextmanager
import io
import torch
import torchvision.transforms as T
from fastapi import FastAPI, UploadFile, File, Request
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

# ---------------------------------------------------------
# Global ML Models
# ---------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

detection_model = None
DETECT_CONFIDENCE_THRESHOLD = 0.4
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

ocr_reader = None
pose_model = None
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
    except:
        return []

@asynccontextmanager
async def lifespan(app: FastAPI):
    global detection_model, ocr_reader, pose_model, classification_model, classification_weights, imagenet_labels
    print("Loading AI Models for Quest Game...")
    
    # 1. Detection
    try:
        from torchvision.models.detection import ssdlite320_mobilenet_v3_large, SSDLite320_MobileNet_V3_Large_Weights
        weights = SSDLite320_MobileNet_V3_Large_Weights.COCO_V1
        detection_model = ssdlite320_mobilenet_v3_large(weights=weights).to(device)
        detection_model.eval()
    except Exception as e: print(e)
        
    # 2. OCR
    try:
        import easyocr
        ocr_reader = easyocr.Reader(['ko', 'en'], gpu=(device.type == 'cuda'))
    except Exception as e: print(e)
        
    # 3. Pose
    try:
        from ultralytics import YOLO
        pose_model = YOLO("yolo11n-pose.pt")
    except Exception as e: print(e)
        
    # 4. Classification
    try:
        import torchvision.models as models
        classification_weights = models.MobileNet_V2_Weights.IMAGENET1K_V1
        classification_model = models.mobilenet_v2(weights=classification_weights).to(device)
        classification_model.eval()
        imagenet_labels = load_imagenet_labels()
    except Exception as e: print(e)
        
    print("Quest Models Ready!")
    yield

app = FastAPI(lifespan=lifespan, title="QuestCam AI Engine")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

templates = Jinja2Templates(directory="templates")

# ---------------------------------------------------------
# Quest Logic Engine
# ---------------------------------------------------------

QUESTS = {
    1: {
        "id": 1,
        "title": "집중의 흔적",
        "description": "학자의 작업 공간에 남겨진 단서를 확보하라. (컵, 책/노트북)",
        "icon": "fa-coffee",
        "reward_sticker": "focus_explorer",
        "rules": {
            "req_objects": ["cup", ["book", "laptop"]]
        }
    },
    2: {
        "id": 2,
        "title": "글자의 사냥꾼",
        "description": "숨겨진 문장이나 단어를 찾아 번역하라. (5글자 이상 타이포그래피)",
        "icon": "fa-font",
        "reward_sticker": "text_hunter",
        "rules": {
            "req_ocr_min_len": 5
        }
    },
    3: {
        "id": 3,
        "title": "캠퍼스 생존 키트",
        "description": "캠퍼스를 거니는 학생의 필수템을 찾아라. (가방, 컵, 스마트폰)",
        "icon": "fa-backpack",
        "reward_sticker": "campus_survivor",
        "rules": {
            "req_objects": [["backpack", "handbag"], "cup", "cell phone"]
        }
    },
    4: {
        "id": 4,
        "title": "도시의 탐색가",
        "description": "길거리 풍경이나 차량이 등장하는 사진을 찍어라.",
        "icon": "fa-car",
        "reward_sticker": "city_explorer",
        "rules": {
            "req_classification": ["street", "car", "vehicle", "truck", "road", "bus", "pedestrian"]
        }
    },
    5: {
        "id": 5,
        "title": "포즈 챌린저",
        "description": "사람 한 명이 뚜렷하게 등장해 자세를 취하라.",
        "icon": "fa-person-walking",
        "reward_sticker": "camera_star",
        "rules": {
            "req_pose": True
        }
    },
    6: {
        "id": 6,
        "title": "완벽한 공부존",
        "description": "책이나 노트북이 보이며, '작업 공간'으로 분류되는 사진을 올려라.",
        "icon": "fa-laptop",
        "reward_sticker": "perfect_study",
        "rules": {
            "req_objects": [["book", "laptop"]],
            "req_classification": ["desk", "laptop", "monitor", "screen", "room", "office", "table"]
        }
    }
}

def load_image(file_bytes):
    try:
        return Image.open(io.BytesIO(file_bytes)).convert("RGB")
    except:
        return None

def analyze_image(quest, img_bytes):
    image = load_image(img_bytes)
    if not image:
        return {"error": "Invalid Image"}
        
    matched = []
    missing = []
    total = 0
    met = 0
    
    rules = quest["rules"]
    
    # Run Object Detection if needed
    if "req_objects" in rules and detection_model:
        transform = T.Compose([T.ToTensor()])
        input_tensor = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            preds = detection_model(input_tensor)[0]
        
        scores = preds["scores"].cpu()
        labels = preds["labels"].cpu()
        mask = scores >= DETECT_CONFIDENCE_THRESHOLD
        detected_labels = labels[mask].tolist()
        detected_classes = [COCO_CLASSES[lbl] for lbl in detected_labels if lbl < len(COCO_CLASSES)]
        
        for req in rules["req_objects"]:
            total += 1
            if isinstance(req, list):
                # OR condition
                if any(obj in detected_classes for obj in req):
                    met += 1
                    matched.append(f"{' or '.join(req)} 감지됨")
                else:
                    missing.append(f"{' or '.join(req)} 없음")
            else:
                if req in detected_classes:
                    met += 1
                    matched.append(f"{req} 감지됨")
                else:
                    missing.append(f"{req} 없음")

    # Run OCR if needed
    if "req_ocr_min_len" in rules and ocr_reader:
        total += 1
        results = ocr_reader.readtext(img_bytes)
        combined_text = "".join([t[1] for t in results]).strip()
        
        if len(combined_text) >= rules["req_ocr_min_len"]:
            met += 1
            matched.append(f"텍스트 추출 성공 ({len(combined_text)}자)")
        else:
            missing.append(f"텍스트 발견 못함 (조건: {rules['req_ocr_min_len']}자)")
            
    # Run Pose if needed
    if "req_pose" in rules and pose_model:
        total += 1
        results = pose_model(image, device=0 if device.type == 'cuda' else 'cpu', verbose=False)
        found_pose = False
        if len(results) > 0 and results[0].keypoints is not None:
            if len(results[0].keypoints.data.cpu().numpy().tolist()) > 0:
                found_pose = True
        
        if found_pose:
            met += 1
            matched.append("사람의 뼈대/포즈 감지됨")
        else:
            missing.append("포즈 감지 실패 (사람 없음)")
            
    # Run Classification if needed
    if "req_classification" in rules and classification_model:
        total += 1
        transform = classification_weights.transforms()
        input_tensor = transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            output = classification_model(input_tensor)
            probs = torch.nn.functional.softmax(output[0], dim=0)
            top_k = torch.topk(probs, 5)
            
        top_labels = [imagenet_labels[idx.item()].lower() for idx in top_k.indices] if imagenet_labels else []
        
        req_classes = rules["req_classification"]
        found = False
        matched_lbl = ""
        for top_lbl in top_labels:
            for r in req_classes:
                if r in top_lbl:
                    found = True
                    matched_lbl = top_lbl
                    break
            if found: break
            
        if found:
            met += 1
            matched.append(f"분류 일치: {matched_lbl}")
        else:
            missing.append(f"분류 불일치 (원하는 장소/객체 아님)")
            
    # Calculate Final Score
    score = (met / total) * 100 if total > 0 else 0
    if score == 100:
        status = "success"
        grade = "perfect"
    elif score >= 50:
        status = "fail"
        grade = "close"
    else:
        status = "fail"
        grade = "fail"
        
    stickers = []
    if status == "success":
        stickers.append({"type": "quest", "name": quest["reward_sticker"], "label": quest["title"], "desc": quest["description"]})
        stickers.append({"type": "success", "name": "quest_cleared", "label": "미션 클리어!", "desc": "첫 퀘스트 성공"})
    else:
        stickers.append({"type": "fail", "name": "try_again", "label": "도전의 증표", "desc": "실패는 성공의 어머니"})
        
    return {
        "status": status,
        "grade": grade,
        "matched": matched,
        "missing": missing,
        "score": score,
        "stickers": stickers,
        "quest_title": quest["title"]
    }

# ---------------------------------------------------------
# UI Routes
# ---------------------------------------------------------

@app.get("/quest/home")
async def quest_home(request: Request):
    return templates.TemplateResponse("quest/home.html", {"request": request, "quests": QUESTS.values()})

@app.get("/quest/{quest_id}/view")
async def quest_detail(request: Request, quest_id: int):
    quest = QUESTS.get(quest_id)
    return templates.TemplateResponse("quest/detail.html", {"request": request, "quest": quest})

@app.get("/quest/stickers_book")
async def quest_stickers(request: Request):
    return templates.TemplateResponse("quest/stickers.html", {"request": request})

@app.post("/api/quest/{quest_id}/submit")
async def quest_submit(quest_id: int, file: UploadFile = File(...)):
    quest = QUESTS.get(quest_id)
    if not quest:
        return JSONResponse(status_code=404, content={"error": "Quest Not Found"})
        
    img_bytes = await file.read()
    result = analyze_image(quest, img_bytes)
    return JSONResponse(content=result)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8001)
