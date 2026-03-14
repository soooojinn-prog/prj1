"""
GPU Object Detection 테스트 & 시각화 스크립트
=============================================
대표적인 경량 Object Detection 모델들을 GPU에서 테스트하고
탐지 결과를 시각화합니다.

테스트 모델:
  1. Faster R-CNN (MobileNetV3-Large-FPN)  - 고정밀 경량 모델
  2. FCOS (ResNet50-FPN)                   - Anchor-free 디텍터
  3. SSD300 (VGG16)                        - 실시간 탐지 모델
  4. SSDLite (MobileNetV3-Large)           - 모바일용 초경량 SSD

출력:
  - 각 모델별 탐지 결과 시각화 이미지 (output/ 폴더)
  - 모든 모델 비교 이미지 (output/comparison.png)
"""

import os
import time
import warnings
from io import BytesIO
from pathlib import Path

import torch
import torchvision
import torchvision.transforms as T
from PIL import Image, ImageDraw, ImageFont
import urllib.request

warnings.filterwarnings("ignore")

# ──────────────────────────────────────────────
# 설정
# ──────────────────────────────────────────────
OUTPUT_DIR = Path("output")
CONFIDENCE_THRESHOLD = 0.5
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# COCO 데이터셋 클래스 이름 (91개 중 주요 80개)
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

# 바운딩 박스 색상 팔레트 (클래스별 구분용)
COLOR_PALETTE = [
    "#FF4136", "#FF851B", "#FFDC00", "#2ECC40", "#0074D9",
    "#B10DC9", "#FF69B4", "#01FF70", "#7FDBFF", "#F012BE",
    "#3D9970", "#111111", "#AAAAAA", "#E65100", "#1565C0",
    "#00897B", "#6A1B9A", "#C62828", "#AD1457", "#4527A0",
]


def get_color(class_id):
    """클래스 ID에 따른 색상을 반환합니다."""
    return COLOR_PALETTE[class_id % len(COLOR_PALETTE)]


# ──────────────────────────────────────────────
# 샘플 이미지 다운로드
# ──────────────────────────────────────────────
def download_sample_images():
    """테스트용 샘플 이미지들을 다운로드합니다."""
    OUTPUT_DIR.mkdir(exist_ok=True)

    images = {}

    # 1) output/ 폴더에 이미 있는 jpg/png 이미지 찾기
    for ext in ["*.jpg", "*.jpeg", "*.png"]:
        for filepath in OUTPUT_DIR.glob(ext):
            # 결과 이미지(모델명 포함)는 제외, 원본 이미지만 사용
            if any(model_key in filepath.name for model_key in
                   ["FasterRCNN", "FCOS", "SSD", "comparison", "test_generated"]):
                continue
            try:
                img = Image.open(filepath).convert("RGB")
                images[filepath.name] = img
                print(f"  ✅ {filepath.name} (기존 파일, {img.size[0]}x{img.size[1]})")
            except Exception:
                pass

    # 2) 이미지가 없으면 다운로드 시도
    if not images:
        sample_urls = {
            "dog.jpg": "https://images.unsplash.com/photo-1517849845537-4d257902454a?w=640",
            "city.jpg": "https://images.unsplash.com/photo-1477959858617-67f85cf4f1df?w=640",
        }
        for filename, url in sample_urls.items():
            filepath = OUTPUT_DIR / filename
            try:
                print(f"  ⬇️  {filename} 다운로드 중...")
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                data = urllib.request.urlopen(req, timeout=15).read()
                img = Image.open(BytesIO(data)).convert("RGB")
                img.save(filepath)
                images[filename] = img
                print(f"  ✅ {filename} 저장 완료 ({img.size[0]}x{img.size[1]})")
            except Exception as e:
                print(f"  ⚠️  {filename} 다운로드 실패: {e}")

    # 3) 그래도 없으면 컬러 테스트 이미지 생성
    if not images:
        print("  ℹ️  샘플 이미지 없음 → 테스트 이미지 생성")
        img = Image.new("RGB", (640, 480), (100, 150, 200))
        draw = ImageDraw.Draw(img)
        draw.rectangle([100, 100, 300, 400], fill=(200, 100, 50))
        draw.ellipse([350, 150, 550, 350], fill=(50, 200, 100))
        img.save(OUTPUT_DIR / "test_generated.jpg")
        images["test_generated.jpg"] = img

    return images


# ──────────────────────────────────────────────
# 모델 정의
# ──────────────────────────────────────────────
def get_detection_models():
    """테스트할 Object Detection 모델 목록을 반환합니다."""
    from torchvision.models.detection import (
        fasterrcnn_mobilenet_v3_large_fpn,
        FasterRCNN_MobileNet_V3_Large_FPN_Weights,
        fcos_resnet50_fpn,
        FCOS_ResNet50_FPN_Weights,
        ssd300_vgg16,
        SSD300_VGG16_Weights,
        ssdlite320_mobilenet_v3_large,
        SSDLite320_MobileNet_V3_Large_Weights,
    )

    return {
        "FasterRCNN-MobileNetV3": {
            "constructor": fasterrcnn_mobilenet_v3_large_fpn,
            "weights": FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1,
            "description": "Faster R-CNN + MobileNetV3 (고정밀 경량)",
        },
        "FCOS-ResNet50": {
            "constructor": fcos_resnet50_fpn,
            "weights": FCOS_ResNet50_FPN_Weights.COCO_V1,
            "description": "FCOS Anchor-free 디텍터 (ResNet50 백본)",
        },
        "SSD300-VGG16": {
            "constructor": ssd300_vgg16,
            "weights": SSD300_VGG16_Weights.COCO_V1,
            "description": "SSD 300x300 (VGG16 백본, 실시간)",
        },
        "SSDLite-MobileNetV3": {
            "constructor": ssdlite320_mobilenet_v3_large,
            "weights": SSDLite320_MobileNet_V3_Large_Weights.COCO_V1,
            "description": "SSDLite 320 (모바일용 초경량)",
        },
    }


# ──────────────────────────────────────────────
# 추론
# ──────────────────────────────────────────────
def run_detection(model, image, device):
    """이미지에 대해 Object Detection을 수행합니다."""
    transform = T.Compose([T.ToTensor()])
    input_tensor = transform(image).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        # 워밍업
        _ = model(input_tensor)
        torch.cuda.synchronize()

        # 실제 추론 (시간 측정)
        torch.cuda.synchronize()
        start = time.perf_counter()
        predictions = model(input_tensor)
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000  # ms

    pred = predictions[0]
    return pred, elapsed


# ──────────────────────────────────────────────
# 시각화
# ──────────────────────────────────────────────
def try_load_font(size=16):
    """폰트를 로드합니다. 실패하면 기본 폰트를 사용합니다."""
    font_paths = [
        "C:/Windows/Fonts/malgun.ttf",    # 맑은 고딕
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/consola.ttf",
    ]
    for fp in font_paths:
        try:
            return ImageFont.truetype(fp, size)
        except (IOError, OSError):
            continue
    return ImageFont.load_default()


def visualize_detection(image, prediction, model_name, elapsed_ms,
                        threshold=CONFIDENCE_THRESHOLD):
    """
    탐지 결과를 이미지에 시각화합니다.

    Args:
        image: 원본 PIL Image
        prediction: 모델 출력 (boxes, labels, scores)
        model_name: 모델 이름
        elapsed_ms: 추론 시간 (ms)
        threshold: 신뢰도 임계값

    Returns:
        시각화된 PIL Image
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)
    font = try_load_font(18)
    font_small = try_load_font(14)
    font_title = try_load_font(24)

    boxes = prediction["boxes"].cpu()
    labels = prediction["labels"].cpu()
    scores = prediction["scores"].cpu()

    # 임계값 이상인 탐지 결과만 필터링
    mask = scores >= threshold
    boxes = boxes[mask]
    labels = labels[mask]
    scores = scores[mask]

    num_detections = len(boxes)

    # 바운딩 박스 그리기
    for i in range(num_detections):
        box = boxes[i].tolist()
        label_id = labels[i].item()
        score = scores[i].item()
        class_name = COCO_CLASSES[label_id] if label_id < len(COCO_CLASSES) else f"class_{label_id}"
        color = get_color(label_id)

        x1, y1, x2, y2 = box

        # 바운딩 박스 (두께 3)
        for t in range(3):
            draw.rectangle([x1 - t, y1 - t, x2 + t, y2 + t], outline=color)

        # 라벨 배경
        label_text = f"{class_name} {score:.0%}"
        bbox = draw.textbbox((0, 0), label_text, font=font)
        text_w = bbox[2] - bbox[0]
        text_h = bbox[3] - bbox[1]
        padding = 4

        label_bg = [x1, y1 - text_h - padding * 2, x1 + text_w + padding * 2, y1]
        if label_bg[1] < 0:  # 위로 넘어가면 아래에 그리기
            label_bg = [x1, y2, x1 + text_w + padding * 2, y2 + text_h + padding * 2]
            text_pos = (x1 + padding, y2 + padding)
        else:
            text_pos = (x1 + padding, y1 - text_h - padding)

        draw.rectangle(label_bg, fill=color)
        draw.text(text_pos, label_text, fill="white", font=font)

    # 제목 바 (상단)
    title_h = 40
    draw.rectangle([0, 0, img.width, title_h], fill=(0, 0, 0, 200))
    title_text = f"{model_name}  |  {num_detections} objects  |  {elapsed_ms:.1f} ms"
    draw.text((10, 8), title_text, fill="white", font=font_title)

    return img


def create_comparison_image(result_images, output_path):
    """
    모든 모델의 결과를 하나의 비교 이미지로 합칩니다.

    Args:
        result_images: dict {model_name: PIL Image}
        output_path: 저장 경로
    """
    images = list(result_images.values())
    names = list(result_images.keys())
    n = len(images)

    if n == 0:
        return

    # 2x2 그리드
    cols = 2
    rows = (n + cols - 1) // cols

    # 각 이미지를 동일 크기로 리사이즈
    target_w = 800
    target_h = 600
    resized = []
    for img in images:
        resized.append(img.resize((target_w, target_h), Image.LANCZOS))

    # 비교 이미지 생성
    gap = 4
    comp_w = target_w * cols + gap * (cols + 1)
    comp_h = target_h * rows + gap * (rows + 1)
    comparison = Image.new("RGB", (comp_w, comp_h), (30, 30, 30))

    for i, img in enumerate(resized):
        col = i % cols
        row = i // cols
        x = gap + col * (target_w + gap)
        y = gap + row * (target_h + gap)
        comparison.paste(img, (x, y))

    comparison.save(output_path, quality=95)
    print(f"\n  📊 비교 이미지 저장: {output_path}")


# ──────────────────────────────────────────────
# 출력 포맷팅
# ──────────────────────────────────────────────
def print_header(text, char="═", width=70):
    print(f"\n{char * width}")
    print(f"  {text}")
    print(f"{char * width}")


def print_subheader(text, char="─", width=70):
    print(f"\n{char * width}")
    print(f"  {text}")
    print(f"{char * width}")


# ──────────────────────────────────────────────
# 메인 실행
# ──────────────────────────────────────────────
def main():
    print_header("🔍 GPU Object Detection 벤치마크 & 시각화", "═", 70)

    # GPU 확인
    if not torch.cuda.is_available():
        print("\n❌ CUDA GPU를 사용할 수 없습니다!")
        return

    device = torch.device(DEVICE)
    print(f"\n📌 시스템 정보")
    print(f"   PyTorch     : {torch.__version__}")
    print(f"   torchvision : {torchvision.__version__}")
    print(f"   GPU         : {torch.cuda.get_device_name(0)}")
    print(f"   신뢰도 임계값 : {CONFIDENCE_THRESHOLD:.0%}")

    # 샘플 이미지 다운로드
    print_subheader("🖼️  샘플 이미지 준비", "─", 70)
    images = download_sample_images()

    if not images:
        print("❌ 테스트할 이미지가 없습니다!")
        return

    # 첫 번째 이미지를 메인 테스트 이미지로 사용
    main_img_name = list(images.keys())[0]
    main_image = images[main_img_name]
    print(f"\n  🎯 메인 테스트 이미지: {main_img_name} ({main_image.size[0]}x{main_image.size[1]})")

    # 모델 테스트
    model_configs = get_detection_models()
    all_results = {}  # 비교 이미지용
    summary = []

    for idx, (name, config) in enumerate(model_configs.items(), 1):
        print_subheader(f"[{idx}/{len(model_configs)}] {name}", "─", 70)
        print(f"  📝 {config['description']}")

        # 모델 로드
        print(f"  ⏳ 모델 로딩 중...")
        torch.cuda.reset_peak_memory_stats()
        mem_before = torch.cuda.memory_allocated() / (1024 ** 2)

        model = config["constructor"](weights=config["weights"]).to(device)
        model.eval()

        mem_after = torch.cuda.memory_allocated() / (1024 ** 2)
        mem_used = mem_after - mem_before

        num_params = sum(p.numel() for p in model.parameters())
        print(f"  ✅ 로드 완료 (파라미터: {num_params / 1e6:.1f}M, GPU 메모리: {mem_used:.1f}MB)")

        # 모든 이미지에 대해 탐지
        for img_name, img in images.items():
            print(f"\n  🔎 탐지 중: {img_name}")
            pred, elapsed = run_detection(model, img, device)

            # 필터링된 결과 수
            n_above = (pred["scores"] >= CONFIDENCE_THRESHOLD).sum().item()
            n_total = len(pred["scores"])
            print(f"     탐지 결과: {n_above}개 (임계값 이상) / {n_total}개 (전체)")
            print(f"     추론 시간: {elapsed:.1f} ms")

            # 탐지된 객체 출력
            for i in range(min(n_above, 10)):
                label_id = pred["labels"][i].item()
                score = pred["scores"][i].item()
                box = pred["boxes"][i].tolist()
                class_name = COCO_CLASSES[label_id] if label_id < len(COCO_CLASSES) else f"class_{label_id}"
                print(f"     • {class_name:<15s} {score:.1%}  "
                      f"[{box[0]:.0f}, {box[1]:.0f}, {box[2]:.0f}, {box[3]:.0f}]")

            # 시각화
            vis_img = visualize_detection(img, pred, name, elapsed)
            safe_name = name.replace(" ", "_").replace("/", "_")
            save_name = f"{safe_name}_{img_name}"
            save_path = OUTPUT_DIR / save_name
            vis_img.save(save_path, quality=95)
            print(f"     💾 저장: {save_path}")

            # 메인 이미지 결과를 비교용으로 저장
            if img_name == main_img_name:
                all_results[name] = vis_img

        # 벤치마크 (5회 반복 평균)
        print(f"\n  ⏱️  속도 벤치마크 (5회 평균)...")
        transform = T.Compose([T.ToTensor()])
        input_tensor = transform(main_image).unsqueeze(0).to(device)

        times = []
        with torch.no_grad():
            for _ in range(5):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = model(input_tensor)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000)

        avg_time = sum(times) / len(times)
        print(f"     평균: {avg_time:.1f} ms | 최소: {min(times):.1f} ms | 최대: {max(times):.1f} ms")

        summary.append({
            "name": name,
            "params_m": num_params / 1e6,
            "gpu_mem_mb": mem_used,
            "avg_ms": avg_time,
            "detections": n_above,
        })

        # 메모리 정리
        del model
        torch.cuda.empty_cache()

    # 비교 이미지 생성
    if all_results:
        create_comparison_image(all_results, OUTPUT_DIR / "comparison.png")

    # 종합 결과
    print_header("📊 종합 비교 결과", "═", 70)
    header = f"{'모델':<26s} │ {'파라미터':>8s} │ {'GPU메모리':>8s} │ {'추론(ms)':>8s} │ {'탐지수':>5s}"
    print(header)
    print("─" * 75)
    for r in summary:
        print(f"{r['name']:<26s} │ {r['params_m']:>6.1f}M │ {r['gpu_mem_mb']:>6.1f}MB │ "
              f"{r['avg_ms']:>8.1f} │ {r['detections']:>5d}")

    # 순위
    print_subheader("🏆 순위 (추론 속도 기준)", "─", 70)
    for rank, r in enumerate(sorted(summary, key=lambda x: x["avg_ms"]), 1):
        medal = ["🥇", "🥈", "🥉"][rank - 1] if rank <= 3 else f" {rank}."
        print(f"  {medal} {r['name']:<26s}  {r['avg_ms']:>8.1f} ms")

    # 결과 파일 목록
    print_subheader("📁 출력 파일", "─", 70)
    for f in sorted(OUTPUT_DIR.glob("*.png")) + sorted(OUTPUT_DIR.glob("*.jpg")):
        size_kb = f.stat().st_size / 1024
        print(f"  📄 {f.name:<40s}  ({size_kb:.0f} KB)")

    # 결과 이미지 표시
    comparison_path = OUTPUT_DIR / "comparison.png"
    if comparison_path.exists():
        print(f"\n  🖼️  비교 이미지 열기: {comparison_path.absolute()}")
        try:
            os.startfile(str(comparison_path.absolute()))
        except Exception:
            print("     (자동 열기 실패 — 파일을 직접 열어주세요)")

    print(f"\n{'═' * 70}")
    print(f"  ✅ Object Detection 벤치마크 완료!")
    print(f"{'═' * 70}\n")


if __name__ == "__main__":
    main()
