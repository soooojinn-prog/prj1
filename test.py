"""
GPU 경량 이미지 분류 모델 벤치마크 테스트 스크립트
=================================================
대표적인 경량 이미지 분류 모델들의 성능을 GPU에서 테스트합니다.

테스트 모델:
  1. MobileNetV2      - 모바일/엣지 디바이스용 경량 모델
  2. MobileNetV3-Small - MobileNetV2의 후속 경량 모델
  3. EfficientNet-B0   - 효율적인 스케일링 기반 모델
  4. ResNet-18         - 클래식 경량 ResNet
  5. ShuffleNetV2      - 채널 셔플 기반 초경량 모델
  6. SqueezeNet 1.1    - Fire 모듈 기반 압축 모델

측정 항목:
  - 모델 파라미터 수
  - 모델 크기 (MB)
  - GPU 메모리 사용량
  - 추론 시간 (단일 이미지 / 배치)
  - Top-5 예측 결과
"""

import time
import warnings
from collections import OrderedDict

import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image

warnings.filterwarnings("ignore")


# ──────────────────────────────────────────────
# 설정
# ──────────────────────────────────────────────
BATCH_SIZE = 16          # 배치 추론 테스트용 배치 크기
WARMUP_ITERS = 10        # GPU 워밍업 반복 횟수
BENCHMARK_ITERS = 50     # 벤치마크 반복 횟수
IMAGE_SIZE = 224          # 입력 이미지 크기
NUM_CLASSES = 1000        # ImageNet 클래스 수


# ──────────────────────────────────────────────
# ImageNet 클래스 라벨 (Top-K 표시용, 대표 일부)
# ──────────────────────────────────────────────
def load_imagenet_labels():
    """ImageNet 1000 클래스 라벨을 로드합니다."""
    try:
        import urllib.request
        import json
        url = "https://raw.githubusercontent.com/anishathalye/imagenet-simple-labels/master/imagenet-simple-labels.json"
        response = urllib.request.urlopen(url, timeout=5)
        labels = json.loads(response.read().decode())
        return labels
    except Exception:
        return None


# ──────────────────────────────────────────────
# 모델 정의
# ──────────────────────────────────────────────
def get_models():
    """테스트할 경량 모델 목록을 반환합니다."""
    model_configs = OrderedDict({
        "MobileNetV2": {
            "constructor": models.mobilenet_v2,
            "weights": models.MobileNet_V2_Weights.IMAGENET1K_V1,
            "description": "모바일/엣지 디바이스용 경량 모델 (Inverted Residual)",
        },
        "MobileNetV3-Small": {
            "constructor": models.mobilenet_v3_small,
            "weights": models.MobileNet_V3_Small_Weights.IMAGENET1K_V1,
            "description": "MobileNetV2 후속 경량 모델 (SE + H-Swish)",
        },
        "EfficientNet-B0": {
            "constructor": models.efficientnet_b0,
            "weights": models.EfficientNet_B0_Weights.IMAGENET1K_V1,
            "description": "컴파운드 스케일링 기반 효율 모델",
        },
        "ResNet-18": {
            "constructor": models.resnet18,
            "weights": models.ResNet18_Weights.IMAGENET1K_V1,
            "description": "잔차 연결 기반 경량 ResNet",
        },
        "ShuffleNetV2-x1.0": {
            "constructor": models.shufflenet_v2_x1_0,
            "weights": models.ShuffleNet_V2_X1_0_Weights.IMAGENET1K_V1,
            "description": "채널 셔플 기반 초경량 모델",
        },
        "SqueezeNet 1.1": {
            "constructor": models.squeezenet1_1,
            "weights": models.SqueezeNet1_1_Weights.IMAGENET1K_V1,
            "description": "Fire 모듈 기반 압축 모델",
        },
    })
    return model_configs


# ──────────────────────────────────────────────
# 유틸리티 함수
# ──────────────────────────────────────────────
def count_parameters(model):
    """모델의 총 파라미터 수를 반환합니다."""
    return sum(p.numel() for p in model.parameters())


def get_model_size_mb(model):
    """모델 크기를 MB 단위로 반환합니다."""
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024 ** 2)


def get_gpu_memory_mb():
    """현재 GPU 메모리 사용량을 MB 단위로 반환합니다."""
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / (1024 ** 2)
    return 0.0


def create_test_input(batch_size=1, device="cuda"):
    """테스트용 랜덤 입력 텐서를 생성합니다."""
    return torch.randn(batch_size, 3, IMAGE_SIZE, IMAGE_SIZE, device=device)


def create_sample_image(device="cuda"):
    """
    테스트용 샘플 이미지를 생성합니다.
    실제 이미지가 없으면 랜덤 텐서를 사용합니다.
    """
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
    ])

    # 테스트 이미지 경로 (있으면 사용)
    test_image_paths = ["test.jpg", "test.png", "sample.jpg", "sample.png"]
    for path in test_image_paths:
        try:
            img = Image.open(path).convert("RGB")
            return transform(img).unsqueeze(0).to(device), path
        except FileNotFoundError:
            continue

    # 이미지가 없으면 랜덤 컬러 이미지 생성
    print("  ℹ️  테스트 이미지 없음 → 랜덤 입력 사용")
    return create_test_input(1, device), "random_tensor"


# ──────────────────────────────────────────────
# 벤치마크 함수
# ──────────────────────────────────────────────
def benchmark_inference(model, device, batch_size=1):
    """
    모델의 추론 속도를 벤치마크합니다.

    Returns:
        dict: warmup_time, avg_time, min_time, max_time, throughput
    """
    model.eval()
    input_tensor = create_test_input(batch_size, device)

    # 워밍업
    with torch.no_grad():
        for _ in range(WARMUP_ITERS):
            _ = model(input_tensor)
    torch.cuda.synchronize()

    # 벤치마크
    times = []
    with torch.no_grad():
        for _ in range(BENCHMARK_ITERS):
            torch.cuda.synchronize()
            start = time.perf_counter()
            _ = model(input_tensor)
            torch.cuda.synchronize()
            end = time.perf_counter()
            times.append((end - start) * 1000)  # ms

    avg_time = sum(times) / len(times)
    min_time = min(times)
    max_time = max(times)
    throughput = (batch_size / avg_time) * 1000  # images/sec

    return {
        "avg_ms": avg_time,
        "min_ms": min_time,
        "max_ms": max_time,
        "throughput": throughput,
    }


def get_top_k_predictions(model, input_tensor, labels=None, k=5):
    """Top-K 예측 결과를 반환합니다."""
    model.eval()
    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        top_k = torch.topk(probabilities, k)

    results = []
    for i in range(k):
        idx = top_k.indices[i].item()
        prob = top_k.values[i].item()
        label = labels[idx] if labels else f"class_{idx}"
        results.append((idx, label, prob))

    return results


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


def print_separator(char="─", width=70):
    print(char * width)


# ──────────────────────────────────────────────
# 메인 실행
# ──────────────────────────────────────────────
def main():
    print_header("🚀 GPU 경량 이미지 분류 모델 벤치마크", "═", 70)

    # ── GPU 확인 ──
    if not torch.cuda.is_available():
        print("\n❌ CUDA GPU를 사용할 수 없습니다!")
        print("   PyTorch CUDA 버전을 설치해주세요:")
        print("   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
        return

    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    gpu_total_mem = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)

    print(f"\n📌 시스템 정보")
    print(f"   PyTorch  : {torch.__version__}")
    print(f"   CUDA     : {torch.version.cuda}")
    print(f"   cuDNN    : {torch.backends.cudnn.version()}")
    print(f"   GPU      : {gpu_name}")
    print(f"   GPU 메모리: {gpu_total_mem:.1f} GB")
    print(f"   배치 크기 : {BATCH_SIZE}")
    print(f"   벤치마크  : {BENCHMARK_ITERS}회 반복")

    # ── ImageNet 라벨 로드 ──
    print("\n📥 ImageNet 라벨 로딩...")
    labels = load_imagenet_labels()
    if labels:
        print(f"   ✅ {len(labels)}개 클래스 라벨 로드 완료")
    else:
        print("   ⚠️  라벨 로드 실패 (인덱스로 표시)")

    # ── 샘플 이미지 ──
    print("\n🖼️  테스트 이미지 준비...")
    sample_input, img_source = create_sample_image(device)
    print(f"   입력 소스: {img_source}")
    print(f"   입력 크기: {list(sample_input.shape)}")

    # ── 모델 테스트 ──
    model_configs = get_models()
    results_summary = []

    for idx, (name, config) in enumerate(model_configs.items(), 1):
        print_subheader(f"[{idx}/{len(model_configs)}] {name}", "─", 70)
        print(f"  📝 {config['description']}")

        # 모델 로드
        print(f"  ⏳ 모델 로딩 중...")
        torch.cuda.reset_peak_memory_stats()
        mem_before = get_gpu_memory_mb()

        model = config["constructor"](weights=config["weights"]).to(device)
        model.eval()

        mem_after = get_gpu_memory_mb()
        mem_used = mem_after - mem_before

        # 모델 정보
        num_params = count_parameters(model)
        model_size = get_model_size_mb(model)

        print(f"  ✅ 모델 로드 완료")
        print(f"     파라미터 수 : {num_params:>12,}")
        print(f"     모델 크기   : {model_size:>10.2f} MB")
        print(f"     GPU 메모리  : {mem_used:>10.2f} MB")

        # 단일 이미지 벤치마크
        print(f"  ⏱️  단일 이미지 추론 벤치마크...")
        single_result = benchmark_inference(model, device, batch_size=1)
        print(f"     평균: {single_result['avg_ms']:.2f} ms | "
              f"최소: {single_result['min_ms']:.2f} ms | "
              f"최대: {single_result['max_ms']:.2f} ms")
        print(f"     처리량: {single_result['throughput']:.1f} images/sec")

        # 배치 추론 벤치마크
        print(f"  ⏱️  배치(BS={BATCH_SIZE}) 추론 벤치마크...")
        batch_result = benchmark_inference(model, device, batch_size=BATCH_SIZE)
        print(f"     평균: {batch_result['avg_ms']:.2f} ms | "
              f"최소: {batch_result['min_ms']:.2f} ms | "
              f"최대: {batch_result['max_ms']:.2f} ms")
        print(f"     처리량: {batch_result['throughput']:.1f} images/sec")

        # Top-5 예측
        print(f"  🎯 Top-5 예측 결과:")
        predictions = get_top_k_predictions(model, sample_input, labels, k=5)
        for rank, (class_idx, label, prob) in enumerate(predictions, 1):
            bar = "█" * int(prob * 30)
            print(f"     {rank}. [{class_idx:>4}] {label:<25s} {prob:>6.2%} {bar}")

        # 결과 저장
        results_summary.append({
            "name": name,
            "params": num_params,
            "size_mb": model_size,
            "gpu_mem_mb": mem_used,
            "single_avg_ms": single_result["avg_ms"],
            "single_throughput": single_result["throughput"],
            "batch_avg_ms": batch_result["avg_ms"],
            "batch_throughput": batch_result["throughput"],
        })

        # GPU 메모리 정리
        del model
        torch.cuda.empty_cache()

    # ──────────────────────────────────────────
    # 📊 종합 비교 테이블
    # ──────────────────────────────────────────
    print_header("📊 종합 비교 결과", "═", 70)

    # 헤더
    header = (
        f"{'모델':<22s} │ {'파라미터':>10s} │ {'크기(MB)':>8s} │ "
        f"{'단일(ms)':>8s} │ {'배치(ms)':>8s} │ {'처리량':>10s}"
    )
    print(header)
    print("─" * len(header.encode('ascii', 'ignore').decode()) + "─" * 20)

    for r in results_summary:
        params_str = f"{r['params'] / 1e6:.1f}M"
        print(
            f"{r['name']:<22s} │ {params_str:>10s} │ {r['size_mb']:>8.1f} │ "
            f"{r['single_avg_ms']:>8.2f} │ {r['batch_avg_ms']:>8.2f} │ "
            f"{r['batch_throughput']:>8.0f}/s"
        )

    # ── 순위 ──
    print_subheader("🏆 순위 (배치 처리량 기준)", "─", 70)
    sorted_by_throughput = sorted(results_summary, key=lambda x: x["batch_throughput"], reverse=True)
    for rank, r in enumerate(sorted_by_throughput, 1):
        medal = ["🥇", "🥈", "🥉"][rank - 1] if rank <= 3 else f" {rank}."
        print(f"  {medal} {r['name']:<22s}  {r['batch_throughput']:>8.0f} images/sec")

    print_subheader("🏆 순위 (모델 크기 기준, 작은 순)", "─", 70)
    sorted_by_size = sorted(results_summary, key=lambda x: x["size_mb"])
    for rank, r in enumerate(sorted_by_size, 1):
        medal = ["🥇", "🥈", "🥉"][rank - 1] if rank <= 3 else f" {rank}."
        print(f"  {medal} {r['name']:<22s}  {r['size_mb']:>8.1f} MB")

    print_subheader("🏆 순위 (추론 속도 기준, 빠른 순)", "─", 70)
    sorted_by_speed = sorted(results_summary, key=lambda x: x["single_avg_ms"])
    for rank, r in enumerate(sorted_by_speed, 1):
        medal = ["🥇", "🥈", "🥉"][rank - 1] if rank <= 3 else f" {rank}."
        print(f"  {medal} {r['name']:<22s}  {r['single_avg_ms']:>8.2f} ms")

    print(f"\n{'═' * 70}")
    print(f"  ✅ 벤치마크 완료!")
    print(f"{'═' * 70}\n")


if __name__ == "__main__":
    main()
