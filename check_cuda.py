import torch

print("=" * 50)
print("  PyTorch CUDA 지원 확인")
print("=" * 50)
print(f"  PyTorch version : {torch.__version__}")
print(f"  CUDA available  : {torch.cuda.is_available()}")
print(f"  CUDA version    : {torch.version.cuda}")
print(f"  cuDNN version   : {torch.backends.cudnn.version()}")
print(f"  cuDNN enabled   : {torch.backends.cudnn.enabled}")

if torch.cuda.is_available():
    print(f"  GPU count       : {torch.cuda.device_count()}")
    print(f"  GPU name        : {torch.cuda.get_device_name(0)}")
    mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"  GPU memory      : {mem:.1f} GB")

    # 간단한 GPU 연산 테스트
    x = torch.randn(1000, 1000, device="cuda")
    y = torch.randn(1000, 1000, device="cuda")
    z = torch.matmul(x, y)
    print(f"  GPU tensor test : {z.device} - OK")
    print("=" * 50)
    print("  CUDA is working correctly!")
else:
    print("=" * 50)
    print("  WARNING: CUDA is NOT available!")
print("=" * 50)
