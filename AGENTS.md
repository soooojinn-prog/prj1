# Project Configuration

## 가상환경

- **환경 관리**: Conda
- **환경 이름**: `prj1`
- **Python 버전**: 3.12
- **Python 경로**: `C:\Users\804\miniforge3\envs\prj1\python.exe`

### 실행 방법

```powershell
# 환경 활성화
conda activate prj1

# 스크립트 실행 (환경 활성화 없이)
C:\Users\804\miniforge3\envs\prj1\python.exe <script.py>

# Windows 터미널에서 한글/유니코드 출력 시
$env:PYTHONIOENCODING='utf-8'; C:\Users\804\miniforge3\envs\prj1\python.exe <script.py>
```

## 주요 패키지

- PyTorch 2.6.0+cu124 (CUDA 12.4)
- torchvision 0.21.0+cu124

## GPU

- NVIDIA GeForce RTX 3050 (6GB)
