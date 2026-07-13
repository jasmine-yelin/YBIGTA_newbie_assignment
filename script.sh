#!/bin/bash
cd "$(dirname "$0")" || exit 1
SCRIPT_DIR=$(pwd)

# anaconda(또는 miniconda)가 존재하지 않을 경우 설치해주세요!
if command -v conda >/dev/null 2>&1; then
    echo "[INFO] Conda 설치 확인: 성공"
else
    echo "[INFO] Conda 설치 확인: 실패"

    ##설치 시도
    wget "https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh" -O miniconda.sh
    bash miniconda.sh -b -p "$HOME/miniconda"
    rm -f miniconda.sh

    ##conda를 쉘에서 바로 쓸 수 있게 등록
    source "$HOME/miniconda/etc/profile.d/conda.sh"

    ## 설치 성공 확인
    if command -v conda >/dev/null 2>&1; then
        echo "[INFO] Conda 설치 확인: 성공"
    else
        echo "[INFO] Conda 설치 확인: 실패"
        exit 1 
    fi
fi

# Conda 환셩 생성 및 활성화
conda create -n myenv python=3.11 -y
source "$HOME/miniconda/etc/profile.d/conda.sh"
conda activate myenv

## 건드리지 마세요! ##
python_env=$(python -c "import sys; print(sys.prefix)")
if [[ "$python_env" == *"/envs/myenv"* ]]; then
    echo "[INFO] 가상환경 활성화: 성공"
else
    echo "[INFO] 가상환경 활성화: 실패"
    exit 1 
fi

# 필요한 패키지 설치
pip install mypy

# Submission 폴더 파일 실행
# mypy 테스트 실행 및 mypy_log.txt 저장
cd submission || { echo "[INFO] submission 디렉토리로 이동 실패"; exit 1; }
> ../mypy_log.txt

for file in *.py; do
    problem=$(echo "$file" | cut -d'_' -f2 | cut -d'.' -f1)

    python "$file" \
        < "../input/${problem}_input" \
        > "../output/${problem}_output"
    
    echo "===== $file =====" >> ../mypy_log.txt
    mypy "$file" >> ../mypy_log.txt 2>&1
done

# conda.yml 파일 생성
conda env export > conda.yml

# 가상환경 비활성화
conda deactivate