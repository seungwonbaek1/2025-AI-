from pathlib import Path
from datasets import load_dataset, logging as hf_logging

# 1) 현재 파일(.py) 위치 기준으로 캐시 폴더 지정
CACHE_DIR = Path(__file__).resolve().parent / "doclaynet_cache"
CACHE_DIR.mkdir(exist_ok=True)          # 없으면 자동 생성

# 2) 진행 상황 보기용 로그
hf_logging.set_verbosity_info()         # tqdm bar + 상세 로그 표시

# 3) 데이터셋 다운로드 & 로드
ds_train = load_dataset(
    "ds4sd/DocLayNet",   # 리포
    name="2022.08",      # 유일 config
    split="train",
    trust_remote_code=True,
    cache_dir=str(CACHE_DIR)            # ← 현재 작업 폴더 하위
)

print(ds_train[0]["objects"][0])        # 첫 샘플 확인