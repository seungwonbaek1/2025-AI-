"""
DocLayNet (COCO) → YOLO v5~v11 라벨 변환 스크립트
-------------------------------------------------
* prerequisites : pip install tqdm
* 위치          : baseline_submit/COCOtoYOLO.py
* 실행          : python COCOtoYOLO.py
* 출력 구조
  datasets/doclaynet_yolo/
     ├─ images/train/  (PNG 이미지)
     └─ labels/train/  (YOLO txt 라벨)
"""

from pathlib import Path
import json, os, shutil, sys
from tqdm import tqdm

# ------------------------------------------------------------------
# 1) 경로 설정
#    - CACHE_DIR : 앞서 datasets.load_dataset() 때 지정했던 캐시 폴더
#    - OUT_ROOT  : 변환 결과 저장 폴더
# ------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
CACHE_DIR  = SCRIPT_DIR / "doclaynet_cache"
OUT_ROOT   = SCRIPT_DIR / "datasets" / "doclaynet_yolo"

(OUT_ROOT / "images/train").mkdir(parents=True, exist_ok=True)
(OUT_ROOT / "labels/train").mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------
# 2) COCO train.json & PNG 폴더 자동 탐색
# ------------------------------------------------------------------
coco_paths = list(CACHE_DIR.glob("**/COCO/train.json"))
if not coco_paths:
    sys.exit("❌ train.json을 doclaynet_cache에서 찾지 못했습니다.")
coco_path = coco_paths[0]
IMG_ROOT  = coco_path.parent.parent / "PNG"

print(f"📄 COCO JSON : {coco_path}")
print(f"🖼  IMG ROOT  : {IMG_ROOT}")

# ------------------------------------------------------------------
# 3) COCO JSON 로드
# ------------------------------------------------------------------
with open(coco_path, "r", encoding="utf-8") as f:
    coco = json.load(f)

id2meta = {img["id"]: img for img in coco["images"]}

# DocLayNet → 대회 6종 클래스 매핑
KEEP_CLASS_IDS = [1, 2, 3, 4, 5, 6]                    # 순서 중요
CLASS_MAP = {1: "title", 2: "subtitle", 3: "text",
             4: "image", 5: "table", 6: "equation"}

# ------------------------------------------------------------------
# 4) 어노테이션 → YOLO txt 변환
# ------------------------------------------------------------------
print("\n🚀 Converting COCO → YOLO labels")
for ann in tqdm(coco["annotations"], unit="anno"):
    cid = ann["category_id"]
    if cid not in KEEP_CLASS_IDS:
        continue

    img_id = ann["image_id"]
    meta   = id2meta[img_id]
    w_img, h_img = meta["width"], meta["height"]

    # COCO bbox (x, y, w, h) → YOLO (xc, yc, w, h) 정규화
    x, y, w, h = ann["bbox"]
    xc = (x + w / 2) / w_img
    yc = (y + h / 2) / h_img
    wn = w / w_img
    hn = h / h_img

    yolo_cls = KEEP_CLASS_IDS.index(cid)   # 0~5

    stem = Path(meta["file_name"]).stem
    label_file = OUT_ROOT / "labels/train" / f"{stem}.txt"
    with open(label_file, "a") as lf:
        lf.write(f"{yolo_cls} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}\n")

print("✅ 라벨 변환 완료")

# ------------------------------------------------------------------
# 5) 이미지 복사 (Windows는 심볼릭 제한 → 복사/하드링크)
# ------------------------------------------------------------------
print("\n🚀 Copying images to datasets folder")
for meta in tqdm(id2meta.values(), unit="img"):
    src = IMG_ROOT / meta["file_name"]
    dst = OUT_ROOT / "images/train" / meta["file_name"]
    if dst.exists():
        continue
    try:
        # NTFS 하드링크 시도(빠르고 용량 절약) → 실패 시 복사
        os.link(src, dst)
    except (OSError, AttributeError):
        shutil.copy(src, dst)

print("\n🎉 변환 + 이미지 준비 완료!  이제 data.yaml만 작성하면 학습할 수 있습니다.")
