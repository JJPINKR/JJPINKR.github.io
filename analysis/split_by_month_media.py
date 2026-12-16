"""빅카인즈 기사 엑셀을 월별로 통합하고, 언론사별·월별로 분류해 기사 수를 센다.

설치:  pip install pandas openpyxl
실행:  python 분류코드_월별_언론사별.py <NewsResult_*.xlsx 가 있는 폴더>
       (폴더를 생략하면 이 파일이 있는 폴더를 읽는다)
"""
import re
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent
OUT = ROOT / "분류결과"
OUT.mkdir(exist_ok=True)

# 1. 월별 분류: 파일 이름의 시작 날짜(YYYYMMDD)에서 년·월을 읽는다
groups = defaultdict(list)
for f in sorted(ROOT.glob("NewsResult_*.xlsx")):
    m = re.fullmatch(r"NewsResult_(\d{6})\d{2}-\d{8}\.xlsx", f.name)
    if m:
        groups[m.group(1)].append(f)          # 예: "202601" -> 1월 파일 목록

months = []
for month, files in sorted(groups.items()):
    df = pd.concat([pd.read_excel(f, dtype=str) for f in files], ignore_index=True)
    df.to_excel(OUT / f"NewsResult_{month}.xlsx", index=False)
    print(month, "파일", len(files), "개 /", len(df), "건")
    months.append(df)

if not months:
    raise SystemExit("NewsResult_*.xlsx 파일을 찾지 못했습니다.")
data = pd.concat(months, ignore_index=True)

# 2. 정제: 빅카인즈 '분석제외' 기사와 중복 제거
data = data[data["분석제외 여부"].isna()]
data = data.drop_duplicates("URL").drop_duplicates("뉴스 식별자")

# 3. 언론사별·월별 분류
data["월"] = data["일자"].str[4:6].astype(int)
table = data.pivot_table(index="언론사", columns="월", values="뉴스 식별자", aggfunc="count", fill_value=0)
table["합계"] = table.sum(axis=1)
table.to_excel(OUT / "언론사x월_기사수.xlsx")
print(table)

# 4. 언론사별 파일로 나눠 저장
for media, part in data.groupby("언론사"):
    part.to_excel(OUT / f"언론사_{media}.xlsx", index=False)
    print(media, len(part), "건")
