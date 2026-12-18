"""보고서 <표 9>의 구간 오즈비와 언론사별 방향 검증, 언론사별 광고성 기사 수

keyword_agenda.py는 키워드-의제 오즈비를 월마다 따로 계산한다. 보고서 <표 9>는 변화 전후를
두 구간(예: 1~2월 → 3~4월)으로 묶어 비교하므로, 이 코드가 그 구간 오즈비를 계산하고
1) 9개 언론사 전체: 구간별 오즈비와 변화 방향
2) 언론사별: 같은 계산을 언론사마다 따로 하여, 전체와 같은 방향으로 변한 언론사 수
   (변화가 특정 언론사의 기사 비중 때문인지 확인)
3) 원인 확인용 기사 제목: 변화 후 구간에서 키워드가 나온 해당 의제 기사 제목을 쌍마다 최대 7건
4) 광고성(스탁론) 기사의 언론사별 제외 수
를 저장한다.

분석 단위와 의제 기준은 keyword_agenda.py와 같다: 통합 분류1이 '경제>'인 기사(기사당 의제 1개).
오즈비는 할데인 보정(모든 칸에 0.5를 더함)을 쓴다.

사용법: python analysis/period_check.py <작업폴더> [캐시파일.pkl]
  결과는 <작업폴더>/분석결과/키워드의제관계/구간오즈비_검증.xlsx 에 저장한다.
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KWCOL, MEDIA, agenda_sets, disp, load_articles, tokens  # noqa: E402

ROOT = sys.argv[1]
CACHE = sys.argv[2] if len(sys.argv) > 2 else None
OUT = os.path.join(ROOT, "분석결과", "키워드의제관계")
os.makedirs(OUT, exist_ok=True)

# (키워드, 의제, 변화 전 월, 변화 후 월): keyword_agenda.py의 06_월별_차이·07_주요키워드_오즈비에서
# 월별 오즈비가 크게 바뀐 쌍을 골라, 바뀌기 전후의 달을 묶었다.
PAIRS = [
    ("중동", "외환", ["01", "02"], ["03", "04"]),
    ("중동", "자동차", ["01", "02"], ["03", "04"]),
    ("상반기", "유통", ["04", "05"], ["07", "08"]),
    ("삼성전기", "증권_증시", ["01"], ["05", "06", "07", "08"]),
    ("esg", "산업_기업", ["03", "04"], ["06", "07"]),
    ("중동", "무역", ["01"], ["06", "07", "08"]),
]
N_TITLES = 7

# ---------------------------------------------------------------- 적재
df, ad_counts = load_articles(ROOT, CACHE)
ag = agenda_sets(df, primary_only=True)
df = df[[len(a) == 1 for a in ag]].reset_index(drop=True)
df["의제"] = [next(iter(a)) for a in ag if len(a) == 1]
df["월"] = df["일자"].str[4:6]
toks = df[KWCOL].map(tokens)
print("1순위 경제 기사", len(df))


def haldane_or(sel, is_agenda, has_kw):
    """sel 기사 안에서 (키워드 유무 × 해당 의제 여부) 2x2 표의 오즈비."""
    a = (sel & is_agenda & has_kw).sum()
    b = (sel & is_agenda & ~has_kw).sum()
    c = (sel & ~is_agenda & has_kw).sum()
    d = (sel & ~is_agenda & ~has_kw).sum()
    return (a + 0.5) * (d + 0.5) / ((b + 0.5) * (c + 0.5)), int(a)


def months_label(ms):
    ms = [int(m) for m in ms]
    return f"{ms[0]}월" if len(ms) == 1 else f"{ms[0]}~{ms[-1]}월"


summary, by_media, titles = [], [], []
for kw, agenda, before, after in PAIRS:
    has_kw = toks.map(lambda t, w=kw: w in t)
    is_agenda = df["의제"] == agenda
    pre, post = df["월"].isin(before), df["월"].isin(after)
    label = f"{disp(kw)}–{agenda}"

    or_pre, a_pre = haldane_or(pre, is_agenda, has_kw)
    or_post, a_post = haldane_or(post, is_agenda, has_kw)
    up = or_post > or_pre

    same = []
    for m in MEDIA:
        mm = df["언론사"] == m
        m_pre, n_pre = haldane_or(pre & mm, is_agenda, has_kw)
        m_post, n_post = haldane_or(post & mm, is_agenda, has_kw)
        agree = (m_post > m_pre) == up
        same.append(agree)
        by_media.append({"쌍": label, "언론사": m, f"변화 전 오즈비": round(m_pre, 2), "변화 후 오즈비": round(m_post, 2),
                         "변화 전 동시 출현 기사": n_pre, "변화 후 동시 출현 기사": n_post, "전체와 같은 방향": "예" if agree else "아니오"})

    summary.append({
        "쌍": label, "키워드": disp(kw), "의제": agenda,
        "변화 전": months_label(before), "변화 후": months_label(after),
        "변화 전 오즈비": round(or_pre, 2), "변화 후 오즈비": round(or_post, 2), "방향": "증가" if up else "감소",
        "변화 전 동시 출현 기사": a_pre, "변화 후 동시 출현 기사": a_post,
        "같은 방향 언론사 수": f"{sum(same)}/{len(MEDIA)}",
        "다른 방향 언론사": ", ".join(m for m, s in zip(MEDIA, same) if not s) or "-",
    })

    hit = df[post & is_agenda & has_kw]
    for _, r in hit.sample(min(N_TITLES, len(hit)), random_state=1).sort_values("일자").iterrows():
        titles.append({"쌍": label, "구간": months_label(after), "일자": r["일자"], "언론사": r["언론사"], "제목": r["제목"]})

summary = pd.DataFrame(summary)
print(summary[["쌍", "변화 전", "변화 후", "변화 전 오즈비", "변화 후 오즈비", "같은 방향 언론사 수", "다른 방향 언론사"]].to_string(index=False))

method = pd.DataFrame({"항목": ["목적", "분석 단위", "오즈비", "구간", "언론사별 검증", "기사 제목", "광고성 기사", "주의"], "내용": [
    "보고서 <표 9>의 구간 오즈비와, 그 변화가 9개 언론사에서 같은 방향인지 확인",
    f"통합 분류1이 경제인 기사 {len(df):,}건 (기사당 의제 1개, keyword_agenda.py와 같음)",
    "할데인 보정 오즈비 (a+0.5)(d+0.5)/[(b+0.5)(c+0.5)]. a=키워드·해당 의제, b=키워드 없음·해당 의제, c=키워드·다른 의제, d=키워드 없음·다른 의제",
    "keyword_agenda.py의 월별 오즈비에서 크게 바뀐 쌍을 골라 변화 전후의 달을 묶음 (PAIRS)",
    "같은 계산을 언론사마다 따로 하여, 오즈비가 전체와 같은 방향(증가/감소)으로 변한 언론사 수를 셈",
    f"변화 후 구간에서 키워드가 나온 해당 의제 기사를 쌍마다 최대 {N_TITLES}건 무작위 추출(random_state=1)",
    "빅카인즈 '키워드' 열에 '스탁론'이 든 기사를 언론사별로 셈 (common.load_articles)",
    "오즈비 변화는 함께 나오는 정도의 변화일 뿐 원인을 증명하지 않음. 원인은 기사 제목으로 확인",
]})
ads = pd.DataFrame({"언론사": MEDIA, "광고성 기사 제외 수": ad_counts.values})
ads.loc[len(ads)] = ["합계", int(ad_counts.sum())]

path = os.path.join(OUT, "구간오즈비_검증.xlsx")
with pd.ExcelWriter(path) as xw:
    method.to_excel(xw, sheet_name="00_방법", index=False)
    summary.to_excel(xw, sheet_name="01_구간오즈비", index=False)
    pd.DataFrame(by_media).to_excel(xw, sheet_name="02_언론사별_방향", index=False)
    pd.DataFrame(titles).to_excel(xw, sheet_name="03_기사제목_표본", index=False)
    ads.to_excel(xw, sheet_name="04_광고성기사_언론사별", index=False)
print("저장:", path)
