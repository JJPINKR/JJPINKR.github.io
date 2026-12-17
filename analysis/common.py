"""분석 스크립트가 함께 쓰는 적재·정제·토큰화·통계 함수

- load_articles: 월별 통합 엑셀을 읽고 정제 (분석제외·URL 중복 제거, 광고성 기사 제외, 기자 이름 수집)
- tokens: 키워드 문자열 → 분석용 단어 집합 (기사 단위 중복 제거)

이 프로젝트에서 '키워드'는 빅카인즈 '특성추출(가중치순 상위 50개)' 항목을 뜻한다(KWCOL).
빅카인즈 '키워드' 항목(본문 명사 전체, ADCOL)은 광고성 기사를 가려낼 때만 쓴다.
- agenda_sets: 통합 분류 → 기사별 경제 의제 집합
- log_odds_z: 정보적 사전분포 로그 오즈비 z값 (Monroe, Colaresi & Quinn, 2008)
"""
import glob
import math
import os
import re

import pandas as pd

MEDIA = ["서울경제", "머니투데이", "매일경제", "헤럴드경제", "한국경제", "아시아경제", "이투데이", "이데일리", "파이낸셜뉴스"]
TRCOL = "특성추출(가중치순 상위 50개)"
KWCOL = TRCOL       # 분석에 쓰는 키워드 = 빅카인즈 특성추출 항목
ADCOL = "키워드"     # 빅카인즈 키워드 항목: 광고성 기사 판별에만 사용

NUMLIKE = re.compile(r"^[\d.,%~\-+/]+[가-힣]{0,2}$")   # 1866억, 11.3%, 4분기 같은 숫자형 토큰
ENGLISH_WORD = re.compile(r"^[a-z]{5,}$")                # company, market 같은 영문 서식어 (ETF·EPS 등 4자 이하 약어는 유지)

# 기사 내용이 아니라 형식(사진 캡션, 저작권 문구, 기사 서식 등)에서 나오는 단어
STOP_FORMAT = {
    "사진", "제공", "기자", "뉴스", "무단", "전재", "재배포", "금지", "저작권", "그래픽", "자료", "출처",
    "이미지", "사진제공", "연합뉴스", "뉴시스", "뉴스1", "게티이미지뱅크", "게티이미지", "클립아트코리아",
    "전경", "왼쪽", "오른쪽", "가운데", "기념촬영",
    # 사진 캡션
    "전광판", "ci", "조감", "조감도", "투시도", "로고", "촬영", "홍보", "기념", "본점", "사옥", "페이지",
    "딜링룸", "딜링", "표시", "포즈", "앞줄", "뒷줄", "기념사진", "캡처",
    # 자동 생성 공시·시세 기사, 속보 표기
    "전년비", "잠정", "계약기간", "계약금액", "배당금총액", "시가배당율", "예정일", "buy", "속보", "상보", "종합",
    # 방송·연재·의견 기사 표기
    "앵커", "출연", "방송", "vs", "칼럼", "기고", "사설", "특파원", "편집", "집슐랭", "부동산atoz", "워치", "클릭",
}
STOP_MEDIA = set(MEDIA) | {"mt", "edaily", "fn", "fnnews", "mk", "hankyung", "asiae", "etoday", "heraldcorp", "sedaily"}
REPORTERS = set()   # load_articles가 기고자 열에서 뽑은 기자 이름으로 채운다

REPORTER_PATTERN = r"([가-힣]{2,4})\s*(?:기자|특파원|선임기자|인턴기자|객원기자|논설위원|위원)"
COLUMNS = ["뉴스 식별자", "일자", "언론사", "기고자", "제목", "통합 분류1", "통합 분류2", "통합 분류3", KWCOL, ADCOL, "URL", "분석제외 여부"]


def load_articles(root, cache=None, extra_cols=()):
    """정제된 기사표와 언론사별 광고성 기사 제외 수를 돌려준다.

    1) 빅카인즈 '분석제외'(중복·예외) 기사 제거  2) URL·뉴스 식별자 중복 제거
    3) 기고자 열에서 기자 이름 수집(REPORTERS)    4) 키워드에 '스탁론'이 든 광고성 기사 제외
    extra_cols: 기본 열 외에 더 읽을 열 (예: TRCOL). 캐시에 그 열이 없으면 원자료를 다시 읽는다.
    """
    cols = COLUMNS + [c for c in extra_cols if c not in COLUMNS]
    df = pd.read_pickle(cache) if cache and os.path.exists(cache) else None
    if df is None or not set(cols) <= set(df.columns):
        files = sorted(glob.glob(os.path.join(root, "월별통합", "*.xlsx")))
        df = pd.concat([pd.read_excel(f, usecols=cols, dtype=str) for f in files], ignore_index=True)
        df = df[df["분석제외 여부"].isna()].drop_duplicates("URL").drop_duplicates("뉴스 식별자").reset_index(drop=True)
        if cache:
            df.to_pickle(cache)
    print("분석 대상 기사", len(df))

    REPORTERS.update(df["기고자"].dropna().str.findall(REPORTER_PATTERN).explode().dropna())
    print("기자 이름", len(REPORTERS), "개 제외")

    is_ad = df[ADCOL].fillna("").str.lower().str.contains("스탁론")
    ad_counts = df[is_ad].groupby("언론사").size().reindex(MEDIA, fill_value=0)
    df = df[~is_ad].reset_index(drop=True)
    print("광고성 기사 제외:", ad_counts[ad_counts > 0].to_dict(), "→ 남은 기사", len(df))
    return df, ad_counts


def tokens(s):
    """키워드(특성추출) 문자열 → 분석용 단어 집합."""
    out = set()
    if not isinstance(s, str):
        return out
    for t in s.split(","):
        t = t.strip(" .·'\"").lower()
        if len(t) < 2 or NUMLIKE.match(t) or t in STOP_FORMAT or t in STOP_MEDIA or t in REPORTERS:
            continue
        if ENGLISH_WORD.match(t):
            continue
        out.add(t)
    return out


def raw_tokens(s):
    """필터 없이 소문자로만 바꾼 단어 집합 (외부 요인 지표처럼 숫자형 단어도 필요할 때)."""
    if not isinstance(s, str):
        return set()
    return {t.strip(" .·'\"").lower() for t in s.split(",") if t.strip()}


def disp(t):
    return t.upper() if t.isascii() and len(t) <= 4 else t


def agenda_sets(df, primary_only):
    """기사별 경제 의제 집합. primary_only면 통합 분류1만, 아니면 분류 1~3을 모두 쓴다."""
    cols = ["통합 분류1"] if primary_only else ["통합 분류1", "통합 분류2", "통합 분류3"]
    return [
        {x.strip()[3:] for x in r if isinstance(x, str) and x.strip().startswith("경제>")}
        for r in df[cols].itertuples(index=False)
    ]


def log_odds_z(yi, yj, aw, ni, nj, a0):
    """집단 i와 j에서 단어의 등장 횟수 yi, yj, 사전 가상 관측치 aw, 집단별 총합 ni, nj, 사전 총합 a0 → z값."""
    d = math.log((yi + aw) / (ni + a0 - yi - aw)) - math.log((yj + aw) / (nj + a0 - yj - aw))
    return d / math.sqrt(1 / (yi + aw) + 1 / (yj + aw))
