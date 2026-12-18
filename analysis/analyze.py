"""2026년 1~9월 경제일간지 경제뉴스 의제·키워드 분석 (프로젝트 계획서 기준)

키워드는 빅카인즈 '특성추출(가중치순 상위 50개)' 항목을 쓰며, 정제 규칙(common.tokens)과 광고성 기사 제외는 다른 분석 코드와 같다.

사용법: python analysis/analyze.py <작업폴더>
  <작업폴더>/월별통합/*.xlsx (빅카인즈 월별 통합 파일)을 읽고, <작업폴더>/분석결과/ 에 표와 그래프를 저장한다.
"""
import glob
import os
import re
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402
from common import ADCOL, KWCOL, disp, tokens  # noqa: E402

ROOT = sys.argv[1]
OUT = os.path.join(ROOT, "분석결과")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 110

MEDIA = ["서울경제", "머니투데이", "매일경제", "헤럴드경제", "한국경제", "아시아경제", "이투데이", "이데일리", "파이낸셜뉴스"]

# ------------------------------------------------------------------ 1. 적재·정제
cols = ["뉴스 식별자", "일자", "언론사", "기고자", "제목", "통합 분류1", "통합 분류2", "통합 분류3", KWCOL, ADCOL, "URL", "분석제외 여부"]
raw = pd.concat(
    [pd.read_excel(f, usecols=cols, dtype=str) for f in sorted(glob.glob(os.path.join(ROOT, "월별통합", "*.xlsx")))],
    ignore_index=True,
)
log = [("원자료 기사 수", len(raw))]
df = raw[raw["분석제외 여부"].isna()]
log.append(("빅카인즈 '분석제외'(중복·예외) 제거 후", len(df)))
df = df.drop_duplicates("URL")
log.append(("URL 중복 제거 후", len(df)))
df = df.drop_duplicates("뉴스 식별자")
log.append(("뉴스 식별자 중복 제거 후", len(df)))
common.REPORTERS.update(df["기고자"].dropna().str.findall(common.REPORTER_PATTERN).explode().dropna())
df = df[~df[ADCOL].fillna("").str.lower().str.contains("스탁론")]
log.append(("광고성(스탁론) 기사 제외 후 (= 최종 분석 대상)", len(df)))
df = df.reset_index(drop=True)
df["월"] = df["일자"].str[:6].map(lambda s: f"{int(s[4:])}월")
MONTHS = [f"{i}월" for i in range(1, 10)]


def cats(row):
    return {x.strip()[3:] for x in row if isinstance(x, str) and x.strip().startswith("경제>")}


df["의제"] = [cats(r) for r in df[["통합 분류1", "통합 분류2", "통합 분류3"]].itertuples(index=False)]
log.append(("경제 분류가 없는 기사", int((df["의제"].str.len() == 0).sum())))
N_ALL = len(df)
N_MM = df.groupby(["언론사", "월"]).size()
N_M = df.groupby("월").size()
N_MEDIA = df.groupby("언론사").size()

# ------------------------------------------------------------------ 2. 의제 분석
ag = df[["언론사", "월", "의제"]].explode("의제").dropna(subset=["의제"])
ag_all = ag.groupby("의제").size()
AGENDAS = ag_all.sort_values(ascending=False).index.tolist()

ag_media_n = ag.groupby(["의제", "언론사"]).size().unstack(fill_value=0).reindex(index=AGENDAS, columns=MEDIA)
ag_media_pct = ag_media_n.div(N_MEDIA.reindex(MEDIA), axis=1) * 100
ag_media_pct.insert(0, "전체", ag_all.reindex(AGENDAS) / N_ALL * 100)
ag_media_n.insert(0, "전체", ag_all.reindex(AGENDAS))

ag_month_n = ag.groupby(["의제", "월"]).size().unstack(fill_value=0).reindex(index=AGENDAS, columns=MONTHS)
ag_month_pct = ag_month_n.div(N_M.reindex(MONTHS), axis=1) * 100

ag_mm = ag.groupby(["언론사", "월", "의제"]).size().rename("기사수").reset_index()
ag_mm["전체기사수"] = [N_MM[(a, b)] for a, b in zip(ag_mm["언론사"], ag_mm["월"])]
ag_mm["포함률(%)"] = ag_mm["기사수"] / ag_mm["전체기사수"] * 100


def streak(flags):
    best = cur = 0
    for f in flags:
        cur = cur + 1 if f else 0
        best = max(best, cur)
    return best


def agenda_persist(pct_table):
    top3 = pct_table.rank(axis=0, ascending=False, method="min") <= 3
    above = pct_table.gt(pct_table.mean(axis=1), axis=0)
    out = pd.DataFrame(
        {
            "월평균 포함률(%)": pct_table.mean(axis=1),
            "최고 포함률(%)": pct_table.max(axis=1),
            "최고 월": pct_table.idxmax(axis=1),
            "최고 월 급증폭(평균 대비 %p)": pct_table.max(axis=1) - pct_table.mean(axis=1),
            "평균 초과 월수": above.sum(axis=1),
            "평균 초과 최대 연속 월수": above.apply(lambda r: streak(r[MONTHS].tolist()), axis=1),
            "평균 초과 월": above.apply(lambda r: ", ".join(mo for mo in MONTHS if r[mo]), axis=1),
            "월별 상위3 의제 포함 월수": top3.sum(axis=1),
            "상위3 최대 연속 월수": top3.apply(lambda r: streak(r[MONTHS].tolist()), axis=1),
        }
    )
    return out


ag_persist_all = agenda_persist(ag_month_pct).sort_values("월평균 포함률(%)", ascending=False)
rows = []
for m in MEDIA:
    t = ag_mm[ag_mm["언론사"] == m].pivot(index="의제", columns="월", values="포함률(%)").reindex(index=AGENDAS, columns=MONTHS).fillna(0)
    p = agenda_persist(t)
    p.insert(0, "언론사", m)
    rows.append(p.reset_index())
ag_persist_media = pd.concat(rows, ignore_index=True)

# ------------------------------------------------------------------ 3. 키워드 분석
def count_tokens(col):
    by = {}
    for (m, mo), idx in df.groupby(["언론사", "월"]).groups.items():
        c = Counter()
        for s in df.loc[idx, col]:
            c.update(tokens(s))
        by[(m, mo)] = c
    return by


def top10(counter, n):
    items = sorted(counter.items(), key=lambda x: (-x[1], x[0]))[:10]
    return [(disp(t), c, c / n * 100) for t, c in items]


def analyze(col, label):
    by = count_tokens(col)
    by_media = {m: sum((by[(m, mo)] for mo in MONTHS), Counter()) for m in MEDIA}
    by_month = {mo: sum((by[(m, mo)] for m in MEDIA), Counter()) for mo in MONTHS}
    allc = sum(by_media.values(), Counter())

    def long(sel):
        rows = []
        for key, (counter, n) in sel.items():
            for r, (t, c, p) in enumerate(top10(counter, n), 1):
                rows.append((*key, r, t, c, n, p))
        return rows

    # 언론사별(전기간)
    media_long = pd.DataFrame(long({(m,): (by_media[m], N_MEDIA[m]) for m in MEDIA}), columns=["언론사", "순위", label, "기사수", "전체기사수", "비율(%)"])
    media_wide = media_long.assign(v=lambda d: d[label] + " (" + d["비율(%)"].round(1).astype(str) + "%)").pivot(index="순위", columns="언론사", values="v")[MEDIA]
    # 월별(전체 언론사)
    month_long = pd.DataFrame(long({(mo,): (by_month[mo], N_M[mo]) for mo in MONTHS}), columns=["월", "순위", label, "기사수", "전체기사수", "비율(%)"])
    month_wide = month_long.assign(v=lambda d: d[label] + " (" + d["비율(%)"].round(1).astype(str) + "%)").pivot(index="순위", columns="월", values="v")[MONTHS]
    # 언론사×월
    mm_long = pd.DataFrame(long({(m, mo): (by[(m, mo)], N_MM[(m, mo)]) for m in MEDIA for mo in MONTHS}), columns=["언론사", "월", "순위", label, "기사수", "전체기사수", "비율(%)"])

    # 지속성: 월별 상위10 포함 월수 (전체 / 언론사별)
    def persist(sel_keys, getc, getn, extra=None):
        hits = {}
        for mo in MONTHS:
            for t, c, p in top10(getc(mo), getn(mo)):
                hits.setdefault(t, {})[mo] = p
        rows = []
        for t, d in hits.items():
            tl = t.lower()
            shares = [getc(mo)[tl] / getn(mo) * 100 for mo in MONTHS]
            rows.append(
                {
                    label: t,
                    "월별 상위10 포함 월수": len(d),
                    "최대 연속 월수": streak([mo in d for mo in MONTHS]),
                    "월평균 비율(%)": np.mean(shares),
                    "최고 비율(%)": max(shares),
                    "최고 월": MONTHS[int(np.argmax(shares))],
                    "상위10 포함 월": ", ".join(mo for mo in MONTHS if mo in d),
                }
            )
        return pd.DataFrame(rows).sort_values(["월별 상위10 포함 월수", "월평균 비율(%)"], ascending=False)

    persist_all = persist(None, lambda mo: by_month[mo], lambda mo: N_M[mo])
    parts = []
    for m in MEDIA:
        p = persist(None, lambda mo, m=m: by[(m, mo)], lambda mo, m=m: N_MM[(m, mo)])
        p.insert(0, "언론사", m)
        parts.append(p)
    persist_media = pd.concat(parts, ignore_index=True)

    # 월별 추이 (전체)용 시계열
    def series(tok):
        tl = tok.lower()
        return [by_month[mo][tl] / N_M[mo] * 100 for mo in MONTHS]

    return dict(media_long=media_long, media_wide=media_wide, month_long=month_long, month_wide=month_wide, mm_long=mm_long,
                persist_all=persist_all, persist_media=persist_media, series=series, by_media=by_media, by_month=by_month, label=label)


KW = analyze(KWCOL, "키워드")

# 월별 급등 키워드: 빈도 상위는 '시장·확대·기업' 같은 일반어가 매달 차지하므로,
# 어느 달에 MIN_PEAK% 이상 나온 단어 가운데 최고 월 비율이 9개월 평균의 몇 배인지(급등 배율)로 순위를 매긴다.
MIN_PEAK = 1.0   # 특성추출은 기사당 50개라 월 포함률이 낮으므로 1% 기준
_bm = KW["by_month"]
_words = {w for mo in MONTHS for w, c in _bm[mo].items() if c / N_M[mo] * 100 >= MIN_PEAK}
_rows = []
for w in _words:
    sh = [_bm[mo][w] / N_M[mo] * 100 for mo in MONTHS]
    k = int(np.argmax(sh))
    _rows.append({"키워드": disp(w), "월평균 비율(%)": np.mean(sh), "최고 비율(%)": sh[k], "최고 월": MONTHS[k],
                  "급등 배율": sh[k] / np.mean(sh), **dict(zip(MONTHS, sh))})
SPIKE = pd.DataFrame(_rows).sort_values("급등 배율", ascending=False).reset_index(drop=True)

# ------------------------------------------------------------------ 4. 엑셀 저장
overview = pd.DataFrame(log, columns=["단계", "기사 수"])
media_cnt = N_MEDIA.reindex(MEDIA).rename("분석 대상 기사 수").to_frame().T
month_cnt = N_M.reindex(MONTHS).rename("분석 대상 기사 수").to_frame().T
mm_cnt = N_MM.unstack().reindex(index=MEDIA, columns=MONTHS)

sheets = {
    "00_자료개요": None,
    "01_의제_언론사별(%)": ag_media_pct.round(2),
    "02_의제_언론사별(건)": ag_media_n,
    "03_의제_월별(%)": ag_month_pct.round(2),
    "04_의제_언론사x월": ag_mm,
    "05_의제_지속성(전체)": ag_persist_all.round(2),
    "06_의제_지속성(언론사)": ag_persist_media.round(2),
    "07_키워드_언론사Top10": KW["media_wide"],
    "08_키워드_언론사Top10(상세)": KW["media_long"].round(2),
    "09_키워드_월별Top10": KW["month_wide"],
    "10_키워드_월별Top10(상세)": KW["month_long"].round(2),
    "11_키워드_언론사x월Top10": KW["mm_long"].round(2),
    "12_키워드_지속성(전체)": KW["persist_all"].round(2),
    "13_키워드_지속성(언론사)": KW["persist_media"].round(2),
    "14_키워드_월별급등": SPIKE.round(2),
}
xl = os.path.join(OUT, "분석결과표.xlsx")
with pd.ExcelWriter(xl, engine="openpyxl") as w:
    r = 0
    overview.to_excel(w, sheet_name="00_자료개요", index=False, startrow=r)
    r += len(overview) + 3
    media_cnt.to_excel(w, sheet_name="00_자료개요", startrow=r)
    r += 4
    month_cnt.to_excel(w, sheet_name="00_자료개요", startrow=r)
    r += 4
    mm_cnt.to_excel(w, sheet_name="00_자료개요", startrow=r)
    for name, t in sheets.items():
        if t is None:
            continue
        keep_index = name[:2] in {"01", "02", "03", "05", "07", "09"}
        t.to_excel(w, sheet_name=name[:31], index=keep_index)
    from openpyxl.styles import Font
    for ws in w.book.worksheets:
        ws.freeze_panes = "B2" if ws.title != "00_자료개요" else None
        for c in ws[1]:
            c.font = Font(bold=True)
        for col in ws.columns:
            width = max((len(str(c.value)) if c.value is not None else 0) for c in col[:300])
            ws.column_dimensions[col[0].column_letter].width = min(max(10, width * 1.6 + 2), 60)

# ------------------------------------------------------------------ 5. 그래프
C = plt.cm.tab10.colors


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight")
    plt.close(fig)


# 5-1 의제 × 언론사 히트맵
fig, ax = plt.subplots(figsize=(11, 6.5))
hm = ag_media_pct
im = ax.imshow(hm.values, cmap="Blues", aspect="auto")
ax.set_xticks(range(hm.shape[1]), hm.columns, rotation=30)
ax.set_yticks(range(hm.shape[0]), hm.index)
for i in range(hm.shape[0]):
    for j in range(hm.shape[1]):
        v = hm.values[i, j]
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=8, color="white" if v > hm.values.max() * 0.55 else "black")
ax.set_title("언론사별 경제 의제 포함률(%) — 해당 언론사 전체 경제뉴스 대비 (복수 분류 허용)")
fig.colorbar(im, ax=ax, shrink=0.8)
save(fig, "01_의제_언론사별_히트맵.png")

# 5-2 월별 의제 추이 (전체)
fig, ax = plt.subplots(figsize=(11, 6))
for i, a in enumerate(AGENDAS[:8]):
    ax.plot(MONTHS, ag_month_pct.loc[a], marker="o", label=a, color=C[i])
ax.set_ylabel("포함률(%)")
ax.set_title("월별 주요 경제 의제 포함률 추이 (상위 8개 의제, 9개 언론사 전체)")
ax.legend(ncol=4, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.08))
ax.grid(alpha=0.3)
save(fig, "02_의제_월별추이_전체.png")

# 5-3 언론사별 월별 의제 추이 (상위 5개)
fig, axes = plt.subplots(3, 3, figsize=(15, 11), sharey=True)
for ax, m in zip(axes.ravel(), MEDIA):
    t = ag_mm[ag_mm["언론사"] == m].pivot(index="의제", columns="월", values="포함률(%)").reindex(index=AGENDAS, columns=MONTHS).fillna(0)
    for i, a in enumerate(AGENDAS[:5]):
        ax.plot(MONTHS, t.loc[a], marker="o", ms=3, label=a, color=C[i])
    ax.set_title(m)
    ax.grid(alpha=0.3)
    ax.tick_params(axis="x", labelsize=8)
axes[0, 0].legend(fontsize=8)
fig.suptitle("언론사별 월별 의제 포함률(%) 추이 — 전체 상위 5개 의제", y=1.0)
save(fig, "03_의제_월별추이_언론사별.png")


# 5-4 언론사별 Top10 막대
def media_bars(R, fname, title):
    fig, axes = plt.subplots(3, 3, figsize=(15, 13))
    for ax, m in zip(axes.ravel(), MEDIA):
        d = R["media_long"][R["media_long"]["언론사"] == m].sort_values("순위", ascending=False)
        ax.barh(d[R["label"]], d["비율(%)"], color=C[MEDIA.index(m) % 10])
        for y, v in enumerate(d["비율(%)"]):
            ax.text(v, y, f" {v:.1f}", va="center", fontsize=8)
        ax.set_title(m)
        ax.set_xlim(0, d["비율(%)"].max() * 1.18)
    fig.suptitle(title, y=1.0)
    save(fig, fname)


media_bars(KW, "04_키워드_언론사별Top10.png", "언론사별 키워드 상위 10개 — 해당 언론사 전체 기사 중 포함 기사 비율(%)")


# 5-5 월별 추이 + 지속성
def trend(R, fname, title):
    p = R["persist_all"].head(8)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 5.5), gridspec_kw={"width_ratios": [1.6, 1]})
    for i, t in enumerate(p[R["label"]]):
        a1.plot(MONTHS, R["series"](t), marker="o", ms=4, label=t, color=C[i])
    a1.set_ylabel("포함 기사 비율(%)")
    a1.set_title("월별 비율 추이 (상위10 포함 월수 상위 8개)")
    a1.legend(ncol=2, fontsize=9)
    a1.grid(alpha=0.3)
    q = R["persist_all"].head(15).iloc[::-1]
    a2.barh(q[R["label"]], q["월별 상위10 포함 월수"], color="#4c78a8")
    a2.set_xlim(0, 9.6)
    a2.set_title("월별 상위 10개 포함 월수 (최대 9)")
    fig.suptitle(title, y=1.0)
    save(fig, fname)


trend(KW, "06_키워드_월별추이_지속성.png", "키워드 월별 추이와 지속성 (9개 언론사 전체)")

# 5-5b 월별 급등 키워드: 보고서에서 읽기 쉽도록 추이(07a)와 배율 순위(07b)를 따로 그린다
SP_LAB = SPIKE["키워드"].map(lambda t: re.sub(r"[a-z]+", lambda m: m.group().upper(), t))   # 스페이스x → 스페이스X

# 07a: 급등 배율 상위 8개 키워드의 월별 포함률 (각 선의 정점에 이름 표시)
LABEL_OFFSET = {"신년사": (8, -6), "그린란드": (8, -4), "주주총회": (10, -16)}   # 겹치는 이름만 위치 조정
fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
for i in range(8):
    y = SPIKE.loc[i, MONTHS].astype(float).values
    ax.plot(MONTHS, y, marker="o", ms=5, lw=2, color=C[i], label=SP_LAB[i])
    k = int(y.argmax())
    ax.annotate(SP_LAB[i], (k, y[k]), xytext=LABEL_OFFSET.get(SP_LAB[i], (8, 2)), textcoords="offset points",
                fontsize=10, color=C[i], fontweight="bold")
ax.set_ylabel("포함 기사 비율(%)", fontsize=11)
ax.set_title("급등 배율 상위 8개 키워드의 월별 포함률", fontsize=13)
ax.tick_params(labelsize=10)
ax.set_ylim(0, SPIKE.loc[:7, MONTHS].astype(float).values.max() * 1.18)
ax.legend(ncol=4, fontsize=10, loc="upper center", bbox_to_anchor=(0.5, -0.1), frameon=False)
ax.grid(alpha=0.3)
save(fig, "07a_키워드_월별급등_추이.png")

# 07b: 급등 배율 상위 15개 키워드
q = SPIKE.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(10, 5.6), dpi=150)
ax.barh(SP_LAB[q.index] + " (" + q["최고 월"] + ")", q["급등 배율"], color="#4c78a8")
for y, v in enumerate(q["급등 배율"]):
    ax.text(v, y, f" {v:.1f}배", va="center", fontsize=10)
ax.set_xlim(0, q["급등 배율"].max() * 1.15)
ax.set_xlabel("급등 배율 (최고 월 포함률 ÷ 9개월 월평균)", fontsize=11)
ax.set_title(f"급등 배율 상위 15개 키워드 (최고 월 포함률 {MIN_PEAK:.0f}% 이상 단어)", fontsize=13)
ax.tick_params(labelsize=10.5)
ax.grid(axis="x", alpha=0.3)
save(fig, "07b_키워드_월별급등_배율.png")

# 5-6 의제 지속성 (월별 상위3 포함 월수)
fig, ax = plt.subplots(figsize=(10, 5.5))
q = ag_persist_all.iloc[::-1]
q = ag_persist_all.sort_values("최고 월 급증폭(평균 대비 %p)").copy()
ax.barh(q.index, q["최고 월 급증폭(평균 대비 %p)"], color="#59a14f")
for y, (v, k, mo) in enumerate(zip(q["최고 월 급증폭(평균 대비 %p)"], q["평균 초과 월수"], q["최고 월"])):
    ax.text(v, y, f" +{v:.1f}%p ({mo}) · 평균 초과 {k}개월", va="center", fontsize=8)
ax.set_xlim(0, q["최고 월 급증폭(평균 대비 %p)"].max() * 1.7)
ax.set_title("의제별 최고 월 급증폭(9개월 평균 대비)과 평균 초과 월수")
save(fig, "08_의제_지속성.png")

print("DONE", xl)
print(overview.to_string(index=False))
print("\n[의제 언론사별 %]\n", ag_media_pct.round(1).to_string())
print("\n[의제 월별 %]\n", ag_month_pct.round(1).to_string())
print("\n[의제 지속성]\n", ag_persist_all.round(1).to_string())
for R in (KW,):
    print(f"\n[{R['label']} 언론사 Top10]\n", R["media_wide"].to_string())
    print(f"\n[{R['label']} 월별 Top10]\n", R["month_wide"].to_string())
    print("\n[월별 급등]\n", SPIKE.head(25).round(1).to_string())
    print(f"\n[{R['label']} 지속성 상위]\n", R["persist_all"].head(20).round(1).drop(columns=["상위10 포함 월"]).to_string())
