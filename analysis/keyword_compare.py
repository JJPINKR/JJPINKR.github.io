"""같은 의제 안에서 언론사별로 강조·축소한 키워드 비교

각 의제(예: 부동산)에 속한 기사만 모은 뒤, 한 언론사와 나머지 8개사를 비교한다.
단어별로 '그 단어가 들어간 기사 수'를 세고, 정보적 사전분포를 쓴 로그 오즈비
(Monroe, Colaresi & Quinn, 2008)의 z값으로 강조(+)·축소(-)를 판단한다.
모든 언론사가 비슷하게 쓰는 범용어는 z값이 0에 가까워 자연스럽게 걸러진다.

사용법: python analysis/keyword_compare.py <작업폴더> [캐시파일.pkl]
  <작업폴더>/월별통합/*.xlsx 를 읽고 <작업폴더>/분석결과/키워드비교/ 에 결과를 저장한다.
"""
import glob
import os
import sys
from collections import Counter, defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KWCOL, MEDIA, REPORTERS, STOP_FORMAT, agenda_sets, disp, load_articles, log_odds_z, tokens  # noqa: E402

ROOT = sys.argv[1]
CACHE = sys.argv[2] if len(sys.argv) > 2 else None
OUT = os.path.join(ROOT, "분석결과", "키워드비교")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------- 설정
ALPHA_SCALE = 0.01      # 사전분포 크기: 의제 전체 빈도의 1%를 가상 관측치로 더함
MIN_TOTAL = 50          # 의제 안에서 최소 50개 기사에 나온 단어만 비교
MIN_SHARE_UP = 1.0      # 강조어: 해당 언론사 기사 중 1% 이상에 등장
MIN_SHARE_DOWN = 2.0    # 축소어: 다른 언론사 기사 중 2% 이상에 등장
TOP_N = 10
HOUSE_Z = 4.0          # 매체 형식어: 한 의제에서 z가 이 값 이상이면 '특징어로 잡힘'
HOUSE_RATIO = 0.6      # 단어가 비교된 의제 중 60% 이상에서 특징어로 잡히면 매체 형식어
HOUSE_MIN = 5          # 그리고 최소 5개 의제 이상

# ---------------------------------------------------------------- 1. 적재·정제 (common.load_articles)
df, AD_COUNTS = load_articles(ROOT, CACHE)

# 의제: 1순위 분류(통합 분류1)만 사용. 2·3순위 분류에는 의제와 무관한 기사가 섞여
# (예: 부동산 2순위로 분류된 배당 공시 기사) 의제 안 비교를 흐리기 때문이다.
PRIMARY_ONLY = True
agendas = agenda_sets(df, PRIMARY_ONLY)
print("의제가 있는 기사", sum(1 for a in agendas if a))

# ---------------------------------------------------------------- 2. 의제×언론사별 단어 포함 기사 수
y = defaultdict(Counter)      # (의제, 언론사) -> 단어별 기사 수
n_docs = Counter()            # (의제, 언론사) -> 기사 수
for ags, media, kw in zip(agendas, df["언론사"], df[KWCOL]):
    tk = tokens(kw)
    for a in ags:
        y[(a, media)].update(tk)
        n_docs[(a, media)] += 1

AGENDAS = sorted({a for a, _ in n_docs}, key=lambda a: -sum(n_docs[(a, m)] for m in MEDIA))


def compare(agenda, exclude=frozenset()):
    """언론사 하나 vs 나머지 8개사: 단어별 z값과 비율 차이."""
    total = sum((y[(agenda, m)] for m in MEDIA), Counter())
    docs_total = sum(n_docs[(agenda, m)] for m in MEDIA)
    vocab = [w for w, c in total.items() if c >= MIN_TOTAL and w not in exclude]
    alpha = {w: total[w] * ALPHA_SCALE for w in vocab}
    a0 = sum(alpha.values())
    rows = []
    for m in MEDIA:
        ym = y[(agenda, m)]
        dm = n_docs[(agenda, m)]
        dr = docs_total - dm
        nm = sum(ym[w] for w in vocab)
        nr = sum(total[w] - ym[w] for w in vocab)
        for w in vocab:
            yi, yj, aw = ym[w], total[w] - ym[w], alpha[w]
            z = log_odds_z(yi, yj, aw, nm, nr, a0)
            rows.append((m, w, disp(w), z, yi, dm, yi / dm * 100, yj / dr * 100))
    t = pd.DataFrame(rows, columns=["언론사", "w", "키워드", "z", "해당사 기사수", "해당사 의제기사수", "해당사 비율(%)", "다른 8개사 비율(%)"])
    t["차이(%p)"] = t["해당사 비율(%)"] - t["다른 8개사 비율(%)"]
    t["배율"] = t["해당사 비율(%)"] / t["다른 8개사 비율(%)"].where(t["다른 8개사 비율(%)"] > 0)
    t.insert(0, "의제", agenda)
    return t


def pick(t):
    up = t[(t["z"] > 0) & (t["해당사 비율(%)"] >= MIN_SHARE_UP)].sort_values(["z", "키워드"], ascending=[False, True])
    down = t[(t["z"] < 0) & (t["다른 8개사 비율(%)"] >= MIN_SHARE_DOWN)].sort_values(["z", "키워드"])
    parts = []
    for m in MEDIA:
        u = up[up["언론사"] == m].head(TOP_N).assign(구분="강조", 순위=range(1, TOP_N + 1)[: min(TOP_N, (up["언론사"] == m).sum())])
        d = down[down["언론사"] == m].head(TOP_N).assign(구분="축소", 순위=range(1, TOP_N + 1)[: min(TOP_N, (down["언론사"] == m).sum())])
        parts += [u, d]
    out = pd.concat(parts, ignore_index=True)
    cols = ["의제", "언론사", "구분", "순위", "키워드", "z", "해당사 비율(%)", "다른 8개사 비율(%)", "차이(%p)", "배율", "해당사 기사수", "해당사 의제기사수"]
    return out[cols]


# 1차 비교: 의제와 상관없이 한 언론사에서 늘 튀는 단어 = 매체 형식어(연재명, 바이라인, 안내 문구 등)
first = pd.concat([compare(a) for a in AGENDAS], ignore_index=True)
first["hit"] = (first["z"] >= HOUSE_Z) & (first["해당사 비율(%)"] >= MIN_SHARE_UP)
hs = first.groupby(["언론사", "w"]).agg(
    키워드=("키워드", "first"), 특징어_의제수=("hit", "sum"), 비교된_의제수=("hit", "size"),
    평균_해당사비율=("해당사 비율(%)", "mean"), 평균_다른사비율=("다른 8개사 비율(%)", "mean"), 평균_z=("z", "mean"),
).reset_index()
house = hs[(hs["특징어_의제수"] >= HOUSE_MIN) & (hs["특징어_의제수"] >= HOUSE_RATIO * hs["비교된_의제수"])]
house = house.sort_values(["언론사", "평균_z"], ascending=[True, False])
HOUSE = frozenset(house["w"])
print("매체 형식어", len(HOUSE), "개")
for m in MEDIA:
    print(f"  {m}:", ", ".join(house[house["언론사"] == m]["키워드"].head(15)))

# 2차 비교: 매체 형식어를 뺀 뒤 의제 안에서의 강조·축소
results = {a: pick(compare(a, HOUSE)) for a in AGENDAS}

# ---------------------------------------------------------------- 3. 엑셀 저장
summary = []
for a in AGENDAS:
    r = results[a]
    for m in MEDIA:
        s = r[(r["언론사"] == m)]
        summary.append({
            "의제": a,
            "언론사": m,
            "의제 기사수": n_docs[(a, m)],
            "강조 상위5": ", ".join(s[s["구분"] == "강조"]["키워드"].head(5)),
            "축소 상위5": ", ".join(s[s["구분"] == "축소"]["키워드"].head(5)),
        })
summary = pd.DataFrame(summary)

xl = os.path.join(OUT, "의제별_언론사_특징어.xlsx")
with pd.ExcelWriter(xl, engine="openpyxl") as w:
    pd.DataFrame({
        "항목": ["비교 방식", "통계량", "사전분포", "비교 대상 단어", "강조어 조건", "축소어 조건", "제외 기사", "제외 단어", "매체 형식어"],
        "내용": [
            "의제별로 언론사 1곳 vs 나머지 8개사. 의제는 " + ("1순위 분류(통합 분류1)만 사용" if PRIMARY_ONLY else "통합 분류 1~3 모두 사용"),
            "정보적 사전분포 로그 오즈비 z값 (Monroe 외, 2008). |z|>1.96이면 5% 수준에서 유의",
            f"의제 전체 단어 빈도의 {ALPHA_SCALE:.0%}",
            f"의제 안에서 {MIN_TOTAL}개 이상 기사에 등장한 단어",
            f"z>0, 해당 언론사 기사 중 {MIN_SHARE_UP}% 이상에 등장",
            f"z<0, 다른 8개사 기사 중 {MIN_SHARE_DOWN}% 이상에 등장",
            "키워드에 '스탁론'이 포함된 광고성 기사: " + ", ".join(f"{m} {c:,}건" for m, c in AD_COUNTS.items() if c > 0),
            "숫자형 토큰, 1글자, 5자 이상 영문 단어, 언론사명, 기고자 열에서 뽑은 기자 이름 " + f"{len(REPORTERS):,}개, "
            "사진·저작권·캡션·기사 서식 문구(" + ", ".join(sorted(STOP_FORMAT)) + ")",
            f"한 언론사에서 비교된 의제의 {HOUSE_RATIO:.0%} 이상(최소 {HOUSE_MIN}개)에서 z≥{HOUSE_Z}인 단어 {len(HOUSE)}개. "
            "의제와 무관한 연재명·바이라인·안내 문구로 보고 2차 비교에서 제외 ('02_매체형식어' 시트)",
        ],
    }).to_excel(w, sheet_name="00_방법", index=False)
    summary.to_excel(w, sheet_name="01_요약", index=False)
    house.drop(columns=["w"]).round(2).to_excel(w, sheet_name="02_매체형식어", index=False)
    for i, a in enumerate(AGENDAS, 3):
        results[a].round(2).to_excel(w, sheet_name=f"{i:02d}_{a}"[:31], index=False)
    for ws in w.book.worksheets:
        ws.freeze_panes = "A2"
        for col in ws.columns:
            width = max((len(str(c.value)) if c.value is not None else 0) for c in col[:200])
            ws.column_dimensions[col[0].column_letter].width = min(max(8, width * 1.5 + 2), 70)

# ---------------------------------------------------------------- 4. 그래프: 의제별 3x3 (강조 5 / 축소 5)
ORANGE, BLUE = "#D9711C", "#2F5DA8"
FOCUS = [a for a in ["증권_증시", "유통", "자동차", "금융_재테크", "반도체", "부동산"] if a in AGENDAS]
for old in glob.glob(os.path.join(OUT, "특징어_*.png")):
    os.remove(old)
for a in FOCUS:
    r = results[a]
    fig, axes = plt.subplots(3, 3, figsize=(16, 14))
    for ax, m in zip(axes.ravel(), MEDIA):
        s = r[r["언론사"] == m]
        up = s[s["구분"] == "강조"].head(5)
        dn = s[s["구분"] == "축소"].head(5)
        d = pd.concat([dn.iloc[::-1], up.iloc[::-1]])
        labels = [f"{k}" for k in d["키워드"]]
        colors = [ORANGE if v > 0 else BLUE for v in d["차이(%p)"]]
        ax.barh(range(len(d)), d["차이(%p)"], color=colors)
        ax.set_yticks(range(len(d)), labels, fontsize=10)
        ax.axvline(0, color="#888", lw=0.8)
        for yv, (v, z) in enumerate(zip(d["차이(%p)"], d["z"])):
            ax.text(v, yv, f" {v:+.1f}" if v > 0 else f"{v:+.1f} ", va="center", ha="left" if v > 0 else "right", fontsize=8)
        lim = max(1, d["차이(%p)"].abs().max() * 1.35)
        ax.set_xlim(-lim, lim)
        ax.set_title(f"{m} (기사 {n_docs[(a, m)]:,}건)", fontsize=12)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle(f"[{a}] 의제 안에서 언론사별 강조(주황)·축소(파랑) 키워드 — 다른 8개사 대비 포함 비율 차이(%p)", fontsize=14, y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"특징어_{FOCUS.index(a) + 1}_{a}.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)

print("저장:", xl)
pd.set_option("display.width", 250)
print(summary[summary["의제"].isin(FOCUS)].to_string(index=False))
