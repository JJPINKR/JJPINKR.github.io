"""의제별 특성추출 키워드 포함률 Top10

각 의제(1순위 분류)에 속한 기사만 모아, 특성추출 단어가 그 의제 기사 중 몇 %에 들어 있는지(포함률)를 센다.

  포함률 = 그 단어가 특성추출에 든 고유 기사 수 ÷ 그 의제의 전체 기사 수

포함률 상위 단어에는 '미국·한국·관계자'처럼 어느 의제에나 많이 나오는 범용어가 섞인다.
그래서 두 가지를 함께 낸다.
  1) 포함률 Top10: 그 의제 기사에 가장 많이 들어간 단어 + 다른 의제 대비 배율
  2) 특징어 Top10: 다른 의제 전체와 비교한 로그 오즈비 z값(Monroe 외, 2008) 상위 단어
     (그 의제 기사 중 MIN_SHARE% 이상에 나온 단어만)

사용법: python analysis/agenda_traits.py <작업폴더> [캐시파일.pkl]
  <작업폴더>/월별통합/*.xlsx 를 읽고 <작업폴더>/분석결과/의제별특성추출/ 에 결과를 저장한다.
"""
import os
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import TRCOL, agenda_sets, disp, load_articles, log_odds_z, tokens  # noqa: E402

ROOT = sys.argv[1]
CACHE = sys.argv[2] if len(sys.argv) > 2 else None
OUT = os.path.join(ROOT, "분석결과", "의제별특성추출")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

TOP_N = 10
ALPHA_SCALE = 0.01   # 사전분포: 전체 빈도의 1%를 가상 관측치로 더함 (keyword_compare와 같음)
MIN_TOTAL = 50       # 전체에서 50개 이상 기사에 나온 단어만 특징어 비교
MIN_SHARE = 3.0      # 특징어: 그 의제 기사 중 3% 이상에 나온 단어만
HIGH_RATIO = 2.0     # 그래프에서 다른 의제 대비 2배 이상인 단어를 강조

# ---------------------------------------------------------------- 1. 적재·정제
df, AD_COUNTS = load_articles(ROOT, CACHE, extra_cols=[TRCOL])
ags = agenda_sets(df, primary_only=True)          # 1순위 분류는 기사당 하나
df["의제"] = [next(iter(a)) if a else None for a in ags]
df = df[df["의제"].notna()].reset_index(drop=True)
print("1순위 경제 의제가 있는 기사", len(df))

# ---------------------------------------------------------------- 2. 의제별 단어 포함 기사 수
cnt, n_docs = {}, Counter()
for a, s in zip(df["의제"], df[TRCOL]):
    cnt.setdefault(a, Counter()).update(tokens(s))
    n_docs[a] += 1
AGENDAS = sorted(n_docs, key=lambda a: -n_docs[a])
total = sum(cnt.values(), Counter())
N = sum(n_docs.values())

vocab = [w for w, c in total.items() if c >= MIN_TOTAL]
alpha = {w: total[w] * ALPHA_SCALE for w in vocab}
a0 = sum(alpha.values())

rows = []
for a in AGENDAS:
    ya, na = cnt[a], n_docs[a]
    no = N - na
    sa = sum(ya[w] for w in vocab)
    so = sum(total[w] - ya[w] for w in vocab)
    for w in vocab:
        yi, yo = ya[w], total[w] - ya[w]
        if yi == 0:
            continue
        rows.append((a, disp(w), yi, na, yi / na * 100, yo / no * 100, log_odds_z(yi, yo, alpha[w], sa, so, a0)))
T = pd.DataFrame(rows, columns=["의제", "특성추출", "기사수", "의제 기사수", "포함률(%)", "다른 의제 포함률(%)", "z"])
T["차이(%p)"] = T["포함률(%)"] - T["다른 의제 포함률(%)"]
T["배율"] = T["포함률(%)"] / T["다른 의제 포함률(%)"].where(T["다른 의제 포함률(%)"] > 0)

COLS = ["의제", "순위", "특성추출", "포함률(%)", "다른 의제 포함률(%)", "배율", "z", "기사수", "의제 기사수"]
top = (T.sort_values(["의제", "포함률(%)", "특성추출"], ascending=[True, False, True]).groupby("의제").head(TOP_N)
       .assign(순위=lambda d: d.groupby("의제").cumcount() + 1))
feat = (T[(T["z"] > 0) & (T["포함률(%)"] >= MIN_SHARE)].sort_values(["의제", "z"], ascending=[True, False]).groupby("의제").head(TOP_N)
        .assign(순위=lambda d: d.groupby("의제").cumcount() + 1))
order = {a: i for i, a in enumerate(AGENDAS)}
top = top.sort_values(["의제", "순위"], key=lambda s: s.map(order) if s.name == "의제" else s)[COLS]
feat = feat.sort_values(["의제", "순위"], key=lambda s: s.map(order) if s.name == "의제" else s)[COLS]


def wide(t):
    w = t.assign(v=lambda d: d["특성추출"] + " (" + d["포함률(%)"].round(1).astype(str) + "%)")
    return w.pivot(index="순위", columns="의제", values="v").reindex(columns=AGENDAS)


# 여러 의제의 포함률 Top10에 함께 든 단어 = 의제를 가리지 않는 범용어
common = (top.groupby("특성추출").agg(Top10_의제수=("의제", "size"), 의제=("의제", lambda s: ", ".join(s)))
          .sort_values("Top10_의제수", ascending=False).reset_index())
common = common[common["Top10_의제수"] >= 3]

# ---------------------------------------------------------------- 3. 엑셀
xl = os.path.join(OUT, "의제별_특성추출.xlsx")
with pd.ExcelWriter(xl, engine="openpyxl") as w:
    pd.DataFrame({
        "항목": ["대상", "의제", "단어", "포함률", "다른 의제 포함률·배율", "특징어", "제외 기사", "제외 단어"],
        "내용": [
            f"1순위(통합 분류1) 경제 의제가 있는 기사 {N:,}건",
            "통합 분류1만 사용 (2·3순위에는 의제와 무관한 기사가 섞임). 의제별 기사 수: "
            + ", ".join(f"{a} {n_docs[a]:,}" for a in AGENDAS),
            f"'{TRCOL}' 열을 쉼표로 나누고 기사 단위로 중복 제거",
            "그 단어가 든 고유 기사 수 ÷ 그 의제 전체 기사 수",
            "같은 단어가 나머지 13개 의제 기사에 든 비율, 그리고 '포함률 ÷ 다른 의제 포함률'",
            f"정보적 사전분포 로그 오즈비 z값 상위 {TOP_N}개 (사전분포 = 전체 빈도의 {ALPHA_SCALE:.0%}, "
            f"전체 {MIN_TOTAL}건 이상 단어, 그 의제 기사 {MIN_SHARE}% 이상)",
            "키워드에 '스탁론'이 든 광고성 기사: " + ", ".join(f"{m} {c:,}건" for m, c in AD_COUNTS.items() if c > 0),
            "숫자형 토큰, 1글자, 5자 이상 영문 단어, 언론사명, 기자 이름, 사진·저작권·기사 서식 문구 (common.py)",
        ],
    }).to_excel(w, sheet_name="00_기준", index=False)
    wide(top).to_excel(w, sheet_name="01_포함률Top10")
    top.round(2).to_excel(w, sheet_name="02_포함률Top10(상세)", index=False)
    wide(feat).to_excel(w, sheet_name="03_특징어Top10")
    feat.round(2).to_excel(w, sheet_name="04_특징어Top10(상세)", index=False)
    common.to_excel(w, sheet_name="05_여러의제공통어", index=False)
    for ws in w.book.worksheets:
        ws.freeze_panes = "B2"
        for col in ws.columns:
            width = max((len(str(c.value)) if c.value is not None else 0) for c in col[:300])
            ws.column_dimensions[col[0].column_letter].width = min(max(8, width * 1.5 + 2), 80)

# ---------------------------------------------------------------- 4. 그래프 (14개 의제, 4x4)
ORANGE, GRAY = "#D9711C", "#AFB1B4"


def grid(t, fname, title):
    fig, axes = plt.subplots(4, 4, figsize=(17, 16))
    for ax, a in zip(axes.ravel(), AGENDAS):
        d = t[t["의제"] == a].iloc[::-1]
        ax.barh(d["특성추출"], d["포함률(%)"], color=[ORANGE if r >= HIGH_RATIO else GRAY for r in d["배율"].fillna(99)])
        ax.barh(d["특성추출"], d["다른 의제 포함률(%)"], height=0.25, color="#14213D")
        for yv, (v, r) in enumerate(zip(d["포함률(%)"], d["배율"])):
            ax.text(v, yv, f" {v:.1f}" + (f" (×{r:.1f})" if pd.notna(r) else ""), va="center", fontsize=8)
        ax.set_xlim(0, d["포함률(%)"].max() * 1.45)
        ax.set_title(f"{a} (기사 {n_docs[a]:,}건)", fontsize=12)
        ax.tick_params(axis="y", labelsize=10)
        ax.grid(axis="x", alpha=0.3)
    for ax in axes.ravel()[len(AGENDAS):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=14, y=1.0)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=110, bbox_inches="tight")
    plt.close(fig)


NOTE = f"막대 = 그 의제 기사 중 포함률(%), 가는 남색 막대 = 다른 의제 기사 중 포함률, 주황 = 다른 의제 대비 {HIGH_RATIO:.0f}배 이상"
grid(top, "01_의제별_특성추출_포함률Top10.png", f"의제별 특성추출 포함률 상위 {TOP_N}개 — {NOTE}")
grid(feat, "02_의제별_특성추출_특징어Top10.png", f"의제별 특성추출 특징어 상위 {TOP_N}개 (다른 의제 대비 로그 오즈비 z) — {NOTE}")

print("저장:", xl)
pd.set_option("display.width", 250)
print(wide(top).to_string())
print(wide(feat).to_string())
print(common.to_string(index=False))
