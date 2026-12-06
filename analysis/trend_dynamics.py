"""의제의 시기 변화를 입체적으로 보기: 언제·누가·무엇이·무엇과 함께 움직였나

1) 주 단위 의제 비율과 급증 주 탐지
   의제마다 주별 비율의 중앙값·MAD로 견고한 z값을 계산한다. z≥2인 주를 '급증 주'로,
   z≥1이 이어지면서 급증 주를 포함하는 구간을 '급증 국면'으로 본다.
2) 언론사별 반응 시점
   급증 국면에서 각 언론사 비율이 평소 수준(국면 밖 중앙값)과 정점의 중간을 처음 넘은 주
   (절반 상승 시점)를 비교해, 어느 언론사가 먼저 따라 올라갔는지 본다.
3) 상승의 내용
   같은 의제 기사(1순위 분류)를 급증 국면과 그 밖으로 나눠 키워드를 로그 오즈비로 비교한다.
   급증 국면에 두드러진 단어가 '무엇 때문에 올랐는가'를 보여 준다. 정점 주의 대표 기사 제목도 뽑는다.
4) 외부 요인 지표
   유가·중동, 금리, 관세, 실적 시즌, 수출, 환율, AI 같은 외부 사건을 키워드 묶음으로 정의하고
   주별 등장 비율을 의제 비율과 비교한다(수준 상관과 주간 변화량 상관). 상관은 인과가 아니다.

사용법: python analysis/trend_dynamics.py <작업폴더> [캐시파일.pkl]
  결과는 <작업폴더>/분석결과/시기변화/ 에 저장한다.
"""
import os
import sys
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KWCOL, MEDIA, agenda_sets, disp, load_articles, log_odds_z, raw_tokens, tokens  # noqa: E402

ROOT = sys.argv[1]
CACHE = sys.argv[2] if len(sys.argv) > 2 else None
OUT = os.path.join(ROOT, "분석결과", "시기변화")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# ---------------------------------------------------------------- 설정
SURGE_Z = 2.0          # 급증 주: 견고한 z ≥ 2
EPISODE_Z = 1.0        # 급증 국면: z ≥ 1이 이어지는 구간 (급증 주를 하나 이상 포함)
ALWAYS_FOCUS = ["반도체", "자원"]   # 중간 발표에서 다룬 의제는 항상 포함
N_FOCUS = 6
ALPHA_SCALE = 0.01
MIN_TOTAL = 30
TOP_KW = 15

# 외부 요인 지표: 기사 키워드에 아래 단어 중 하나라도 있으면 해당 지표 기사로 센다
INDICATORS = {
    "유가·중동": {"중동", "이란", "이스라엘", "호르무즈", "유가", "국제유가", "wti", "브렌트유", "원유"},
    "금리·통화정책": {"기준금리", "금통위", "금융통화위원회", "금리인하", "금리인상", "연준", "fomc", "연방준비제도"},
    "관세·통상": {"관세", "상호관세", "보복관세", "무역협상", "통상"},
    "실적 시즌": {"1분기", "2분기", "3분기", "4분기", "잠정실적", "실적발표", "어닝"},
    "수출": {"수출", "수출액", "무역수지", "수출입"},
    "환율": {"환율", "원달러", "원·달러", "원화값", "외환시장"},
    "AI·HBM": {"ai", "인공지능", "hbm", "엔비디아", "데이터센터"},
}

ORANGE, BLUE, GREY, INK = "#D9711C", "#2F5DA8", "#B8BDC7", "#14213D"

# ---------------------------------------------------------------- 1. 적재
df, _ = load_articles(ROOT, CACHE)
dates = pd.to_datetime(df["일자"], format="%Y%m%d")
df["주"] = (dates - pd.to_timedelta(dates.dt.weekday, unit="D")).dt.date   # 그 주의 월요일
WEEKS = sorted(df["주"].unique())
WLAB = [f"{w.month}/{w.day}" for w in WEEKS]
print("주 수", len(WEEKS), WEEKS[0], "~", WEEKS[-1])

ag_all = agenda_sets(df, primary_only=False)   # 비율 추이: 분류 1~3 (결과 1·2와 같은 기준)
ag_pri = agenda_sets(df, primary_only=True)    # 키워드 내용: 1순위 분류 (분류 잡음 감소)
kw_tok = [tokens(s) for s in df[KWCOL]]
kw_raw = [raw_tokens(s) for s in df[KWCOL]]

n_w = df.groupby("주").size().reindex(WEEKS)
n_mw = df.groupby(["언론사", "주"]).size().unstack(fill_value=0).reindex(index=MEDIA, columns=WEEKS, fill_value=0)

ex = pd.DataFrame({"주": df["주"], "언론사": df["언론사"], "의제": ag_all}).explode("의제").dropna(subset=["의제"])
cnt_aw = ex.groupby(["의제", "주"]).size().unstack(fill_value=0).reindex(columns=WEEKS, fill_value=0)
share = cnt_aw.div(n_w, axis=1) * 100                                   # 의제 × 주 (%)
cnt_amw = ex.groupby(["의제", "언론사", "주"]).size()


def robust_z(s):
    med = s.median()
    mad = (s - med).abs().median() * 1.4826
    return (s - med) / (mad if mad > 0 else s.std())


def episodes(z):
    """z≥EPISODE_Z가 이어지는 구간 중 z≥SURGE_Z인 주를 포함하는 것: [(시작 index, 끝 index), ...]"""
    out, start = [], None
    flags = list(z >= EPISODE_Z) + [False]
    for i, f in enumerate(flags):
        if f and start is None:
            start = i
        elif not f and start is not None:
            if (z.iloc[start:i] >= SURGE_Z).any():
                out.append((start, i - 1))
            start = None
    return out


# ---------------------------------------------------------------- 2. 의제 요약과 급증 주
rows, surge_rows, EPI = [], [], {}
for a in share.index:
    s = share.loc[a]
    z = robust_z(s)
    eps = episodes(z)
    EPI[a] = eps
    pk = int(np.argmax(s.values))
    rows.append({
        "의제": a, "주별 중앙값(%)": s.median(), "최고(%)": s.max(), "최고 주": WLAB[pk], "최대 z": z.max(),
        "급증 주 수(z≥2)": int((z >= SURGE_Z).sum()),
        "급증 국면": "; ".join(f"{WLAB[i]}~{WLAB[j]} ({j - i + 1}주)" for i, j in eps),
    })
    for i, w in enumerate(WEEKS):
        if z.iloc[i] >= SURGE_Z:
            surge_rows.append({"의제": a, "주(월요일)": WLAB[i], "비율(%)": s.iloc[i], "중앙값(%)": s.median(), "z": z.iloc[i], "주 전체 기사수": int(n_w.iloc[i])})
summary = pd.DataFrame(rows).sort_values("최대 z", ascending=False)
surges = pd.DataFrame(surge_rows).sort_values(["의제", "주(월요일)"])

FOCUS = list(ALWAYS_FOCUS)
for a in summary["의제"]:
    if len(FOCUS) >= N_FOCUS:
        break
    if a not in FOCUS and EPI[a]:
        FOCUS.append(a)
for a in ALWAYS_FOCUS:
    # 급증 주(z≥2)가 없는 의제는 '완만한 상승 국면'으로 본다: 정점 주를 포함해
    # 중앙값을 넘는 주가 이어지는 구간 (한 주 아래로 내려간 것은 이어진 것으로 본다)
    if not EPI[a]:
        s = share.loc[a]
        above = (s > s.median()).values
        pk = int(np.argmax(s.values))
        i = j = pk
        while i > 0 and (above[i - 1] or (i > 1 and above[i - 2])):
            i -= 1
        while j < len(WEEKS) - 1 and (above[j + 1] or (j < len(WEEKS) - 2 and above[j + 2])):
            j += 1
        EPI[a] = [(i, j)]
        summary.loc[summary["의제"] == a, "급증 국면"] = f"(완만) {WLAB[i]}~{WLAB[j]} ({j - i + 1}주)"
print("집중 분석 의제:", FOCUS)


def main_episode(a):
    """정점 주를 포함하는 급증 국면 (없으면 가장 긴 국면)."""
    pk = int(np.argmax(share.loc[a].values))
    for i, j in EPI[a]:
        if i <= pk <= j:
            return i, j
    return max(EPI[a], key=lambda e: e[1] - e[0])


# ---------------------------------------------------------------- 3. 언론사별 반응 시점
def half_rise(series, base, peak, lo, hi):
    target = base + 0.5 * (peak - base)
    for i in range(lo, hi + 1):
        if series.iloc[i] >= target:
            return i
    return None


react_rows = []
for a in FOCUS:
    i0, i1 = main_episode(a)
    lo, hi = max(0, i0 - 4), min(len(WEEKS) - 1, i1 + 2)     # 국면 시작 4주 전부터 탐색
    outside = [k for k in range(len(WEEKS)) if k < i0 or k > i1]
    s_all = share.loc[a]
    base_all, peak_all = s_all.iloc[outside].median(), s_all.iloc[i0:i1 + 1].max()
    hr_all = half_rise(s_all, base_all, peak_all, lo, hi)
    for m in MEDIA:
        c = pd.Series([cnt_amw.get((a, m, w), 0) for w in WEEKS])
        s = c / n_mw.loc[m].replace(0, np.nan).values * 100
        base, peak = s.iloc[outside].median(), s.iloc[i0:i1 + 1].max()
        hr = half_rise(s, base, peak, lo, hi)
        react_rows.append({
            "의제": a, "국면": f"{WLAB[i0]}~{WLAB[i1]}", "언론사": m,
            "평소(%)": base, "국면 최고(%)": peak, "상승폭(%p)": peak - base,
            "최고 주": WLAB[i0 + int(np.argmax(s.iloc[i0:i1 + 1].values))],
            "절반 상승 주": WLAB[hr] if hr is not None else "-",
            "전체 대비 시차(주)": (hr - hr_all) if (hr is not None and hr_all is not None) else np.nan,
        })
react = pd.DataFrame(react_rows)

# ---------------------------------------------------------------- 4. 상승의 내용: 급증 국면 vs 그 밖 키워드
kw_rows, title_rows = [], []
for a in FOCUS:
    i0, i1 = main_episode(a)
    ep_weeks = set(WEEKS[i0:i1 + 1])
    yi, yj = Counter(), Counter()
    di = dj = 0
    for k, (ags, w) in enumerate(zip(ag_pri, df["주"])):
        if a not in ags:
            continue
        if w in ep_weeks:
            yi.update(kw_tok[k]); di += 1
        else:
            yj.update(kw_tok[k]); dj += 1
    total = yi + yj
    vocab = [w for w, c in total.items() if c >= MIN_TOTAL]
    alpha = {w: total[w] * ALPHA_SCALE for w in vocab}
    a0 = sum(alpha.values())
    ni, nj = sum(yi[w] for w in vocab), sum(yj[w] for w in vocab)
    t = pd.DataFrame([
        (w, disp(w), log_odds_z(yi[w], yj[w], alpha[w], ni, nj, a0), yi[w] / di * 100, yj[w] / dj * 100) for w in vocab
    ], columns=["w", "키워드", "z", "국면 비율(%)", "그 밖 비율(%)"])
    t["차이(%p)"] = t["국면 비율(%)"] - t["그 밖 비율(%)"]
    up = t[(t["z"] > 0) & (t["국면 비율(%)"] >= 1)].sort_values(["z", "키워드"], ascending=[False, True]).head(20)
    dn = t[(t["z"] < 0) & (t["그 밖 비율(%)"] >= 1)].sort_values(["z", "키워드"]).head(10)
    for lab, part in (("국면에 증가", up), ("국면에 감소", dn)):
        for r, row in enumerate(part.itertuples(index=False), 1):
            kw_rows.append({"의제": a, "국면": f"{WLAB[i0]}~{WLAB[i1]}", "국면 기사수": di, "그 밖 기사수": dj, "구분": lab, "순위": r,
                            "키워드": row.키워드, "z": row.z, "국면 비율(%)": row[3], "그 밖 비율(%)": row[4], "차이(%p)": row[5]})

    # 정점 주의 대표 기사: 국면 증가 키워드 상위 15개를 많이 담은 기사
    top = set(up["w"].head(TOP_KW))
    pk_week = WEEKS[i0 + int(np.argmax(share.loc[a].iloc[i0:i1 + 1].values))]
    cand = []
    for k, (ags, w) in enumerate(zip(ag_pri, df["주"])):
        if a in ags and w == pk_week:
            cand.append((len(kw_tok[k] & top), df.at[k, "일자"], df.at[k, "언론사"], df.at[k, "제목"]))
    seen = set()
    for score, d, m, title in sorted(cand, key=lambda x: (-x[0], x[1])):
        key = str(title)[:15]
        if key in seen or score == 0:
            continue
        seen.add(key)
        title_rows.append({"의제": a, "정점 주": f"{pk_week.month}/{pk_week.day}", "일자": d, "언론사": m, "제목": title, "포함 키워드 수": score})
        if sum(1 for r in title_rows if r["의제"] == a) >= 10:
            break
kwdf = pd.DataFrame(kw_rows)
titles = pd.DataFrame(title_rows)

# ---------------------------------------------------------------- 5. 외부 요인 지표
ind_cnt = {name: Counter() for name in INDICATORS}
for toks, w in zip(kw_raw, df["주"]):
    for name, terms in INDICATORS.items():
        if toks & terms:
            ind_cnt[name][w] += 1
ind = pd.DataFrame({name: [ind_cnt[name][w] for w in WEEKS] for name in INDICATORS}, index=WEEKS).div(n_w.values, axis=0) * 100

corr_rows = []
for a in FOCUS:
    s = share.loc[a].values
    for name in INDICATORS:
        x = ind[name].values
        corr_rows.append({
            "의제": a, "외부 지표": name,
            "수준 상관 r": np.corrcoef(s, x)[0, 1],
            "주간 변화량 상관 r": np.corrcoef(np.diff(s), np.diff(x))[0, 1],
            "지표 1주 선행 변화량 상관 r": np.corrcoef(np.diff(s)[1:], np.diff(x)[:-1])[0, 1],
        })
corr = pd.DataFrame(corr_rows)

# ---------------------------------------------------------------- 6. 엑셀 저장
xl = os.path.join(OUT, "시기변화_분석.xlsx")
weekly = share.T.copy()
weekly.index = WLAB
weekly.insert(0, "주 전체 기사수", n_w.values)
ind_out = ind.copy()
ind_out.index = WLAB
with pd.ExcelWriter(xl, engine="openpyxl") as w:
    pd.DataFrame({"항목": ["주 단위", "급증 주", "급증 국면", "언론사 반응 시점", "상승의 내용", "대표 기사", "외부 요인 지표", "주의"], "내용": [
        f"월요일 시작 주. {WLAB[0]}주와 {WLAB[-1]}주는 기간 경계라 일부 날짜만 포함",
        f"의제별 {len(WEEKS)}주 비율의 중앙값·MAD(×1.4826)로 구한 견고한 z ≥ {SURGE_Z}",
        f"z ≥ {EPISODE_Z}가 이어지고 급증 주를 하나 이상 포함하는 구간. 집중 분석은 정점 주가 속한 국면",
        "국면 밖 주의 중앙값(평소)과 국면 최고값의 중간을 처음 넘은 주(절반 상승 주). 전체 9개사 합계 대비 몇 주 빠르거나(−) 느린지(+)",
        f"같은 의제(1순위 분류) 기사를 국면 안/밖으로 나눠 로그 오즈비 z (사전분포 {ALPHA_SCALE:.0%}, 최소 {MIN_TOTAL}개 기사)",
        f"정점 주 기사 중 '국면에 증가' 상위 {TOP_KW}개 키워드를 많이 담은 기사",
        "; ".join(f"{k}: {', '.join(sorted(v))}" for k, v in INDICATORS.items()),
        "외부 지표도 같은 기사 묶음에서 계산했으므로 상관은 '함께 움직였다'는 뜻일 뿐 인과가 아니다. 원인은 대표 기사와 실제 일정으로 확인해야 한다",
    ]}).to_excel(w, sheet_name="00_방법", index=False)
    summary.round(2).to_excel(w, sheet_name="01_의제요약", index=False)
    weekly.round(2).to_excel(w, sheet_name="02_주별비율")
    surges.round(2).to_excel(w, sheet_name="03_급증주", index=False)
    react.round(2).to_excel(w, sheet_name="04_언론사반응", index=False)
    kwdf.round(2).to_excel(w, sheet_name="05_급증키워드", index=False)
    titles.to_excel(w, sheet_name="06_대표기사", index=False)
    ind_out.round(2).to_excel(w, sheet_name="07_외부지표_주별")
    corr.round(2).to_excel(w, sheet_name="08_외부지표_상관", index=False)
    for ws in w.book.worksheets:
        ws.freeze_panes = "B2"
        for col in ws.columns:
            width = max((len(str(c.value)) if c.value is not None else 0) for c in col[:200])
            ws.column_dimensions[col[0].column_letter].width = min(max(8, width * 1.4 + 2), 80)

# ---------------------------------------------------------------- 7. 그래프
x = np.arange(len(WEEKS))
tick = list(range(0, len(WEEKS), 4))


def shade(ax, a):
    for i, j in EPI[a]:
        ax.axvspan(i - 0.5, j + 0.5, color=ORANGE, alpha=0.12, lw=0)


# 7-1 주별 의제 추이 + 급증 국면
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
for ax, a in zip(axes.ravel(), FOCUS):
    s = share.loc[a]
    z = robust_z(s)
    shade(ax, a)
    ax.plot(x, s.values, color=INK, lw=1.8)
    ax.axhline(s.median(), color=GREY, ls="--", lw=1)
    hot = np.where(z.values >= SURGE_Z)[0]
    ax.scatter(hot, s.values[hot], color=ORANGE, zorder=3, s=30, label="급증 주(z≥2)")
    ax.set_title(f"{a}  (중앙값 {s.median():.1f}%, 최고 {s.max():.1f}%)", fontsize=12)
    ax.set_xticks(tick, [WLAB[i] for i in tick], fontsize=9)
    ax.grid(axis="y", alpha=0.3)
axes.ravel()[0].legend(fontsize=9)
for ax in axes.ravel()[len(FOCUS):]:
    ax.axis("off")
fig.suptitle("주별 의제 비율(%)과 급증 국면(주황 음영) — 점선은 전체 기간 주별 중앙값", fontsize=14, y=1.0)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "01_주별_의제추이_급증국면.png"), dpi=110, bbox_inches="tight")
plt.close(fig)

# 7-2 언론사별 반응: 평소 대비 %p 히트맵 + 절반 상승 주 표시
for a in FOCUS:
    i0, i1 = main_episode(a)
    lo, hi = max(0, i0 - 6), min(len(WEEKS) - 1, i1 + 4)
    r = react[react["의제"] == a].set_index("언론사")
    mat = []
    for m in MEDIA:
        c = np.array([cnt_amw.get((a, m, w), 0) for w in WEEKS])
        s = c / np.where(n_mw.loc[m].values == 0, np.nan, n_mw.loc[m].values) * 100
        mat.append(s[lo:hi + 1] - r.loc[m, "평소(%)"])
    mat = np.array(mat)
    lim = np.nanmax(np.abs(mat))
    fig, ax = plt.subplots(figsize=(max(9, (hi - lo + 1) * 0.55), 5.5))
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    def lag_label(m):
        lag = r.loc[m, "전체 대비 시차(주)"]
        return f"{m}  (-)" if pd.isna(lag) else f"{m}  ({int(lag):+d}주)"
    ax.set_yticks(range(len(MEDIA)), [lag_label(m) for m in MEDIA], fontsize=10)
    ax.set_xticks(range(hi - lo + 1), WLAB[lo:hi + 1], fontsize=8, rotation=90)
    for k, m in enumerate(MEDIA):
        h = r.loc[m, "절반 상승 주"]
        if h in WLAB[lo:hi + 1]:
            ax.scatter(WLAB[lo:hi + 1].index(h), k, marker="o", s=60, facecolors="none", edgecolors=INK, lw=2)
    ax.axvline(i0 - lo - 0.5, color=INK, lw=1, ls=":")
    ax.axvline(i1 - lo + 0.5, color=INK, lw=1, ls=":")
    fig.colorbar(im, ax=ax, shrink=0.8, label="평소 대비 %p")
    ax.set_title(f"[{a}] 언론사별 평소 대비 비율 차이(%p) — ○ 절반 상승 주, 괄호는 전체 대비 시차, 점선은 급증 국면", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f"02_언론사반응_{a}.png"), dpi=110, bbox_inches="tight")
    plt.close(fig)

# 7-3 급증 국면에 늘어난 키워드
fig, axes = plt.subplots(2, 3, figsize=(17, 11))
for ax, a in zip(axes.ravel(), FOCUS):
    k = kwdf[(kwdf["의제"] == a) & (kwdf["구분"] == "국면에 증가")].head(12).iloc[::-1]
    ax.barh(k["키워드"], k["차이(%p)"], color=ORANGE)
    for yv, (v, zz) in enumerate(zip(k["차이(%p)"], k["z"])):
        ax.text(v, yv, f" +{v:.1f}%p (z {zz:.0f})", va="center", fontsize=8)
    ax.set_xlim(0, k["차이(%p)"].max() * 1.6 if len(k) else 1)
    ax.set_title(f"{a}  국면 {k['국면'].iloc[0] if len(k) else ''}", fontsize=12)
    ax.tick_params(axis="y", labelsize=10)
for ax in axes.ravel()[len(FOCUS):]:
    ax.axis("off")
fig.suptitle("급증 국면에 늘어난 키워드 — 같은 의제의 국면 밖 기사 대비 포함 비율 차이(%p)", fontsize=14, y=1.0)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "03_급증국면_키워드.png"), dpi=110, bbox_inches="tight")
plt.close(fig)

# 7-4 외부 요인: 의제별로 주간 변화량 상관이 가장 큰 지표와 함께 그리기
fig, axes = plt.subplots(2, 3, figsize=(17, 9))
for ax, a in zip(axes.ravel(), FOCUS):
    c = corr[corr["의제"] == a].sort_values("주간 변화량 상관 r", ascending=False).iloc[0]
    shade(ax, a)
    ax.plot(x, share.loc[a].values, color=INK, lw=1.8, label=a)
    ax2 = ax.twinx()
    ax2.plot(x, ind[c["외부 지표"]].values, color=BLUE, lw=1.5, ls="-", alpha=0.85, label=c["외부 지표"])
    weak = "" if c["주간 변화량 상관 r"] >= 0.4 else "  ※ 뚜렷한 지표 없음"
    ax.set_title(f"{a} vs {c['외부 지표']}  (수준 r={c['수준 상관 r']:.2f}, 변화량 r={c['주간 변화량 상관 r']:.2f}){weak}", fontsize=11)
    ax.set_xticks(tick, [WLAB[i] for i in tick], fontsize=9)
    ax.set_ylabel(f"{a} 비율(%)", color=INK, fontsize=9)
    ax2.set_ylabel(f"{c['외부 지표']} 기사 비율(%)", color=BLUE, fontsize=9)
    ax.grid(axis="y", alpha=0.3)
for ax in axes.ravel()[len(FOCUS):]:
    ax.axis("off")
fig.suptitle("의제 비율(검정)과 가장 함께 움직인 외부 요인 지표(파랑) — 상관은 인과가 아님", fontsize=14, y=1.0)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "04_외부요인_지표.png"), dpi=110, bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- 출력
pd.set_option("display.width", 250)
print("저장:", xl)
print(summary.round(2).to_string(index=False))
print(react[["의제", "국면", "언론사", "평소(%)", "국면 최고(%)", "상승폭(%p)", "절반 상승 주", "전체 대비 시차(주)"]].round(2).to_string(index=False))
for a in FOCUS:
    k = kwdf[kwdf["의제"] == a]
    print(f"\n[{a}] 증가:", ", ".join(k[k["구분"] == "국면에 증가"]["키워드"].head(15)), "| 감소:", ", ".join(k[k["구분"] == "국면에 감소"]["키워드"].head(8)))
print(titles.to_string(index=False))
print(corr.round(2).to_string(index=False))
