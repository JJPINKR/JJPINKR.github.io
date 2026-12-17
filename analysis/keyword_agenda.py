"""키워드와 의제의 관계: 유무 → 세기 → 구조 → 언론사·월별 차이

1) 유무: 키워드·의제 쌍마다 기사 단위 2x2 표로 카이제곱 검정, FDR 보정 (기대 빈도 5 미만은 제외)
2) 세기: 파이(절댓값 = 크라메르 V)와 향상도
3) 구조: 대응분석 2차원 지도 (탐색용)
4) 차이: 언론사·월별 로그 오즈비와 동질성 검정(Woolf). 차이의 크기는 표본오차를 뺀
   집단 간 표준편차 tau(DerSimonian-Laird)로 본다.

분석 단위는 기사 1건, 의제는 통합 분류1이 '경제>'인 기사만(기사당 의제 1개) 사용한다.
방법을 고른 근거는 method_check.py 참고.

사용법: python analysis/keyword_agenda.py <작업폴더> [캐시파일.pkl]
  결과는 <작업폴더>/분석결과/키워드의제관계/ 에 저장한다.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KWCOL, MEDIA, agenda_sets, disp, load_articles, tokens  # noqa: E402

ROOT = sys.argv[1]
CACHE = sys.argv[2] if len(sys.argv) > 2 else None
OUT = os.path.join(ROOT, "분석결과", "키워드의제관계")
os.makedirs(OUT, exist_ok=True)
plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

MIN_DF = 50          # 키워드 최소 기사수
MIN_EXP = 5          # 카이제곱 검정의 최소 기대 빈도
V_STRONG = 0.1       # '뚜렷한 관계'로 볼 최소 V
V_DIFF = 0.05        # 집단 비교 대상으로 삼을 최소 파이
MIN_CELL = 10        # 집단 비교: 모든 집단에서 동시 출현 기대 빈도의 최솟값
FOCUS = ["ai", "중동", "관세", "금리", "환율", "삼성전자"]   # 여러 의제에 걸치는 키워드 (분석자가 선정)
ORANGE, INK = "#D9711C", "#14213D"

# ---------------------------------------------------------------- 적재
df, _ = load_articles(ROOT, CACHE)
ag = agenda_sets(df, primary_only=True)
df = df[[len(a) == 1 for a in ag]].reset_index(drop=True)
agenda = pd.Categorical([next(iter(a)) for a in ag if len(a) == 1])
A = list(agenda.categories)
N, K = len(df), len(A)
vocab, ri, ci = {}, [], []
for i, s in enumerate(df[KWCOL]):
    for t in tokens(s):
        ri.append(i)
        ci.append(vocab.setdefault(t, len(vocab)))
X = sparse.csr_matrix((np.ones(len(ri)), (ri, ci)), shape=(N, len(vocab)))
words = np.array(list(vocab))
ok = np.asarray(X.sum(0)).ravel() >= MIN_DF
X, words = X[:, ok], words[ok]
W = {w: j for j, w in enumerate(words)}
Y = sparse.csr_matrix((np.ones(N), (agenda.codes, np.arange(N))), shape=(K, N))
GROUPS = {"언론사": (df["언론사"].values, MEDIA),
          "월": (df["일자"].str[4:6].values, sorted(df["일자"].str[4:6].unique()))}


def table(idx=None):
    x, y = (X, Y) if idx is None else (X[idx], Y[:, idx])
    return (y @ x).toarray(), np.asarray(x.sum(0)).ravel(), np.asarray(y.sum(1)).reshape(-1, 1), x.shape[0]


def log_or(a, kw, g, n):
    """할데인 보정(0.5)을 한 로그 오즈비와 분산"""
    b, c = g - a, kw - a
    cells = [v + 0.5 for v in (a, b, c, n - a - b - c)]
    return np.log(cells[0] * cells[3] / (cells[1] * cells[2])), sum(1 / v for v in cells)


# ---------------------------------------------------------------- 1·2. 유무와 세기
a, kw, g, n = table()
exp = g * kw / n
min_exp = np.minimum(np.minimum(exp, g - exp), np.minimum(kw - exp, n - g - kw + exp))
valid = min_exp >= MIN_EXP
phi = (a * n - g * kw) / np.sqrt(g * (n - g) * kw * (n - kw))
q = np.ones_like(phi)
q[valid] = stats.false_discovery_control(stats.chi2.sf(n * phi[valid] ** 2, 1))
lor_all, _v = log_or(a, kw, g, n)
ii, jj = np.where(valid & (q < 0.05) & (np.abs(phi) >= V_DIFF))
pairs = pd.DataFrame({
    "의제": np.array(A)[ii], "키워드": [disp(words[j]) for j in jj], "파이": phi[ii, jj], "V": np.abs(phi[ii, jj]),
    "방향": np.where(phi[ii, jj] > 0, "함께 나옴", "서로 피함"), "향상도": a[ii, jj] / exp[ii, jj],
    "오즈비": np.exp(lor_all[ii, jj]), "동시 출현 기사수": a[ii, jj].astype(int), "키워드 기사수": kw[jj].astype(int),
    "의제 안 포함률(%)": a[ii, jj] / g[ii, 0] * 100, "카이제곱": n * phi[ii, jj] ** 2, "FDR q": q[ii, jj],
}).sort_values(["의제", "파이"], ascending=[True, False])
strong = (phi >= V_STRONG) & valid
n_link = strong.sum(0)
summ = pd.DataFrame([{
    "의제": A[i], "기사수": int(g[i, 0]), "V≥0.1 함께 나옴": int(strong[i].sum()),
    "V≥0.1 서로 피함": int(((phi[i] <= -V_STRONG) & valid[i]).sum()), "최대 V": phi[i].max(),
    "상위 10개 평균 V": np.sort(phi[i])[-10:].mean(),
    "대표 키워드(파이 순)": ", ".join(disp(words[j]) for j in np.argsort(-phi[i])[:10]),
    "가장 피하는 키워드": ", ".join(disp(words[j]) for j in np.argsort(phi[i])[:5]),
} for i in range(K)]).sort_values("상위 10개 평균 V", ascending=False)
bridge = pd.DataFrame([{
    "키워드": disp(words[j]), "연결 의제 수": int(n_link[j]), "키워드 기사수": int(kw[j]),
    "연결 의제(파이)": ", ".join(f"{A[i]}({phi[i, j]:.2f})" for i in np.argsort(-phi[:, j]) if strong[i, j]),
} for j in np.where(n_link >= 2)[0]]).sort_values(["연결 의제 수", "키워드 기사수"], ascending=False)

# ---------------------------------------------------------------- 3. 대응분석
sel = np.unique(np.argsort(-phi, axis=1)[:, :30])
P = a[:, sel] / a[:, sel].sum()
r, c = P.sum(1), P.sum(0)
U, sv, Vt = np.linalg.svd((P - np.outer(r, c)) / np.sqrt(np.outer(r, c)), full_matrices=False)
U, sv, Vt = U[:, :K - 1], sv[:K - 1], Vt[:K - 1]
F, G = U * sv / np.sqrt(r)[:, None], Vt.T * sv / np.sqrt(c)[:, None]
inertia = sv ** 2 / (sv ** 2).sum() * 100
cos2 = (F[:, :2] ** 2).sum(1) / (F ** 2).sum(1)
ca = pd.DataFrame({"의제": A, "1차원": F[:, 0], "2차원": F[:, 1], "2차원 표현 품질(cos2)": cos2}).sort_values("2차원 표현 품질(cos2)", ascending=False)

# ---------------------------------------------------------------- 4. 언론사·월별 차이
LOR, SE, het = {}, {}, {}
for name, (lab, order) in GROUPS.items():
    L, S, mexp = [], [], np.full_like(phi, np.inf)
    for lv in order:
        t = table(np.where(lab == lv)[0])
        l_, v_ = log_or(*t)
        L.append(l_)
        S.append(np.sqrt(v_))
        mexp = np.minimum(mexp, t[2] * t[1] / t[3])
    L, S = np.array(L), np.array(S)
    LOR[name], SE[name] = L, S
    pi, pj = np.where((phi >= V_DIFF) & valid & (mexp >= MIN_CELL))
    l_, w = L[:, pi, pj], 1 / S[:, pi, pj] ** 2
    mean = (w * l_).sum(0) / w.sum(0)
    Q, k = (w * (l_ - mean) ** 2).sum(0), len(order)
    tau = np.sqrt(np.maximum(0, (Q - (k - 1)) / (w.sum(0) - (w ** 2).sum(0) / w.sum(0))))
    hi, lo = l_.argmax(0), l_.argmin(0)
    t = pd.DataFrame({
        "의제": np.array(A)[pi], "키워드": [disp(words[j]) for j in pj], "전체 파이": phi[pi, pj], "키워드 기사수": kw[pj].astype(int),
        "tau(집단 간 표준편차)": tau, "FDR q": stats.false_discovery_control(stats.chi2.sf(Q, k - 1)),
        "가장 강한 집단": np.array(order)[hi], "최대 오즈비": np.exp(l_.max(0)),
        "가장 약한 집단": np.array(order)[lo], "최소 오즈비": np.exp(l_.min(0)),
    })
    for x, lv in enumerate(order):
        t[f"오즈비_{lv}"] = np.exp(l_[x])
    het[name] = t.sort_values("tau(집단 간 표준편차)", ascending=False)

frows = []
for w in FOCUS:
    for name, (_, order) in GROUPS.items():
        for x, lv in enumerate(order):
            for i in range(K):
                l_, s_ = LOR[name][x, i, W[w]], SE[name][x, i, W[w]]
                frows.append({"키워드": disp(w), "비교": name, "집단": lv, "의제": A[i], "오즈비": np.exp(l_),
                              "95% 하한": np.exp(l_ - 1.96 * s_), "95% 상한": np.exp(l_ + 1.96 * s_)})
focus = pd.DataFrame(frows)

# ---------------------------------------------------------------- 저장
method = pd.DataFrame([
    ("분석 단위", f"통합 분류1이 경제인 기사 {N:,}건 (기사당 의제 1개), 키워드 {len(words):,}개(기사 {MIN_DF}건 이상)"),
    ("유무", f"2x2 카이제곱 검정, 기대 빈도 {MIN_EXP} 이상인 {valid.sum():,}쌍만 FDR 보정 → 유의 {(q < 0.05).sum():,}쌍"),
    ("세기", f"파이(절댓값=크라메르 V). V≥{V_STRONG}를 뚜렷한 관계로 봄: 함께 나옴 {strong.sum():,}쌍"),
    ("구조", f"대응분석: 의제별 상위 30개 키워드 {len(sel)}개. 2차원 설명 비율 {inertia[:2].sum():.1f}% → 탐색용"),
    ("차이", f"집단별 로그 오즈비, Woolf 동질성 검정, tau. 파이≥{V_DIFF}이고 모든 집단 기대 빈도 {MIN_CELL} 이상인 쌍"),
    ("주의", "의제는 자동 분류 값이라 의제 이름과 같은 키워드의 관계는 당연함(동어 반복). 집단별 차이를 중심으로 해석. 인과가 아님"),
], columns=["항목", "내용"])
sheets = {"00_방법": method, "01_의제별_요약": summ, "02_키워드의제_관계": pairs, "03_여러의제_연결키워드": bridge, "04_대응분석": ca,
          "05_언론사별_차이": het["언론사"], "06_월별_차이": het["월"], "07_주요키워드_오즈비": focus}
with pd.ExcelWriter(os.path.join(OUT, "키워드_의제_관계.xlsx"), engine="openpyxl") as xw:
    for name, t in sheets.items():
        num = t.select_dtypes("float").columns.difference(["FDR q"])
        t = t.copy()
        t[num] = t[num].round(3)
        t.to_excel(xw, sheet_name=name, index=False)
        ws = xw.sheets[name]
        ws.freeze_panes = "A2"
        for col in ws.columns:
            width = max(len(str(v.value)) for v in col[:60])
            ws.column_dimensions[col[0].column_letter].width = min(max(9, width * 1.5 + 2), 90)

# ---------------------------------------------------------------- 그래프
# 1) 의제 × 대표 키워드 파이 히트맵 (의제별 상위 3개)
cols = list(dict.fromkeys(j for i in range(K) for j in np.argsort(-phi[i])[:3]))
m = phi[:, cols]
fig, ax = plt.subplots(figsize=(18, 7))
im = ax.imshow(m, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
ax.set_xticks(range(len(cols)), [disp(words[j]) for j in cols], rotation=60, ha="right", fontsize=10)
ax.set_yticks(range(K), A, fontsize=10)
for y, x in zip(*np.where(np.abs(m) >= V_STRONG)):
    ax.text(x, y, f"{m[y, x]:.2f}", ha="center", va="center", fontsize=7, color="white" if abs(m[y, x]) > 0.35 else INK)
fig.colorbar(im, ax=ax, label="파이 (+ 함께 나옴 / - 서로 피함)")
ax.set_title("의제별 대표 키워드 3개와 모든 의제의 관계 세기 (숫자는 V 0.1 이상)", fontsize=13)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "01_의제_키워드_관계세기.png"), dpi=110)
plt.close(fig)

# 2) 대응분석 지도 (의제별 대표 키워드 3개)
fig, ax = plt.subplots(figsize=(13, 10))
ax.axhline(0, color="#cccccc", lw=0.8)
ax.axvline(0, color="#cccccc", lw=0.8)
pos = {j: p for p, j in enumerate(sel)}
pts = [(G[pos[j], 0], G[pos[j], 1], disp(words[j]), False) for j in cols] + [(F[i, 0], F[i, 1], A[i], True) for i in range(K)]
placed = []
ax.scatter([p[0] for p in pts if not p[3]], [p[1] for p in pts if not p[3]], s=14, color=ORANGE, label="키워드")
ax.scatter([p[0] for p in pts if p[3]], [p[1] for p in pts if p[3]], s=60, marker="s", color=INK, label="의제")
xs, ys = [p[0] for p in pts], [p[1] for p in pts]
dy, dx = (max(ys) - min(ys)) / 45, (max(xs) - min(xs)) / 13
for x, y, lab, is_a in sorted(pts, key=lambda p: not p[3]):
    ty = next(y + s * dy for s in (0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, 9, 10, 11, 12)
              if all(abs(y + s * dy - py) >= dy * 0.95 or abs(x - px) >= dx for px, py in placed) or s == 12)
    placed.append((x, ty))
    ax.annotate(lab, (x, y), xytext=(x + dx * 0.08, ty), va="center", fontsize=11 if is_a else 9,
                fontweight="bold" if is_a else "normal", color=INK if is_a else ORANGE,
                arrowprops=dict(arrowstyle="-", color="#bbbbbb", lw=0.5) if ty != y else None)
ax.set_xlabel(f"1차원 ({inertia[0]:.1f}%)")
ax.set_ylabel(f"2차원 ({inertia[1]:.1f}%)")
ax.set_title(f"대응분석 지도: 2차원이 전체 관계의 {inertia[:2].sum():.1f}%만 설명 (탐색용)", fontsize=13)
ax.legend(loc="best")
fig.tight_layout()
fig.savefig(os.path.join(OUT, "02_대응분석_지도.png"), dpi=110)
plt.close(fig)

# 3·4) 주요 키워드: 의제 × 월 / 의제 × 언론사 오즈비 (95% 신뢰구간이 1을 포함하면 흐리게 '·')
for num, name in ((3, "월"), (4, "언론사")):
    order = GROUPS[name][1]
    fig, axes = plt.subplots(2, 3, figsize=(20, 13))
    for ax, w in zip(axes.ravel(), FOCUS):
        l_, s_ = LOR[name][:, :, W[w]].T, SE[name][:, :, W[w]].T
        im = ax.imshow(l_ / np.log(2), cmap="RdBu_r", vmin=-4, vmax=4, aspect="auto")
        for y in range(K):
            for x in range(len(order)):
                sig = abs(l_[y, x]) > 1.96 * s_[y, x]
                ax.text(x, y, f"{np.exp(l_[y, x]):.1f}" if sig else "·", ha="center", va="center", fontsize=8,
                        color="white" if abs(l_[y, x]) > 2.5 * np.log(2) else INK)
        ax.set_xticks(range(len(order)), [f"{int(o)}월" if name == "월" else o for o in order], fontsize=9, rotation=0 if name == "월" else 45)
        ax.set_yticks(range(K), A, fontsize=9)
        ax.set_title(f"'{disp(w)}'", fontsize=13)
    fig.suptitle(f"주요 키워드가 각 의제와 묶이는 정도: {name}별 오즈비 (1보다 크면 함께 나옴, ·는 유의하지 않음)", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    fig.savefig(os.path.join(OUT, f"0{num}_주요키워드_{name}별_오즈비.png"), dpi=100)
    plt.close(fig)

# ---------------------------------------------------------------- 출력
pd.set_option("display.width", 260, "display.max_columns", 30, "display.max_colwidth", 110)
print(method.to_string(index=False))
print(summ.round(2).to_string(index=False))
print(bridge.head(25).to_string(index=False))
print(ca.round(2).to_string(index=False))
for name, t in het.items():
    s_ = t[t["FDR q"] < 0.05]
    print(f"\n[{name}] 비교 {len(t)}쌍, 유의 {len(s_)}쌍, tau 중앙값 {t.iloc[:, 4].median():.2f}, tau≥0.5 {(t.iloc[:, 4] >= 0.5).sum()}쌍")
    print(t.iloc[:40, :10].round(2).to_string(index=False))
