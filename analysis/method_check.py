"""키워드-의제 관계 분석에 어떤 통계방법이 적합한지 실제 데이터로 비교한다.

분석 단위는 기사 1건, 의제는 통합 분류1이 '경제>'인 기사만(기사당 의제 1개) 사용한다.
A) 전제 조건: 2x2 표의 기대 빈도가 5 이상인가
B) 유의성 포화: 표본이 크면 p값이 관계의 세기를 구분해 주는가
C) 지표 비교: 단순 빈도·향상도(PMI)·파이(카이제곱)·로그 오즈비 z의 상위 10개 키워드를
   희귀어 치우침, 의제 간 중복, 반분 안정성으로 비교
D) 대응분석: 2차원 지도가 전체 관계를 얼마나 담는가
E) 집단 간 비교: 언론사·월마다 관계가 다른지 볼 때 파이와 오즈비 중 무엇이 적합한가

사용법: python analysis/method_check.py <작업폴더> [캐시파일.pkl]
  결과는 <작업폴더>/분석결과/방법검토/ 에 저장한다.
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy import sparse, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import KWCOL, MEDIA, agenda_sets, disp, load_articles, tokens  # noqa: E402

ROOT = sys.argv[1]
CACHE = sys.argv[2] if len(sys.argv) > 2 else None
OUT = os.path.join(ROOT, "분석결과", "방법검토")
os.makedirs(OUT, exist_ok=True)
MIN_DF = 50        # 이보다 적은 기사에 나온 키워드는 제외
TOP = 10
ALPHA_SCALE = 0.01
rng = np.random.default_rng(42)

df, _ = load_articles(ROOT, CACHE)
ag = agenda_sets(df, primary_only=True)
keep = np.array([len(a) == 1 for a in ag])
df = df[keep].reset_index(drop=True)
agenda = pd.Categorical([next(iter(a)) for a in ag if len(a) == 1])
A = list(agenda.categories)
N, K = len(df), len(A)

vocab, r_i, c_i = {}, [], []
for i, s in enumerate(df[KWCOL]):
    for t in tokens(s):
        r_i.append(i)
        c_i.append(vocab.setdefault(t, len(vocab)))
X = sparse.csr_matrix((np.ones(len(r_i)), (r_i, c_i)), shape=(N, len(vocab)))
words = np.array(list(vocab))
ok = np.asarray(X.sum(0)).ravel() >= MIN_DF
X, words = X[:, ok], words[ok]
Y = sparse.csr_matrix((np.ones(N), (agenda.codes, np.arange(N))), shape=(K, N))
print(f"기사 {N:,} · 의제 {K} · 키워드 {len(words):,} · 쌍 {K * len(words):,}")


def measures(a, kw, ag_n, n):
    """a: 의제x키워드 동시 기사수, kw: 키워드 기사수, ag_n: 의제 기사수(열벡터), n: 전체 기사수"""
    b, c = ag_n - a, kw - a
    d = n - a - b - c
    exp = ag_n * kw / n
    with np.errstate(divide="ignore", invalid="ignore"):
        phi = (a * d - b * c) / np.sqrt(ag_n * (n - ag_n) * kw * (n - kw))
        pmi = np.where(a > 0, np.log2(a / exp), -np.inf)
    aw = kw * ALPHA_SCALE
    a0 = aw.sum()
    ni = a.sum(1, keepdims=True)
    nj = kw.sum() - ni
    lo = np.log((a + aw) / (ni + a0 - a - aw)) - np.log((c + aw) / (nj + a0 - c - aw))
    return {"단순 빈도": a, "향상도(PMI)": pmi, "파이(카이제곱)": np.nan_to_num(phi),
            "로그 오즈비 z": lo / np.sqrt(1 / (a + aw) + 1 / (c + aw))}, exp


def table(idx=None):
    x, y = (X, Y) if idx is None else (X[idx], Y[:, idx])
    return (y @ x).toarray(), np.asarray(x.sum(0)).ravel(), np.asarray(y.sum(1)).reshape(-1, 1), x.shape[0]


a, kw, ag_n, n = table()
M, exp = measures(a, kw, ag_n, n)
phi = M["파이(카이제곱)"]
tops = {m: np.argsort(-v, axis=1, kind="stable")[:, :TOP] for m, v in M.items()}

# A. 전제 조건 / B. 유의성 포화
min_exp = np.minimum(exp, np.minimum(ag_n - exp, kw - exp))
p = stats.chi2.sf(n * phi ** 2, 1)
q = stats.false_discovery_control(p.ravel()).reshape(p.shape)
sig = q < 0.05
idx = rng.choice(N, N // 20, replace=False)
a5, k5, g5, n5 = table(idx)
phi5 = measures(a5, k5, g5, n5)[0]["파이(카이제곱)"]
strong = np.abs(phi) >= 0.1
ab = pd.DataFrame([
    ("기사 수", N), ("키워드-의제 쌍", phi.size),
    ("기대 빈도 5 이상인 쌍(%)", (min_exp >= 5).mean() * 100),
    ("FDR 보정 후 유의한 쌍(%)", sig.mean() * 100),
    ("유의하지만 V<0.01인 쌍(유의한 쌍 중 %)", (np.abs(phi[sig]) < 0.01).mean() * 100),
    ("V>=0.1인 쌍(개)", strong.sum()),
    ("V>=0.1인 쌍(%)", strong.mean() * 100),
    ("V>=0.1 쌍: 전체 자료 카이제곱 중앙값", np.median(n * phi[strong] ** 2)),
    ("V>=0.1 쌍: 5% 표본 카이제곱 중앙값", np.median(n5 * phi5[strong] ** 2)),
    ("V>=0.1 쌍: 전체 자료 V 중앙값", np.median(np.abs(phi[strong]))),
    ("V>=0.1 쌍: 5% 표본 V 중앙값", np.median(np.abs(phi5[strong]))),
], columns=["항목", "값"])

# C. 지표 비교
stab = {m: [] for m in M}
for _ in range(5):
    perm = rng.permutation(N)
    halves = []
    for h in (perm[: N // 2], perm[N // 2:]):
        mm, _e = measures(*table(h))
        halves.append({m: np.argsort(-v, axis=1, kind="stable")[:, :TOP] for m, v in mm.items()})
    for m in M:
        stab[m].append(np.mean([len(set(halves[0][m][i]) & set(halves[1][m][i])) / TOP for i in range(K)]))
comp = pd.DataFrame([{
    "지표": m,
    "상위10 키워드의 기사수 중앙값": np.median(kw[t]),
    "의제 안 포함률 중앙값(%)": np.median(np.take_along_axis(a, t, 1) / ag_n) * 100,
    "서로 다른 단어 비율(%)": len(np.unique(t)) / t.size * 100,
    "반분 일치율(%)": np.mean(stab[m]) * 100,
    "파이 상위10과 겹침(%)": np.mean([len(set(t[i]) & set(tops["파이(카이제곱)"][i])) for i in range(K)]) / TOP * 100,
} for m, t in tops.items()])
examples = pd.DataFrame([{"의제": A[i], **{m: ", ".join(disp(words[j]) for j in t[i]) for m, t in tops.items()}} for i in range(K)])

# D. 대응분석: 의제별 파이 상위 30개 키워드의 합집합
sel = np.unique(np.argsort(-phi, axis=1)[:, :30])
P = a[:, sel] / a[:, sel].sum()
r, c = P.sum(1), P.sum(0)
sv = np.linalg.svd((P - np.outer(r, c)) / np.sqrt(np.outer(r, c)), compute_uv=False)
inertia = sv[: K - 1] ** 2 / (sv ** 2).sum() * 100
ca = pd.DataFrame({"차원": range(1, K), "설명 비율(%)": inertia, "누적(%)": inertia.cumsum()})

# E. 집단별 관계: V>=0.1인 양의 쌍에서 집단별 파이와 로그 오즈비, 오즈비 동질성 검정(Woolf)
ii, jj = np.where(phi >= 0.1)
hom = []
for label, g, order in (("언론사", df["언론사"].values, MEDIA), ("월", df["일자"].str[4:6].values, sorted(df["일자"].str[4:6].unique()))):
    ph, lor, var, prev = [], [], [], []
    for lv in order:
        aa, kk, gg, nn = table(np.where(g == lv)[0])
        x1 = aa[ii, jj]; b1 = gg[ii, 0] - x1; c1 = kk[jj] - x1; d1 = nn - x1 - b1 - c1
        x1, b1, c1, d1 = (v + 0.5 for v in (x1, b1, c1, d1))
        ph.append((x1 * d1 - b1 * c1) / np.sqrt((x1 + b1) * (c1 + d1) * (x1 + c1) * (b1 + d1)))
        lor.append(np.log(x1 * d1 / (b1 * c1)))
        var.append(1 / x1 + 1 / b1 + 1 / c1 + 1 / d1)
        prev.append(np.log((x1 + c1) / nn))
    ph, lor, w, prev = np.array(ph), np.array(lor), 1 / np.array(var), np.array(prev)
    mean = (w * lor).sum(0) / w.sum(0)
    Q = (w * (lor - mean) ** 2).sum(0)
    k = len(order)
    qh = stats.false_discovery_control(stats.chi2.sf(Q, k - 1))
    cen = lambda v: (v - v.mean(0)).ravel()
    hom.append({
        "비교 집단": label, "쌍 수": len(ii), "오즈비가 집단마다 다른 쌍(FDR 5%, %)": (qh < 0.05).mean() * 100,
        "이질성 I2 중앙값(%)": np.median(np.maximum(0, (Q - (k - 1)) / Q)) * 100,
        "파이 변화와 키워드 빈도 변화의 상관": np.corrcoef(cen(np.log(np.clip(ph, 1e-3, None))), cen(prev))[0, 1],
        "로그 오즈비 변화와 키워드 빈도 변화의 상관": np.corrcoef(cen(lor), cen(prev))[0, 1],
    })
hom = pd.DataFrame(hom)

with pd.ExcelWriter(os.path.join(OUT, "통계방법_적합성검토.xlsx"), engine="openpyxl") as xw:
    for name, t in (("01_전제와_유의성", ab), ("02_지표비교", comp), ("03_지표별_상위키워드", examples), ("04_대응분석", ca), ("05_집단비교", hom)):
        t.round(3).to_excel(xw, sheet_name=name, index=False)
pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 120)
for t in (ab, comp, ca.head(6), hom):
    print(t.round(3).to_string(index=False), "\n")
for _, e in examples.iterrows():
    print(e["의제"], *[f"  {m}: {e[m]}" for m in M], sep="\n")
