"""CPU 小算子数值对齐用例集框架（课题 2.5，标准库 + numpy，无 torch）。

定位（对齐 dossiers/systems-hardware-cluster.md §2.6 与 RESEARCH.md 结论节）：
确定性小算子 × 固定种子/形状/dtype 建用例集，逐算子记 max/mean 数值差与
来源初判，非一致算子按差量级排序落盘。

用例接口（两种实现路径在同一接口下对比）：
    OpCase(name, op, shape, dtype, seed, impl_a, impl_b, ...)
    - impl_a：参考实现（如 numpy 向量化 / float64 累加）
    - impl_b：变形实现（如分块累加顺序不同、float32 累加、逐行顺序求和、
      pairwise 求和开合不同）
    - 累加顺序 / 累加 dtype 写在用例元数据里，供来源初判规则使用。

来源初判规则（初判，不是正式归因；仅报告差量级阶段同样适用）：
    1. max_abs_diff == 0（且 top-k 下标完全一致）        -> 一致 (consistent)
    2. 差非零且两路径累加 dtype 宽度不同                 -> 精度敏感 (precision-sensitive)
    3. 差非零且累加 dtype 相同但累加顺序不同              -> 累加顺序敏感 (accumulation-order-sensitive)
    4. 其余差非零情形按规则 2/3 之外记为「累加顺序敏感」兜底，
       并在类别说明里标注兜底，避免静默归类。
    top-k 语义不同：数值差看选中值差，下标不一致单独给 index_match_rate；
    下标不一致且精度路径不同判精度敏感（近并列值在窄精度下翻转选择），
    下标不一致且同精度判累加顺序敏感。规则是可复跑的启发式，
    正式训推两侧（verl × vLLM）的来源判定须在真实栈上另做。

容差口径（硬接口，见 ToleranceConfig / judge）：
    默认容差未配置时只报告差量级，judge 返回 NOT_JUDGED、passed=None，
    绝不下通过结论。**多少差算「零」须 Mentor 预注册容差后才判通过/不通过**，
    本框架不预设任何默认容差数值。

torch 扩展路径（本机无 torch，本文件不 import torch；仅探测 find_spec）：
    同一 OpCase 接口可接 torch 双实现——用例生成仍由本文件的
    generate_inputs() 按 seed 产出 numpy 输入；torch 路径 A 为
    torch CPU eager 参考实现（torch.manual_seed(seed)、
    torch.use_deterministic_algorithms(True)），路径 B 为变形实现
    （分块累加、torch.compile 或目标推理核），输入经
    torch.from_numpy(x.copy()) 转换、输出经 .detach().numpy() 转回，
    再走同一套 compute_metrics()/classify_source()/judge()。
    torch_torch_available() 只探测不导入；未装 torch 时调用
    run_case_torch() 明确抛错，不冒充已跑。
"""

from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

NOT_JUDGED = "NOT_JUDGED"
TOLERANCE_NOT_PREREGISTERED_NOTE = (
    "容差未预注册：仅报告差量级，不下通过/不通过结论；"
    "多少差算「零」须 Mentor 预注册容差后才判通过/不通过。"
)

CATEGORY_CONSISTENT = "一致"
CATEGORY_ACCUM_ORDER = "累加顺序敏感"
CATEGORY_PRECISION = "精度敏感"
CATEGORY_EN = {
    CATEGORY_CONSISTENT: "consistent",
    CATEGORY_ACCUM_ORDER: "accumulation-order-sensitive",
    CATEGORY_PRECISION: "precision-sensitive",
}


# --------------------------------------------------------------------------
# 容差口径接口
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class ToleranceConfig:
    """预注册容差配置。字段全为 None 等价于未配置（不下结论）。

    max_abs_tol: max abs diff 的通过上限（None = 该项未预注册）
    max_rel_tol: max rel diff 的通过上限（None = 该项未预注册）
    只有至少一项被预注册时 judge 才下 True/False；已预注册项必须全过，
    未预注册项不参与判定但要在结果里标注。
    """

    max_abs_tol: float | None = None
    max_rel_tol: float | None = None

    @property
    def configured(self) -> bool:
        return self.max_abs_tol is not None or self.max_rel_tol is not None


def judge(result: "CaseResult", tolerance: ToleranceConfig | None = None) -> dict:
    """通过/不通过判定。未配置容差 -> NOT_JUDGED 且 passed=None（不误报通过）。"""
    if tolerance is None or not tolerance.configured:
        return {
            "status": NOT_JUDGED,
            "passed": None,
            "note": TOLERANCE_NOT_PREREGISTERED_NOTE,
        }
    checks: dict[str, bool] = {}
    if tolerance.max_abs_tol is not None:
        checks["max_abs_diff"] = bool(result.max_abs_diff <= tolerance.max_abs_tol)
    if tolerance.max_rel_tol is not None:
        checks["max_rel_diff"] = bool(result.max_rel_diff <= tolerance.max_rel_tol)
    if result.index_match_rate is not None:
        checks["index_match_rate"] = bool(result.index_match_rate == 1.0)
    passed = all(checks.values())
    return {
        "status": "JUDGED",
        "passed": passed,
        "checks": checks,
        "note": "按已预注册容差判定；容差由 Mentor 预注册，本框架不预设默认值。",
    }


# --------------------------------------------------------------------------
# 算子实现（A=参考路径，B=变形路径；都是手写 numpy，无一调用上游框架）
# --------------------------------------------------------------------------
def _seq_sum_f32(row: np.ndarray) -> np.float32:
    acc = np.float32(0.0)
    for v in row:
        acc = np.float32(acc + np.float32(v))
    return acc


def layernorm_vec(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """参考：向量化 mean/var（numpy pairwise 求和），保持输入 dtype 计算。"""
    mean = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)).astype(x.dtype, copy=False)


def layernorm_seq(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """变形：逐行、逐元素顺序累加 mean/var，float32 标量累加（顺序敏感）。"""
    x32 = x.astype(np.float32, copy=False)
    out = np.empty_like(x32)
    n = x32.shape[-1]
    for i in range(x32.shape[0]):
        acc = np.float32(0.0)
        for v in x32[i]:
            acc = np.float32(acc + v)
        mean = np.float32(acc / np.float32(n))
        vacc = np.float32(0.0)
        for v in x32[i]:
            d = np.float32(v - mean)
            vacc = np.float32(vacc + np.float32(d * d))
        var = np.float32(vacc / np.float32(n))
        denom = np.float32(np.sqrt(np.float32(var + np.float32(eps))))
        for j in range(n):
            out[i, j] = np.float32(np.float32(x32[i, j] - mean) / denom)
    return out.astype(x.dtype, copy=False)


def layernorm_f64(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """参考（精度路径）：float64 内部计算后转回输入 dtype。"""
    xd = x.astype(np.float64)
    mean = np.mean(xd, axis=-1, keepdims=True)
    var = np.var(xd, axis=-1, keepdims=True)
    return ((xd - mean) / np.sqrt(var + eps)).astype(x.dtype, copy=False)


def layernorm_f32(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """变形（精度路径）：全程 float32 内部计算。"""
    x32 = x.astype(np.float32)
    mean = np.mean(x32, axis=-1, keepdims=True)
    var = np.var(x32, axis=-1, keepdims=True)
    return ((x32 - mean) / np.sqrt(var + np.float32(eps))).astype(x.dtype, copy=False)


def softmax_stable(x: np.ndarray) -> np.ndarray:
    """参考：减最大值再 exp，向量化，数值稳定（大输入不溢出）。"""
    m = np.max(x, axis=-1, keepdims=True)
    e = np.exp(x - m)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(x.dtype, copy=False)


def softmax_seq(x: np.ndarray) -> np.ndarray:
    """变形：逐行顺序 exp/累加，float32 顺序求和（顺序敏感），仍减最大值保稳定。"""
    x32 = x.astype(np.float32, copy=False)
    out = np.empty_like(x32)
    for i in range(x32.shape[0]):
        m = np.float32(np.max(x32[i]))
        acc = np.float32(0.0)
        exps = np.empty(x32.shape[1], dtype=np.float32)
        for j in range(x32.shape[1]):
            exps[j] = np.float32(np.exp(np.float32(x32[i, j] - m)))
            acc = np.float32(acc + exps[j])
        for j in range(x32.shape[1]):
            out[i, j] = np.float32(exps[j] / acc)
    return out.astype(x.dtype, copy=False)


def softmax_f64(x: np.ndarray) -> np.ndarray:
    xd = x.astype(np.float64)
    m = np.max(xd, axis=-1, keepdims=True)
    e = np.exp(xd - m)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(x.dtype, copy=False)


def softmax_f32(x: np.ndarray) -> np.ndarray:
    x32 = x.astype(np.float32)
    m = np.max(x32, axis=-1, keepdims=True)
    e = np.exp(x32 - m)
    return (e / np.sum(e, axis=-1, keepdims=True)).astype(x.dtype, copy=False)


def matmul_ref(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """参考：numpy dot（BLAS 分块/pairwise 由库决定），保持 dtype。"""
    return np.dot(a, b).astype(np.result_type(a, b), copy=False)


def matmul_blocked(a: np.ndarray, b: np.ndarray, block_k: int = 8) -> np.ndarray:
    """变形：沿 K 维分块、块间顺序累加，块内 numpy dot（累加顺序敏感）。"""
    dtype = np.result_type(a, b)
    acc = np.zeros((a.shape[0], b.shape[1]), dtype=dtype)
    for k0 in range(0, a.shape[1], block_k):
        k1 = min(k0 + block_k, a.shape[1])
        acc = acc + np.dot(a[:, k0:k1], b[k0:k1, :]).astype(dtype, copy=False)
    return acc.astype(dtype, copy=False)


def matmul_f64(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.dot(a.astype(np.float64), b.astype(np.float64)).astype(
        np.result_type(a, b), copy=False
    )


def matmul_f32(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return matmul_blocked(a.astype(np.float32), b.astype(np.float32))


def row_sum_pairwise(x: np.ndarray) -> np.ndarray:
    """参考：numpy sum（pairwise 求和）。"""
    return np.sum(x, axis=-1)


def row_sum_seq(x: np.ndarray) -> np.ndarray:
    """变形：逐行顺序累加（pairwise 开合差异）。"""
    out = np.empty(x.shape[0], dtype=x.dtype)
    for i in range(x.shape[0]):
        out[i] = _seq_sum_f32(x[i].astype(np.float32, copy=False))
    return out.astype(x.dtype, copy=False)


def topk_full_sort_idx(scores: np.ndarray, k: int) -> np.ndarray:
    """参考：全排序选 top-k；值降序、并列时下标升序（确定性 tie-break）。"""
    idx = np.empty((scores.shape[0], k), dtype=np.int64)
    for i, row in enumerate(scores):
        order = sorted(range(row.shape[0]), key=lambda j: (-row[j], j))
        idx[i] = order[:k]
    return idx


def topk_argpartition_idx(scores: np.ndarray, k: int) -> np.ndarray:
    """变形：argpartition 粗选再排序，同一 tie-break 规则（算法不同路径）。"""
    idx = np.empty((scores.shape[0], k), dtype=np.int64)
    for i, row in enumerate(scores):
        part = np.argpartition(-row, kth=k - 1)[:k] if k < row.shape[0] else np.arange(row.shape[0])
        order = sorted((int(j) for j in part), key=lambda j: (-row[j], j))
        idx[i] = order
    return idx


def topk_f64_as_f32(scores: np.ndarray, k: int) -> np.ndarray:
    """变形（精度路径）：先四舍五入到 float32 再选（近并列值可能翻转）。"""
    return topk_full_sort_idx(scores.astype(np.float32).astype(scores.dtype), k)


# --------------------------------------------------------------------------
# 用例定义与执行
# --------------------------------------------------------------------------
ImplFn = Callable[..., np.ndarray]


@dataclass(frozen=True)
class OpCase:
    name: str
    op: str  # layernorm / softmax / matmul / row_sum / topk
    shape: tuple[int, ...]  # 单输入算子形状；matmul 为 (M,K,N) 专用见 make 逻辑
    dtype: str  # "float32"
    seed: int
    impl_a_name: str
    impl_b_name: str
    order_a: str
    order_b: str
    accum_dtype_a: str
    accum_dtype_b: str
    impl_a: ImplFn = field(repr=False)
    impl_b: ImplFn = field(repr=False)
    k: int | None = None  # topk 的 k，其余算子 None
    scale: float = 1.0
    offset: float = 0.0
    description: str = ""


@dataclass
class CaseResult:
    name: str
    op: str
    shape: list[int]
    dtype: str
    seed: int
    impl_a: str
    impl_b: str
    variant_kind: str
    max_abs_diff: float
    mean_abs_diff: float
    max_rel_diff: float
    category: str  # 一致 / 累加顺序敏感 / 精度敏感
    category_en: str
    index_match_rate: float | None = None  # 仅 topk
    verdict: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "op": self.op,
            "shape": self.shape,
            "dtype": self.dtype,
            "seed": self.seed,
            "impl_a": self.impl_a,
            "impl_b": self.impl_b,
            "variant_kind": self.variant_kind,
            "max_abs_diff": self.max_abs_diff,
            "mean_abs_diff": self.mean_abs_diff,
            "max_rel_diff": self.max_rel_diff,
            "category": self.category,
            "category_en": self.category_en,
            "index_match_rate": self.index_match_rate,
            "verdict": self.verdict,
        }


def generate_inputs(case: OpCase) -> tuple[np.ndarray, ...]:
    """按固定 seed 确定性生成输入（同种子两次逐位一致）。

    matmul 的 shape 约定为 (M, K, N)，生成 A(M,K)、B(K,N)。
    topk_flip 为专用构造：近并列边界值，float64 可分辨、float32 并列。
    """
    rng = np.random.default_rng(case.seed)
    dt = np.dtype(case.dtype)
    if case.op == "matmul":
        m, kk, n = case.shape
        a = (rng.standard_normal((m, kk)) * case.scale + case.offset).astype(dt)
        b = (rng.standard_normal((kk, n)) * case.scale).astype(dt)
        return a, b
    if case.name == "topk_precision_flip":
        x = (rng.standard_normal(case.shape) * 0.1).astype(np.float64)
        # 每行第 3 列 = 1.0，第 7 列 = 1.0 + 2^-25（f32 舍入后并列，f64 可分辨）
        x[:, 3] = 1.0
        x[:, 7] = 1.0 + 2.0**-25
        return (x.astype(dt),)
    x = (rng.standard_normal(case.shape) * case.scale + case.offset).astype(dt)
    return (x,)


def compute_metrics(ref: np.ndarray, other: np.ndarray) -> tuple[float, float, float]:
    """max/mean abs diff 与 max rel diff（rel = max_abs / max|ref|，ref 全零时记 0/ inf 口径见下）。"""
    ref64 = ref.astype(np.float64)
    diff = np.abs(ref64 - other.astype(np.float64))
    max_abs = float(np.max(diff)) if diff.size else 0.0
    mean_abs = float(np.mean(diff)) if diff.size else 0.0
    denom = float(np.max(np.abs(ref64))) if ref64.size else 0.0
    max_rel = float(max_abs / denom) if denom > 0 else (0.0 if max_abs == 0.0 else float("inf"))
    return max_abs, mean_abs, max_rel


def classify_source(
    case: OpCase,
    max_abs_diff: float,
    index_match_rate: float | None = None,
) -> tuple[str, str]:
    """来源初判规则（见模块docstring）。返回 (中文类别, variant_kind)。"""
    indices_ok = index_match_rate is None or index_match_rate == 1.0
    if max_abs_diff == 0.0 and indices_ok:
        return CATEGORY_CONSISTENT, "identical"
    if case.accum_dtype_a != case.accum_dtype_b:
        return CATEGORY_PRECISION, "precision"
    if case.order_a != case.order_b:
        return CATEGORY_ACCUM_ORDER, "accumulation_order"
    # 兜底：同 dtype 同顺序声明却出现非零差，保守标累加顺序敏感并在 kind 标注兜底
    return CATEGORY_ACCUM_ORDER, "accumulation_order_fallback"


def evaluate_case(
    case: OpCase, tolerance: ToleranceConfig | None = None
) -> CaseResult:
    """跑一个用例：生成输入 -> 两路径 -> 差值 -> 初判 -> 容差判定（可缺省）。"""
    inputs = generate_inputs(case)
    if case.op == "topk":
        assert case.k is not None
        idx_a = case.impl_a(inputs[0], case.k)
        idx_b = case.impl_b(inputs[0], case.k)
        agree = idx_a == idx_b
        index_match_rate = float(np.mean(agree)) if agree.size else 1.0
        # 数值差口径：选中值差（按各自选出的下标取值比较），另记下标一致率
        vals_a = np.take_along_axis(inputs[0].astype(np.float64), idx_a, axis=1)
        vals_b = np.take_along_axis(inputs[0].astype(np.float64), idx_b, axis=1)
        max_abs, mean_abs, max_rel = compute_metrics(vals_a, vals_b)
    else:
        out_a = case.impl_a(*inputs)
        out_b = case.impl_b(*inputs)
        max_abs, mean_abs, max_rel = compute_metrics(out_a, out_b)
        index_match_rate = None
    category, variant_kind = classify_source(case, max_abs, index_match_rate)
    result = CaseResult(
        name=case.name,
        op=case.op,
        shape=list(case.shape),
        dtype=case.dtype,
        seed=case.seed,
        impl_a=case.impl_a_name,
        impl_b=case.impl_b_name,
        variant_kind=variant_kind,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        max_rel_diff=max_rel,
        category=category,
        category_en=CATEGORY_EN[category],
        index_match_rate=index_match_rate,
    )
    result.verdict = judge(result, tolerance)
    return result


def run_cases(
    cases: list[OpCase], tolerance: ToleranceConfig | None = None
) -> list[CaseResult]:
    return [evaluate_case(c, tolerance) for c in cases]


def rank_results(results: list[CaseResult]) -> list[CaseResult]:
    """按 max_abs_diff 降序排序（topk 另看 index_match_rate 列，不混排成通过）。"""
    return sorted(results, key=lambda r: r.max_abs_diff, reverse=True)


def default_cases() -> list[OpCase]:
    """默认 CPU 小算子用例集：归一化/softmax/矩阵乘/行求和/top-k，含对照组。"""
    return [
        OpCase("layernorm_identical_control", "layernorm", (8, 64), "float32", 20251216,
               "layernorm_vec", "layernorm_vec", "vectorized", "vectorized",
               "float32", "float32", layernorm_vec, layernorm_vec,
               scale=3.0, offset=5.0, description="同实现对照组，应一致"),
        OpCase("layernorm_accum_order", "layernorm", (8, 64), "float32", 20251216,
               "layernorm_vec", "layernorm_seq", "vectorized_pairwise", "sequential",
               "float32", "float32", layernorm_vec, layernorm_seq,
               scale=3.0, offset=5.0, description="向量化 vs 逐元素顺序累加"),
        OpCase("layernorm_precision", "layernorm", (8, 64), "float32", 20251216,
               "layernorm_f64", "layernorm_f32", "vectorized", "vectorized",
               "float64", "float32", layernorm_f64, layernorm_f32,
               scale=3.0, offset=5.0, description="float64 累加 vs float32 累加"),
        OpCase("softmax_accum_order", "softmax", (8, 64), "float32", 7,
               "softmax_stable", "softmax_seq", "vectorized_pairwise", "sequential",
               "float32", "float32", softmax_stable, softmax_seq,
               description="向量化求和 vs 逐行顺序求和"),
        OpCase("softmax_precision", "softmax", (8, 64), "float32", 7,
               "softmax_f64", "softmax_f32", "vectorized", "vectorized",
               "float64", "float32", softmax_f64, softmax_f32,
               description="float64 vs float32 累加"),
        OpCase("matmul_blocked_order", "matmul", (32, 48, 16), "float32", 11,
               "matmul_ref", "matmul_blocked_k8", "blas_dot", "blocked_k8_sequential",
               "float32", "float32", matmul_ref,
               lambda a, b: matmul_blocked(a, b, block_k=8),
               description="整块 dot vs K 维分块顺序累加"),
        OpCase("matmul_precision", "matmul", (32, 48, 16), "float32", 11,
               "matmul_f64", "matmul_f32_blocked", "blas_dot", "blocked_k8_sequential",
               "float64", "float32", matmul_f64, matmul_f32,
               description="float64 累加 vs float32 分块累加"),
        OpCase("rowsum_pairwise_vs_seq", "row_sum", (16, 1024), "float32", 13,
               "row_sum_pairwise", "row_sum_seq", "pairwise", "sequential",
               "float32", "float32", row_sum_pairwise, row_sum_seq,
               scale=100.0, description="pairwise 求和 vs 顺序求和（大长度放大）"),
        OpCase("topk_consistent", "topk", (16, 50), "float32", 17,
               "topk_full_sort", "topk_argpartition", "full_sort", "argpartition_then_sort",
               "float32", "float32", topk_full_sort_idx, topk_argpartition_idx, k=5,
               description="两种选择算法在连续随机分数上应选出同下标"),
        OpCase("topk_precision_flip", "topk", (8, 20), "float64", 19,
               "topk_f64", "topk_f32_rounded", "full_sort", "full_sort",
               "float64", "float32", topk_full_sort_idx, topk_f64_as_f32, k=1,
               description="近并列值：f64 分辨 top1，f32 并列后按 tie-break 翻转"),
    ]


# --------------------------------------------------------------------------
# torch 扩展探测（不 import torch；未装时明确抛错）
# --------------------------------------------------------------------------
def torch_available() -> bool:
    return importlib.util.find_spec("torch") is not None


def run_case_torch(case: OpCase) -> CaseResult:
    """torch 双实现扩展入口：当前环境无 torch，直接抛错说明如何接线。

    接线方式（装好 CPU torch 后在此实现，不改上层 evaluate 流程）：
      inputs = generate_inputs(case)  # numpy, 按 seed
      torch.manual_seed(case.seed); torch.use_deterministic_algorithms(True)
      path_a = torch.from_numpy(inputs[0].copy()) -> torch 参考实现（eager）
      path_b = torch.from_numpy(inputs[0].copy()) -> torch 变形实现
      out_a = path_a.detach().numpy(); out_b = path_b.detach().numpy()
      然后复用 compute_metrics()/classify_source()/judge()。
    """
    raise RuntimeError(
        "torch 未安装（本机探针已实测缺失）：此入口只说明同一 OpCase 接口的 "
        "torch 双实现接线方式（见函数docstring），不在本框架内安装或冒充执行。"
    )
