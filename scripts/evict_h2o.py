#!/usr/bin/env python
"""H2O（Heavy-Hitter Oracle）打分逻辑——纯函数，不占 GPU、不依赖在线驱逐。

背景（Task 7）：brief 设想「借 `KVCacheMetricsCollector.on_block_accessed` 累积计数，
释放低频块」实现 H2O。经可行性核查（见 ``runs/qwen7b_evict/h2o_blocker.md``），
该 collector 是**观测性**组件：默认关闭（``kv_cache_metrics=False``）、默认采样率
0.01，且 ``on_block_accessed`` 仅在 prefix caching 打开时由 ``BlockPool.touch``
触发；研究协议固定 prefix caching 关闭，主路径上该回调**从不触发**。真正的 H2O
需要 attention kernel 内的逐 token softmax 累积分数（在 Triton tile 的寄存器里算，
未导出）加任意分散 victim 集与对应 mask——远超合理努力范围。

因此本模块只交付**可复用、可验证的打分逻辑**（无论在线是否接通都有价值）：

  - ``access_score_update``：累积每块访问分数（支持加权，对应 H2O 的累积注意力质量）；
  - ``select_victims``：按分数从低到高挑 victim，保护块（sink/heavy hitter）保留。

 honors "研究诚信第一"：本模块**不**声称实现了在线 H2O 驱逐，不产出任何 PPL/NIAH
 数字。在线可行性结论与降级理由见 blocker 文档与 task-7-report.md。
"""
from collections.abc import Iterable, Mapping, Sequence


def access_score_update(
    counts: dict[int, float],
    accessed_blocks: Iterable[int],
    weights: Sequence[float] | None = None,
) -> dict[int, float]:
    """把本步被访问的块累积到 ``counts``（原地更新，返回同一对象便于链式调用）。

    Args:
        counts: ``{block_id: score}``，会被原地修改。
        accessed_blocks: 本步被访问（attended）的块 id 序列。
        weights: 可选，与 ``accessed_blocks`` 等长的访问质量（如该块在本步获得的
            注意力质量）；省略时每块 +1（退化为访问次数计数）。

    Raises:
        ValueError: ``weights`` 给定但长度与 ``accessed_blocks`` 不符。
    """
    if weights is None:
        for bid in accessed_blocks:
            counts[bid] = counts.get(bid, 0.0) + 1.0
    else:
        blocks = list(accessed_blocks)
        if len(weights) != len(blocks):
            raise ValueError(
                f"weights 长度({len(weights)}) 与 accessed_blocks 长度"
                f"({len(blocks)}) 不符"
            )
        for bid, w in zip(blocks, weights):
            counts[bid] = counts.get(bid, 0.0) + float(w)
    return counts


def select_victims(
    counts: Mapping[int, float],
    protect_blocks: Iterable[int],
    n_evict: int,
) -> list[int]:
    """按累积分数从低到高选出 ``n_evict`` 个可驱逐块（skip 集合）。

    - ``protect_blocks``（sink 段 + heavy hitter）**永不**进入 skip；
    - 同分按 ``block_id`` 升序决定顺序，保证确定性、可复现；
    - 请求数超过候选数时返回全部候选（不报错）；``n_evict<=0`` 返回空；
      负预算抛 ``ValueError``。

    Returns:
        按驱逐优先级（分数升序）排列的 block id 列表。
    """
    if n_evict < 0:
        raise ValueError(f"n_evict 不能为负，实际 {n_evict}")
    if n_evict == 0:
        return []
    protect = set(protect_blocks)
    candidates = [
        (score, bid)
        for bid, score in counts.items()
        if bid not in protect
    ]
    # 分数升序、同分按 block_id 升序（元组天然按第二元素排）
    candidates.sort(key=lambda t: (t[0], t[1]))
    return [bid for _, bid in candidates[:n_evict]]
