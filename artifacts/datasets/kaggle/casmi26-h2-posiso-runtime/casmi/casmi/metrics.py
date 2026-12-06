"""Metric của cuộc thi và phần rã của nó.

MRR@25 = độ phủ × thứ hạng có điều kiện. Hai thành phần này phải đo riêng:
một cải tiến xếp hạng không bù được một đáp án bị thiếu khỏi bể ứng viên, và
ngược lại. Gộp chúng vào một con số duy nhất sẽ che mất nguyên nhân thất bại.
"""

from __future__ import annotations

import numpy as np

MAX_RANK = 25


def reciprocal_rank(rank: int | None, max_rank: int = MAX_RANK) -> float:
    """Điểm của một phân tử: 1/vị trí đoán đúng đầu tiên, 0 nếu trượt top-k.

    `rank` là vị trí 1-based, hoặc None nếu không có đoán đúng nào trong top-k.
    """
    if rank is None or rank < 1 or rank > max_rank:
        return 0.0
    return 1.0 / rank


def mrr_at_k(ranks, max_rank: int = MAX_RANK) -> float:
    """Trung bình nghịch đảo thứ hạng trên toàn bộ phân tử."""
    vals = [reciprocal_rank(r, max_rank) for r in ranks]
    return float(np.mean(vals)) if vals else 0.0


def decomposition(ranks, covered, max_rank: int = MAX_RANK) -> dict:
    """Tách MRR thành độ phủ và thứ hạng có điều kiện.

    covered[i] = đáp án của phân tử i có nằm trong bể ứng viên hay không.
    Thứ hạng có điều kiện chỉ tính trên các phân tử đã được phủ.
    """
    ranks = list(ranks)
    covered = np.asarray(covered, dtype=bool)
    rr = np.array([reciprocal_rank(r, max_rank) for r in ranks])

    cond = rr[covered]
    return {
        "n_molecules": len(ranks),
        "coverage": float(covered.mean()) if len(covered) else 0.0,
        "conditional_mrr": float(cond.mean()) if cond.size else 0.0,
        "mrr": float(rr.mean()) if rr.size else 0.0,
        "mean_rank_given_covered": float(
            np.mean([r for r, c in zip(ranks, covered) if c and r is not None])
        ) if any(c and r is not None for r, c in zip(ranks, covered)) else float("nan"),
        "top1_rate": float(np.mean([r == 1 for r in ranks])) if ranks else 0.0,
    }


def recall_at_k(pool_sizes, answer_in_pool, k: int) -> float:
    """Tỷ lệ đáp án chắc chắn lọt vào bài nộp top-k.

    Chỉ tính là đạt khi đáp án nằm trong bể VÀ bể đủ nhỏ để nộp trọn. Một bể
    100 ứng viên có chứa đáp án vẫn có thể mất đáp án khi chỉ được nộp 25.
    """
    sizes = np.asarray(pool_sizes)
    inside = np.asarray(answer_in_pool, dtype=bool)
    if sizes.size == 0:
        return 0.0
    return float(np.mean(inside & (sizes <= k)))


def summarize_pool_sizes(pool_sizes) -> dict:
    s = np.asarray(pool_sizes)
    if s.size == 0:
        return {}
    return {
        "median": float(np.median(s)),
        "p25": float(np.percentile(s, 25)),
        "p75": float(np.percentile(s, 75)),
        "p90": float(np.percentile(s, 90)),
        "max": int(s.max()),
    }
