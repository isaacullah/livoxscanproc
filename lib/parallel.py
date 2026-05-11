from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
from typing import Callable, Iterable, List, TypeVar

T = TypeVar("T")
R = TypeVar("R")


def default_worker_count() -> int:
    """Return max usable workers (n-1 CPUs)."""
    return max(1, multiprocessing.cpu_count() - 1)


def parallel_map(fn: Callable[[T], R], items: Iterable[T], *, n_workers: int | None = None) -> List[R]:
    """Fail-fast parallel map.

    - Caps workers to number of tasks.
    - Uses n-1 CPUs by default.
    - Preserves input order.
    - Raises immediately on first failure.
    """
    items_list = list(items)
    if not items_list:
        return []

    # Determine worker count
    if n_workers is None:
        n_workers = default_worker_count()

    # Never use more workers than tasks
    n_workers = min(n_workers, len(items_list))

    if n_workers <= 1:
        return [fn(x) for x in items_list]

    results: List[R] = [None] * len(items_list)  # type: ignore

    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        fut_to_idx = {ex.submit(fn, items_list[i]): i for i in range(len(items_list))}
        try:
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                results[idx] = fut.result()
        except Exception:
            for fut in fut_to_idx:
                fut.cancel()
            raise

    return results
