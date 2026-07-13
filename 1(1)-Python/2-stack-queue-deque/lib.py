from __future__ import annotations
from collections import deque


"""
TODO:
- rotate_and_remove 구현하기
"""


def create_circular_queue(n: int) -> deque[int]:
    """1부터 n까지의 숫자로 deque를 생성합니다."""
    return deque(range(1, n + 1))


def rotate_and_remove(queue: deque[int], k: int) -> int:
    """
    큐에서 k번째 원소를 제거하고 반환합니다.
    앞에서 k-1칸 회전시키면 k번째 원소가 맨 앞에 오므로,
    그 원소를 popleft로 꺼낸다.
    """
    queue.rotate(-(k - 1))
    return queue.popleft()
