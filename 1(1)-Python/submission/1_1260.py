from __future__ import annotations
import copy
from collections import deque
from collections import defaultdict
from typing import DefaultDict, List


"""
TODO:
- __init__ 구현하기
- add_edge 구현하기
- dfs 구현하기 (재귀 또는 스택 방식 선택)
- bfs 구현하기
"""


class Graph:
    def __init__(self, n: int) -> None:
        """
        그래프 초기화
        n: 정점의 개수 (1번부터 n번까지)
        """
        self.n = n
        # 1..n번 정점의 인접 리스트. 중복 간선이 들어올 수 있으나
        # 방문 체크로 걸러지므로 그대로 저장한다.
        self.adj: DefaultDict[int, List[int]] = defaultdict(list)

    def add_edge(self, u: int, v: int) -> None:
        """
        양방향 간선 추가
        """
        self.adj[u].append(v)
        self.adj[v].append(u)

    def dfs(self, start: int) -> list[int]:
        """
        깊이 우선 탐색 (DFS)

        명시적 스택을 사용한 반복 방식.
        정점 번호가 작은 것을 먼저 방문해야 하므로,
        스택에는 내림차순으로 넣어 작은 번호가 먼저 pop 되게 한다.
        (N이 최대 1000이라 재귀 깊이 제한을 피하기 위해 스택 방식 사용)
        """
        visited = [False] * (self.n + 1)
        result: list[int] = []
        stack: list[int] = [start]
        while stack:
            node = stack.pop()
            if visited[node]:
                continue
            visited[node] = True
            result.append(node)
            for nxt in sorted(self.adj[node], reverse=True):
                if not visited[nxt]:
                    stack.append(nxt)
        return result

    def bfs(self, start: int) -> list[int]:
        """
        너비 우선 탐색 (BFS)
        큐를 사용하여 구현. 작은 번호부터 큐에 넣는다.
        """
        visited = [False] * (self.n + 1)
        result: list[int] = []
        queue: deque[int] = deque([start])
        visited[start] = True
        while queue:
            node = queue.popleft()
            result.append(node)
            for nxt in sorted(self.adj[node]):
                if not visited[nxt]:
                    visited[nxt] = True
                    queue.append(nxt)
        return result

    def search_and_print(self, start: int) -> None:
        """
        DFS와 BFS 결과를 출력
        """
        dfs_result = self.dfs(start)
        bfs_result = self.bfs(start)

        print(' '.join(map(str, dfs_result)))
        print(' '.join(map(str, bfs_result)))



from typing import Callable
import sys


"""
-아무것도 수정하지 마세요!
"""


def main() -> None:
    intify: Callable[[str], list[int]] = lambda l: [*map(int, l.split())]

    lines: list[str] = sys.stdin.readlines()

    N, M, V = intify(lines[0])

    graph = Graph(N)  # 그래프 생성

    for i in range(1, M + 1): # 간선 정보 입력
        u, v = intify(lines[i])
        graph.add_edge(u, v)

    graph.search_and_print(V) # DFS와 BFS 수행 및 출력


if __name__ == "__main__":
    main()
