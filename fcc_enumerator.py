import itertools


def build_fcc_unit_cell():
    """Строит 14-узловую элементарную ячейку ГЦК (8 вершин куба + 6 центров граней)
    в удвоенных координатах (сторона куба = 2), чтобы все координаты были целыми.
    """
    nodes = []
    # 8 вершин куба
    for x, y, z in itertools.product([0, 2], repeat=3):
        nodes.append((x, y, z))

    # 6 центров граней
    face_centers = [
        (1, 1, 0),
        (1, 1, 2),
        (1, 0, 1),
        (1, 2, 1),
        (0, 1, 1),
        (2, 1, 1),
    ]
    nodes.extend(face_centers)
    nodes = sorted(list(set(nodes)))

    # 12 векторов ближайших соседей ⟨110⟩ (квадрат длины = 2 в удвоенных координатах)
    adj = {i: [] for i in range(len(nodes))}
    for i, u in enumerate(nodes):
        for j, v in enumerate(nodes):
            if i != j:
                dist_sq = sum((a - b) ** 2 for a, b in zip(u, v))
                if dist_sq == 2:
                    adj[i].append(j)

    return nodes, adj


def canonicalize_cycle(cycle):
    """Приводит замкнутый цикл к каноническому виду (минимальный лексикографический кортеж),

    устраняя дубликаты от выбора стартовой вершины и направления обхода.
    """
    n = len(cycle)
    rotations = [tuple(cycle[i:] + cycle[:i]) for i in range(n)]
    rev_cycle = list(reversed(cycle))
    rev_rotations = [tuple(rev_cycle[i:] + rev_cycle[:i]) for i in range(n)]
    return min(rotations + rev_rotations)


def has_collinear_steps(cycle, nodes):
    """Проверяет, есть ли в замкнутом контуре прямые участки (угол 0° между соседними звеньями)."""
    n = len(cycle)
    for i in range(n):
        u = nodes[cycle[(i - 1) % n]]
        v = nodes[cycle[i]]
        w = nodes[cycle[(i + 1) % n]]
        vec1 = tuple(v[k] - u[k] for k in range(3))
        vec2 = tuple(w[k] - v[k] for k in range(3))
        if vec1 == vec2:
            return True
    return False


def enumerate_loops(nodes, adj, max_len=14):
    """Поиск в глубину (DFS) всех простых замкнутых циклов в элементарной ячейке ГЦК."""
    unique_cycles = set()
    num_nodes = len(nodes)

    def dfs(start, current, path, visited):
        if len(path) >= 3:
            if start in adj[current]:
                unique_cycles.add(canonicalize_cycle(path))

        if len(path) == max_len:
            return

        for nxt in adj[current]:
            # Оптимизация симметрии: посещаем только узлы с индексом > start
            if nxt > start and nxt not in visited:
                visited.add(nxt)
                path.append(nxt)
                dfs(start, nxt, path, visited)
                path.pop()
                visited.remove(nxt)

    for start_node in range(num_nodes):
        dfs(start_node, start_node, [start_node], {start_node})

    return unique_cycles


if __name__ == "__main__":
    print("Генерация 14-узловой ячейки ГЦК...")
    nodes, adj = build_fcc_unit_cell()
    print(f"Узлов в ячейке: {len(nodes)}")

    print("Перебор простых замкнутых циклов (L = 3..14)...")
    cycles = enumerate_loops(nodes, adj, max_len=14)

    # Эталонные значения из таблицы следствия С100 корпуса ГТВ
    corpus_targets = {
        3: (32, 0),
        4: (75, 0),
        5: (216, 0),
        6: (624, 0),
        7: (1464, 0),
        8: (2532, 0),
        9: (3064, 1608),
        10: (2436, 1668),
        11: (1104, 912),
        12: (200, 168),
        13: (0, 0),
        14: (0, 0),
    }

    print(
        f"\n{'L':<4} | {'Найдено':<10} | {'Эталон С100':<12} | {'Прямые (0°)':<12} | {'Эталон (0°)':<12} | Статус"
    )
    print("-" * 72)

    total_found = 0
    total_collinear = 0

    for L in range(3, 15):
        c_L = [c for c in cycles if len(c) == L]
        col_L = [c for c in c_L if has_collinear_steps(c, nodes)]

        count = len(c_L)
        col_count = len(col_L)
        total_found += count
        total_collinear += col_count

        target_tot, target_col = corpus_targets[L]
        status = (
            "OK" if (count == target_tot and col_count == target_col) else "MISMATCH"
        )
        print(
            f"{L:<4} | {count:<10} | {target_tot:<12} | {col_count:<12} | {target_col:<12} | {status}"
        )

    print("-" * 72)
    print(
        f"ИТОГО: найдено {total_found} контуров (эталон: 11747), из них с прямыми участками: {total_collinear} (эталон: 4356)"
    )

import math



