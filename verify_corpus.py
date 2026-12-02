import json
import math
import os
from fcc_enumerator import build_fcc_unit_cell, enumerate_loops, has_collinear_steps


def quat_mul(q1, q2):
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def load_darboux_table(filepath="darboux_144.json"):
    """Загружает таблицу 144 поворотов из JSON и строит быстрый словарь переходов."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Файл {filepath} не найден. Сначала сгенерируйте таблицу 144"
            " поворотов."
        )

    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Отображение вектора направления <110> в его индекс (0..11)
    dir_to_idx = {tuple(d): idx for idx, d in enumerate(data["directions_110"])}

    # Матрица кватернионов (from_idx, to_idx) -> (w, x, y, z)
    q_table = {}
    for tr in data["transitions"]:
        q_table[(tr["from_idx"], tr["to_idx"])] = tuple(tr["quaternion"])

    return dir_to_idx, q_table


def classify_loop_with_table(cycle, nodes, dir_to_idx, q_table):
    """Обходит замкнутый контур по таблице 144 кватернионов и определяет класс (С34, С100)."""
    n_len = len(cycle)
    edge_indices = []

    for i in range(n_len):
        u = nodes[cycle[i]]
        v = nodes[cycle[(i + 1) % n_len]]
        vec = tuple(v[k] - u[k] for k in range(3))
        edge_indices.append(dir_to_idx[vec])

    q_total = (1.0, 0.0, 0.0, 0.0)
    for i in range(n_len):
        idx_in = edge_indices[i]
        idx_out = edge_indices[(i + 1) % n_len]
        q_step = q_table[(idx_in, idx_out)]
        q_total = quat_mul(q_total, q_step)

    w, x, y, z = q_total
    vec_norm = math.sqrt(x * x + y * y + z * z)

    if vec_norm < 1e-6:
        if abs(w - 1.0) < 1e-6:
            return q_total, "boson"
        elif abs(w + 1.0) < 1e-6:
            return q_total, "fermion"

    return q_total, "unclosed"


def run_verification():
    print("=== ЗАПУСК ВЕРИФИКАЦИИ КОРПУСА ГТВ (С34-С36, С100) ===\n")

    # 1. Загрузка таблицы 144 поворотов
    dir_to_idx, q_table = load_darboux_table("darboux_144.json")
    assert len(q_table) == 144, f"Ожидалось 144 перехода, найдено {len(q_table)}"
    print("[OK] Таблица darboux_144.json загружена (144 кватерниона).")

    # 2. Генерация 14-узловой ячейки ГЦК и перебор контуров
    nodes, adj = build_fcc_unit_cell()
    assert len(nodes) == 14, f"Ожидалось 14 узлов, найдено {len(nodes)}"

    cycles = enumerate_loops(nodes, adj, max_len=14)
    assert (
        len(cycles) == 11747
    ), f"Ожидалось 11747 контуров, найдено {len(cycles)}"
    print("[OK] Геометрический перебор в ячейке ГЦК: ровно 11 747 контуров.")

    # 3. Топологическая фильтрация по длинам L = 3..12
    # Эталон из таблицы следствия С100: L: (всего, фермионы, бозоны)
    expected_s100 = {
        3: (32, 32, 0),
        4: (75, 51, 0),
        5: (216, 0, 0),
        6: (624, 16, 48),
        7: (1464, 0, 48),
        8: (2532, 132, 132),
        9: (3064, 0, 26),
        10: (2436, 0, 0),
        11: (1104, 0, 0),
        12: (200, 0, 0),
    }

    total_fermions = 0
    total_bosons = 0

    print(
        f"\n{'L':<4} | {'Всего':<8} | {'Фермионы':<10} | {'Бозоны':<8} | {'Статус'}"
    )
    print("-" * 46)

    for L in range(3, 13):
        c_L = [c for c in cycles if len(c) == L]
        fermions_L = 0
        bosons_L = 0

        for c in c_L:
            _, cls = classify_loop_with_table(c, nodes, dir_to_idx, q_table)
            if cls == "fermion":
                fermions_L += 1
            elif cls == "boson":
                bosons_L += 1

        total_fermions += fermions_L
        total_bosons += bosons_L

        exp_tot, exp_f, exp_b = expected_s100[L]
        ok = len(c_L) == exp_tot and fermions_L == exp_f and bosons_L == exp_b
        status = "OK" if ok else f"DIFF (ожидалось {exp_f}F/{exp_b}B)"
        print(
            f"{L:<4} | {len(c_L):<8} | {fermions_L:<10} | {bosons_L:<8} | {status}"
        )

    print("-" * 46)
    print(
        f"ИТОГО ВЫЖИВШИХ КОНТУРОВ: {total_fermions + total_bosons} из 11 747"
    )
    print(f" -> Фермионы (U = -I): {total_fermions} (эталон: 231)")
    print(f" -> Бозоны   (U = +I): {total_bosons} (эталон: 254)")

    if total_fermions == 231 and total_bosons == 254:
        print(
            "\nALL CORPUS CHECKS PASSED: 11747 loops -> 231 fermions + 254"
            " bosons (485 total)."
        )
    else:
        print(
            "\nВНИМАНИЕ: Распределение не совпало с эталоном С100. Проверьте"
            " конвенцию знаков нормалей в darboux_144.json."
        )


if __name__ == "__main__":
    run_verification()
