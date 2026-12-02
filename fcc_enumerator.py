import math


def quat_mul(q1, q2):
    """Умножение двух кватернионов q = (w, x, y, z)."""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return (
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    )


def quat_from_axis_angle(axis, angle_rad):
    """Строит кватернион поворота вокруг единичной оси на угол angle_rad."""
    half = angle_rad / 2.0
    s = math.sin(half)
    return (math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s)


def normalize(v):
    norm = math.sqrt(sum(c * c for c in v))
    return tuple(c / norm for c in v) if norm > 1e-12 else (0.0, 0.0, 0.0)


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def get_face_normal(t_prev, t_curr):
    """Определяет каноническую нормаль грани ГЦК для пары последовательных ребер ⟨110⟩.

    Если ребра неколлинеарны, их векторное произведение задает нормаль плоскости перехода
    (плоскости {111} для углов 60°/120°, {100} для 90°, {110} для 180°).
    """
    n = cross(t_prev, t_curr)
    if math.sqrt(dot(n, n)) > 1e-9:
        return normalize(n)
    # Для прямого участка (0°) нормаль не меняется (кручение = 0)
    return None


def rotation_between_frames(frame1, frame2):
    """Вычисляет кватернион минимального поворота, переводящего ортонормированный

    репер Дарбу frame1 = (t1, n1, b1) в frame2 = (t2, n2, b2).
    """
    t1, n1, b1 = frame1
    t2, n2, b2 = frame2

    # Матрица перехода R = F2 * F1^T
    m00 = t2[0] * t1[0] + n2[0] * n1[0] + b2[0] * b1[0]
    m01 = t2[0] * t1[1] + n2[0] * n1[1] + b2[0] * b1[1]
    m02 = t2[0] * t1[2] + n2[0] * n1[2] + b2[0] * b1[2]

    m10 = t2[1] * t1[0] + n2[1] * n1[0] + b2[1] * b1[0]
    m11 = t2[1] * t1[1] + n2[1] * n1[1] + b2[1] * b1[1]
    m12 = t2[1] * t1[2] + n2[1] * n1[2] + b2[1] * b1[2]

    m20 = t2[2] * t1[0] + n2[2] * n1[0] + b2[2] * b1[0]
    m21 = t2[2] * t1[1] + n2[2] * n1[1] + b2[2] * b1[1]
    m22 = t2[2] * t1[2] + n2[2] * n1[2] + b2[2] * b1[2]

    trace = m00 + m11 + m22
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (m21 - m12) * s
        y = (m02 - m20) * s
        z = (m10 - m01) * s
    elif (m00 > m11) and (m00 > m22):
        s = 2.0 * math.sqrt(1.0 + m00 - m11 - m22)
        w = (m21 - m12) / s
        x = 0.25 * s
        y = (m01 + m10) / s
        z = (m02 + m20) / s
    elif m11 > m22:
        s = 2.0 * math.sqrt(1.0 + m11 - m00 - m22)
        w = (m02 - m20) / s
        x = (m01 + m10) / s
        y = 0.25 * s
        z = (m12 + m21) / s
    else:
        s = 2.0 * math.sqrt(1.0 + m22 - m00 - m11)
        w = (m10 - m01) / s
        x = (m02 + m20) / s
        y = (m12 + m21) / s
        z = 0.25 * s

    return (w, x, y, z)


def classify_loop_darbu(cycle, nodes):
    """Обходит замкнутый контур с переносом репера Дарбу (t, n, b).

    Возвращает итоговый кватернион Q_end и класс частицы:
    'fermion' (Q = -I), 'boson' (Q = +I) или 'unclosed'.
    """
    n_len = len(cycle)
    edges = []
    for i in range(n_len):
        u = nodes[cycle[i]]
        v = nodes[cycle[(i + 1) % n_len]]
        edges.append(normalize(tuple(v[k] - u[k] for k in range(3))))

    # Инициализация репера на первом ребре
    t0 = edges[0]
    n0 = get_face_normal(edges[-1], t0)
    if n0 is None:
        # Если первый угол 0°, ищем первый ненулевой поворот в цикле
        for i in range(n_len):
            cand = get_face_normal(edges[i - 1], edges[i])
            if cand is not None:
                n0 = cand
                break
    b0 = cross(t0, n0)
    start_frame = (t0, n0, b0)

    curr_frame = start_frame
    q_total = (1.0, 0.0, 0.0, 0.0)

    for i in range(n_len):
        t_next = edges[(i + 1) % n_len]
        n_next = get_face_normal(curr_frame[0], t_next)
        if n_next is None:
            n_next = curr_frame[1]
        b_next = cross(t_next, n_next)
        next_frame = (t_next, n_next, b_next)

        q_step = rotation_between_frames(curr_frame, next_frame)
        q_total = quat_mul(q_total, q_step)
        curr_frame = next_frame

    # Проверка замыкания в SU(2) / Spin(3): +I = (1,0,0,0), -I = (-1,0,0,0)
    w, x, y, z = q_total
    vec_norm = math.sqrt(x * x + y * y + z * z)

    if vec_norm < 1e-6:
        if abs(w - 1.0) < 1e-6:
            return q_total, "boson"
        elif abs(w + 1.0) < 1e-6:
            return q_total, "fermion"

    return q_total, "unclosed"
