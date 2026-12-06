"""Kiem luat thay duoi cua channel 18M tren du lieu gia.

Sao lai dung doan logic trong CELL cua scripts/build_pool18m_variant.py. Muc dich la
chung minh 4 tinh chat, khong phai mo phong toan bo channel:
  1. diem moi <= diem cu  -> khong doi gi
  2. diem moi >  diem cu  -> thay dung vi tri YEU NHAT, khong dung vi tri manh
  3. index 0 (hang 1)     -> khong bao gio bi thay
  4. danh sach 1 ung vien -> khong doi gi
"""

from __future__ import annotations


def apply_rule(
    old: list[str], ex: list[float | None], add: list[tuple[float, str]], slots: int = 5
):
    have = set(old)
    picked = []
    for value, smi in add:
        if len(picked) >= slots:
            break
        if smi in have:
            continue
        have.add(smi)
        picked.append((value, smi))
    if not picked:
        return list(old)
    ranked = sorted(
        (
            (ex[j] if j < len(ex) and ex[j] is not None else float("-inf"), j)
            for j in range(1, len(old))
        )
    )
    res = list(old)
    for (value, smi), (old_value, j) in zip(picked, ranked):
        if not (value > old_value):
            break
        res[j] = smi
    return res


def main() -> None:
    old = [f"old{i}" for i in range(25)]
    ex = [0.9 - 0.01 * i for i in range(25)]  # giam dan, old24 yeu nhat

    # 1. diem moi thap hon diem cu yeu nhat
    res = apply_rule(old, ex, [(0.1, "new_a")])
    assert res == old, "diem thap hon khong duoc thay"

    # 2. diem moi cao hon -> thay vi tri yeu nhat (index 24)
    res = apply_rule(old, ex, [(0.95, "new_b")])
    assert res[24] == "new_b" and res[0] == old[0], res[-3:]

    # 3. hang 1 khong bao gio bi cham, ke ca khi _old chi con 1 phan tu
    res = apply_rule(["only"], [0.0], [(0.99, "new_c")])
    assert res == ["only"], res
    res = apply_rule(old, ex, [(0.99, f"n{i}") for i in range(5)])
    assert res[0] == old[0], res[0]

    # 4. diem None o vi tri cu duoc coi la yeu nhat -> duoc thay truoc
    ex2 = list(ex)
    ex2[10] = None
    res = apply_rule(old, ex2, [(0.5, "new_d")])
    assert res[10] == "new_d", res[10]

    # 5. khong tao trung lap voi danh sach cu
    res = apply_rule(old, ex, [(0.99, "old3"), (0.98, "new_e")])
    assert "old3" in res and res.count("old3") == 1

    print("P18 guard OK: 5/5 tinh chat")


if __name__ == "__main__":
    main()
