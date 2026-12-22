"""The 2D and 3D lookup tables as flat arrays for feature_aware_sfc_cpp.

The C++ code has no tables of its own; these arrays are passed in on every call.
"""

import numpy as np

from .sfc_2d_tables import (
    crossing_excursion_insert_positions,
    linearization_crossing,
    linearization_regular,
)

_KEY_CHAR_CODE = {"x": 0, "i": 1, "o": 2, "e": 3}
_KEY_CHARS = "xioe"  # key char -> code 0..3; key code = sum(code_k * 4**k)


def _key_code(key):
    """Table key (string over x/i/o/e) -> int, sum(code(char_k) * 4**k)."""
    return sum(_KEY_CHAR_CODE[ch] * 4 ** k for k, ch in enumerate(key))


def encode_tables_2d():
    """The lookup tables as flat arrays for feature_aware_sfc_cpp.assemble_2d, or None if an
    entry does not have the expected shape. Read on every call, so the dicts
    in sfc_2d_tables.py stay the single source."""
    reg = np.zeros((256, 4), dtype=np.int64)
    reg_ok = np.zeros(256, dtype=np.uint8)
    cross = np.zeros((256, 4), dtype=np.int64)
    cross_ok = np.zeros(256, dtype=np.uint8)
    ins = [[] for _ in range(256)]
    try:
        for key, order in linearization_regular.items():
            if len(key) != 4 or sorted(order) != [0, 1, 2, 3]:
                return None
            code = _key_code(key)
            reg[code] = order
            reg_ok[code] = 1
        for key, order in linearization_crossing.items():
            positions = crossing_excursion_insert_positions.get(key)
            if positions is None:
                continue
            if len(key) != 4 or sorted(order) != [0, 1, 2, 3]:
                return None
            code = _key_code(key)
            cross[code] = order
            cross_ok[code] = 1
            ins[code] = [int(p) for p in positions]
    except (KeyError, TypeError, ValueError):
        return None
    ins_off = np.zeros(257, dtype=np.int64)
    ins_off[1:] = np.cumsum([len(v) for v in ins])
    ins_val = np.asarray([p for v in ins for p in v], dtype=np.int64)
    return reg.ravel(), reg_ok, cross.ravel(), ins_off, ins_val, cross_ok


def encode_tables_3d(regular_lookup, crossing_lookup):
    """regular_lookup / crossing_lookup for all 4**6 keys as flat arrays for
    feature_aware_sfc_cpp.assemble_3d (fallback entries included), or None if an entry does
    not have the expected shape. Calls the lookup functions it is given on
    every call, so they stay the single source."""
    n = 4 ** 6
    reg = np.zeros((n, 8), dtype=np.int64)
    cross = np.zeros((n, 8), dtype=np.int64)
    ins = []
    for code in range(n):
        key = "".join(_KEY_CHARS[(code >> (2 * k)) & 3] for k in range(6))
        r_order = regular_lookup(key)
        c_order, positions = crossing_lookup(key)
        if sorted(r_order) != list(range(8)) or sorted(c_order) != list(range(8)):
            return None
        reg[code] = r_order
        cross[code] = c_order
        ins.append([int(p) for p in positions])
    ins_off = np.zeros(n + 1, dtype=np.int64)
    ins_off[1:] = np.cumsum([len(v) for v in ins])
    ins_val = np.asarray([p for v in ins for p in v], dtype=np.int64)
    return reg.ravel(), cross.ravel(), ins_off, ins_val
