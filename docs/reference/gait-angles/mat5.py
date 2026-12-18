"""Minimal MATLAB MAT-file v5 reader (pure Python, no numpy/scipy).

Reads numeric arrays, char arrays, cells and structs, which is all the open cat
kinematics files used by gait-angles-gen.py contain. Arrays come back as nested
lists in MATLAB order: a 2-D m x n array is a list of m rows; vectors (1 x n or
n x 1) are flat lists; scalars are plain numbers. Structs are dicts (a 1 x 1
struct) or lists of dicts; cells are lists.
"""
import struct, zlib

_NUM = {1: "b", 2: "B", 3: "h", 4: "H", 5: "i", 6: "I", 7: "f", 9: "d", 12: "q", 13: "Q"}
MI_MATRIX, MI_COMPRESSED = 14, 15
CLS_CELL, CLS_STRUCT, CLS_CHAR = 1, 2, 4


def _elements(buf, end):
    pos = 0
    while pos + 8 <= len(buf):
        typ, size = struct.unpack(end + "II", buf[pos:pos + 8])
        if typ >> 16:  # small data element: size in the upper half, data in 4 bytes
            size, typ = typ >> 16, typ & 0xFFFF
            yield typ, buf[pos + 4:pos + 4 + size]
            pos += 8
            continue
        yield typ, buf[pos + 8:pos + 8 + size]
        pos += 8 + size + (-size % 8)


def _values(typ, data, end):
    fmt = _NUM[typ]
    n = len(data) // struct.calcsize(fmt)
    return list(struct.unpack(end + fmt * n, data[:n * struct.calcsize(fmt)]))


def _shape(flat, dims):
    """Column-major flat list -> nested lists (2-D) or flat (vector/scalar)."""
    if len(dims) == 2:
        m, n = dims
        if m * n == 1:
            return flat[0]
        if m == 1 or n == 1:
            return flat
        return [[flat[i + j * m] for j in range(n)] for i in range(m)]
    return flat  # higher-rank arrays stay flat (column-major); not used here


def _matrix(data, end):
    parts = list(_elements(data, end))
    if not parts:
        return []
    flags = _values(parts[0][0], parts[0][1], end)
    cls = flags[0] & 0xFF
    dims = _values(parts[1][0], parts[1][1], end)
    count = 1
    for d in dims:
        count *= d
    rest = parts[3:]
    if cls == CLS_CELL:
        return _shape([_matrix(d, end) for _, d in rest], dims)
    if cls == CLS_STRUCT:
        flen = _values(rest[0][0], rest[0][1], end)[0]
        raw = rest[1][1]
        names = [raw[i:i + flen].split(b"\0")[0].decode() for i in range(0, len(raw), flen)]
        items = [_matrix(d, end) for _, d in rest[2:]]
        recs = [dict(zip(names, items[k * len(names):(k + 1) * len(names)])) for k in range(count)]
        return recs[0] if count == 1 else _shape(recs, dims)
    if not rest:
        return []
    vals = _values(rest[0][0], rest[0][1], end)
    if cls == CLS_CHAR:
        return "".join(chr(c) for c in vals)
    if len(rest) > 1:  # complex: keep the real part
        pass
    return _shape(vals, dims)


def loadmat(path):
    """Return {variable name: value} for a MAT v5 file."""
    with open(path, "rb") as f:
        raw = f.read()
    end = "<" if raw[126:128] == b"IM" else ">"
    out = {}
    body = raw[128:]
    for typ, data in _elements(body, end):
        if typ == MI_COMPRESSED:
            data = zlib.decompress(data)
            typ, size = struct.unpack(end + "II", data[:8])
            data = data[8:8 + size]
        if typ != MI_MATRIX:
            continue
        parts = list(_elements(data, end))
        name = parts[2][1].decode()
        out[name] = _matrix(data, end)
    return out
