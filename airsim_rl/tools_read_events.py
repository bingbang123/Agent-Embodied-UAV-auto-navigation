"""极简 tensorboard 事件解析器（不依赖 tensorboard / protobuf 包）。

TFRecord 记录格式: [8B 长度][4B masked-crc][length B 数据][4B masked-crc]
数据是 serialized tensorboard Event protobuf：
  Event.step        = field 2 (varint)
  Event.summary     = field 5 (message)
    Summary.value   = field 1 (repeated message)
      Value.tag       = 字符串字段
      Value.simple_value = float 字段 (wire type 5)
"""

import struct
import sys


def read_records(path):
    data = open(path, "rb").read()
    i, out = 0, []
    while i + 12 <= len(data):
        (length,) = struct.unpack("<Q", data[i:i + 8])
        i += 12
        if length <= 0 or i + length > len(data):
            break
        out.append(data[i:i + length])
        i += length + 4
    return out


def _varint(buf, p):
    shift = val = 0
    while True:
        b = buf[p]
        p += 1
        val |= (b & 0x7F) << shift
        if not b & 0x80:
            return val, p
        shift += 7


def fields(buf):
    """返回 [(field_no, wire_type, value)]，len-delimited 的 value 是 bytes。"""
    p, n, out = 0, len(buf), []
    while p < n:
        key, p = _varint(buf, p)
        fno, wt = key >> 3, key & 7
        if wt == 0:                       # varint
            v, p = _varint(buf, p)
        elif wt == 1:                     # 64-bit
            v = struct.unpack("<d", buf[p:p + 8])[0]; p += 8
        elif wt == 2:                     # length-delimited
            ln, p = _varint(buf, p)
            v = buf[p:p + ln]; p += ln
        elif wt == 5:                     # 32-bit float
            v = struct.unpack("<f", buf[p:p + 4])[0]; p += 4
        else:
            break
        out.append((fno, wt, v))
    return out


def parse(path):
    rows = []
    for rec in read_records(path):
        step, tag, value = None, None, None
        for fno, wt, v in fields(rec):
            if fno == 2 and wt == 0:
                step = v
            elif fno == 5 and wt == 2:
                for sf, swt, sv in fields(v):
                    if sf == 1 and swt == 2:
                        for vf, vwt, vv in fields(sv):
                            if vwt == 2:
                                try:
                                    tag = vv.decode("utf-8")
                                except Exception:
                                    pass
                            elif vwt == 5:
                                value = vv
        if tag is not None and value is not None:
            rows.append((step, tag, value))
    return rows


if __name__ == "__main__":
    for p in sys.argv[1:]:
        rows = parse(p)
        rows.sort()
        print("== %s: %d 个点" % (p, len(rows)))
        if rows:
            vals = [r[2] for r in rows]
            print("   步数 %d ~ %d" % (rows[0][0], rows[-1][0]))
            print("   首值 %.4f  末值 %.4f  最小 %.4f  最大 %.4f"
                  % (vals[0], vals[-1], min(vals), max(vals)))
            for r in rows[:3]:
                print("   step %-7d %.4f" % (r[0], r[2]))
            print("   ...")
            for r in rows[-3:]:
                print("   step %-7d %.4f" % (r[0], r[2]))