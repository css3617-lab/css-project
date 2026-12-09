"""Minimal ONNX protobuf editor (no `onnx` package needed).

Functions
- list_nodes(path): [(op_type, name, inputs, outputs)]
- add_outputs_and_dynamic(path, out_path, new_outputs, dynamic_hw=False)
  appends graph outputs (name only; ORT infers type) and optionally makes the
  H/W dims of the first graph input symbolic, so that conv nets accept any size.
"""
import sys


def _varint(buf, i):
    r = s = 0
    while True:
        b = buf[i]; i += 1
        r |= (b & 0x7F) << s; s += 7
        if b < 0x80:
            return r, i


def _enc_varint(v):
    out = bytearray()
    while True:
        b = v & 0x7F; v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b); return bytes(out)


def fields(buf):
    """Yield (field_no, wire_type, value_or_bytes, start, end)."""
    i, n = 0, len(buf)
    while i < n:
        st = i
        key, i = _varint(buf, i)
        f, wt = key >> 3, key & 7
        if wt == 0:
            v, i = _varint(buf, i)
        elif wt == 1:
            v = buf[i:i + 8]; i += 8
        elif wt == 2:
            l, i = _varint(buf, i); v = buf[i:i + l]; i += l
        elif wt == 5:
            v = buf[i:i + 4]; i += 4
        else:
            raise ValueError(f"wire type {wt}")
        yield f, wt, v, st, i


def _ld(f, payload):
    return _enc_varint((f << 3) | 2) + _enc_varint(len(payload)) + payload


def _get_graph(model):
    for f, wt, v, st, en in fields(model):
        if f == 7:
            return v, st, en
    raise ValueError("no graph")


def list_nodes(path):
    model = open(path, 'rb').read()
    graph, _, _ = _get_graph(model)
    nodes = []
    for f, wt, v, _, _ in fields(graph):
        if f == 1:  # NodeProto
            ins, outs, name, op = [], [], '', ''
            for nf, _, nv, _, _ in fields(v):
                if nf == 1: ins.append(bytes(nv).decode())
                elif nf == 2: outs.append(bytes(nv).decode())
                elif nf == 3: name = bytes(nv).decode()
                elif nf == 4: op = bytes(nv).decode()
            nodes.append((op, name, ins, outs))
    return nodes


def graph_io(path):
    model = open(path, 'rb').read()
    graph, _, _ = _get_graph(model)
    ins, outs = [], []
    for f, wt, v, _, _ in fields(graph):
        if f in (11, 12):
            name = [bytes(nv).decode() for nf, _, nv, _, _ in fields(v) if nf == 1][0]
            (ins if f == 11 else outs).append(name)
    return ins, outs


def _dynamic_input(vi):
    """ValueInfoProto -> same with dims 0, 2, 3 replaced by dim_param."""
    out = bytearray()
    for f, wt, v, st, en in fields(vi):
        if f != 2:
            out += vi[st:en]; continue
        # TypeProto: field 1 tensor_type
        tp = bytearray()
        for tf, twt, tv, tst, ten in fields(v):
            if tf != 1:
                tp += v[tst:ten]; continue
            tt = bytearray()
            for ttf, ttwt, ttv, ttst, tten in fields(tv):
                if ttf != 2:
                    tt += tv[ttst:tten]; continue
                # TensorShapeProto: repeated dim (field 1)
                shp = bytearray(); k = 0
                for sf, swt, sv, sst, sen in fields(ttv):
                    if sf == 1:
                        if k in (0, 2, 3):
                            name = {0: 'N', 2: 'H', 3: 'W'}[k].encode()
                            shp += _ld(1, _ld(2, name))  # dim_param=2
                        else:
                            shp += ttv[sst:sen]
                        k += 1
                    else:
                        shp += ttv[sst:sen]
                tt += _ld(2, bytes(shp))
            tp += _ld(1, bytes(tt))
        out += _ld(2, bytes(tp))
    return bytes(out)


def add_outputs_and_dynamic(path, out_path, new_outputs, dynamic_hw=False, drop_old_outputs=False):
    model = open(path, 'rb').read()
    graph, gst, gen = _get_graph(model)
    g = bytearray(); first_input = True
    for f, wt, v, st, en in fields(graph):
        if f == 11 and dynamic_hw and first_input:
            g += _ld(11, _dynamic_input(v)); first_input = False
        elif f == 12 and drop_old_outputs:
            continue
        elif f == 13 and dynamic_hw:
            continue  # drop value_info (static shapes would conflict)
        else:
            g += graph[st:en]
    for name in new_outputs:
        g += _ld(12, _ld(1, name.encode()))
    newmodel = bytes(model[:gst]) + _ld(7, bytes(g)) + bytes(model[gen:])
    open(out_path, 'wb').write(newmodel)


if __name__ == '__main__':
    for op, name, ins, outs in list_nodes(sys.argv[1]):
        print(op, name, ins[:2], outs)
