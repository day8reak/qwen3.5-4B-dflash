"""Widen the measured M64 body while keeping 64-row cache and GDR transitions in order."""

import copy
from collections import Counter
import numpy as np
from assets import require
from gate import custom_nodes
from ge import dependency_order, dtype_shape, nd_desc, node_name, tensor_node

MM, DQ, OP = "QuantBatchMatmulV4444", "DynamicQuant", "TargetGateUpPanel"
PAGE = 64
QUAD, STREAM = "TargetGateUpQuad", "TargetGateUpStream"
FEATURE_PAGES = ("features", *(f"features_next{p * PAGE}" for p in range(1, 8)))


def gate_nodes(cls, branch, rows, panel, name):
    nodes, output = custom_nodes(cls, branch, rows, panel, name, activation_tile=128 if rows == 512 else None)
    if rows in (256, 512):
        nodes[-1].type = QUAD if rows == 256 else STREAM
        del nodes[-1].attr["cube_dequant"]
        del nodes[-1].attr["prefetch_b"]
    return nodes, output


class Builder:
    def __init__(self, cls, pages=2):
        self.cls = cls
        self.pages = pages
        self.rows = pages * PAGE
        self.prefix = f"pf{self.rows}_"
        self.nodes = {}
        self.constants = {}

    def add(self, n):
        require(n.name not in self.nodes, "duplicate wide Prefill node: " + n.name)
        self.nodes[n.name] = n
        return n.name + ":0"

    def op(self, name, kind, ins, outs):
        return self.add(tensor_node(self.cls, self.prefix + name, kind, ins, outs))

    def const(self, value, dt=7):
        key = (tuple(value), dt)
        if key not in self.constants:
            a = np.array(value, dtype={5: "<i2", 7: "<i4", 8: "<i8"}[dt])
            index = len(self.constants)
            while self.prefix + "c" + str(index) in self.nodes:
                index += 1
            n = tensor_node(self.cls, self.prefix + "c" + str(index), "Const", [], [("y", dt, a.shape)])
            t = n.attr["value"].t
            t.desc.CopyFrom(n.output_desc[0])
            t.data = a.tobytes()
            self.constants[key] = self.add(n)
        return self.constants[key]

    def slice_rows(self, stem, edge, dt, shape, axis, offset, length):
        begin, size = [0] * len(shape), list(shape)
        begin[axis], size[axis] = offset, length
        return self.op(
            stem,
            "Slice",
            [
                (edge, "x", dt, shape),
                (self.const(begin), "offsets", 7, [len(shape)]),
                (self.const(size), "size", 7, [len(shape)]),
            ],
            [("y", dt, size)],
        )

    def split_pages(self, stem, edge, dt, width=None):
        full = [1, self.rows] if width is None else [1, self.rows, width]
        return [self.slice_rows(f"{stem}_p{i}", edge, dt, full, 1, i * PAGE, PAGE) for i in range(self.pages)]

    def join(self, name, edges, dt, part_rows, width):
        edge = self.op(
            name,
            "ConcatD",
            [(e, f"x{i}", dt, [1, part_rows, width]) for i, e in enumerate(edges)],
            [("y", dt, [1, part_rows * len(edges), width])],
        )
        op = self.nodes[node_name(edge)]
        op.attr["N"].i, op.attr["concat_dim"].i = len(edges), 1
        return edge


def widen(model, abi, layers, panels, *, pages=2):
    """Preserve per-page attention masks, recurrence, ref ordering and every public state."""
    (g,) = model.graph
    src = {n.name: n for n in g.op}
    (net,) = (n for n in g.op if n.type == "NetOutput")
    data = sorted((n for n in g.op if n.type in ("Data", "RefData")), key=lambda n: n.attr["index"].i)
    named = {s["name"]: n for s, n in zip(abi["inputs"], data, strict=True)}
    ports = {s["name"]: e for s, e in zip(abi["outputs"], net.input[: len(abi["outputs"])], strict=True)}
    controls = list(net.input[len(ports) :])
    require(
        len(src) == len(g.op)
        and list(ports)[:2] == ["prefill_head_input", "features"]
        and set(named) == {"input_ids", "start_position", "valid_rows", *list(ports)[2:]}
        and all(e.endswith(":-1") for e in controls),
        "unexpected split-Head Target ABI",
    )
    require(
        abi["inputs"][0] == dict(name="input_ids", dtype="int64", shape=[1, PAGE])
        and abi["outputs"][1]["shape"][:2] == [1, PAGE],
        "expected M64 source",
    )
    require(pages in (2, 4, 8), "unsupported number of native Prefill pages")
    b = Builder(type(net), pages)
    rows = b.rows
    shared = {n.name for n in g.op if n.type in ("Const", "FileConstant", "Data", "RefData")}
    for name in shared:
        n = type(net)()
        n.CopyFrom(src[name])
        b.add(n)
    ids = named["input_ids"].name
    for d in (*b.nodes[ids].input_desc, *b.nodes[ids].output_desc):
        nd_desc(d, d.name, 8, [1, rows])
    blocks = b.split_pages("ids", ids + ":0", 8)
    start = named["start_position"].name + ":0"
    valid = named["valid_rows"].name + ":0"
    last_offset = (pages - 1) * PAGE
    tail = b.op(
        "next_valid",
        "Sub",
        [(valid, "x1", 5, [1]), (b.const([last_offset], 5), "x2", 5, [1])],
        [("y", 5, [1])],
    )
    data_edges = []
    for page in range(pages):
        offsets = {ids + ":0": blocks[page], valid: tail if page == pages - 1 else b.const([PAGE], 5)}
        if page:
            offsets[start] = b.op(
                f"start_{page}",
                "Add",
                [(start, "x1", 8, [1]), (b.const([page * PAGE], 8), "x2", 8, [1])],
                [("y", 8, [1])],
            )
        data_edges.append(offsets)

    def page_edge(e, page):
        if not e or e in data_edges[page]:
            return data_edges[page].get(e, e)
        if not page or node_name(e) in shared:
            return e
        return ("pf_next_" if page == 1 else f"pf_page{page}_") + e

    for page in range(1, pages):
        for state in list(ports)[2:]:
            data_edges[page][named[state].name + ":0"] = page_edge(ports[state], page - 1)

    # The native cache writer can alias its reference. Finish the first attention
    # read before the second write on the same K/V cache in this graph.
    readers = {}
    for n in g.op:
        if n.type == "AdnFusedInferAttention":
            for e in n.input[1:3]:
                writer = node_name(e)
                require(src[writer].type == "CacheUpdate" and writer not in readers, "unexpected page writer")
                readers[writer] = n.name
    for n in g.op:
        if n.name in shared or n.name == net.name:
            continue
        for page in range(pages):
            v = type(net)()
            v.CopyFrom(n)
            v.name = node_name(page_edge(n.name + ":0", page))
            v.input[:] = [page_edge(e, page) for e in n.input]
            if page and n.name in readers:
                v.input.append(page_edge(readers[n.name] + ":-1", page - 1))
            b.add(v)

    rewires, quantized, joins, wide_values = {}, {}, {}, {}

    def rowwise(e):
        # Gate -> SiLU -> multiply by Up -> down projection can stay at M128.
        # Only lift elementwise operations whose *every* input is already wide.
        if e in wide_values:
            return wide_values[e]
        n = src[node_name(e)]
        if (
            e != n.name + ":0"
            or n.type not in ("Cast", "Identity", "Swish", "Sigmoid", "Mul", "Muls")
            or not n.input
            or any(not x or x.endswith(":-1") for x in n.input)
            or len(n.input_desc) != len(n.input)
            or len(n.output_desc) != 1
            or n.output_desc[0].dtype not in (1, 2, 3)
        ):
            return None
        parents = [rowwise(x) for x in n.input]
        if any(x is None for x in parents) or len({x[2] for x in parents}) != 1:
            return None
        width = parents[0][2]
        v = type(net)()
        v.CopyFrom(n)
        v.name = b.prefix + "element_" + n.name
        for j, (edge, dtype, _) in enumerate(parents):
            v.input[j] = edge
            nd_desc(v.input_desc[j], v.input_desc[j].name, dtype, [1, rows, width])
        dt = v.output_desc[0].dtype
        nd_desc(v.output_desc[0], v.output_desc[0].name, dt, [1, rows, width])
        wide_values[e] = (b.add(v), dt, width)
        return wide_values[e]

    def wide_quant(dq_name, k):
        if dq_name in quantized:
            return quantized[dq_name]
        dq = src[dq_name]
        require(dq.type == DQ and len(dq.input) == 1 and len(dq.output_desc) == 2, "unexpected row quantizer")
        x = dq.input[0]
        direct = rowwise(x)
        if direct is not None:
            require(direct[1:] == (2, k), "different physical activation for " + dq_name)
            joined = direct[0]
        elif x not in joins:
            joined = b.join("join_" + dq_name, [page_edge(x, i) for i in range(pages)], 2, PAGE, k)
            joins[x] = (joined, k)
        else:
            joined, width = joins[x]
            require(width == k, "inconsistent shared activation width")
        n = type(net)()
        n.CopyFrom(dq)
        n.name = b.prefix + dq_name
        n.input[0] = joined
        nd_desc(n.input_desc[0], n.input_desc[0].name, 2, [1, rows, k])
        nd_desc(n.output_desc[0], n.output_desc[0].name, 3, [1, rows, k])
        nd_desc(n.output_desc[1], n.output_desc[1].name, 1, [1, rows])
        b.add(n)
        flat = b.op(
            dq_name + "_scales",
            "Reshape",
            [(n.name + ":1", "x", 1, [1, rows]), (b.const([rows]), "shape", 7, [1])],
            [("y", 1, [rows])],
        )
        quantized[dq_name] = (n.name, node_name(flat))
        return quantized[dq_name]

    def publish(original, wide_name, widths):
        for j, width in enumerate(widths):
            wide_values[f"{original}:{j}"] = (f"{wide_name}:{j}", 2, width)
            split = b.split_pages(original + "_out" + str(j), f"{wide_name}:{j}", 2, width)
            for i in range(pages):
                rewires[page_edge(f"{original}:{j}", i)] = split[i]
                rewires[page_edge(original + ":-1", i)] = wide_name + ":-1"

    by_name = {entry["fused"]: str(i) for i, entry in layers.items()}
    for n in g.op:
        if n.type == MM:
            require(len(n.input) == 6 and not any(n.input[3:5]), "unsupported optional W8 inputs: " + n.name)
            dt, (k, width) = dtype_shape(src[node_name(n.input[1])])
            dq = node_name(n.input[0])
            scales = src[node_name(n.input[5])]
            require(
                dt == 2 and scales.type == "Reshape" and scales.input[0] == dq + ":1", "different W8 scales"
            )
            q, sc = wide_quant(dq, k)
            v = type(net)()
            v.CopyFrom(n)
            v.name = b.prefix + n.name
            v.input[0], v.input[5] = q + ":0", sc + ":0"
            nd_desc(v.input_desc[0], v.input_desc[0].name, 3, [1, rows, k])
            # Raw GE may omit the descriptors of the two empty optional inputs.
            require(len(v.input_desc) in (4, 6), "unexpected W8 input descriptor arity at " + n.name)
            nd_desc(v.input_desc[-1], v.input_desc[-1].name, 1, [rows])
            nd_desc(v.output_desc[0], v.output_desc[0].name, 2, [1, rows, width])
            b.add(v)
            publish(n.name, v.name, [width])
        elif n.type == OP:
            i = by_name[n.name]
            valid_scale = src[node_name(n.input[2])]
            dq = node_name(valid_scale.input[0])
            trans = src[node_name(n.input[0])]
            require(
                valid_scale.type == "Reshape"
                and valid_scale.input[0] == dq + ":1"
                and trans.type == "Transpose"
                and src[node_name(trans.input[0])].input[0] == dq + ":0",
                "unexpected packed Gate/Up operands",
            )
            q, sc = wide_quant(dq, 2560)
            branch = {
                "gate": dict(dq=q, rows=sc, scale=node_name(n.input[3])),
                "up": dict(scale=node_name(n.input[4])),
            }
            stem = b.prefix + "mlp_" + i
            nodes, op = gate_nodes(type(net), branch, rows, panels[i]["path"], stem)
            for v in nodes:
                b.add(v)
            publish(n.name, op, [9216, 9216])

    ab = copy.deepcopy(abi)
    ab["inputs"][0]["shape"][1] = rows
    ab["outputs"].extend(dict(ab["outputs"][1], name=name) for name in FEATURE_PAGES[1:pages])
    output_edges = [page_edge(e, 0 if name == "features" else pages - 1) for name, e in ports.items()]
    output_edges.extend(page_edge(ports["features"], i) for i in range(1, pages))
    end = type(net)()
    end.CopyFrom(net)
    end.input[:] = [*output_edges, *(page_edge(e, i) for i in range(pages) for e in controls)]
    del end.input_desc[len(ports) :]
    for _ in range(1, pages):
        end.input_desc.add().CopyFrom(net.input_desc[1])
    for attr in ("_input_name_key", "_input_name_value"):
        end.attr[attr].Clear()
    for key, idx in sorted((f"input{i}".encode(), i) for i in range(len(output_edges))):
        end.attr["_input_name_key"].list.s.append(key)
        end.attr["_input_name_value"].list.i.append(idx)
    end.attr["_input_name_key"].list.val_type = 1
    end.attr["_input_name_value"].list.val_type = 2
    b.add(end)
    ordered = dependency_order(b.nodes, [*(n.name for n in data), net.name], rewires)
    del g.op[:]
    for i, name in enumerate(ordered):
        v = g.op.add()
        v.CopyFrom(b.nodes[name])
        v.input[:] = [rewires.get(e, e) for e in v.input]
        v.id = i
    if g.output:
        g.output[:] = [rewires.get(e, e) for e in output_edges]
    return ab, dict(Counter(n.type for n in g.op))
