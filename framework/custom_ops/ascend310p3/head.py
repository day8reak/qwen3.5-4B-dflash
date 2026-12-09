"""Winning W8A8 projection and stable Top-16 shortlist with tied FP16 embedding rescore."""

import os
import numpy as np
from assets import LOCK, require, sha
from ge import file_path, node_name, shape, tensor_node

MM = "QuantBatchMatmulV4444"
DQ = "DynamicQuant"
PANEL_WIDTHS = (65280, 65280, 65280, 52480)


def pack_head(weight, folder):
    """Write the per-channel scale and the measured sequence of K32-major native B panels."""
    require(sha(weight) == LOCK["embedding_sha256"], "expected the measured tied FP16 table")
    n, k = sum(PANEL_WIDTHS), 2560
    w = np.memmap(weight, "<f2", mode="r", shape=(n, k))
    folder.mkdir()
    base = 2.0 ** int(np.floor(np.log2(60000.0 / (k * 128**2))))
    scales = np.empty(n, "<f2")
    packed = np.memmap(folder / "native-b-panels.i8", np.int8, mode="w+", shape=(n * k,))
    start = 0
    for width in PANEL_WIDTHS:
        panel = packed[start * k : (start + width) * k].reshape(k // 32, width, 32)
        for off in range(0, width, 512):
            count = min(512, width - off)
            i = start + off
            v = w[i : i + count].astype("f4")
            peak = np.max(np.abs(v), axis=1)
            require(np.isfinite(peak).all(), "nonfinite Head weights")
            s = np.where(
                peak == 0, 1.0, np.maximum(peak / 127.0, float(np.nextafter(np.float16(0), np.float16(1))))
            ).astype("<f2")
            scales[i : i + count] = s
            codes = np.rint(v / s.astype("f4")[:, None]).clip(-127, 127).astype(np.int8)
            panel[:, off : off + count, :] = codes.reshape(count, k // 32, 32).transpose(1, 0, 2)
        start += width
    packed.flush()
    ratio = (scales.astype("f4") / base).astype("<f2")
    require(np.array_equal(ratio.astype("f4") * base, scales.astype("f4")), "inexact native dequant scale")
    ratio.tofile(folder / "ratio.f16")
    np.array([base], "<f4").tofile(folder / "scalar.f32")
    return {
        k: folder / f
        for k, f in (("native", "native-b-panels.i8"), ("ratio", "ratio.f16"), ("scalar", "scalar.f32"))
    }


def head_inputs(model):
    """Return the tied embedding and packed constants from the W8A8 body used for this build."""
    table = {v.name: v for v in model.graph[0].op}
    embed = table["target_embedding"]
    require(
        list(embed.attr["shape"].list.i) == [248320, 2560] and embed.attr["dtype"].dt == 1,
        "unexpected tied embedding",
    )
    weights = {
        "native": file_path(table["draft_head_quant_native_int8"]),
        "scalar": file_path(table["draft_head_quant_native_scale"]),
        "ratio": file_path(table["draft_head_quant_column_ratio"]),
    }
    return file_path(embed), weights


def native_template(model, k, n):
    table = {x.name: x for x in model.graph[0].op}
    hits = []
    for x in table.values():
        if x.type == MM and len(x.input) > 1:
            w = table[node_name(x.input[1])]
            if w.type == "FileConstant" and list(w.attr["shape"].list.i) == [k, n]:
                hits.append(x)
    require(len(hits) == 1, "cannot locate the measured Target Verify vocabulary projection")
    mm = hits[0]
    dq = table[node_name(mm.input[0])]
    require(
        dq.type == DQ
        and len(dq.input) == 1
        and len(mm.input) == 6
        and list(mm.input[3:5]) == ["", ""]
        and table[node_name(mm.input[5])].type == "Reshape",
        "different Target W8A8 dequant ABI",
    )
    return dq, mm


class Top16Head:
    count = 16
    tile = 128

    def __init__(self, cls, root, rows, k, n):
        self.cls, self.rows, self.k, self.n = cls, rows, k, n
        self.outputs = {root: (2, [rows, k])}
        self.root = root
        self.nodes = []

    def add(self, tag, op, inputs, outputs, attrs=None, template=None):
        name = "draft_head_quant_" + tag
        require(all(z.name != name for z in self.nodes), "duplicate Head node: " + name)
        ports = [(edge, port, *self.outputs[edge]) for port, edge in inputs if edge]
        v = tensor_node(self.cls, name, op, ports, outputs)
        if template is not None:
            for key, val in template.attr.items():
                v.attr[key].CopyFrom(val)
        if any(not e for _, e in inputs):
            v.input[:] = [e for _, e in inputs]
            if template is not None and len(template.input_desc) == len(inputs):
                old = list(v.input_desc)
                del v.input_desc[:]
                pos = 0
                for i, (_, e) in enumerate(inputs):
                    d = v.input_desc.add()
                    if e:
                        d.CopyFrom(old[pos])
                        pos += 1
                    else:
                        d.CopyFrom(template.input_desc[i])
        if template is not None and len(template.input_desc) == len(v.input_desc):
            for a, b in zip(v.input_desc, template.input_desc):
                a.name = b.name
            for a, b in zip(v.output_desc, template.output_desc):
                a.name = b.name
        for key, (field, value) in (attrs or {}).items():
            setattr(v.attr[key], field, value)
        for i, (_, dt, s) in enumerate(outputs):
            self.outputs[name + ":" + str(i)] = (dt, list(s))
        self.nodes.append(v)
        return name + ":0"

    def ints(self, tag, values):
        a = np.array(values, dtype="<i4")
        e = self.add(tag, "Const", [], [("y", 7, list(a.shape))])
        v = self.nodes[-1]
        v.attr["value"].t.desc.CopyFrom(v.output_desc[0])
        v.attr["value"].t.data = a.tobytes()
        return e

    def file(self, tag, path, dt, dims):
        e = self.add(tag, "FileConstant", [], [("y", dt, dims)])
        v = self.nodes[-1]
        v.attr["dtype"].dt = {1: 0, 2: 1, 3: 2}[dt]
        v.attr["shape"].list.i[:] = dims
        v.attr["shape"].list.val_type = 2
        v.attr["file_path"].s = os.fsencode(path)
        return e

    def reshape(self, tag, e, dims):
        shape = self.ints(tag + "_dims", dims)
        return self.add(tag, "Reshape", [("x", e), ("shape", shape)], [("y", self.outputs[e][0], dims)])

    def slice(self, tag, e, dims):
        off = self.ints(tag + "_offset", [0] * len(dims))
        sz = self.ints(tag + "_size", dims)
        return self.add(
            tag, "Slice", [("x", e), ("offsets", off), ("size", sz)], [("y", self.outputs[e][0], dims)]
        )

    def logits(self, files, templates):
        r, k, n = self.rows, self.k, self.n
        # The verified Target native path uses physical M16. Keep all 15 Draft rows and discard only the pad.
        a = self.slice("repeat_first", self.root, [1, k])
        x = self.add(
            "padded",
            "ConcatD",
            [("x0", self.root), ("x1", a)],
            [("y", 2, [r + 1, k])],
            {"N": ("i", 2), "concat_dim": ("i", 0)},
        )
        m = r + 1
        dq, mm = templates
        x3 = self.reshape("x3", x, [1, m, k])
        q = self.add(
            "dynamic_quant", DQ, [("x", x3)], [("y", 3, [1, m, k]), ("scale", 1, [1, m])], template=dq
        )
        sx = self.reshape("row_scales", q[:-1] + "1", [m])
        s = self.file("native_scale", files["scalar"], 1, [1])
        w = self.file("native_int8", files["native"], 3, [k, n])
        args = list(zip(("x1", "x2", "scale", "offset", "bias", "pertoken_scale"), (q, w, s, "", "", sx)))
        scaled = self.add("native_projection", MM, args, [("y", 2, [1, m, n])], template=mm)
        matrix = self.reshape("native_2d", scaled, [m, n])
        ratio = self.file("column_ratio", files["ratio"], 2, [n])
        value = self.add("column_scale", "Mul", [("x1", matrix), ("x2", ratio)], [("y", 2, [m, n])])
        return self.slice("valid_logits", value, [r, n])

    def literal(self, name, array):
        a = np.asarray(array, dtype="<f2")
        edge = self.add("rr_" + name, "Const", [], [("y", 2, list(a.shape))])
        node = self.nodes[-1]
        node.attr["value"].t.desc.CopyFrom(node.output_desc[0])
        node.attr["value"].t.data = a.tobytes()
        return edge

    def cast(self, name, a, dt):
        return self.add(
            "rr_" + name,
            "Cast",
            [("x", a)],
            [("y", dt, self.outputs[a][1])],
            {"dst_type": ("i", {1: 0, 2: 1, 7: 3}[dt])},
        )

    def binary(self, name, kind, a, b, dt, dims):
        return self.add("rr_" + name, kind, [("x1", a), ("x2", b)], [("y", dt, dims)])

    def where(self, name, condition, a, b, dt, dims):
        return self.add(
            "rr_" + name, "SelectV2", [("condition", condition), ("x1", a), ("x2", b)], [("y", dt, dims)]
        )

    def reduce_last(self, name, kind, a, keep=False):
        dt, dims = self.outputs[a]
        axis = self.ints("rr_" + name + "_axis", [len(dims) - 1])
        result = [*dims[:-1], 1] if keep else dims[:-1]
        return self.add(
            "rr_" + name, kind, [("x", a), ("axes", axis)], [("y", dt, result)], {"keep_dims": ("b", keep)}
        )

    def gather(self, name, table, indices, axis, dims):
        dim = self.ints("rr_" + name + "_axis", axis)
        return self.add(
            "rr_" + name,
            "GatherV2",
            [("x", table), ("indices", indices), ("axis", dim)],
            [("y", self.outputs[table][0], dims)],
            {"batch_dims": ("i", 0)},
        )

    def top(self, name, a):
        k = self.ints("rr_" + name + "_k", self.count)
        dt, dims = self.outputs[a]
        dst = [*dims[:-1], self.count]
        e = self.add(
            "rr_" + name,
            "TopKV2",
            [("x", a), ("k", k)],
            [("values", dt, dst), ("indices", 7, dst)],
            {"sorted": ("b", True), "dim": ("i", -1), "largest": ("b", True)},
        )
        return e, e[:-1] + "1"

    def best_indices(self, name, a):
        # Use the cutoff *value* only. The second TopK sees unique integer priorities
        # at every eligible index, even when the first TopK arbitrarily breaks ties.
        _, dims = self.outputs[a]
        rows, width = dims
        require(self.count <= width <= 2048, "half must exactly represent each tie-break priority")
        values, _ = self.top(name + "_values", a)
        cutoff = self.gather(
            name + "_cut", values, self.ints("rr_" + name + "_last", [self.count - 1]), 1, [rows, 1]
        )
        high = self.binary(name + "_above", "Greater", a, cutoff, 11, dims)
        tied = self.binary(name + "_equal", "Equal", a, cutoff, 11, dims)
        pos = np.arange(width, dtype=np.int32)[None, :]
        lower = self.where(
            name + "_tied_key",
            tied,
            self.literal(name + "_order", -pos),
            self.literal(name + "_floor", -width),
            2,
            dims,
        )
        key = self.where(name + "_key", high, self.literal(name + "_high_order", width - pos), lower, 2, dims)
        return self.top(name + "_indices", key)[1]

    def shortlist(self, logits):
        tile = self.tile
        r, n = self.rows, self.n
        require(n % tile == 0, "incomplete vocabulary tile")
        groups = n // tile
        tiles = self.reshape("rr_tiles", logits, [r, groups, tile])
        peaks = self.reduce_last("peaks", "ReduceMax", tiles)
        chosen_groups = self.best_indices("groups", peaks)
        # In this order the relative position in the union has the same ordering as the absolute token ID.
        gf = self.cast("group_fp16", chosen_groups, 2)
        neg = self.add("rr_neg_groups", "Neg", [("x", gf)], [("y", 2, [r, self.count])])
        ordered, _ = self.top("order_groups", neg)
        ordered = self.add("rr_pos_groups", "Neg", [("x", ordered)], [("y", 2, [r, self.count])])
        ordered = self.cast("group_ids", ordered, 7)
        row = np.arange(r, dtype=np.int32)[:, None]
        flat_groups = self.binary(
            "group_offsets", "Add", ordered, self.ints("rr_group_base", row * groups), 7, [r, self.count]
        )
        flat = self.reshape("rr_flat_tiles", logits, [r * groups, tile])
        pool = self.gather("read_tiles", flat, flat_groups, 0, [r, self.count, tile])
        pool = self.reshape("rr_pool", pool, [r, self.count * tile])
        slots = self.best_indices("tokens", pool)
        bases = self.binary(
            "token_offsets", "Mul", ordered, self.ints("rr_tile_width", tile), 7, [r, self.count]
        )
        bases = self.reshape("rr_token_base", bases, [r, self.count, 1])
        ids = self.binary(
            "abs_ids",
            "Add",
            bases,
            self.ints("rr_lane", np.arange(tile, dtype=np.int32)),
            7,
            [r, self.count, tile],
        )
        ids = self.reshape("rr_id_table", ids, [r * self.count * tile])
        slots = self.binary(
            "row_slots", "Add", slots, self.ints("rr_pool_base", row * self.count * tile), 7, [r, self.count]
        )
        return self.gather("shortlist", ids, slots, 0, [r, self.count])

    def winner(self, ids, table):
        r, k = self.rows, self.k
        w = self.gather("weight_rows", table, ids, 0, [r, self.count, k])
        x = self.reshape("rr_vector_x", self.cast("x_fp32", self.root, 1), [r, 1, k])
        prod = self.binary("products", "Mul", x, self.cast("w_fp32", w, 1), 1, [r, self.count, k])
        scores = self.cast("fp16_scores", self.reduce_last("sum", "ReduceSum", prod), 2)
        best = self.reduce_last("max_score", "ReduceMax", scores, True)
        eq = self.binary("wins", "Equal", scores, best, 11, [r, self.count])
        finalists = self.where("winning_ids", eq, ids, self.ints("rr_outside", self.n), 7, [r, self.count])
        return self.reshape("rr_winner", self.reduce_last("lowest_id", "ReduceMin", finalists), [1, r])


def build_top16(model, template, files):
    """Recreate the native INT8 projection and rescore 16 candidates per row with the tied embedding."""
    g = model.graph[0]
    table = {v.name: v for v in g.op}
    (arg,) = (
        v
        for v in g.op
        if v.type == "ArgMaxV2" and len(shape(v.input_desc[0])) == 3 and shape(v.input_desc[0])[-1] == 248320
    )
    batch, r, n = shape(arg.input_desc[0])
    view = table[node_name(arg.input[0])]
    logits = view.input[0]
    repeat = table["draft_head_quant_repeat_first"]
    hidden = repeat.input[0]
    k = shape(repeat.input_desc[0])[1]
    require(
        (batch, r, k, n) == (1, 15, 2560, 248320)
        and view.type == "Reshape"
        and shape(view.input_desc[0]) == [r, n]
        and table[node_name(logits)].type == "Slice"
        and shape(arg.output_desc[0]) == [1, r]
        and arg.output_desc[0].dtype == 7,
        "different native W8A8 Head output",
    )
    b = Top16Head(type(arg), hidden, r, k, n)
    b.logits(files, template)
    b.nodes[-1].name = node_name(logits)
    first = next(i for i, v in enumerate(g.op) if v.name == b.nodes[0].name)
    original_nodes = g.op[first : first + len(b.nodes)]
    require(
        [v.name for v in original_nodes] == [v.name for v in b.nodes],
        "unexpected W8A8 projection in Draft body",
    )
    for original, v in zip(original_nodes, b.nodes, strict=True):
        v.id = original.id
        original.CopyFrom(v)
    b.nodes.clear()
    b.outputs[logits] = (2, [r, n])
    embed = table["target_embedding"]
    require(sha(file_path(embed)) == LOCK["embedding_sha256"], "different tied embedding")
    weight = embed.name + ":0"
    b.outputs[weight] = (2, [n, k])
    ids = b.shortlist(logits)
    b.winner(ids, weight)
    require(not (set(table) & {x.name for x in b.nodes}), "rerank node name collision")
    b.nodes[-1].name = arg.name
    idx = next(i for i, v in enumerate(g.op) if v.name == arg.name)
    del g.op[idx]
    for j, v in enumerate(b.nodes):
        g.op.insert(idx + j, v)
    for i, v in enumerate(g.op):
        v.id = i
