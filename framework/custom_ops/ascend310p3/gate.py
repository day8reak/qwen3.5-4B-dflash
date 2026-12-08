"""Fused Gate/Up for Verify M16 and Prefill M64/M128, with wide M256/M512 panel records."""

import os
import re
import numpy as np
from assets import require
from ge import dependency_order, dtype_shape, file_path, node_name, tensor_node

MM, DQ, OP = "QuantBatchMatmulV4444", "DynamicQuant", "TargetGateUpPanel"
K, N = 2560, 9216


def pack_matrix(w, width):
    """Pack each K x width logical panel as NZ of its transpose for local B1."""
    k, n = w.shape
    require(width > 0 and width % 16 == 0 and n % width == 0 and k % 32 == 0, "invalid B1 panel")
    # [panel, K1, N1 within this panel, N0=16, K0=32].
    return w.reshape(k // 32, 32, n // width, width // 16, 16).transpose(2, 0, 3, 4, 1).copy()


def signature(n):
    return {k: v.SerializeToString(deterministic=True) for k, v in n.attr.items() if not k.startswith("_")}


def pairs(graph):
    nodes = {n.name: n for n in graph.op}
    found = {}
    for n in graph.op:
        if n.type != MM:
            continue
        w = nodes[node_name(n.input[1])]
        mt = re.fullmatch(r"body_layers_(\d+)_mlp_(gate|up)_proj_W_q", file_path(w).name)
        if not mt:
            continue
        i, branch = int(mt[1]), mt[2]
        scale = nodes[node_name(n.input[2])]
        dq, row = nodes[node_name(n.input[0])], nodes[node_name(n.input[5])]
        require(
            len(n.input) == 6
            and not any(n.input[3:5])
            and dtype_shape(w) == (2, (K, N))
            and file_path(w).stat().st_size == K * N
            and dtype_shape(scale) == (0, (1,))
            and file_path(scale).stat().st_size == 4
            and dq.type == DQ
            and len(dq.input) == 1
            and n.input[0] == dq.name + ":0"
            and row.type == "Reshape"
            and row.input[0] == dq.name + ":1",
            "unsupported Target quantized projection: " + n.name,
        )
        slots = found.setdefault(i, {})
        require(branch not in slots, "duplicate MLP projection")
        slots[branch] = dict(
            mm=n.name, weight=w.name, scale=scale.name, dq=dq.name, rows=row.name, x=dq.input[0]
        )
    require(set(found) == set(range(32)), "missing receiver MLP layers")
    for i, p in found.items():
        require(
            set(p) == {"gate", "up"}
            and p["gate"]["x"] == p["up"]["x"]
            and signature(nodes[p["gate"]["dq"]]) == signature(nodes[p["up"]["dq"]])
            and signature(nodes[p["gate"]["mm"]]) == signature(nodes[p["up"]["mm"]]),
            f"Gate/Up input or quantization differs at layer {i}",
        )
    return found


def custom_nodes(cls, branch, rows, packed_file, prefix, *, activation_tile=None, m64_width=256):
    width = m64_width if rows == 64 else 128
    nodes = []

    def const(stem, value):
        a = np.array(value, dtype="<i4")
        n = tensor_node(cls, prefix + "_" + stem, "Const", [], [("y", 7, a.shape)])
        n.attr["value"].t.desc.CopyFrom(n.output_desc[0])
        n.attr["value"].t.data = a.tobytes()
        nodes.append(n)
        return n.name + ":0"

    # Public ND carrier of the already-built kernel. The inner dimensions encode
    # the tiling width; each flat K*width payload uses the B1 order above.
    wshape = [2 * N // width, width // 32, K // 16, 16, 32]
    w = tensor_node(cls, prefix + "_panels", "FileConstant", [], [("y", 3, wshape)])
    w.attr["shape"].list.i[:] = wshape
    w.attr["shape"].list.val_type = 2
    w.attr["dtype"].dt = 2
    w.attr["file_path"].s = os.fsencode(packed_file)
    nodes.append(w)
    gate, up = branch["gate"], branch["up"]
    x = gate["dq"] + ":0"
    xshape = [1, rows, K]
    shape = [rows, K // 32, 32]
    order = [1, 0, 2]
    if activation_tile is not None:
        require(activation_tile > 0 and rows % activation_tile == 0, "invalid activation row tile")
        shape = [rows // activation_tile, activation_tile, K // 32, 32]
        order = [0, 2, 1, 3]
    dims = const("dims", shape)
    view = tensor_node(
        cls,
        prefix + "_rows",
        "Reshape",
        [(x, "x", 3, xshape), (dims, "shape", 7, [len(shape)])],
        [("y", 3, shape)],
    )
    perm = const("permutation", order)
    xshape = [shape[i] for i in order]
    trans = tensor_node(
        cls,
        prefix + "_pack_a",
        "Transpose",
        [(view.name + ":0", "x", 3, shape), (perm, "perm", 7, [len(order)])],
        [("y", 3, xshape)],
    )
    nodes.extend([view, trans])
    x = trans.name + ":0"
    yshape = [1, rows, N]
    n = tensor_node(
        cls,
        prefix + "_gate_up",
        OP,
        [
            (x, "x", 3, xshape),
            (w.name + ":0", "panels", 3, wshape),
            (gate["rows"] + ":0", "row_scale", 1, [rows]),
            (gate["scale"] + ":0", "gate_scale", 1, [1]),
            (up["scale"] + ":0", "up_scale", 1, [1]),
        ],
        [("gate", 2, yshape), ("up", 2, yshape)],
    )
    n.attr["cube_dequant"].i = 1
    n.attr["prefetch_b"].i = int(rows == 16)
    nodes.append(n)
    return nodes, n.name


def fuse(model, abi, panels, *, m64_width=256):
    (graph,) = model.graph
    original = list(graph.op)
    table = {n.name: n for n in original}
    (net,) = (n for n in original if n.type == "NetOutput")
    (rows,) = (v["shape"][1] for v in abi["inputs"] if v["name"] == "input_ids")
    branches = pairs(graph)
    require(
        rows in (16, 64) and len(table) == len(original) and set(panels) == set(map(str, branches)),
        "different Target gear, duplicate nodes, or missing weight panels",
    )
    # Keep all unrelated ops, including disconnected side effects. Only the two
    # matmuls and their now-unused private inputs are eligible for pruning.
    prune, rewires, layers = set(), {}, {}
    next_id = max(n.id for n in original) + 1
    for i, branch in sorted(branches.items()):
        prefix = f"target_mlp_l{i}"
        new, name = custom_nodes(type(net), branch, rows, panels[str(i)]["path"], prefix, m64_width=m64_width)
        for n in new:
            require(n.name not in table, "new Gate/Up node name collision: " + n.name)
            n.id = next_id
            next_id += 1
            table[n.name] = n
        for port, kind in enumerate(("gate", "up")):
            p = branch[kind]
            mm = table[p["mm"]]
            require(len(mm.output_desc) == 1 and mm.output_desc[0].dtype == 2, "expected one FP16 projection")
            rewires[mm.name + ":0"] = f"{name}:{port}"
            rewires[mm.name + ":-1"] = name + ":-1"
            prune.update((mm.name, p["weight"]))
        up = branch["up"]
        if up["dq"] != branch["gate"]["dq"]:
            for port in (":0", ":1", ":-1"):
                rewires[up["dq"] + port] = branch["gate"]["dq"] + port
        prune.update((up["dq"], up["rows"]))
        prune.update(
            node_name(e) for e in table[up["rows"]].input if e and table[node_name(e)].type == "Const"
        )
        layers[str(i)] = dict(gate=branch["gate"]["mm"], up=up["mm"], fused=name)

    graph.output[:] = [rewires.get(e, e) for e in graph.output]
    roots = [n.name for n in original if n.name not in prune]
    roots.extend(node_name(e) for e in [*graph.input, *graph.output] if e)
    ordered = dependency_order(table, roots, rewires)
    kept = set(ordered)
    for entry in layers.values():
        require(entry["fused"] in kept and not {entry["gate"], entry["up"]} & kept, "incomplete MLP rewrite")
    for name in ordered:
        n = table[name]
        for j, e in enumerate(n.input):
            if e in rewires:
                n.input[j] = rewires[e]
    del graph.op[:]
    graph.op.extend(table[name] for name in ordered)
    require(
        sum(n.type == OP for n in graph.op) == 32
        and sum(n.type == MM for n in original) - sum(n.type == MM for n in graph.op) == 64,
        "expected 64 native projections to become 32 dual-output projections",
    )
    return layers
