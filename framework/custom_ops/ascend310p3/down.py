"""Full-K Target Down for the selected M128 and M512 Prefill bodies."""

import re
from assets import require
from ge import dtype_shape, file_path, node_name
from prefill import Builder

MM, DQ, OP = "QuantBatchMatmulV4444", "DynamicQuant", "TargetDownProjection"
K, N = 9216, 2560
LAYOUTS = ("nz-nk", "blocked-nk")
SCHEDULES = {"packed64x32": (2, 32), "packed32x64": (2, 64)}


def sites(model, rows):
    g = model.graph[0]
    tab = {v.name: v for v in g.op}
    found = {}
    for n in g.op:
        if n.type != MM:
            continue
        w = tab[node_name(n.input[1])]
        if w.type != "FileConstant" or dtype_shape(w) != (2, (K, N)):
            continue
        path = file_path(w)
        match = re.fullmatch(r"(?:body_)?layers_(\d+)_mlp_down_proj_W_q", path.name)
        require(match is not None, "unidentified Down weight: " + path.name)
        i = int(match[1])
        require(
            i not in found
            and len(n.input) == 6
            and list(n.input[3:5]) == ["", ""]
            and len(n.input_desc) in (4, 6)
            and len(n.output_desc) == 1,
            "unexpected Down operands: " + n.name,
        )
        dq, scale, row = (tab[node_name(n.input[j])] for j in (0, 2, 5))
        require(
            dq.type == DQ
            and len(dq.input) == 1
            and n.input[0] == dq.name + ":0"
            and row.type == "Reshape"
            and row.input[0] == dq.name + ":1"
            and scale.type == "FileConstant"
            and dtype_shape(scale) == (0, (1,))
            and path.stat().st_size == K * N
            and file_path(scale).stat().st_size == 4,
            "wrong scalar/per-row dequant or weight span at " + n.name,
        )
        for port, dt, ds in ((n.input_desc[0], 3, [1, rows, K]), (n.output_desc[0], 2, [1, rows, N])):
            require(
                port.dtype in (0, dt) and (not port.shape.dim or list(port.shape.dim) == ds),
                "different projection dtype/shape: " + n.name,
            )
        found[i] = dict(
            node=n.name,
            x=dq.input[0],
            q=n.input[0],
            row_scale=n.input[5],
            weight=n.input[1],
            weight_scale=n.input[2],
            weight_file=str(path),
            scale_file=str(file_path(scale)),
        )
    require(set(found) == set(range(32)), f"expected 32 Target Down nodes, got {len(found)}")
    return found


def replacement(original, site, index, rows, mode, layout):
    b = Builder(type(original))
    b.prefix = f"target_down_l{index}_{mode}_"
    schedule, width = SCHEDULES[mode]
    require(layout in LAYOUTS, "unexpected physical Down weight layout")
    q = site["q"]
    xshape = [1, rows, K]
    tm = min(rows, 32 if width == 64 else 64)
    dims = [rows // tm, tm, K // 32, 32]
    resh = b.op(
        "split_rows",
        "Reshape",
        [(q, "x", 3, xshape), (b.const(dims), "shape", 7, [4])],
        [("y", 3, dims)],
    )
    xshape = [rows // tm, K // 32, tm, 32]
    q = b.op(
        "pack_a",
        "Transpose",
        [(resh, "x", 3, dims), (b.const([0, 2, 1, 3]), "perm", 7, [4])],
        [("y", 3, xshape)],
    )
    out = b.op(
        "project",
        OP,
        [
            (q, "x", 3, xshape),
            (site["weight"], "weight", 3, [K, N]),
            (site["weight_scale"], "weight_scale", 1, [1]),
            (site["row_scale"], "row_scale", 1, [rows]),
        ],
        [("y", 2, [1, rows, N])],
    )
    op = b.nodes[node_name(out)]
    for a, v in (("schedule", schedule), ("tile_n", width), ("weight_layout", LAYOUTS.index(layout))):
        op.attr[a].i = v
    nodes = list(b.nodes.values())
    require(nodes[-1].name == node_name(out), "unpublished Down epilogue")
    nodes[-1].name = original.name
    return nodes


def apply_down(model, rows, layout):
    mode = {128: "packed64x32", 512: "packed32x64"}[rows]
    layers = sites(model, rows)
    g = model.graph[0]
    names = {n.name for n in g.op}
    work = {layers[i]["node"]: (i, layers[i]) for i in layers}
    for j in reversed(range(len(g.op))):
        n = g.op[j]
        if n.name not in work:
            continue
        i, site = work.pop(n.name)
        add = replacement(n, site, i, rows, mode, layout)
        require(not names.intersection(v.name for v in add[:-1]), "Down graph name collision")
        names.update(v.name for v in add[:-1])
        del g.op[j]
        for v in reversed(add):
            g.op.insert(j, v)
    require(not work, "missing Down node in rewrite")
    for i, n in enumerate(g.op):
        n.id = i
