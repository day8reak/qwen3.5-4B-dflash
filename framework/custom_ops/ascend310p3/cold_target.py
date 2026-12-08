"""Read the receiver model package, split its vocabulary Head and select committed convolution windows."""

from collections import defaultdict
import os
import re

import numpy as np

from assets import require, sha
from ge import file_path, nd_desc, node_name
from receiver import SOURCE_SHA, UNION, TargetIR, const_int


ROW = "prefill_head_input"


def split_model(source, abi, vocab=248320):
    (g,) = source.graph
    table = {n.name: n for n in g.op}
    (net,) = (n for n in g.op if n.type == "NetOutput")
    count = len(abi["outputs"])
    require(
        len(table) == len(g.op)
        and ROW not in table
        and abi["outputs"][0] == dict(name="target_top1", dtype="int64", shape=[1, 1])
        and abi["outputs"][1]["name"] == "features"
        and len(net.input_desc) >= count
        and len(net.input) >= count
        and all(e.endswith(":-1") for e in net.input[count:]),
        "unexpected Target output ABI",
    )
    top = net.input[0]
    argmax = table[node_name(top)]
    mm = table[node_name(argmax.input[0])]
    dq = table[node_name(mm.input[0])]
    cut = dq.input[0]
    row = table[node_name(cut)]
    weight = table[node_name(mm.input[1])]
    shape = list(weight.attr["shape"].list.i)
    require(
        argmax.type == "ArgMaxV2"
        and mm.type == "QuantBatchMatmulV4444"
        and dq.type == "DynamicQuant"
        and weight.type == "FileConstant"
        and len(shape) == 2
        and shape[0] > 0
        and shape[1] == vocab
        and row.type == "GatherV2"
        and cut == row.name + ":0"
        and len(dq.input) == 1
        and row.output_desc[0].dtype == dq.input_desc[0].dtype == 2,
        "cannot identify the last-row Gather -> DynamicQuant -> vocabulary matmul -> ArgMax",
    )
    handoff = dict(name=ROW, dtype="float16", shape=[1, 1, shape[0]])

    def ancestry(edges, boundary=None):
        seen = set()
        pending = [node_name(e) for e in edges if e and e != boundary]
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            pending.extend(node_name(e) for e in table[name].input if e and e != boundary)
        return seen

    head = ancestry([top], cut)
    # Preserve every non-Head receiver operation, including ordering edges. Only
    # the exclusive suffix is removed from the body; shared literals may be copied.
    other = set(table) - head - {net.name}
    keep = ancestry([cut, *net.input[1:], *(n + ":0" for n in other)])
    require(
        not ({argmax.name, mm.name, dq.name, weight.name} & keep)
        and not any(table[n].type in ("Data", "RefData", "ChunkGatedDeltaRule", "CacheUpdate") for n in head)
        and all(node_name(e) in keep for e in g.input)
        and row.name in keep,
        "Head is required by a retained state/feature or another public input",
    )
    require(
        sum(table[n].type == "QuantBatchMatmulV4444" for n in head) == 1
        and sum(table[n].type == "DynamicQuant" for n in head) == 1,
        "ambiguous vocabulary branch",
    )
    if g.output:
        require(list(g.output) == list(net.input[:count]), "unexpected secondary graph-output mapping")

    body = type(source)()
    body.CopyFrom(source)
    bg = body.graph[0]
    del bg.op[:]
    for n in g.op:
        if n.name in keep or n.name == net.name:
            v = bg.op.add()
            v.CopyFrom(n)
            if n.name == net.name:
                v.input[0] = cut
                d = v.input_desc[0]
                name = d.name
                d.Clear()
                nd_desc(d, name, 2, handoff["shape"])
    if bg.output:
        bg.output[0] = cut

    model = type(source)(
        name="target_prefill_head", version=source.version, custom_version=source.custom_version
    )
    hg = model.graph.add(name=model.name)
    inp = hg.op.add(name=ROW, type="Data")
    inp.attr["index"].i = 0
    nd_desc(inp.output_desc.add(), "y", 2, handoff["shape"])
    inp.input_desc.add().CopyFrom(inp.output_desc[0])
    hg.input.append(ROW + ":0")
    for n in g.op:
        if n.name not in head:
            continue
        v = hg.op.add()
        v.CopyFrom(n)
        for i, edge in enumerate(v.input):
            if edge == cut:
                v.input[i] = ROW + ":0"
                name = v.input_desc[i].name
                v.input_desc[i].CopyFrom(inp.output_desc[0])
                v.input_desc[i].name = name
    end = hg.op.add(name=net.name, type="NetOutput")
    end.input.append(top)
    end.input_desc.add().CopyFrom(net.input_desc[0])
    if "_input_name_key" in net.attr:
        for key in ("_input_name_key", "_input_name_value"):
            end.attr[key].CopyFrom(net.attr[key])
        end.attr["_input_name_key"].list.s[:] = [b"input0"]
        end.attr["_input_name_value"].list.i[:] = [0]
    if g.output:
        hg.output.append(top)
    for i, v in enumerate(hg.op):
        v.id = i
    abis = {
        "body": dict(inputs=abi["inputs"], outputs=[handoff, *abi["outputs"][1:]]),
        "head": dict(inputs=[handoff], outputs=abi["outputs"][:1]),
    }
    return (
        {"body": body, "head": model},
        abis,
    )


def direct_windows(model, abi):
    (g,) = model.graph
    original = list(g.op)
    table = {op.name: op for op in original}
    (net,) = (op for op in original if op.type == "NetOutput")
    data = sorted(
        (op for op in original if op.type in ("Data", "RefData")), key=lambda op: op.attr["index"].i
    )
    require(len(original) == len(table) and len(data) == len(abi["inputs"]), "ambiguous Target AIR ports")
    inputs = {v["name"]: op.name + ":0" for v, op in zip(abi["inputs"], data, strict=True)}
    ports = {v["name"]: i for i, v in enumerate(abi["outputs"])}
    (rows,) = (v["shape"][1] for v in abi["inputs"] if v["name"] == "input_ids")
    verify = "accepted_count" in ports
    require(rows == (16 if verify else 64), "unexpected Target gear")
    require(not g.output or list(g.output) == list(net.input[: len(ports)]), "unexpected graph outputs")
    added, branches, old_window, old_transposes = [], {}, set(), set()

    def op(edge, kind):
        n = table[node_name(edge)]
        require(edge == n.name + ":0" and n.type == kind, f"expected {kind}, found {n.type} at {edge}")
        return n

    def literal(edge, values):
        a = const_int(op(edge, "Const"))
        require(
            a is not None and a.reshape(-1).tolist() == values,
            f"unexpected literal {edge}, expected {values}",
        )

    def uncast(edge):
        while table[node_name(edge)].type == "Cast":
            n = op(edge, "Cast")
            require(
                len(n.input) == 1 and n.output_desc[0].dtype in (5, 7, 8), "unexpected prefix-length cast"
            )
            edge = n.input[0]
        return edge

    def new(name, kind):
        require(name not in table, f"duplicate Target node {name}")
        n = type(net)(name=name, type=kind, id=next_id + len(added))
        table[name] = n
        added.append(n)
        return n

    def constant(name, value, dtype=8):
        a = np.asarray(value, dtype={7: "<i4", 8: "<i8"}[dtype])
        n = new(name, "Const")
        d = n.output_desc.add()
        nd_desc(d, "y", dtype, a.shape)
        n.attr["value"].t.desc.CopyFrom(d)
        n.attr["value"].t.data = a.tobytes()
        return n.name + ":0"

    def operand(n, edge, port, dtype, shape):
        n.input.append(edge)
        nd_desc(n.input_desc.add(), port, dtype, shape)

    next_id = max(n.id for n in original) + 1
    # Prefill reads [valid_rows, ..., valid_rows+3]; Verify reads [accepted+1, ..., accepted+4].
    # Reuse the old INT64 committed length, including the original INT16 GDR boundary.
    columns = None
    for name, index in ports.items():
        if not re.fullmatch(r"t\d+_conv", name):
            continue
        spec = abi["outputs"][index]
        batch, channels, width = spec["shape"]
        require(batch == 1 and width == 4 and spec["dtype"] == "float16", "unexpected window ABI")
        squeeze = op(net.input[index], "Squeeze")
        require(list(squeeze.attr["axis"].list.i) == [1] and len(squeeze.input) == 1, "wrong prefix squeeze")
        pick = op(squeeze.input[0], "GatherV2")
        require(
            len(pick.input) == 3 and ("batch_dims" not in pick.attr or pick.attr["batch_dims"].i == 0),
            "wrong window gather",
        )
        literal(pick.input[2], [1])
        sub = op(pick.input[1], "Sub")
        literal(sub.input[1], [1])
        length = sub.input[0]
        require(table[node_name(length)].output_desc[0].dtype == 8, "window index is not INT64")
        base = uncast(length)
        if verify:
            inc = op(base, "Add")
            require(
                inc.input[0] == net.input[ports["accepted_count"]], "Verify must select the accepted prefix"
            )
            literal(inc.input[1], [1])
        else:
            require(base == inputs["valid_rows"], "Prefill must select the valid prefix")

        identity = op(pick.input[0], "Identity")
        shaped = op(identity.input[0], "Reshape")
        literal(shaped.input[1], [1, rows, channels, width])
        transpose = op(shaped.input[0], "Transpose")
        literal(transpose.input[1], [1, 0, 2])
        flat = op(transpose.input[0], "Reshape")
        literal(flat.input[1], [channels, rows, width])
        pack = op(flat.input[0], "Pack")
        require(
            pack.attr["axis"].i == -1 and pack.attr["N"].i == len(pack.input) == width, "wrong window Pack"
        )
        slices = [op(edge, "StridedSliceV2") for edge in pack.input]
        history = op(slices[0].input[0], "ConcatV2")
        require(
            len(history.input) == 3 and history.input[0] == inputs[name], f"cross-layer history at {name}"
        )
        literal(history.input[2], [-1])
        for offset, s in enumerate(slices, start=1):
            require(
                len(s.input) == 5
                and s.input[0] == history.name + ":0"
                and not any(
                    s.attr[k].i
                    for k in ("begin_mask", "end_mask", "ellipsis_mask", "new_axis_mask", "shrink_axis_mask")
                    if k in s.attr
                ),
                "slices do not select four consecutive history columns",
            )
            for edge, val in zip(s.input[1:], (offset, offset + rows, 2, 1), strict=True):
                literal(edge, [val])
        if columns is None:
            offsets = constant("target_conv_offsets", [0, 1, 2, 3])
            axis_dtype = op(pick.input[2], "Const").attr["value"].t.desc.dtype
            axis = constant("target_conv_axis", 2, axis_dtype)
            add = new("target_conv_indices", "Add")
            operand(add, length, "x1", 8, [1])
            operand(add, offsets, "x2", 8, [width])
            nd_desc(add.output_desc.add(), "y", 8, [width])
            columns = add.name + ":0"
        gather = new("target_conv_window_" + name, "GatherV2")
        operand(gather, history.name + ":0", "x", 2, [1, channels, rows + width])
        operand(gather, columns, "indices", 8, [width])
        operand(gather, axis, "axis", axis_dtype, [])
        nd_desc(gather.output_desc.add(), "y", 2, spec["shape"])
        net.input[index] = gather.name + ":0"
        if g.output:
            g.output[index] = net.input[index]
        old_window.update(n.name for n in (squeeze, pick, identity, shaped, transpose, flat, pack, *slices))
        old_transposes.add(transpose.name)
        branches[name] = dict(history=history.name, previous=transpose.name, gather=gather.name)

    require(bool(branches) and len(old_transposes) == len(branches), "missing or shared window branches")
    # Keep shared computations, graph controls and every unrelated node. Remove any orphaned
    # provisional selection from the same bank as well as its published selection.
    live = set()
    todo = [net.name, *(node_name(e) for e in [*g.input, *g.output] if e)]
    while todo:
        name = todo.pop()
        if name not in live:
            live.add(name)
            todo.extend(node_name(e) for e in table[name].input if e)
    drop = old_window - live
    require(old_transposes <= drop, "another live output needs a full window transpose")
    users = defaultdict(set)
    for n in original:
        for e in n.input:
            if e:
                users[node_name(e)].add(n.name)
    todo = list(drop)
    while todo:
        for name in users[todo.pop()] - drop:
            require(
                name not in live
                and table[name].type in ("Identity", "GatherV2", "Squeeze", "Cast", "Reshape"),
                "unexpected consumer of a discarded window: " + name,
            )
            drop.add(name)
            todo.append(name)
    out = []
    for n in original:
        if n.name == net.name:
            out.extend(added)
        if n.name not in drop:
            out.append(n)
    kept = {n.name for n in out}
    require(all(node_name(e) in kept for n in out for e in n.input if e), "dangling GE edge")
    del g.op[:]
    g.op.extend(out)
    require(len(branches) == 24, "expected 24 convolution windows")


def asset(root, record):
    p = (root / record["path"]).resolve(strict=True)
    require(
        root in p.parents and p.stat().st_size == record["bytes"] and sha(p) == record["sha256"],
        "receiver input does not match the manifest: " + str(p),
    )
    return p


def load_source(cls, root, rec):
    src = asset(root, rec["air"])
    model = cls.FromString(src.read_bytes())
    (graph,) = model.graph
    # FileConstant paths in a receiver AIR may be relative to that AIR. Bind only manifest-declared files.
    records = {(root / v["path"]).resolve(): v for v in rec["payload_files"]}
    files = {}
    checked = set()
    for n in graph.op:
        if n.type == "FileConstant":
            p = (src.parent / file_path(n)).resolve()
            require(p in records and root in p.parents, "unbound receiver weight: " + str(p))
            if p not in checked:
                asset(root, records[p])
                checked.add(p)
            n.attr["file_path"].s = os.fsencode(p)
            files[n.name] = p
    return model, files


def expanded_abi(abi):
    def public(v):
        name = v["name"]
        if name.endswith("_recurrent") and not name.startswith("verify_discard_"):
            return dict(v, dtype="float32")
        if name.endswith(("_key", "_value")):
            return dict(v, shape=[33, 64, 64, 16])
        if name == "features":
            return dict(v, shape=[1, 64, 2560 * len(UNION)])
        return v

    return {side: [public(v) for v in abi[side]] for side in ("inputs", "outputs")}


def target_sources(cls, manifest, root, out):
    sources = {g["name"]: g for g in manifest["graphs"] if g["name"] in SOURCE_SHA}
    require(set(sources) == set(SOURCE_SHA), "missing receiver Prefill or Verify AIR")
    for role, rec in sources.items():
        md = rec["metadata"]
        contract = md["incremental_contract"]
        require(md.get("target_quant_mode") == "w8a8_dynamic", "expected a W8A8 Target")
        old = contract["abi"] == "qwen35-dflash-chunk-v3"
        if old:
            require(
                rec["air"]["sha256"] == SOURCE_SHA[role] and contract["capacity"] == 512,
                "different 512-token receiver graph",
            )
        else:
            require(
                contract["abi"] == "qwen35-dflash-chunk-v4"
                and (contract["capacity"], contract["cache_capacity"]) == (2048, 2112)
                and list(contract["target_feature_layers"]) == list(UNION),
                "different Target export contract",
            )
        model, files = load_source(cls, root, rec)
        abi = md["tensor_abi"]
        if old:
            new_abi = expanded_abi(abi)
            ir = TargetIR(model.graph[0], abi, new_abi)
            verify = role == "target_verify"
            rows = 16 if verify else 64
            ir.features(rows)
            ir.recurrent(verify)
            ir.attention(rows, files, out)
            ir.finish()
            abi = new_abi
        if role == "target_prefill":
            parts, abis = split_model(model, abi)
            direct_windows(parts["body"], abis["body"])
            yield "target_prefill_head", parts["head"], abis["head"]
            yield role, parts["body"], abis["body"]
        else:
            direct_windows(model, abi)
            yield role, model, abi
