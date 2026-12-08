"""Lower the checkpoint's DraftGraph.forward to the fixed six Ascend C projections."""

import json
import os
from pathlib import Path
import sys

import torch
from torch import nn

from assets import LOCK, read, require, sha
from draft_context import context_model
from draft_trace import Graph, Value
from ge import model_type, node_name
from head import Top16Head, native_template, pack_head
from models.dflash_v1.dflash_ops import TorchDFlashOps
from models.dflash_v1.draft_quantization import load_quantized_draft
from models.dflash_v1.modeling_dflash import DFlashDraftModel
from qwen35_dflash.ascend310p.incremental import DraftGraph
from qwen35_dflash.ascend310p.quant_factory import AirDFlashOps


UNION = (1, 5, 8, 9, 13, 15, 17, 21, 22, 25, 29)
# Output columns and K rows per B panel, from the host tilers in draft/.
PANELS = {
    "gate_up": ("DFlashGatePanel", 64, 2560),
    "down": ("DFlashDownPanel", 64, 4864),
    "q": ("DFlashQPanel", 128, 2560),
    "o": ("DFlashOPanel", 64, 4096),
    "kv16": ("DFlashKvPanel", 64, 2560),
    "kv64": ("DFlashKvPanel", 128, 1280),
    "fc16": ("DFlashFcPanel", 64, 2560),
    "fc64": ("DFlashFcPackedPanel", 160, 1280),
}


class DraftOps(AirDFlashOps):
    def __init__(self, graph, template, files):
        super().__init__(attention_matmul_dtype="float16", quant_matmul_backend="dequant")
        self.graph, self.template, self.files = graph, template, files

    def rms_norm(self, value, weight, eps):
        return TorchDFlashOps.rms_norm(self, value, weight, eps)

    def top1(self, hidden, weight):
        g = self.graph
        root = hidden.reshape(15, 2560)
        builder = Top16Head(type(g.ops[root.name]), root.name + ":0", 15, 2560, 248320)
        logits = builder.logits(self.files, self.template)
        table = weight.name + ":0"
        builder.outputs[table] = (2, [248320, 2560])
        winner = builder.winner(builder.shortlist(logits), table)
        for v in builder.nodes:
            require(v.name not in g.ops, "duplicate Top-16 node")
            op = g.graph.op.add()
            op.CopyFrom(v)
            op.id = len(g.graph.op) - 1
            g.ops[op.name] = op
        return Value(g, node_name(winner), torch.int32, (1, 15)).long()


class Embedding(nn.Module):
    def forward(self, ids):
        return ids.g.emit(
            "GatherV2",
            [("x", self.weight), ("indices", ids), ("axis", torch.tensor(0, dtype=torch.int32))],
            ids.shape + (2560,),
            torch.float16,
            {"batch_dims": ("i", 0)},
        )


class Panel(nn.Module):
    def __init__(self, role, kind, source, gear):
        super().__init__()
        key = kind + str(gear) if kind in ("kv", "fc") else kind
        self.op, w, pk = PANELS[key]
        q = source.integer_weight().cpu().numpy()
        n, k = q.shape
        self.n, self.k, self.role = n, k, role
        self.wshape = (n // w, k // pk, pk * w)
        self.sshape = (n // w, k // 128, w)
        require(
            n % w == k % pk == 0 and tuple(source.scales.shape) == (n, k // 128), "invalid panel: " + role
        )
        self.weight = q.reshape(n // w, w // 16, 16, k // pk, pk).transpose(0, 3, 1, 4, 2).tobytes()
        self.scale = (
            source.scales.detach().cpu().numpy().reshape(n // w, w, k // 128).transpose(0, 2, 1).tobytes()
        )
        self.pack_a = key == "fc64"

    def forward(self, x):
        g = x.g
        flat = x.reshape(-1, self.k)
        m = flat.shape[0]
        if self.pack_a:
            flat = flat.reshape(m, self.k // 16, 16).transpose(0, 1)
        stem = self.role.replace(".", "_")
        w = g.blob(self.weight, torch.int8, self.wshape, name=stem + "_weight")
        s = g.blob(self.scale, torch.float16, self.sshape, name=stem + "_scale")
        y = g.emit(
            self.op, [("x", flat), ("w_tiles", w), ("s", s)], (m, self.n), torch.float16, name="proj_" + stem
        )
        g.projections[self.role] = {"node": y.name}
        return y.reshape(*x.shape[:-1], self.n)


def generate(cls, checkpoint, embedding, files, template, gear):
    g = Graph(cls, f"draft_c{gear}")
    ops = DraftOps(g, template, files)
    model = load_quantized_draft(
        DFlashDraftModel, str(checkpoint), variant="w8a16", ops=ops, device="cpu", dtype=torch.float16
    )
    require(
        list(model.config.target_layer_ids) == [1, 8, 15, 22, 29] and len(model.layers) == 5,
        "incorrect Draft checkpoint",
    )

    def row_update(old, idx, new):
        return g.emit(
            "ScatterNdUpdate",
            [("var", old.unary("TensorMove")), ("indices", idx), ("updates", new)],
            old.shape,
            old.dtype,
        )

    net = DraftGraph(
        model, Embedding(), nn.Module(), row_update=row_update, consume_source=True, feature_layers=UNION
    )
    del model
    net.fc = Panel("fc", "fc", net.fc, gear)
    for i, layer in enumerate(net.layers):
        for kind, attr in (
            ("kv", "kv_linear"),
            ("q", "q_proj"),
            ("o", "o_proj"),
            ("gate_up", "gate_up_linear"),
            ("down", "down_proj"),
        ):
            setattr(layer, attr, Panel(f"layer{i}.{kind}", kind, getattr(layer, attr), gear))
    net.embedding.weight = net.head.weight = g.external(embedding, (248320, 2560), "target_embedding")
    states = [f"d{i}_{kind}" for i in range(5) for kind in ("key", "value")]
    names = ["features", "start_position", "valid_rows", "anchor", "proposal_count", *states]
    dtypes = [torch.float16, torch.int64, torch.int16, torch.int64, torch.int16] + [torch.float16] * 10
    shapes = [(1, gear, 28160), *[(1,)] * 4, *[(1, 8, 2112, 128)] * 10]
    inputs = [g.data(n, t, s, i) for i, (n, t, s) in enumerate(zip(names, dtypes, shapes, strict=True))]
    with torch.inference_mode():
        outputs = g.outputs(net(*inputs), ["draft_top1", *states])
    abi = dict(
        inputs=[
            dict(name=n, dtype=str(t).split(".")[-1], shape=list(s))
            for n, t, s in zip(names, dtypes, shapes, strict=True)
        ],
        outputs=outputs,
    )
    require(len(g.projections) == 26 and outputs[1:] == abi["inputs"][5:], "incomplete Draft graph")
    result = {"draft" if gear == 16 else "draft_static64": (g.model, abi)}
    if gear == 64:
        result["draft_context64"] = context_model(g.model, abi, g.projections)
    return result


def embedding_file(root, dest):
    """Read the tied language embedding a few thousand rows at a time."""
    from safetensors import safe_open

    index = root / "model.safetensors.index.json"
    names = ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight")
    if index.is_file():
        files = read(index)["weight_map"]
        (key,) = (k for k in names if k in files)
        shard = (root / files[key]).resolve(strict=True)
    else:
        shard = root / "model.safetensors"
        with safe_open(shard, framework="pt", device="cpu") as f:
            (key,) = (k for k in names if k in f.keys())
    require(root in shard.parents, "embedding shard outside the Target checkpoint")
    with safe_open(shard, framework="pt", device="cpu") as f, dest.open("xb") as out:
        t = f.get_slice(key)
        require(t.get_shape() == [248320, 2560], "different Target language embedding")
        for i in range(0, 248320, 2048):
            t[i : i + 2048].to(torch.float16).contiguous().numpy().tofile(out)


def write_draft(air, descriptor, gear):
    cls = model_type(descriptor)
    model = cls.FromString((air / "target_verify.air").read_bytes())
    template = native_template(model, 2560, 248320)
    embedding = air / "embedding.f16"
    if gear == 16:
        embedding_file(Path(os.environ["TARGET_DIR"]), embedding)
        files = pack_head(embedding, air / "head")
    else:
        files = {
            k: air / "head" / v
            for k, v in (("native", "native-b-panels.i8"), ("ratio", "ratio.f16"), ("scalar", "scalar.f32"))
        }
    abis = {}
    for role, (m, abi) in generate(
        cls, Path(os.environ["DRAFT_W8A16_DIR"]), embedding, files, template, gear
    ).items():
        (air / (role + ".air")).write_bytes(m.SerializeToString(deterministic=True))
        abis[role] = abi
    (air / f"draft{gear}.json").write_text(json.dumps(abis))


def prompt_batch(path):
    from benchmark_prompts import load_prompts
    from qwen35_dflash.ascend310p.generation import tokenize_prompt
    from qwen35_dflash.ascend310p.workflow import load_tokenizer

    tokenizer, _ = load_tokenizer(model_dir=os.environ["TARGET_DIR"])
    prompts = load_prompts(None)
    short, long = (iter([p for p in prompts if p["group"] == group]) for group in ("short", "long"))
    lines = ["QWEN35_PROMPT_BATCH_V1"]
    for i in range(20):
        p = next(long if (i + 1) * 12 // 20 > i * 12 // 20 else short)
        ids = tokenize_prompt(tokenizer, p["prompt"], chat=True, enable_thinking=True)
        lines.append(f'{p["id"]} "{",".join(map(str, ids))}"')
    path.write_text("\n".join(lines) + "\n")
    require(sha(path) == LOCK["batch_sha256"], "tokenizer or prompt suite differs from release")


if __name__ == "__main__":
    if sys.argv[1] == "--prompt-batch":
        prompt_batch(Path(sys.argv[2]))
    else:
        write_draft(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]))
