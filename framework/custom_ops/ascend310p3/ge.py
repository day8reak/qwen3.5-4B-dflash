"""Public CANN GE protobuf helpers shared by the fixed graph rewrites."""

from functools import lru_cache
from pathlib import Path
from google.protobuf import descriptor_pb2, descriptor_pool, message_factory
from assets import require


@lru_cache(maxsize=2)
def model_type(descriptor):
    pool = descriptor_pool.DescriptorPool()
    for file in descriptor_pb2.FileDescriptorSet.FromString(Path(descriptor).read_bytes()).file:
        pool.Add(file)
    cls = pool.FindMessageTypeByName("ge.proto.ModelDef")
    if hasattr(message_factory, "GetMessageClass"):
        return message_factory.GetMessageClass(cls)
    return message_factory.MessageFactory(pool).GetPrototype(cls)


def node_name(edge):
    return edge.rsplit(":", 1)[0]


def file_path(op):
    require(op.type == "FileConstant", "expected a FileConstant")
    return Path(op.attr["file_path"].s.decode())


def shape(desc):
    return list(desc.shape.dim)


def dtype_shape(op):
    return op.attr["dtype"].dt, tuple(op.attr["shape"].list.i)


def nd_desc(d, name, dt, shape):
    d.name = name
    d.dtype = dt
    d.layout = "ND"
    d.shape.dim[:] = shape
    d.attr["format_for_int"].i = 2
    d.attr["origin_format_for_int"].i = 2
    d.attr["origin_shape"].list.val_type = 2
    d.attr["origin_shape"].list.i[:] = shape
    d.attr["origin_format_is_set"].b = True
    d.attr["origin_shape_initialized"].b = True


def tensor_node(cls, name, kind, ports, outputs):
    n = cls(name=name, type=kind)
    for edge, port, dt, shape in ports:
        n.input.append(edge)
        nd_desc(n.input_desc.add(), port, dt, shape)
    for port, dt, shape in outputs:
        nd_desc(n.output_desc.add(), port, dt, shape)
    return n


def dependency_order(table, roots, rewires):
    """Visit dependencies before each root, including GE control edges, without recursion."""
    ordered, done, pending = [], set(), set()
    for root in roots:
        stack = [(root, False)]
        while stack:
            k, finish = stack.pop()
            if k in done:
                continue
            if finish:
                ordered.append(k)
                done.add(k)
                pending.remove(k)
                continue
            require(k not in pending and k in table, "invalid edge at " + k)
            pending.add(k)
            stack.append((k, True))
            stack.extend((node_name(rewires.get(v, v)), False) for v in reversed(table[k].input) if v)
    return ordered
