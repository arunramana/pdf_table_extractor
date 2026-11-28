"""Add an input `keep` (int64 [1]) to the Qwen ONNX graph: logits only for the last `keep` positions."""
import sys, onnx
from onnx import helper, TensorProto
m = onnx.load(sys.argv[1])
g = m.graph
node = next(n for n in g.node if "logits" in n.output)
x = node.input[0]
g.input.append(helper.make_tensor_value_info("keep", TensorProto.INT64, [1]))
g.initializer.extend([helper.make_tensor("keep_big", TensorProto.INT64, [1], [2**62]),
                      helper.make_tensor("keep_axis", TensorProto.INT64, [1], [1])])
neg = helper.make_node("Neg", ["keep"], ["keep_neg"], name="keep_neg")
sl = helper.make_node("Slice", [x, "keep_neg", "keep_big", "keep_axis"], ["keep_sliced"], name="keep_slice")
node.input[0] = "keep_sliced"
idx = list(g.node).index(node)
g.node.insert(idx, sl)
g.node.insert(idx, neg)
onnx.save(m, sys.argv[2])
print("ok")
