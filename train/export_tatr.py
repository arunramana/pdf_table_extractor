"""One-time export of microsoft/table-transformer-structure-recognition-v1.1-all to ONNX."""
import torch, sys
from transformers import TableTransformerForObjectDetection
m = TableTransformerForObjectDetection.from_pretrained("microsoft/table-transformer-structure-recognition-v1.1-all").eval()
print(m.config.id2label)
class W(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, x, mask):
        o = s.m(pixel_values=x, pixel_mask=mask)
        return o.logits, o.pred_boxes
x = torch.randn(1, 3, 800, 600); mask = torch.ones(1, 800, 600, dtype=torch.long)
with torch.no_grad():
    torch.onnx.export(W(m), (x, mask), sys.argv[1], input_names=["pixel_values", "pixel_mask"],
                      output_names=["logits", "boxes"], opset_version=17, dynamo=False,
                      dynamic_axes={"pixel_values": {2: "h", 3: "w"}, "pixel_mask": {1: "h", 2: "w"}})
print("ok")
