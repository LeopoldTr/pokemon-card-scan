"""The production QuadDet (same weights as the embedder) exported to ONNX, ending at export_tensor as the scanner does."""
import sys
import torch

sys.path.insert(0, "")
from cardcorpus_scanner.detector import build, export_tensor
from safetensors.torch import load_file

W = str(CARDCORPUS_WEIGHTS / "models/detector.safetensors")
OUT = str(WORK / "models/distill/quaddet.onnx")


class Wrapped(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return export_tensor(*self.m(x))


m = build({"backbone": "mobilenetv4_conv_small", "corners": True})
m.load_state_dict(load_file(W))
m.eval()
print("params", sum(p.numel() for p in m.parameters()))
torch.onnx.export(Wrapped(m), torch.zeros(1, 3, 960, 1280), OUT, input_names=["images"], output_names=["out"],
                  dynamic_axes={"images": {2: "h", 3: "w"}, "out": {2: "oh", 3: "ow"}}, opset_version=17, dynamo=False)
print(OUT)
