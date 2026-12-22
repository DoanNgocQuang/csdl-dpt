"""Tạo model ONNX nhận biết cây từ Mask2Former ADE20K; chỉ cần chạy một lần.

Cần thêm (nên dùng môi trường riêng): torch, transformers, onnx, onnxruntime, onnxconverter-common.
Lần đầu tải khoảng 870 MB từ Hugging Face.
"""
import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from onnxconverter_common import float16
import onnxruntime as ort
import torch
from transformers import Mask2FormerForUniversalSegmentation

from core.tree_segmentation import TREE_MODEL, TREE_MODEL_GPU

SOURCE = "facebook/mask2former-swin-large-ade-semantic"


class ClassProbabilities(torch.nn.Module):
    """Ảnh 1x3x640x640 đã chuẩn hóa -> xác suất 150 lớp, 1x150x160x160."""

    def __init__(self):
        super().__init__()
        local = (TREE_MODEL.parent / "model.safetensors").is_file()
        self.net = Mask2FormerForUniversalSegmentation.from_pretrained(
            TREE_MODEL.parent if local else SOURCE, attn_implementation="eager").eval()

    def forward(self, image):
        output = self.net(pixel_values=image)
        classes = output.class_queries_logits.softmax(-1)[..., :-1]
        scores = torch.einsum("bqc,bqhw->bchw", classes, output.masks_queries_logits.sigmoid())
        return scores / scores.sum(1, keepdim=True).clamp_min(1e-6)


def double_to_float(model):
    """ONNX Runtime không có GridSample cho double."""
    def convert(tensor):
        if tensor.data_type == TensorProto.DOUBLE:
            tensor.CopyFrom(numpy_helper.from_array(
                numpy_helper.to_array(tensor).astype(np.float32), tensor.name))

    del model.graph.value_info[:]
    for tensor in model.graph.initializer:
        convert(tensor)
    for node in model.graph.node:
        for attribute in node.attribute:
            if node.op_type == "Cast" and attribute.i == TensorProto.DOUBLE:
                attribute.i = TensorProto.FLOAT
            if node.op_type in ("Constant", "ConstantOfShape"):
                convert(attribute.t)


def main():
    TREE_MODEL.parent.mkdir(parents=True, exist_ok=True)
    net = ClassProbabilities()
    torch.manual_seed(0)
    image = torch.randn(1, 3, 640, 640)
    with torch.no_grad():
        expected = net(image).numpy()
        temporary = TREE_MODEL.with_suffix(".tmp")
        torch.onnx.export(net, (image,), str(temporary), input_names=["image"],
                          output_names=["probabilities"], opset_version=17, dynamo=False)
    model = onnx.load(str(temporary))
    double_to_float(model)
    onnx.save(model, str(temporary))
    session = ort.InferenceSession(str(temporary), providers=["CPUExecutionProvider"])
    error = np.abs(session.run(None, {"image": image.numpy()})[0] - expected).max()
    if error > 1e-3:
        raise RuntimeError(f"Bản ONNX lệch bản gốc {error:.4f}.")
    del session
    temporary.replace(TREE_MODEL)

    casts = {node.name for node in model.graph.node
             if node.op_type == "Cast" and node.attribute[0].i == TensorProto.FLOAT}
    half = float16.convert_float_to_float16(
        model, keep_io_types=True, op_block_list=["GridSample", "Resize", "Range"])
    for node in half.graph.node:
        if node.name in casts:
            node.attribute[0].i = TensorProto.FLOAT16
    del half.graph.value_info[:]
    onnx.save(half, str(TREE_MODEL_GPU))
    print(f"Đã tạo {TREE_MODEL} và {TREE_MODEL_GPU} (sai lệch tối đa {error:.1e}).")


if __name__ == "__main__":
    main()
