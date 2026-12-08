"""ONNX export of an RTMDet (MMDetection) detector without MMDeploy.

The exported graph takes the letterboxed BGR image as float32 0..255, shape [1, 3, S, S] (the normalisation is inside),
and returns [1, N, 4 + classes]: x1, y1, x2, y2 in input pixels and the class scores (sigmoid). NMS is done outside.
"""
import torch


class Wrapper(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        p = model.data_preprocessor
        self.register_buffer('mean', p.mean.clone().view(1, 3, 1, 1))
        self.register_buffer('std', p.std.clone().view(1, 3, 1, 1))
        self.strides = [s[0] for s in model.bbox_head.prior_generator.strides]

    def forward(self, x):
        x = (x - self.mean) / self.std
        scores, dists = self.model.bbox_head(self.model.neck(self.model.backbone(x)))
        out = []
        for cls, reg, stride in zip(scores, dists, self.strides):
            h, w = cls.shape[2:]
            ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32, device=x.device) * stride,
                                    torch.arange(w, dtype=torch.float32, device=x.device) * stride, indexing='ij')
            px, py = xs.reshape(1, -1), ys.reshape(1, -1)
            reg = reg.flatten(2)                                   # left, top, right, bottom distances in pixels
            box = torch.stack([px - reg[:, 0], py - reg[:, 1], px + reg[:, 2], py + reg[:, 3]], dim=2)
            out.append(torch.cat([box, cls.sigmoid().flatten(2).transpose(1, 2)], dim=2))
        return torch.cat(out, dim=1)


def to_onnx(model, size, path):
    wrapper = Wrapper(model).eval().cpu()
    torch.onnx.export(wrapper, torch.zeros(1, 3, size, size), str(path), opset_version=13,
                      input_names=['images'], output_names=['output'], do_constant_folding=True)
    try:
        import onnx
        from onnxsim import simplify
        simplified, ok = simplify(onnx.load(str(path)))
        if ok:
            onnx.save(simplified, str(path))
    except ImportError:
        pass
    return path
