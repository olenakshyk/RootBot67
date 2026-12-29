"""Give a trained YOLO11 detector one more class without losing the old ones, ready for `train_v2 --init`:

    python -m ml.yolo.add_class <weights.pt> <new class name> <out.pt>

Ultralytics re-initialises the whole class layer when the number of classes changes. Here the last convolution of each
class branch (Detect.cv3[i][2]) keeps the weights and biases of the old outputs; only the new output is initialised:
mean of the old rows (what all pieces have in common), bias = ultralytics' own prior. Everything else is copied as is.
"""
import copy
import math
import sys

import torch


def add_class(model, name):
    """DetectionModel with n classes -> a copy with n + 1"""
    from ultralytics.nn.tasks import DetectionModel
    n = model.model[-1].nc
    new = DetectionModel(dict(copy.deepcopy(model.yaml), nc=n + 1), nc=n + 1, verbose=False).float()
    old_sd, sd = model.float().state_dict(), new.state_dict(); det = f'model.{len(model.model) - 1}.cv3.'
    for k, v in old_sd.items():
        if v.shape == sd[k].shape:
            sd[k] = v.clone(); continue
        assert k.startswith(det) and v.shape[0] == n and sd[k].shape[0] == n + 1, k
        stride = float(model.stride[int(k[len(det):].split('.')[0])])
        row = v.mean(0, keepdim=True) if k.endswith('weight') else torch.tensor([math.log(5 / (n + 1) / (640 / stride) ** 2)])
        sd[k] = torch.cat([v, row.to(v)])
    new.load_state_dict(sd); new.names = {**model.names, n: name}; new.args = model.args
    return new


def main():
    from ultralytics import YOLO
    weights, name, out = sys.argv[1:4]
    ck = torch.load(weights, map_location='cpu', weights_only=False); m = YOLO(weights)
    ck.update(model=add_class(m.model.cpu(), name).half(), ema=None, optimizer=None, epoch=-1, updates=None)
    torch.save(ck, out); print(out, ck['model'].names)


if __name__ == '__main__':
    main()
