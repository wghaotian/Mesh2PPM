# %%
import io
import numpy as np

from torch import nn
import torch.utils.model_zoo as model_zoo
import torch.onnx

# %%
# load model weights
from src.model import SwinTransformerV2
model_weight_file = '/home/felixperfler/ISF/Mesh2PPM/checkpoint-250.pth'

model = SwinTransformerV2(
                device=torch.device('cpu'),
                img_size=256,
                in_chans=50,
                num_classes=54,
                window_size=8,
                depths = [2, 3, 2],
                num_heads = [32, 64, 128],
            )
model.load_state_dict(torch.load(model_weight_file ,map_location=torch.device('cpu'))['model_state_dict'])
model.eval()
# %%
# trace model
x = torch.randn(1, 50, 256, 256, requires_grad=True)
torch_out = model(x)
# %%
# Export the model
torch.onnx.export(model,
                  x,
                  "model.onnx",
                  input_names = ['input'],   # the model's input names
                  output_names = ['output'], # the model's output names
                  dynamic_axes={'input' : {0 : 'batch_size'},
                                'output' : {0 : 'batch_size'}})
# %%
