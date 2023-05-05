# %%
import torch.onnx

# %%
# load model weights
from src.model import SwinTransformerV2, ResNet
from src.utils import load_config

model_type = 'ResNet' # 'Swin' or 'ResNet'

if model_type == 'ResNet':
    model_weight_file = 'models\ResNet_S2_V4_D2_P4_wd0\model_weights\checkpoint-513.pth'
    config = load_config('models\ResNet_S2_V4_D2_P4_wd0')

    model = ResNet(config)

else:
    model_weight_file = 'models\Swin-XT_S2_V4_D2_P4_wd0\model_weights\checkpoint-429.pth'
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

if model_type == 'ResNet':
    torch.onnx.export(model,
                    x,
                    "onnx_models/ResNet_S2_V4_D2_P4_wd0.onnx",
                    input_names = ['input'],   # the model's input names
                    output_names = ['output'], # the model's output names
                    dynamic_axes={'input' : {0 : 'batch_size'},
                                    'output' : {0 : 'batch_size'}})
    
else:
    torch.onnx.export(model,
                x,
                "onnx_models/Swin-XT_S2_V4_D2_P4_wd0.onnx",
                input_names = ['input'],   # the model's input names
                output_names = ['output'], # the model's output names
                dynamic_axes={'input' : {0 : 'batch_size'},
                                'output' : {0 : 'batch_size'}})
# %%
