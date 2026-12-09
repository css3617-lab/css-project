"""Write the feature-exposing backbones used by extract.py from the ONNX Model Zoo files.

python make_feature_models.py ZOO_DIR OUT_DIR
ZOO_DIR holds mobilenet_v2_Opset18.onnx, wide_resnet50_2_Opset18.onnx and
vit_small_patch8_224_dino_Opset18.onnx; OUT_DIR receives mbv2_feat.onnx, wrn50_feat.onnx and
dino_s8_feat.onnx (check them against SHA256SUMS.txt).
"""
import os, sys
from onnx_edit import add_outputs_and_dynamic

MODELS = [
    # zoo file, output file, intermediate tensors, input of any height and width
    ('mobilenet_v2_Opset18.onnx', 'mbv2_feat.onnx',
     ['/features/features.6/Add_output_0', '/features/features.13/Add_output_0',
      '/features/features.16/Add_output_0'], True),                      # stride 8, 16, 32
    ('wide_resnet50_2_Opset18.onnx', 'wrn50_feat.onnx',
     ['/layer2/layer2.3/relu_2/Relu_output_0', '/layer3/layer3.5/relu_2/Relu_output_0'], True),  # layer2, layer3
    ('vit_small_patch8_224_dino_Opset18.onnx', 'dino_s8_feat.onnx',
     ['/blocks/blocks.8/Add_1_output_0', '/blocks/blocks.11/Add_1_output_0'], False),             # blocks 9, 12
]

if __name__ == '__main__':
    zoo, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    for src, dst, names, dyn in MODELS:
        add_outputs_and_dynamic(os.path.join(zoo, src), os.path.join(out, dst), names,
                                dynamic_hw=dyn, drop_old_outputs=True)
        print('wrote', dst)
