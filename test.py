# 对比不同fasterrcnn版本的模型
import torch
import torchvision
from network_files import FasterRCNN, AnchorsGenerator
from backbone import MobileNetV2, vgg, resnet50
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.models.detection import fasterrcnn_resnet50_fpn
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2


num_classes = 91
# 以resnet50为backbone
# 预训练权重地址：https://download.pytorch.org/models/resnet50-19c8e357.pth
res50 = resnet50()
res50.load_state_dict(torch.load("./resnet50.pth", map_location="cpu"))
backbone = create_feature_extractor(res50, return_nodes={"layer3": "0"})
backbone.out_channels = 256

anchor_generator = AnchorsGenerator(sizes=((32, 64, 128, 256, 512),),
                                    aspect_ratios=((0.5, 1.0, 2.0),))

roi_pooler = torchvision.ops.MultiScaleRoIAlign(featmap_names=['0'],  # 在哪些特征层上进行roi pooling
                                                output_size=[7, 7],   # roi_pooling输出特征矩阵尺寸
                                                sampling_ratio=2)  # 采样率

model = FasterRCNN(backbone=backbone,
                    num_classes=num_classes,
                    rpn_anchor_generator=anchor_generator,
                    box_roi_pool=roi_pooler)

model1 = fasterrcnn_resnet50_fpn(weights=None)
model1.backbone

model2 = fasterrcnn_resnet50_fpn_v2(weights=None)

# 测试代码，对比不同模型的参数量
total_params = sum(p.numel() for p in model.parameters())
print(f"模型总参数量: {total_params}")

total_params = sum(p.numel() for p in model1.parameters())
print(f"模型总参数量: {total_params}")

total_params = sum(p.numel() for p in model2.parameters())
print(f"模型总参数量: {total_params}")