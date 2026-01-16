# 根据mmdet复现的Fasterrcnn代码，实际使用torch的底层函数
from torchvision.models.detection import fasterrcnn_resnet50_fpn
import torch
model = fasterrcnn_resnet50_fpn(weights=None)
total_params = sum(p.numel() for p in model.parameters())
print(f"模型总参数量: {total_params}")
# For training
images, boxes = torch.rand(4, 3, 600, 1200), torch.rand(4, 11, 4)
boxes[:, :, 2:4] = boxes[:, :, 0:2] + boxes[:, :, 2:4]
labels = torch.randint(1, 91, (4, 11))
images = list(image for image in images)
targets = []
for i in range(len(images)):
    d = {}
    d['boxes'] = boxes[i]
    d['labels'] = labels[i]
    targets.append(d)
output = model(images, targets)
# For inference
model.eval()
x = [torch.rand(3, 300, 400), torch.rand(3, 500, 400)]
predictions = model(x)
# optionally, if you want to export the model to ONNX:
torch.onnx.export(model, x, "faster_rcnn.onnx", opset_version = 11)

