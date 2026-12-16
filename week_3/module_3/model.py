import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights


# 1. Start from a network that already learned to see
# ResNet18 was trained on 1.2M ImageNet photos. Its early layers detect edges and
# textures, the later ones petals, fur, wheels... We keep all of that and only
# replace the final layer (1000 ImageNet classes -> our 5 flowers).
def build_model(num_classes=5, pretrained=True):
    weights = ResNet18_Weights.DEFAULT if pretrained else None  # downloads ~45MB once
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)  # new head, random init
    return model


# 2. Freezing: requires_grad=False means no gradients -> the optimizer can't change it
def freeze_backbone(model):
    for name, param in model.named_parameters():
        param.requires_grad = name.startswith("fc.")


def unfreeze(model, prefixes=("layer4", "fc")):
    for name, param in model.named_parameters():
        if name.startswith(prefixes):
            param.requires_grad = True


def trainable_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]


def count_trainable(model):
    return sum(p.numel() for p in trainable_parameters(model))


# 3. Frozen BatchNorm (see ANSWER.md Q3)
# requires_grad=False freezes BN's weight/bias, but running_mean/var are buffers that
# model.train() keeps updating. This hook puts frozen BN layers back in eval mode
# before every forward pass. train_one_epoch's model.train() can't undo it.
def keep_frozen_bn_in_eval(model):
    def hook(module, inputs):
        if not module.weight.requires_grad:  # checked every call, so unfreeze() still works
            module.eval()
    for m in model.modules():
        if isinstance(m, nn.BatchNorm2d):
            m.register_forward_pre_hook(hook)
