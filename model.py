from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from transformers import AutoConfig, AutoModelForSequenceClassification
import time

def create_model(config, num_labels, param_init=None):
    if config.model == "roberta-base":
        model_config = AutoConfig.from_pretrained(config.model)
        model_config.num_labels = num_labels
        model = AutoModelForSequenceClassification.from_pretrained(config.model, config=model_config)
    elif config.model == "cnn_feddisco":
        if config.dataset[0] in ["fashion_mnist", "femnist"]:
            model = SimpleCNN_FedDisco(output_dim=num_labels, mnist=True)
        else:
            model = SimpleCNN_FedDisco(output_dim=num_labels)
    elif config.model == "resnet18_feddisco":
        model = ResNet18_FedDisco(output_dim=num_labels)
    elif config.model == "logreg_fednl":
        model = LogisticRegression_FedNL(param_init, config.logreg_lambda)
    elif config.model == "vgg16":
        model = vgg16(batch_norm=False, num_classes=num_labels)
    else:
        raise ValueError(f"Unsupported model: {config.model}")
    
    return model

@dataclass
class ModelOutput:
    loss: torch.Tensor = None
    logits: torch.Tensor = None

class SimpleCNN_FedDisco(nn.Module):
    def __init__(self, output_dim=10, mnist=False):
        super(SimpleCNN_FedDisco, self).__init__()
        self.mnist = mnist
        self.conv1 = nn.Conv2d(3, 6, 5) if not mnist else nn.Conv2d(1, 6, 5)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5 if not mnist else 16 * 4 * 4, 128)
        self.fc2 = nn.Linear(128, 84)
        self.fc3 = nn.Linear(84, output_dim)

    def forward(self, x, labels=None):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(-1, 16 * 5 * 5) if not self.mnist else x.view(-1, 16 * 4 * 4)
        
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)

        if labels is not None:
            return ModelOutput(loss=F.cross_entropy(x, labels), logits=x)
        return ModelOutput(logits=x)

class SimpleCNN_FedLAW(nn.Module):
    def __init__(self, output_dim=10):
        super(SimpleCNN_FedLAW, self).__init__()
        self.layers = nn.ModuleList()
        self.layers.append(nn.Conv2d(3, 32, 3)) #0
        self.maxpool = nn.MaxPool2d(2, 2)
        # self.layers.append(nn.MaxPool2d(2, 2)) # 1
        self.layers.append(nn.Conv2d(32, 64, 3)) # 2
        self.layers.append(nn.Conv2d(64, 64, 3)) #3
        self.layers.append(nn.Linear(64 * 4 * 4, 64))#4
        self.layers.append(nn.Linear(64, output_dim)) #5

    def forward(self, x, labels=None):
        x = self.maxpool(F.relu(self.layers[0](x)))
        x = self.maxpool(F.relu(self.layers[1](x)))
        x = F.relu(self.layers[2](x))
        x = x.view(-1, 64 * 4 * 4)
        x = F.relu(self.layers[3](x))
        x = self.layers[4](x)

        if labels is not None:
            return ModelOutput(loss=F.cross_entropy(x, labels), logits=x)
        return ModelOutput(logits=x)

class ResNet18_FedDisco(nn.Module):
    def __init__(self, output_dim=10):
        super(ResNet18_FedDisco, self).__init__()
        basemodel = models.resnet18()
        basemodel.conv1 = torch.nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        basemodel.maxpool = torch.nn.Identity()
        basemodel.bn1 = nn.GroupNorm(num_groups = 2, num_channels = 64)

        basemodel.layer1[0].bn1 = nn.GroupNorm(num_groups = 2, num_channels = 64)
        basemodel.layer1[0].bn2 = nn.GroupNorm(num_groups = 2, num_channels = 64)
        basemodel.layer1[1].bn1 = nn.GroupNorm(num_groups = 2, num_channels = 64)
        basemodel.layer1[1].bn2 = nn.GroupNorm(num_groups = 2, num_channels = 64)

        basemodel.layer2[0].bn1 = nn.GroupNorm(num_groups = 2, num_channels = 128)
        basemodel.layer2[0].bn2 = nn.GroupNorm(num_groups = 2, num_channels = 128)
        basemodel.layer2[0].downsample[1] = nn.GroupNorm(num_groups = 2, num_channels = 128)
        basemodel.layer2[1].bn1 = nn.GroupNorm(num_groups = 2, num_channels = 128)
        basemodel.layer2[1].bn2 = nn.GroupNorm(num_groups = 2, num_channels = 128)

        basemodel.layer3[0].bn1 = nn.GroupNorm(num_groups = 2, num_channels = 256)
        basemodel.layer3[0].bn2 = nn.GroupNorm(num_groups = 2, num_channels = 256)
        basemodel.layer3[0].downsample[1] = nn.GroupNorm(num_groups = 2, num_channels = 256)
        basemodel.layer3[1].bn1 = nn.GroupNorm(num_groups = 2, num_channels = 256)
        basemodel.layer3[1].bn2 = nn.GroupNorm(num_groups = 2, num_channels = 256)

        basemodel.layer4[0].bn1 = nn.GroupNorm(num_groups = 2, num_channels = 512)
        basemodel.layer4[0].bn2 = nn.GroupNorm(num_groups = 2, num_channels = 512)
        basemodel.layer4[0].downsample[1] = nn.GroupNorm(num_groups = 2, num_channels = 512)
        basemodel.layer4[1].bn1 = nn.GroupNorm(num_groups = 2, num_channels = 512)
        basemodel.layer4[1].bn2 = nn.GroupNorm(num_groups = 2, num_channels = 512)

        self.features = nn.Sequential(*list(basemodel.children())[:-1])
        self.l3 = nn.Linear(basemodel.fc.in_features, output_dim)

    def forward(self, x, labels=None):
        x = self.features(x)
        x = x.squeeze(-1).squeeze(-1)
        x = self.l3(x)

        if labels is not None:
            return ModelOutput(loss=F.cross_entropy(x, labels), logits=x)
        return ModelOutput(logits=x)

class LogisticRegression_FedNL(nn.Module):
    def __init__(self, x_init, lmb):
        super().__init__()
        self.x = nn.Parameter(x_init)
        self.lmb = lmb

    def forward(self, x, labels=None, reg=True):
        a = x
        ax = torch.matmul(a, self.x)
        if labels is None:
            return ModelOutput(logits=ax)
        b = labels
        z = b * ax
        with torch.no_grad():
            tmp = torch.minimum(torch.zeros_like(z), z)
        loss = torch.log((torch.exp(tmp) + torch.exp(tmp - z)) / torch.exp(tmp))
        if reg:
            ans = torch.sum(loss) / a.shape[0] + self.lmb / 2 * torch.linalg.vector_norm(self.x)**2
        else:
            ans = torch.sum(loss) / a.shape[0]
        return ModelOutput(loss=ans, logits=ax)
    
    @torch.no_grad()
    def gradient(self, A, b):
        A = A.to(device=self.x.device)
        b = b.to(device=self.x.device)
        z = b * torch.matmul(A, self.x)
        tmp1 = torch.exp(-z) / (1 + torch.exp(-z))
        tmp2 = -tmp1 * b
        g = torch.matmul(A.T, tmp2) / A.shape[0] + self.lmb * self.x
        return g
    
    @torch.no_grad()
    def hessian(self, A, b):
        A = A.to(device=self.x.device)
        b = b.to(device=self.x.device)
        d = A.shape[1]
        # H = torch.zeros(d, d, device=self.x.device)
        # for l in range(A.shape[0]):
        #     alpha = b[l] ** 2 * torch.exp(-b[l]*A[l].dot(self.x))/(1 + torch.exp(-b[l]*A[l].dot(self.x)))**2
        #     ans = alpha * A[l].reshape(d, 1).matmul(A[l].reshape(1, d))
        #     H += 1/A.shape[0] * ans
        alpha_batch = b ** 2 * torch.exp(-b * A.matmul(self.x))/(1 + torch.exp(-b * A.matmul(self.x)))**2
        H = alpha_batch.reshape(-1, 1) * A
        H = H.T.matmul(A) / A.shape[0]
        H += self.lmb * torch.eye(d, device=self.x.device)
        return H

class VGG(nn.Module):
    def __init__(self, features, num_classes=10):
        super(VGG, self).__init__()
        self.features = features
        self.classifier = nn.Sequential(
            nn.Dropout(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Dropout(),
            nn.Linear(512, 512),
            nn.ReLU(),
            nn.Linear(512, num_classes),
        )
        # Initialize weights
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2.0 / n))
                m.bias.data.zero_()

    def forward(self, x, labels=None):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        
        if labels is not None:
            return ModelOutput(loss=F.cross_entropy(x, labels), logits=x)
        return ModelOutput(logits=x)


def make_layers(cfg, batch_norm=False):
    layers = []
    in_channels = 3
    for v in cfg:
        if v == "M":
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU()]
            else:
                layers += [conv2d, nn.ReLU()]
            in_channels = v
    return nn.Sequential(*layers)


cfgs = {
    "A": [64, "M", 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "B": [64, 64, "M", 128, 128, "M", 256, 256, "M", 512, 512, "M", 512, 512, "M"],
    "D": [64, 64, "M", 128, 128, "M", 256, 256, 256, "M", 512, 512, 512, "M", 512, 512, 512, "M"],
    "E": [64, 64, "M", 128, 128, "M", 256, 256, 256, 256, "M", 512, 512, 512, 512, "M", 512, 512, 512, 512, "M"],
}


def vgg11(batch_norm=False, num_classes=10):
    """VGG 11-layer model (configuration "A")"""
    return VGG(make_layers(cfgs["A"], batch_norm=batch_norm), num_classes)

def vgg16(batch_norm=False, num_classes=10):
    """VGG 16-layer model (configuration "D")"""
    return VGG(make_layers(cfgs["D"], batch_norm=batch_norm), num_classes)
