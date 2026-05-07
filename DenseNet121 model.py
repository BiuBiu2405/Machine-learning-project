import torch
import torch.nn as nn
import torch.nn.functional as F


class BottleneckLayer(nn.Module):
    def __init__(self, in_channels, growth_rate=32):
        super().__init__()
        bottleneck_ch = 4 * growth_rate

        self.bn1   = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, bottleneck_ch, kernel_size=1, bias=False)
        self.bn2   = nn.BatchNorm2d(bottleneck_ch)
        self.conv2 = nn.Conv2d(bottleneck_ch, growth_rate, kernel_size=3, padding=1, bias=False)

    def forward(self, x):
        out = self.conv1(F.relu(self.bn1(x)))
        out = self.conv2(F.relu(self.bn2(out)))
        return torch.cat([x, out], dim=1)


class DenseBlock(nn.Module):
    def __init__(self, in_channels, num_layers, growth_rate=32):
        super().__init__()
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            self.layers.append(BottleneckLayer(in_channels, growth_rate))
            in_channels += growth_rate

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class TransitionLayer(nn.Module):
    def __init__(self, in_channels, compression=0.5):
        super().__init__()
        out_channels = int(in_channels * compression)
        self.bn   = nn.BatchNorm2d(in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        self.out_channels = out_channels

    def forward(self, x):
        return self.pool(self.conv(F.relu(self.bn(x))))


class DenseNet121(nn.Module):

    BLOCK_CONFIG = (6, 12, 24, 16)

    def __init__(self, num_classes=14, growth_rate=32, compression=0.5, init_channels=64):
        super().__init__()

        self.stem = nn.Sequential(
            nn.Conv2d(3, init_channels, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(init_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        self.blocks      = nn.ModuleList()
        self.transitions = nn.ModuleList()

        ch = init_channels
        for i, num_layers in enumerate(self.BLOCK_CONFIG):
            self.blocks.append(DenseBlock(ch, num_layers, growth_rate))
            ch += num_layers * growth_rate
            if i < len(self.BLOCK_CONFIG) - 1:
                trans = TransitionLayer(ch, compression)
                self.transitions.append(trans)
                ch = trans.out_channels

        self.final_bn   = nn.BatchNorm2d(ch)
        self.classifier = nn.Sequential(
            nn.Linear(ch, num_classes),
            nn.Sigmoid()
        )

        self._init_weights()

    def forward(self, x):
        x = self.stem(x)
        for i, block in enumerate(self.blocks):
            x = block(x)
            if i < len(self.transitions):
                x = self.transitions[i](x)
        x = F.relu(self.final_bn(x), inplace=True)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias,   0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)


if __name__ == '__main__':
    model = DenseNet121(num_classes=14)
    x     = torch.randn(2, 3, 224, 224)
    out   = model(x)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Input  : {x.shape}")
    print(f"Output : {out.shape}")
    print(f"Params : {params:,}")