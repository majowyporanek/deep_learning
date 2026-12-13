"""ResNet-56 for CIFAR10 (He et al., 2015, arXiv:1512.03385, Section 4.2).

A residual block adds the untouched input x back to the processed signal F(x):

    y = relu( F(x) + x )           (residual mode)
    y = relu( F(x) )               (plain mode -- the degradation baseline)

The "+ x" shortcut gives the gradient a path whose derivative is exactly 1, so
it never vanishes across depth. This is the ResNet idea; `mode` lets us turn it
off to reproduce the paper's degradation experiment (a plain 56-layer net is
HARDER to train than the residual one).

CIFAR architecture (paper Section 4.2): depth = 6n + 2. For n = 9 -> ResNet-56.
    - first conv: 3x3, 16 filters
    - 3 stages of 2n basic blocks at 16 / 32 / 64 channels, on 32x32 / 16x16 / 8x8
    - global average pool, then a 10-way linear classifier

Every conv is followed by BatchNorm (paper Section 3.4), and weights use He init.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv3x3(in_ch, out_ch, stride=1):
    """3x3 convolution with padding=1 (keeps spatial size when stride=1).
    bias=False because the BatchNorm right after it has its own shift (beta),
    so a conv bias would be redundant."""
    return nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    """One residual block: two 3x3 convs, each followed by BatchNorm, with the
    input added back before the final ReLU.

        x -> conv3x3 -> BN -> ReLU -> conv3x3 -> BN -> (+ shortcut) -> ReLU -> y

    When the block changes shape (first block of stage 2 and 3: stride 2 and a
    doubled channel count), the raw x no longer matches F(x), so the shortcut
    must reshape x first. We use the paper's "option B": a 1x1 conv (+ BN) that
    subsamples and fixes the channel count. When shape is unchanged the shortcut
    is the plain identity (nn.Identity), i.e. a literal "+ x".
    """

    expansion = 1  # basic block keeps the channel count (bottleneck blocks don't)

    def __init__(self, in_ch, out_ch, stride=1, mode="residual"):
        super().__init__()
        self.mode = mode

        # F(x): the two-conv transform. The FIRST conv carries the stride, so it
        # is the one that halves the spatial size (32->16 or 16->8) when stride=2.
        self.conv1 = conv3x3(in_ch, out_ch, stride=stride)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = conv3x3(out_ch, out_ch, stride=1)
        self.bn2 = nn.BatchNorm2d(out_ch)

        # The shortcut path. Identity unless the block changes shape.
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()  # exact "+ x"

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))  # conv -> BN -> ReLU
        out = self.bn2(self.conv2(out))        # conv -> BN  (ReLU comes AFTER the add)

        if self.mode == "residual":
            out = out + self.shortcut(x)       # the highway: F(x) + x

        return F.relu(out)                     # final ReLU, on the summed signal


class ResNetCIFAR(nn.Module):
    """ResNet for CIFAR10. depth = 6n + 2; n=9 -> ResNet-56.

    `mode="plain"` drops every shortcut (the whole net becomes a plain stack of
    the same depth), so you can show plain-56 degrades vs residual-56.
    """

    def __init__(self, n=9, num_classes=10, mode="residual"):
        super().__init__()
        self.in_ch = 16  # running channel count, updated as stages are built

        # Stem: one 3x3 conv (3 -> 16) + BN + ReLU. Size stays 32x32.
        self.conv1 = conv3x3(3, 16)
        self.bn1 = nn.BatchNorm2d(16)

        # 3 stages of 2n blocks each. Stage 1 keeps size; stages 2 and 3 start
        # with a stride-2 block that halves the size and doubles the channels.
        self.stage1 = self._make_stage(16, n, stride=1, mode=mode)  # 16ch, 32x32
        self.stage2 = self._make_stage(32, n, stride=2, mode=mode)  # 32ch, 16x16
        self.stage3 = self._make_stage(64, n, stride=2, mode=mode)  # 64ch, 8x8

        # Head: average each 8x8 map to one number, then classify.
        self.pool = nn.AdaptiveAvgPool2d(1)   # -> [B, 64, 1, 1]
        self.fc = nn.Linear(64, num_classes)  # -> [B, 10] logits

        self._init_weights()  # He init for every conv (paper Section 3.4)

    def _make_stage(self, out_ch, n_blocks, stride, mode):
        """A stage of `n_blocks` blocks. Only the FIRST block uses `stride` and
        changes the channel count; the rest keep shape (stride 1, same channels)."""
        strides = [stride] + [1] * (n_blocks - 1)
        blocks = []
        for s in strides:
            blocks.append(BasicBlock(self.in_ch, out_ch, stride=s, mode=mode))
            self.in_ch = out_ch  # after the first block, in_ch == out_ch
        return nn.Sequential(*blocks)

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                # He/Kaiming init: Var[w] = 2 / fan_in, matched to ReLU (Lecture 5).
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)  # gamma = 1
                nn.init.constant_(m.bias, 0)    # beta  = 0

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))  # [B, 16, 32, 32]
        x = self.stage1(x)                   # [B, 16, 32, 32]
        x = self.stage2(x)                   # [B, 32, 16, 16]
        x = self.stage3(x)                   # [B, 64, 8, 8]
        x = self.pool(x)                     # [B, 64, 1, 1]
        x = torch.flatten(x, 1)              # [B, 64]
        return self.fc(x)                    # [B, 10]  (raw logits)


def resnet56(mode="residual", num_classes=10):
    """Convenience constructor: n=9 gives 6*9 + 2 = 56 layers."""
    return ResNetCIFAR(n=9, num_classes=num_classes, mode=mode)


if __name__ == "__main__":
    # Shape + parameter-count sanity check (CPU, no GPU needed).
    # Paper: ResNet-56 has ~0.85M parameters.
    for mode in ("residual", "plain"):
        net = resnet56(mode=mode)
        dummy = torch.randn(4, 3, 32, 32)  # a fake batch of 4 CIFAR10 images
        out = net(dummy)
        n_params = sum(p.numel() for p in net.parameters())
        n_conv = sum(1 for m in net.modules() if isinstance(m, nn.Conv2d))
        print(f"{mode:8s} -> output {tuple(out.shape)} | "
              f"params {n_params:,} | conv layers {n_conv}")
    assert out.shape == (4, 10)
    print("OK: forward pass produces [4, 10] logits.")
