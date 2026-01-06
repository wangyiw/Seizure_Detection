import torch
import torch.nn as nn
import torch.nn.functional as F
# %% support of mixConv2d

from typing import Tuple, Optional

from torchinfo import summary

from utils.mixed.Sinc_block import sinc_convM


class Conv2dWithConstraint(nn.Conv2d):
    '''
    Lawhern V J, Solon A J, Waytowich N R, et al. EEGNet: a compact convolutional neural network for EEG-based brain–computer interfaces[J]. Journal of neural engineering, 2018, 15(5): 056013.
    权重约束的2d卷积，确保权重的范数不超过指定的最大值
    '''

    def __init__(self, *args, doWeightNorm=True, max_norm=1, **kwargs):
        self.max_norm = max_norm
        self.doWeightNorm = doWeightNorm
        super(Conv2dWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        if self.doWeightNorm:
            self.weight.data = torch.renorm(
                self.weight.data, p=2, dim=0, maxnorm=self.max_norm
            )
        return super(Conv2dWithConstraint, self).forward(x)

    def __call__(self, *input, **kwargs):
        return super()._call_impl(*input, **kwargs)


def _get_padding(kernel_size, stride=1, dilation=1, **_):
    if isinstance(kernel_size, tuple):
        kernel_size = max(kernel_size)
    padding = ((stride - 1) + dilation * (kernel_size - 1)) // 2
    return padding


def _calc_same_pad(i: int, k: int, s: int, d: int):
    return max((-(i // -s) - 1) * s + (k - 1) * d + 1 - i, 0)


def _same_pad_arg(input_size, kernel_size, stride, dilation):
    ih, iw = input_size
    kh, kw = kernel_size
    pad_h = _calc_same_pad(ih, kh, stride[0], dilation[0])
    pad_w = _calc_same_pad(iw, kw, stride[1], dilation[1])
    return [pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2]


def _split_channels(num_chan, num_groups):
    split = [num_chan // num_groups for _ in range(num_groups)]
    split[0] += num_chan - sum(split)
    return split


def conv2d_same(
        x, weight: torch.Tensor, bias: Optional[torch.Tensor] = None, stride: Tuple[int, int] = (1, 1),
        padding: Tuple[int, int] = (0, 0), dilation: Tuple[int, int] = (1, 1), groups: int = 1):
    ih, iw = x.size()[-2:]
    kh, kw = weight.size()[-2:]
    pad_h = _calc_same_pad(ih, kh, stride[0], dilation[0])
    pad_w = _calc_same_pad(iw, kw, stride[1], dilation[1])
    x = F.pad(x, [pad_w // 2, pad_w - pad_w // 2, pad_h // 2, pad_h - pad_h // 2])
    return F.conv2d(x, weight, bias, stride, (0, 0), dilation, groups)


def create_conv2d_pad(in_chs, out_chs, kernel_size, **kwargs):
    padding = kwargs.pop('padding', 'same')
    kwargs.setdefault('bias', False)
    if isinstance(kernel_size, tuple):
        padding = (0, (kernel_size[1] - 1) // 2)
    else:
        padding = (kernel_size - 1) // 2
    return nn.Conv2d(in_chs, out_chs, kernel_size, padding=padding, **kwargs)


class MixedConv2d(nn.ModuleDict):
    """ Mixed Grouped Convolution
    Based on MDConv and GroupedConv in MixNet impl:
      https://github.com/tensorflow/tpu/blob/master/models/official/mnasnet/mixnet/custom_layers.py
    """

    def __init__(self, in_channels, out_channels, kernel_size=3,
                 stride=1, padding='', dilation=1, depthwise=False, **kwargs):
        super(MixedConv2d, self).__init__()

        kernel_size = kernel_size if isinstance(kernel_size, list) else [kernel_size]
        num_groups = len(kernel_size)
        in_splits = _split_channels(in_channels, num_groups)
        out_splits = _split_channels(out_channels, num_groups)
        self.in_channels = sum(in_splits)
        self.out_channels = sum(out_splits)

        for idx, (k, in_ch, out_ch) in enumerate(zip(kernel_size, in_splits, out_splits)):
            conv_groups = out_ch if depthwise else 1
            self.add_module(
                str(idx),
                Conv2dWithConstraint(
                    in_ch, out_ch, k, stride=stride,
                    padding='same', dilation=dilation, groups=conv_groups, **kwargs)
            )
        self.splits = in_splits

    def forward(self, x):
        x_split = torch.split(x, self.splits, 1)
        x_out = [conv(x_split[i]) for i, conv in enumerate(self.values())]
        x = torch.cat(x_out, 1)
        return x


class resBlock(nn.Module):
    # 残差连接块

    def __init__(self, inChan=9, outChan=9, kernel_size=[(1, 15), (1, 31), (1, 63)]):
        super(resBlock, self).__init__()

        self.mixConv2d = nn.Sequential(
            MixedConv2d(in_channels=inChan, out_channels=outChan, kernel_size=kernel_size,
                        stride=1, padding='', dilation=1, depthwise=False, ),
            nn.BatchNorm2d(9),
            # nn.AvgPool2d(kernel_size=(1, 8), stride=(1, 8))
        )

    def forward(self, x):
        res = x
        x = self.mixConv2d(x)
        x = res + x
        return x

class ReshapeAndLogVarLayer(nn.Module):
    def __init__(self, dim, feature, strideFactor=4):
        super(ReshapeAndLogVarLayer, self).__init__()
        self.dim = dim
        self.feature = feature
        self.strideFactor = strideFactor

    def forward(self, x):
        x = x.reshape(-1, self.feature, self.strideFactor, int(x.shape[3] / self.strideFactor))
        return torch.log(torch.clamp(x.var(dim=self.dim, keepdim=True), 1e-6, 1e6))


# 模块定义
class freq_spec(nn.Module):
    def __init__(self, in_channels,out_channels, nChan, outFeature, dropoutP=0.3):
        super(freq_spec, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.nChan = nChan
        self.outFeature = outFeature
        self.sinc_layer = sinc_convM(N_filt=in_channels, Filt_dim=31, fs=256)
        self.resBlock = nn.Sequential(
            MixedConv2d(in_channels=in_channels, out_channels=out_channels,
                        kernel_size=[(1, 15), (1, 31), (1, 63), (1, 125)],
                        stride=1, padding='same', dilation=1, depthwise=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.avg_pool = nn.AvgPool2d(kernel_size=(1, 8), stride=(1, 8))

        self.chanConv = nn.Sequential(
            Conv2dWithConstraint(in_channels=in_channels, out_channels=in_channels, kernel_size=(self.nChan, 1),
                                 stride=(1, 1), padding=(0,0),groups=in_channels, bias=False),
            Conv2dWithConstraint(in_channels=in_channels, out_channels=self.outFeature, kernel_size=(1,1),
                                 stride=(1, 1), padding=(0, 0)),
            nn.BatchNorm2d(self.outFeature),
            nn.ELU(),
            ReshapeAndLogVarLayer(dim=3, feature=self.outFeature, strideFactor=16),
            nn.AvgPool2d(kernel_size=(1, 1), stride=(1, 1)),
            nn.Dropout(p=dropoutP),
            # 去掉 Flatten
        )

        self.fbConv = nn.Sequential(
            Conv2dWithConstraint(in_channels=self.nChan, out_channels=self.nChan, kernel_size=(in_channels, 1),
                                 stride=(1, 1), padding=(0, 0), groups=self.nChan, bias=False),
            Conv2dWithConstraint(in_channels=self.nChan, out_channels=self.outFeature, kernel_size=(1,1),
                                 stride=(1, 1), padding=(0, 0)),

            nn.BatchNorm2d(self.outFeature),
            nn.ELU(),
            ReshapeAndLogVarLayer(dim=3, feature=self.outFeature, strideFactor=16),
            nn.AvgPool2d(kernel_size=(1, 1), stride=(1, 1)),
            nn.Dropout(p=dropoutP),
            # 去掉 Flatten
        )

    def forward(self, x):
        if len(x.shape) != 4:
            x = torch.unsqueeze(x, 1)
        x = x.to(self.device)
        # Instantiate the sinc_conv layer
        x = self.sinc_layer(x)
        x = self.resBlock(x)
        x = self.avg_pool(x)
        fb_conv_out = self.fbConv(x.permute(0, 2, 1, 3))
        x1 = fb_conv_out.permute(0, 1, 3, 2)
        ch_conv_out = self.chanConv(x)
        x2 = ch_conv_out.permute(0, 1, 3, 2)
        EEG_feature = torch.cat((x1, x2), 1)
        return EEG_feature



# Testing the exp_model
if __name__ == "__main__":
    # a simple mixed
    batch_size = 64
    model = freq_spec(in_channels=9, out_channels=9, nChan=18, outFeature=16, dropoutP=0.3).cuda()
    summary(model, (batch_size, 18, 1024))
