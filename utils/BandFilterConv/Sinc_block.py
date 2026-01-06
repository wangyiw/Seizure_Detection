import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
import math


def sinc(band, t_right):
    y_right = torch.sin(2 * math.pi * band * t_right) / (2 * math.pi * band * t_right)
    y_left = torch.flip(y_right, dims=[0])

    y = torch.cat([y_left, Variable(torch.ones(1)).cuda(), y_right])

    return y


class sinc_conv(nn.Module):
    def __init__(self, band_ranges, Filt_dim, fs):
        super(sinc_conv, self).__init__()
        self.band_ranges = band_ranges
        self.N_filt = len(band_ranges)
        self.Filt_dim = Filt_dim
        self.fs = fs

        self.freq_scale = fs * 1.0

        # 将指定频段转换为滤波器参数
        b1 = [low_freq for low_freq, _ in band_ranges]
        b2 = [(high_freq - low_freq) for low_freq, high_freq in band_ranges]

        self.filt_b1 = nn.Parameter(torch.tensor(b1) / self.freq_scale)
        self.filt_band = nn.Parameter(torch.tensor(b2) / self.freq_scale)

    def forward(self, x):
        filters = Variable(torch.zeros((self.N_filt, self.Filt_dim))).cuda()
        N = self.Filt_dim
        t_right = Variable(torch.linspace(1, (N - 1) / 2, steps=int((N - 1) / 2)) / self.fs).cuda()

        min_freq = 1.0
        min_band = 2.0

        filt_beg_freq = torch.abs(self.filt_b1) + min_freq / self.freq_scale
        filt_end_freq = torch.clamp(filt_beg_freq + (torch.abs(self.filt_band) + min_band / self.freq_scale),
                                    min_freq / self.freq_scale, (self.fs / 2) / self.freq_scale)

        n = torch.linspace(0, N, steps=N)
        window = 0.54 - 0.46 * torch.cos(2 * math.pi * n / N)
        window = Variable(window.float().cuda())

        for i in range(self.N_filt):
            low_pass1 = 2 * filt_beg_freq[i].float() * sinc(filt_beg_freq[i].float() * self.freq_scale, t_right)
            low_pass2 = 2 * filt_end_freq[i].float() * sinc(filt_end_freq[i].float() * self.freq_scale, t_right)
            band_pass = (low_pass2 - low_pass1)

            band_pass = band_pass / torch.max(band_pass)  # normalize to one

            filters[i, :] = band_pass.cuda() * window

        x = x.cuda()
        out = F.conv2d(x, filters.view(self.N_filt, 1, 1, self.Filt_dim), padding=(0, int((self.Filt_dim - 1) / 2)))
        return out


# 指定频带范围
class sinc_convM(nn.Module):
    def __init__(self, N_filt, Filt_dim, fs, low_freq=1.0, high_freq=50.0, *args, **kwargs):
        super(sinc_convM, self).__init__()
        super().__init__(*args, **kwargs)
        self.N_filt = N_filt
        self.Filt_dim = Filt_dim
        self.fs = fs
        self.freq_scale = fs * 1.0

        # 在指定的频率范围内生成N_filt个频带
        b1 = np.linspace(low_freq, high_freq, N_filt)
        # b2 = np.diff(b1, append=high_freq) / 2.0  # 每个滤波器的带宽
        b2 = np.full_like(b1, high_freq - low_freq)  # 带宽设为整个频段的范围

        self.filt_b1 = nn.Parameter(torch.from_numpy(b1 / self.freq_scale))
        self.filt_band = nn.Parameter(torch.from_numpy(b2 / self.freq_scale))

    def forward(self, x):
        filters = Variable(torch.zeros((self.N_filt, self.Filt_dim))).cuda()
        N = self.Filt_dim
        t_right = Variable(torch.linspace(1, (N - 1) / 2, steps=int((N - 1) / 2)) / self.fs).cuda()

        min_freq = 1.0
        min_band = 4.0

        filt_beg_freq = torch.abs(self.filt_b1) + min_freq / self.freq_scale
        filt_end_freq = torch.clamp(filt_beg_freq + (torch.abs(self.filt_band) + min_band / self.freq_scale),
                                    min_freq / self.freq_scale, (self.fs / 2) / self.freq_scale)

        n = torch.linspace(0, N, steps=N)
        window = 0.54 - 0.46 * torch.cos(2 * math.pi * n / N)
        window = Variable(window.float().cuda())

        for i in range(self.N_filt):
            low_pass1 = 2 * filt_beg_freq[i].float() * sinc(filt_beg_freq[i].float() * self.freq_scale, t_right)
            low_pass2 = 2 * filt_end_freq[i].float() * sinc(filt_end_freq[i].float() * self.freq_scale, t_right)
            band_pass = (low_pass2 - low_pass1)

            band_pass = band_pass / torch.max(band_pass)  # normalize to one

            filters[i, :] = band_pass.cuda() * window

        x = x.cuda()
        out = F.conv2d(x, filters.view(self.N_filt, 1, 1, self.Filt_dim), padding=(0, int((self.Filt_dim - 1) / 2)))
        return out
