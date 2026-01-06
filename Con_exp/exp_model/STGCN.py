import torch
import torch.nn as nn
import torch.nn.functional as F
from torchsummary import summary


class TemporalAttention(nn.Module):
    def __init__(self, num_vertices, num_features):
        super(TemporalAttention, self).__init__()
        self.U_1 = nn.Parameter(torch.randn(num_vertices, 1))
        self.U_2 = nn.Parameter(torch.randn(num_features, num_features))  # 修复维度
        self.U_3 = nn.Parameter(torch.randn(num_features))
        self.b_e = nn.Parameter(torch.randn(1, 1, 1))
        self.V_e = nn.Parameter(torch.randn(1, 1, 1))

    def forward(self, x):
        batch_size, T, V, F = x.shape

        # 计算 lhs
        lhs = torch.matmul(x.permute(0, 2, 1, 3), self.U_1)  # (batch_size, V, T, 1)
        lhs = lhs.reshape(batch_size, T, F)  # 修复形状

        # 确保 lhs 的最后一维与 self.U_2 的第一维一致
        if lhs.shape[-1] != self.U_2.shape[0]:
            raise ValueError(f"lhs shape {lhs.shape} and U_2 shape {self.U_2.shape} are incompatible")

        lhs = torch.matmul(lhs, self.U_2)  # (batch_size, T, T)

        # 计算 rhs
        rhs = torch.matmul(self.U_3, x.permute(2, 0, 3, 1))  # (batch_size, T, T)
        rhs = rhs.permute(1, 2, 0)  # (batch_size, T, T)

        # 矩阵乘法
        product = torch.matmul(lhs, rhs)  # (batch_size, T, T)

        # 后续逻辑
        S = torch.sigmoid(product + self.b_e)
        S = torch.matmul(self.V_e, S.permute(1, 2, 0))
        S = S.permute(2, 0, 1)

        S = S - S.max(dim=1, keepdim=True)[0]
        exp = torch.exp(S)
        S_normalized = exp / exp.sum(dim=1, keepdim=True)
        return S_normalized


class SpatialAttention(nn.Module):
    def __init__(self, num_timesteps, num_features):
        super(SpatialAttention, self).__init__()
        self.W_1 = nn.Parameter(torch.randn(num_timesteps, 1))
        self.W_2 = nn.Parameter(torch.randn(num_features, num_timesteps))
        self.W_3 = nn.Parameter(torch.randn(num_features))
        self.b_s = nn.Parameter(torch.randn(1, 1, 1))
        self.V_s = nn.Parameter(torch.randn(1, 1, 1))

    def forward(self, x):
        if len(x.shape) == 4 and x.shape[1] == 1:
            x = x.squeeze(1)  # 调整为 (batch_size, T, V, F)
        batch_size, T, V, F = x.shape

        lhs = torch.matmul(x.permute(0, 2, 3, 1), self.W_1)  # (batch_size, V, F, 1)
        lhs = lhs.reshape(batch_size, V, F)
        lhs = torch.matmul(lhs, self.W_2)  # (batch_size, V, T)

        rhs = torch.matmul(self.W_3, x.permute(1, 0, 3, 2))  # (batch_size, T, V)
        rhs = rhs.permute(1, 0, 2)  # (batch_size, T, V)

        product = torch.matmul(lhs, rhs)  # (batch_size, V, V)
        S = torch.sigmoid(product + self.b_s)
        S = torch.matmul(self.V_s, S.permute(1, 2, 0))
        S = S.permute(2, 0, 1)

        S = S - S.max(dim=1, keepdim=True)[0]
        exp = torch.exp(S)
        S_normalized = exp / exp.sum(dim=1, keepdim=True)
        return S_normalized


class GraphLearn(nn.Module):
    def __init__(self, num_features, alpha):
        super(GraphLearn, self).__init__()
        self.alpha = alpha
        self.a = nn.Parameter(torch.randn(num_features, 1))

    def forward(self, x):
        batch_size, T, V, F = x.shape
        S = torch.zeros(batch_size, V, V, device=x.device)
        for t in range(T):
            xt = x[:, t, :, :]  # (batch_size, V, F)
            diff = xt.unsqueeze(2) - xt.unsqueeze(1)  # (batch_size, V, V, F)
            S_t = torch.exp(torch.matmul(diff.abs(), self.a).squeeze(-1))  # (batch_size, V, V)
            S_t = S_t / S_t.sum(dim=-1, keepdim=True)
            S += S_t
        S = S / T
        return S


class ChebConv(nn.Module):
    def __init__(self, in_channels, out_channels, K):
        super(ChebConv, self).__init__()
        self.K = K
        self.weights = nn.ParameterList([nn.Parameter(torch.randn(in_channels, out_channels)) for _ in range(K)])

    def forward(self, x, A):
        batch_size, T, V, F = x.shape
        outputs = []
        for t in range(T):
            x_t = x[:, t, :, :]  # (batch_size, V, F)
            out = torch.zeros(batch_size, V, self.weights[0].shape[1], device=x.device)
            for k in range(self.K):
                T_k = torch.matrix_power(A, k)
                out += torch.matmul(T_k, torch.matmul(x_t, self.weights[k]))
            outputs.append(out.unsqueeze(1))
        return torch.cat(outputs, dim=1)


class TemporalConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size):
        super(TemporalConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, (kernel_size, 1), padding=(kernel_size // 2, 0))

    def forward(self, x):
        return F.relu(self.conv(x))


class STGCN_Block(nn.Module):
    def __init__(self, in_channels, num_cheb_filters, num_time_filters, K):
        super(STGCN_Block, self).__init__()
        self.temporal_att = TemporalAttention(num_vertices=in_channels, num_features=num_cheb_filters)
        self.spatial_att = SpatialAttention(num_timesteps=num_time_filters, num_features=num_cheb_filters)
        self.graph_learn = GraphLearn(num_features=num_cheb_filters, alpha=0.1)
        self.cheb_conv = ChebConv(in_channels, num_cheb_filters, K)
        self.temporal_conv = TemporalConv(num_cheb_filters, num_time_filters, kernel_size=3)

    def forward(self, x):
        T_att = self.temporal_att(x)
        S_att = self.spatial_att(x)
        G = self.graph_learn(x)
        cheb_out = self.cheb_conv(x, G * S_att)
        temporal_out = self.temporal_conv(cheb_out)
        return temporal_out


class STGCN(nn.Module):
    def __init__(self, in_channels, num_blocks, num_cheb_filters, num_time_filters, K, num_classes):
        super(STGCN, self).__init__()
        self.blocks = nn.ModuleList([
            STGCN_Block(in_channels if i == 0 else num_time_filters, num_cheb_filters, num_time_filters, K)
            for i in range(num_blocks)
        ])
        self.fc = nn.Linear(num_time_filters, num_classes)

    def forward(self, x):
        if len(x.shape) != 4:
            x = torch.unsqueeze(x, 1)
        for block in self.blocks:
            x = block(x)
        x = x.mean(dim=1)  # Global average pooling
        x = self.fc(x)
        return x


# Example usage

if __name__ == "__main__":
    batch_size = 64
    T, V, F = 22, 64, 1024  # 时间步长、顶点数量、特征维度
    dummy_input = torch.randn(batch_size, T, V, F).cuda()
    net = STGCN(
        in_channels=F,  # 每个顶点的特征维度
        num_blocks=2,   # STGCN Block 堆叠层数
        num_cheb_filters=32,  # Chebyshev 图卷积过滤器数
        num_time_filters=64,  # 时间卷积过滤器数
        K=3,            # Chebyshev 多项式阶数
        num_classes=2).cuda()

    # 调试输入
    print(f"Input shape: {dummy_input.shape}")
    output = net(dummy_input)
    print("Output shape:", output.shape)

