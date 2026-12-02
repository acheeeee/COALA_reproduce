"""官方 COALA 的音訊前端：CNN connector → ConvBranchformer adapter → BPE CTC + CTC-gate。

移植自 github.com/Guo0911/COALA（commit 7b2e008，MIT License, Copyright (c) 2026 Jhih-Rong Guo）：
  recipes/models/modules/connector.py   CNNConnector
  recipes/models/modules/adapter.py     ConvBranchformerBlock / ConvBranchformerAudioEncoder
  recipes/models/modules/ctc.py         CTC_Module / CTC_Gate_Module
  recipes/models/modules/utils.py       MLP / LLaMaMLP / Attention
層的結構、預設維度（connector k=4、adapter 4 heads × 2 層、gate 128 維）都和官方相同，
只把 4 個檔案合成一個，並在 OfficialFrontend 裡把三段接起來。

和我們原本的 stack 設計差在哪：
  原本  stack ×2 + Linear → CTCHead(29 字元) → ctc_compress 只留非 blank 的 frame 給 LM
  官方  CNN(stride 4) + 2 層 ConvBranchformer → CTC(LM 的 49152 BPE，blank = <|im_end|>)
        → CTC-gate 依 CTC 預測加權，**全部 frame 都給 LM**（不丟任何聲音）
        Stage 1 loss = CE + 0.5 × (CTC + CTC-gate)
"""

import torch
from torch import nn


# ── utils.py ──────────────────────────────────────────────────────────────
class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim=None, output_dim=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        output_dim = output_dim or input_dim
        hidden_dim = hidden_dim or input_dim
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_dim, output_dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.fc1(x)))
        return self.drop(self.fc2(x))


class LLaMaMLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, act_layer=nn.SiLU):
        super().__init__()
        self.gate_proj = nn.Linear(input_dim, hidden_dim)
        self.up_proj = nn.Linear(input_dim, hidden_dim)
        self.down_proj = nn.Linear(hidden_dim, input_dim)
        self.act = act_layer()

    def forward(self, x):
        return self.down_proj(self.act(self.gate_proj(x)) * self.up_proj(x))


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=False, qk_scale=None, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = qk_scale or head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        return self.proj_drop(self.proj(x))


# ── connector.py ──────────────────────────────────────────────────────────
class CNNConnector(nn.Module):
    """(B, 1500, 1280) → (B, 374, 576)：第 2 層 stride k=4，padding 0 → floor((1500-5)/4)+1 = 374。"""

    def __init__(self, in_channels=1280, out_channels=576, k=4):
        super().__init__()
        self.layer = nn.Sequential(
            nn.ReLU(),
            nn.Conv1d(in_channels, out_channels // 2, kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.Conv1d(out_channels // 2, out_channels, kernel_size=5, stride=k, padding=0),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=5, stride=1, padding=2),
        )

    def forward(self, x):
        return self.layer(x.transpose(1, 2)).transpose(1, 2)


# ── adapter.py ────────────────────────────────────────────────────────────
class ConvBranchformerBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, qk_scale=None, drop=0.,
                 attn_drop=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.size = dim
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias, qk_scale=qk_scale,
                              attn_drop=attn_drop, proj_drop=drop)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = MLP(input_dim=dim, hidden_dim=mlp_hidden_dim, act_layer=act_layer, drop=drop)

        self.conv1d = nn.Conv1d(dim, dim * 2, kernel_size=1)
        self.glu_act = nn.GLU()
        self.cnn_norm1 = norm_layer(dim)
        self.cnn_norm2 = norm_layer(dim)
        self.dep_cnn1 = nn.Conv1d(dim, dim, kernel_size=3, groups=dim, padding=1)   # depth-wise
        self.dep_cnn2 = nn.Conv1d(dim, dim, kernel_size=1)
        self.conv1d_2 = nn.Conv1d(dim, dim, kernel_size=1)
        self.cnn_drop = nn.Dropout(0.2)
        self.dropout = nn.Dropout(0.2)

        self.pooling_proj1 = nn.Linear(dim, 1)     # 兩個分支各自做 attention pooling
        self.pooling_proj2 = nn.Linear(dim, 1)
        self.weight_proj1 = nn.Linear(dim, 1)      # 算兩個分支的合併權重
        self.weight_proj2 = nn.Linear(dim, 1)
        self.merge_proj = nn.Linear(dim, dim)      # 官方有定義但 forward 沒用到；保留讓參數名一致
        self.mlp2 = MLP(input_dim=dim, hidden_dim=mlp_hidden_dim, act_layer=act_layer, drop=drop)

    def forward(self, x):
        # attention 分支
        x_att = x + self.attn(self.norm1(x))
        x_att = x_att + self.mlp(self.norm2(x_att))

        # 卷積分支
        x_cnn = self.glu_act(self.conv1d(self.cnn_norm1(x).transpose(1, 2)).transpose(1, 2))
        x_cnn = self.dep_cnn2(self.dep_cnn1(x_cnn.transpose(1, 2))).transpose(1, 2)
        x_cnn = torch.relu(self.cnn_norm2(x_cnn))
        x_cnn = x + self.cnn_drop(self.conv1d_2(x_cnn.transpose(1, 2)).transpose(1, 2))

        # 兩個分支各自 pooling → 算權重 → softmax 合併
        s1 = torch.softmax(self.pooling_proj1(x_att).transpose(1, 2) / self.size ** 0.5, dim=-1)
        w1 = self.weight_proj1(torch.matmul(s1, x_att).squeeze(1))
        s2 = torch.softmax(self.pooling_proj2(x_cnn).transpose(1, 2) / self.size ** 0.5, dim=-1)
        w2 = self.weight_proj2(torch.matmul(s2, x_cnn).squeeze(1))
        w = torch.softmax(torch.cat([w1, w2], dim=-1), dim=-1).unsqueeze(-1).unsqueeze(-1)
        return x + self.dropout(self.mlp2(w[:, 0] * x_att + w[:, 1] * x_cnn))


class ConvBranchformerAudioEncoder(nn.Module):
    def __init__(self, input_dim=576, output_dim=576, num_heads=4, depth=2):
        super().__init__()
        self.proj = MLP(input_dim=input_dim, hidden_dim=output_dim, output_dim=output_dim,
                        act_layer=nn.GELU, drop=0.1)
        self.encoder = nn.ModuleList([ConvBranchformerBlock(dim=output_dim, num_heads=num_heads)
                                      for _ in range(depth)])

    def forward(self, x):
        x = self.proj(x)
        for block in self.encoder:
            x = block(x)
        return x


# ── ctc.py ────────────────────────────────────────────────────────────────
class CTCGate(nn.Module):
    """用 CTC 的預測替每個 frame 加權（不是丟掉），輸出給 LM 的音訊向量 + 第二組 CTC logits。"""

    def __init__(self, hidden_dim, output_dim, vocab_size):
        super().__init__()
        self.linear = nn.Linear(vocab_size, hidden_dim)
        self.conv1d = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, groups=hidden_dim, padding=1),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1),
        )
        self.mlp_concated = MLP(input_dim=output_dim + hidden_dim, output_dim=output_dim)
        self.linear_residual = nn.Linear(output_dim, output_dim)
        self.mlp = LLaMaMLP(output_dim, output_dim * 4)
        self.act = nn.SiLU()
        self.project = nn.Linear(output_dim, vocab_size)

    def forward(self, x, ctc_logits):
        g = self.linear(ctc_logits)                                   # (B, T, H)
        g = self.conv1d(g.transpose(1, 2)).transpose(1, 2)            # (B, T, H)
        x_cat = self.mlp_concated(torch.cat([x, g], dim=-1))          # (B, T, D)
        x = self.act(x_cat) * x + self.linear_residual(x)             # 加權 + 殘差
        x = self.mlp(x)
        return x, self.project(x)                                     # (B, T, D), (B, T, V)


# ── 接起來 ────────────────────────────────────────────────────────────────
class OfficialFrontend(nn.Module):
    """Whisper encoder 輸出 (B, 1500, 1280) → audio (B, 374, 576)、ctc_logits、gate_logits (B, 374, V)。"""

    def __init__(self, vocab_size, d_in=1280, d=576, k=4, gate_dim=128, num_heads=4, depth=2):
        super().__init__()
        self.connector = CNNConnector(d_in, d, k)
        self.adapter = ConvBranchformerAudioEncoder(d, d, num_heads=num_heads, depth=depth)
        self.ctc = nn.Linear(d, vocab_size)
        self.ctc_gate = CTCGate(gate_dim, d, vocab_size)

    def forward(self, x):
        h = self.adapter(self.connector(x))
        ctc_logits = self.ctc(h)
        audio, gate_logits = self.ctc_gate(h, ctc_logits)
        return audio, ctc_logits, gate_logits


def main():
    """不需要下載任何模型：用隨機輸入檢查 shape、參數量、BPE CTC loss 和梯度。"""
    from modules import compute_ctc_loss

    torch.manual_seed(0)
    V = 49152
    fe = OfficialFrontend(vocab_size=V)
    n = sum(p.numel() for p in fe.parameters())
    print(f"參數量 {n:,}（connector {sum(p.numel() for p in fe.connector.parameters()):,}、"
          f"adapter {sum(p.numel() for p in fe.adapter.parameters()):,}、"
          f"ctc {sum(p.numel() for p in fe.ctc.parameters()):,}、"
          f"ctc_gate {sum(p.numel() for p in fe.ctc_gate.parameters()):,}）")

    x = torch.randn(2, 1500, 1280)
    audio, ctc_logits, gate_logits = fe(x)
    print(f"audio {tuple(audio.shape)}  ctc {tuple(ctc_logits.shape)}  gate {tuple(gate_logits.shape)}"
          f"  （預期 (2, 374, 576) / (2, 374, {V})）")

    tgt = torch.randint(3, V, (2, 60))
    tlen = torch.tensor([60, 45])
    loss = compute_ctc_loss(ctc_logits, tgt, tlen, blank_id=2) + compute_ctc_loss(gate_logits, tgt, tlen, blank_id=2)
    loss.backward()
    n_grad = sum(1 for p in fe.parameters() if p.grad is not None)
    n_all = sum(1 for _ in fe.parameters())
    unused = [nm for nm, p in fe.named_parameters() if p.grad is None]
    print(f"CTC loss {loss.item():.2f}；有梯度的張量 {n_grad}/{n_all}（沒梯度的只該是 merge_proj：{unused}）")


if __name__ == "__main__":
    main()
