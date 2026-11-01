# 模型参数量计算详解：CNN / RNN / LSTM / Transformer

> **配套案例**：`DL26_Transformer_classification.ipynb`（IMDb 影评情感分类）
> **目标**：不看代码也能手算出参数量；看代码能说清"每一个数字从哪来"。
> **适用**：深度学习课程第 9 周（Transformer）复习与作业。

---

## 目录

- [0. 先统一三个概念](#0-先统一三个概念)
- [1. 通用规则：所有层都是"权重 + 偏置"](#1-通用规则所有层都是权重--偏置)
- [2. CNN 参数量计算](#2-cnn-参数量计算)
- [3. RNN 参数量计算](#3-rnn-参数量计算)
- [4. LSTM 参数量计算](#4-lstm-参数量计算)
- [5. Transformer 参数量计算](#5-transformer-参数量计算)
- [6. 案例一：本项目 LSTM 逐层手算](#6-案例一本项目-lstm-逐层手算)
- [7. 案例二：本项目 Transformer 逐层手算](#7-案例二本项目-transformer-逐层手算)
- [8. 三种模型横向对照与结论](#8-三种模型横向对照与结论)
- [9. 代码验证：让 PyTorch 自己报数](#9-代码验证让-pytorch-自己报数)
- [10. 常见坑与易错点](#10-常见坑与易错点)
- [11. 练习](#11-练习)

---

## 0. 先统一三个概念

| 概念 | 含义 | 注意 |
| --- | --- | --- |
| **参数量**（parameters） | 需要靠梯度学习的张量元素总数，单位"个" | 只数 `nn.Parameter`，不含 buffer |
| **buffer** | 不需要学习的张量，如 BatchNorm 的 `running_mean`、正弦位置编码 | `model.parameters()` 里**没有**它们 |
| **模型体积** | 参数量 × 每参数字节数 | fp32 是 4 B；1.56 M 参数 ≈ 6.2 MB |

**唯一公式**（所有网络都逃不出这一条）：

```
参数量 P = Σ (每一层的 weight.numel() + bias.numel())
```

`numel()` = number of elements = 张量各维长度相乘。所以只要会**写出每一层权重的 shape**，参数量就是"连乘再相加"。

**为什么偏置不能忘**：一个 `Linear(128, 2)` 是 `128×2 + 2 = 258`，不是 256。模型越大偏置占比越小，但在小模型/对比实验里，差几十个参数就会被学生问"为什么对不上"。

**单位换算**（写报告用）：

| 参数量 | 说法 | fp32 体积 |
| --- | --- | --- |
| 1,558,274 | 约 1.56 M（156 万） | ×4 B ≈ 6.23 MB |
| 1,676,034 | 约 1.68 M（168 万） | ×4 B ≈ 6.70 MB |
| 110,000,000 | 110 M（BERT-base 量级） | ≈ 440 MB |

> **一个必须先记住的结论**：**参数量 ≠ 计算量 ≠ 表达能力**。后面第 8 节会用本项目的真实数字证明这一点。

---

## 1. 通用规则：所有层都是"权重 + 偏置"

### 1.1 常用层的参数公式表

| 层 | 权重 shape | 参数量 | 备注 |
| --- | --- | --- | --- |
| `nn.Linear(in, out)` | `(out, in)` | `in×out + out` | `bias=False` 时只有 `in×out` |
| `nn.Embedding(V, d)` | `(V, d)` | `V×d` | `padding_idx` **不减少**参数（见第 10 节） |
| `nn.Conv1d(C_in, C_out, k)` | `(C_out, C_in/g, k)` | `C_out×(C_in/g)×k + C_out` | g = `groups` |
| `nn.Conv2d(C_in, C_out, k)` | `(C_out, C_in/g, k, k)` | `C_out×(C_in/g)×k² + C_out` | 非方核把 `k²` 换成 `kH×kW` |
| `nn.BatchNorm1d/2d(C)` | — | `2C` | γ、β 各 C 个；`affine=False` → 0 |
| `nn.LayerNorm(d)` | — | `2d` | γ、β 各 d 个 |
| `nn.MultiheadAttention(d, h)` | — | `4d² + 4d` | 见 5.2 节推导 |
| `nn.Dropout` / 池化 / 激活 | 无 | **0** | 只在训练时起作用，没有参数 |

### 1.2 三条"看结构就能估"的口诀

```
CNN    ：卷积核个数 × (输入通道 × 核大小 + 1)
RNN    ：H × (D_in + H + 2)
LSTM   ：4 × H × (D_in + H + 2)          ← 四个门，所以是 RNN 的 4 倍
Transformer 每层：4d² + 2·d·d_ff + d_ff + 9d
```

（H = 隐状态维度，D_in = 输入维度，d = d_model，d_ff = 前馈中间维度）

---

## 2. CNN 参数量计算

### 2.1 卷积层

一维卷积（文本用）：

```
P_conv1d = C_out × (C_in / groups) × k + C_out
             └────── 权重 ──────┘   └偏置┘
```

二维卷积（图像用）：

```
P_conv2d = C_out × (C_in / groups) × kH × kW + C_out
```

**为什么和序列长度 L 无关**：卷积核在整条序列上**滑动复用同一组权重**，这就是"参数共享"。所以输入从 100 词变成 256 词，CNN 的参数量一个都不变——变的是计算量。

### 2.2 分组卷积与深度可分离卷积

| 类型 | 参数量 | 典型用途 |
| --- | --- | --- |
| 普通卷积 `groups=1` | `C_out×C_in×k² + C_out` | 常规 |
| 分组卷积 `groups=g` | `C_out×(C_in/g)×k² + C_out` | ResNeXt |
| 深度卷积 `groups=C_in` | `C_in×k² + C_in` | MobileNet 第一步 |
| 逐点卷积 `1×1` | `C_in×C_out + C_out` | MobileNet 第二步 |
| **深度可分离**（深度+逐点） | `C_in×k² + C_in + C_in×C_out + C_out` | 约为普通卷积的 `1/C_out + 1/k²` |

### 2.3 实例：本课程 `TextCNN`（`DL26_CNN_TextCNN`）

配置：`V=10002, d=128, num_filters=100, kernel_sizes=(3,4,5), output_dim=2`

| 层 | 结构 | 计算 | 参数量 |
| --- | --- | --- | --- |
| 词嵌入 | `Embedding(10002, 128)` | 10002×128 | 1,280,256 |
| 卷积 k=3 | `Conv1d(128, 100, 3)` | 100×(128×3+1) = 100×385 | 38,500 |
| 卷积 k=4 | `Conv1d(128, 100, 4)` | 100×(128×4+1) = 100×513 | 51,300 |
| 卷积 k=5 | `Conv1d(128, 100, 5)` | 100×(128×5+1) = 100×641 | 64,100 |
| Dropout | — | 0 | 0 |
| 分类头 | `Linear(300, 2)` | 300×2+2 | 602 |
| **合计** | | | **1,434,758** |

三个可以讲的细节：

1. **`padding_idx=0` 不省参数**：`<pad>` 那一行仍然是 128 个参数，只是初始化成 0、不更新梯度。所以还是 `10002×128`。
2. **三个卷积核是"并联"不是"串联"**：各自独立，参数量直接相加。
3. **池化层是 0 参数**：`max(dim=2)` 只是取最大值，没有可学的东西。所以 CNN 的"参数大头"永远在 embedding 和全连接。

---

## 3. RNN 参数量计算

### 3.1 最朴素的 RNN

```
h_t = tanh( W_ih · x_t + b_ih + W_hh · h_{t-1} + b_hh )
```

| 参数 | shape | 数量 |
| --- | --- | --- |
| `W_ih` | `(H, D_in)` | `H×D_in` |
| `b_ih` | `(H,)` | `H` |
| `W_hh` | `(H, H)` | `H²` |
| `b_hh` | `(H,)` | `H` |

```
P_RNN(单层单向) = H×D_in + H² + 2H = H × (D_in + H + 2)
```

**关键点**：`W_hh` 在所有时间步**共享**。所以序列长度 L=100 还是 L=1000，RNN 参数量完全一样（这点和 CNN 一样，都是"参数共享"换来的）。

### 3.2 多层、双向

| 结构 | 公式 | 说明 |
| --- | --- | --- |
| L 层单向 | `H(D_in+H+2) + (L-1)·H(2H+2)` | 第 2 层起输入维度变成 H |
| 单层双向 | `2 × H(D_in+H+2)` | 正反两个方向各一套权重 |
| L 层双向 | `2H(D_in+H+2) + (L-1)·2H(3H+2)` | 第 2 层起输入是 `2H`（双向拼接） |

### 3.3 GRU（门控循环单元）

GRU 有 **3 个门**（更新门 z、重置门 r、候选状态 n）：

```
P_GRU(单层单向) = 3 × H × (D_in + H + 2)
```

对比记忆：**RNN : GRU : LSTM = 1 : 3 : 4**（都是 `H(D_in+H+2)` 的倍数）。

---

## 4. LSTM 参数量计算

### 4.1 四个门

LSTM 每个时间步算四个门（输入门 i、遗忘门 f、候选状态 g、输出门 o），**每个门都是一套"输入→隐层"+"隐层→隐层"的线性变换**：

```
i_t = σ(W_ii x_t + b_ii + W_hi h_{t-1} + b_hi)
f_t = σ(W_if x_t + b_if + W_hf h_{t-1} + b_hf)
g_t = tanh(W_ig x_t + b_ig + W_hg h_{t-1} + b_hg)
o_t = σ(W_io x_t + b_io + W_ho h_{t-1} + b_ho)
```

PyTorch 把它们**拼成一个大矩阵**（所以参数名带 `_l0`）：

| 参数名 | shape | 元素数 |
| --- | --- | --- |
| `lstm.weight_ih_l0` | `(4H, D_in)` | `4·H·D_in` |
| `lstm.weight_hh_l0` | `(4H, H)` | `4·H²` |
| `lstm.bias_ih_l0` | `(4H,)` | `4H` |
| `lstm.bias_hh_l0` | `(4H,)` | `4H` |

```
P_LSTM(单层单向) = 4H(D_in + H + 2)
```

**按门拆开看**（更直观，推荐板书用）：

```
每个门 = H×D_in + H×H + 2H = H(D_in + H + 2)
四个门 = 4 × H(D_in + H + 2)
```

### 4.2 多层与双向

| 结构 | 公式 |
| --- | --- |
| L 层单向 | `4H(D_in+H+2) + (L-1)·4H(2H+2)` |
| 单层双向 | `2 × 4H(D_in+H+2)` |
| L 层双向 | `8H(D_in+H+2) + (L-1)·8H(3H+2)` |

> **易错点**：多层 LSTM 的第 2 层输入维度是 **H**（不是 D_in），双向的第 2 层输入维度是 **2H**。这是手算对不上 `print` 结果的第一大原因。

### 4.3 变体对参数的影响

| 设置 | 影响 |
| --- | --- |
| `bias=False` | 少 `8H`（两个 bias 各 4H） |
| `proj_size>0`（投影 LSTM） | 隐状态被投影到 `proj_size`，参数变少，公式需重推 |
| `batch_first=True` | **0 影响**（只改维度顺序，不改权重） |
| `dropout=0.5` | **0 影响**（Dropout 无参数） |
| `num_layers=2` | 多一整套 `4H(2H+2)` |

---

## 5. Transformer 参数量计算

以本项目用的 **Encoder-only** 结构为例：

```
id 序列 → 词嵌入 + 位置嵌入 → [Encoder 层 × N] → 池化 → 分类头
```

逐块算。

### 5.1 词嵌入与位置嵌入

| 模块 | 计算 | 本项目（V=10002, d=128, L_max=100） |
| --- | --- | --- |
| 词嵌入 `Embedding(V, d)` | `V×d` | 10002×128 = **1,280,256** |
| 可学习位置嵌入 `Embedding(L_max, d)` | `L_max×d` | 100×128 = **12,800** |
| 正弦位置编码（原论文） | 固定公式，`register_buffer` | **0** |

> **两种位置编码的参数量差异**：可学习的是 `L_max×d`，正弦的是 0。这也是"换个位置编码写法，参数量就变了"的原因——但注意，`L_max` 只影响**位置嵌入**，不影响别的层。

### 5.2 多头自注意力（MHA）：`4d² + 4d`

多头注意力的"多头"只是把 d 维切成 h 份，**不增加参数**（因为 `h × d_k = h × (d/h) = d`）。参数全在四个投影矩阵上：

| 参数 | shape | 数量 |
| --- | --- | --- |
| `W_Q` | `(d, d)` | `d²` |
| `W_K` | `(d, d)` | `d²` |
| `W_V` | `(d, d)` | `d²` |
| `W_O`（输出投影） | `(d, d)` | `d²` |
| 三个输入投影的 bias | `(3d,)` | `3d` |
| 输出投影的 bias | `(d,)` | `d` |

```
P_MHA = 4d² + 4d
```

PyTorch 里对应：

| 参数名 | shape | 数量 |
| --- | --- | --- |
| `self_attn.in_proj_weight` | `(3d, d)` | `3d²` |
| `self_attn.in_proj_bias` | `(3d,)` | `3d` |
| `self_attn.out_proj.weight` | `(d, d)` | `d²` |
| `self_attn.out_proj.bias` | `(d,)` | `d` |

**本项目**（d=128, h=4，每头 32 维）：

```
P_MHA = 4×128² + 4×128 = 65,536 + 512 = 66,048
```

验证"多头不涨参数"：4 头各有一套 `128×32` 的 Q 投影，`4 × 128×32 = 16,384 = 128×128`，和单头一模一样。

### 5.3 前馈网络（FFN）：`2·d·d_ff + d_ff + d`

```
FFN(x) = W_2 · ReLU(W_1 x + b_1) + b_2
```

| 参数 | shape | 数量 |
| --- | --- | --- |
| `linear1.weight` | `(d_ff, d)` | `d·d_ff` |
| `linear1.bias` | `(d_ff,)` | `d_ff` |
| `linear2.weight` | `(d, d_ff)` | `d_ff·d` |
| `linear2.bias` | `(d,)` | `d` |

```
P_FFN = 2·d·d_ff + d_ff + d
```

**本项目**（d=128, d_ff=256）：`2×128×256 + 256 + 128 = 65,536 + 384 = 65,920`

> 原论文取 `d_ff = 4d`，此时 `P_FFN = 8d² + 5d`，**FFN 是注意力参数的两倍**。很多人以为 Transformer 参数都在注意力上，其实 FFN 才是大头（GPT 系列尤其明显）。

### 5.4 两个 LayerNorm：`4d`

`nn.TransformerEncoderLayer` 里有两个 LayerNorm（`norm1`、`norm2`），每个 `2d`：

```
P_LN = 2 × 2d = 4d
```

**本项目**：`4×128 = 512`

> **`norm_first=True/False`（Pre-LN / Post-LN）参数量完全相同**，只改计算顺序，不改参数。

### 5.5 单个 Encoder 层的合计

```
P_layer = (4d² + 4d) + (2·d·d_ff + d_ff + d) + 4d
        = 4d² + 2·d·d_ff + d_ff + 9d
```

**本项目**：

```
P_layer = 4×128² + 2×128×256 + 256 + 9×128
        = 65,536 + 65,536 + 256 + 1,152
        = 132,480
```

**按模块核对**：`MHA 66,048 + FFN 65,920 + LN 512 = 132,480` ✔

### 5.6 分类头

```
P_head = d×C + C      （C = 类别数）
```

**本项目**：`128×2 + 2 = 258`

### 5.7 整个模型

```
P_total = V·d  +  L_max·d  +  N × (4d² + 2·d·d_ff + d_ff + 9d)  +  (d·C + C)
          └词嵌入┘ └位置嵌入┘ └────────── Encoder × N ──────────┘  └─分类头─┘
```

**本项目**（V=10002, d=128, L_max=100, N=2, d_ff=256, C=2）：

```
1,280,256 + 12,800 + 2×132,480 + 258 = 1,558,274
```

### 5.8 补充：完整 Encoder-Decoder（原论文）的公式

如果做机器翻译那种"编码器 + 解码器"，每个**解码器层**多一个交叉注意力和一个 LayerNorm：

```
P_dec_layer = 4d² + 4d            （自注意力）
            + 4d² + 4d            （交叉注意力，K/V 来自编码器）
            + 2·d·d_ff + d_ff + d（FFN）
            + 6d                  （3 个 LayerNorm）
            = 8d² + 2·d·d_ff + d_ff + 14d
```

若 `d_ff = 4d`，则 `P_dec_layer = 16d² + 19d`，编码器层是 `12d² + 13d`。这就是论文里"每层约 12d²"这个常见估算的来历。

**输出层与权重共享**：最后的 `Linear(d, V)` 是 `d·V + V`。若与词嵌入**绑定权重**（weight tying，GPT/BERT 常用），则这部分参数**不额外增加**，直接省下 `V·d`——一个 10002×128 的嵌入就省 128 万参数。

---

## 6. 案例一：本项目 LSTM 逐层手算

### 6.1 模型定义（notebook 阶段 6.3）

```python
class SimpleLSTM(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, output_dim)
```

### 6.2 代入配置

| 超参 | 值 | 来源 |
| --- | --- | --- |
| `vocab_size` | 10,002 | `max_vocab_size=10000` + `<pad>` + `<unk>` |
| `embedding_dim` (D_in) | 128 | `CONFIG["embedding_dim"]` |
| `hidden_dim` (H) | 256 | `CONFIG["hidden_dim"]` |
| `output_dim` (C) | 2 | 二分类 |
| `num_layers` | 1 | `nn.LSTM` 默认值（**没写就是 1**） |
| `bidirectional` | False | 默认值 |
| `max_seq_len` | 100 | 与参数量**无关** |

### 6.3 逐层计算

**① 词嵌入** `Embedding(10002, 128)`

```
10002 × 128 = 1,280,256
```

**② LSTM 层**（单层单向，D_in=128, H=256）

先算"一个门"：

| 项目 | 计算 | 数量 |
| --- | --- | --- |
| 输入→隐层 `W_ih`（该门） | 256×128 | 32,768 |
| 隐层→隐层 `W_hh`（该门） | 256×256 | 65,536 |
| 两个偏置（`b_ih` + `b_hh`） | 256+256 | 512 |
| **一个门小计** | 32,768+65,536+512 | **98,816** |

四个门（i / f / g / o）：

```
4 × 98,816 = 395,264
```

用合并公式一次算完（等价）：

```
P_LSTM = 4 × H × (D_in + H + 2)
       = 4 × 256 × (128 + 256 + 2)
       = 4 × 256 × 386
       = 395,264
```

**③ 分类头** `Linear(256, 2)`

```
256 × 2 + 2 = 514
```

**④ 合计**

```
1,280,256 + 395,264 + 514 = 1,676,034
```

与 notebook 输出 `LSTM 参数量：1,676,034` **完全一致**。

### 6.4 按 PyTorch 参数名核对

| 参数名 | shape | 元素数 |
| --- | --- | --- |
| `embedding.weight` | (10002, 128) | 1,280,256 |
| `lstm.weight_ih_l0` | (1024, 128) | 131,072 |
| `lstm.weight_hh_l0` | (1024, 256) | 262,144 |
| `lstm.bias_ih_l0` | (1024,) | 1,024 |
| `lstm.bias_hh_l0` | (1024,) | 1,024 |
| `fc.weight` | (2, 256) | 512 |
| `fc.bias` | (2,) | 2 |
| **合计** | | **1,676,034** |

注意 `1024 = 4×256`——PyTorch 把四个门**竖着拼**成一个大矩阵，所以 `weight_ih_l0` 的第一维是 4H 而不是 H。看懂这一点，就不会把 LSTM 参数算成 RNN 的 1 倍。

### 6.5 占比

| 模块 | 参数量 | 占比 |
| --- | --- | --- |
| 词嵌入 | 1,280,256 | 76.39% |
| LSTM | 395,264 | 23.58% |
| 分类头 | 514 | 0.03% |
| **合计** | **1,676,034** | 100% |

**四分之三的参数在词表上，不在"循环"上**。这是小词表/小模型项目的普遍现象。

---

## 7. 案例二：本项目 Transformer 逐层手算

### 7.1 模型定义（notebook 阶段 6.1）

```python
self.embedding  = nn.Embedding(vocab_size, embedding_dim)          # 词嵌入
self.pos_encoder = nn.Embedding(max_seq_len, embedding_dim)        # 可学习位置嵌入
encoder_layers = nn.TransformerEncoderLayer(
    d_model=embedding_dim, nhead=num_heads,
    dim_feedforward=hidden_dim, dropout=0.1, activation="relu",
    batch_first=True)
self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_layers=num_layers)
self.fc = nn.Linear(embedding_dim, output_dim)                     # 分类头
```

### 7.2 代入配置

| 超参 | 值 |
| --- | --- |
| `V` = vocab_size | 10,002 |
| `d` = embedding_dim = d_model | 128 |
| `L_max` = max_seq_len | 100 |
| `h` = num_heads | 4（每头 `d_k = 128/4 = 32`） |
| `d_ff` = dim_feedforward = hidden_dim | 256 |
| `N` = num_layers | 2 |
| `C` = output_dim | 2 |

### 7.3 逐层计算

**① 词嵌入** `Embedding(10002, 128)`

```
10002 × 128 = 1,280,256
```

**② 位置嵌入** `Embedding(100, 128)`

```
100 × 128 = 12,800
```

**③ 第 1 个 Encoder 层**（共 4 个子块）

*3-1 多头自注意力*：`4d² + 4d`

| 项目 | 计算 | 数量 |
| --- | --- | --- |
| `in_proj_weight`（Q/K/V 合并） | 3×128×128 | 49,152 |
| `in_proj_bias` | 3×128 | 384 |
| `out_proj.weight` | 128×128 | 16,384 |
| `out_proj.bias` | 128 | 128 |
| **小计** | 4×128²+4×128 | **66,048** |

*3-2 前馈网络*：`2·d·d_ff + d_ff + d`

| 项目 | 计算 | 数量 |
| --- | --- | --- |
| `linear1.weight` | 256×128 | 32,768 |
| `linear1.bias` | 256 | 256 |
| `linear2.weight` | 128×256 | 32,768 |
| `linear2.bias` | 128 | 128 |
| **小计** | 2×128×256+256+128 | **65,920** |

*3-3 两个 LayerNorm*：`2 × 2d`

| 项目 | 数量 |
| --- | --- |
| `norm1.weight` + `norm1.bias` | 256 |
| `norm2.weight` + `norm2.bias` | 256 |
| **小计** | **512** |

*3-4 单层合计*

```
66,048 + 65,920 + 512 = 132,480
```

**④ 第 2 个 Encoder 层**

结构与第 1 层**完全相同**（输入输出都是 128 维）：

```
132,480 × 2 = 264,960
```

> `nn.TransformerEncoder` 本身**不增加任何参数**，它只是把同一结构的层堆起来。所以 `N` 层就是 `N × P_layer`。

**⑤ 分类头** `Linear(128, 2)`

```
128 × 2 + 2 = 258
```

**⑥ 合计**

```
1,280,256 + 12,800 + 264,960 + 258 = 1,558,274
```

与 notebook 输出 `参数量：1,558,274` **完全一致**。

### 7.4 按 PyTorch 参数名核对（第 1 层）

| 参数名 | shape | 元素数 |
| --- | --- | --- |
| `transformer_encoder.layers.0.self_attn.in_proj_weight` | (384, 128) | 49,152 |
| `transformer_encoder.layers.0.self_attn.in_proj_bias` | (384,) | 384 |
| `transformer_encoder.layers.0.self_attn.out_proj.weight` | (128, 128) | 16,384 |
| `transformer_encoder.layers.0.self_attn.out_proj.bias` | (128,) | 128 |
| `transformer_encoder.layers.0.linear1.weight` | (256, 128) | 32,768 |
| `transformer_encoder.layers.0.linear1.bias` | (256,) | 256 |
| `transformer_encoder.layers.0.linear2.weight` | (128, 256) | 32,768 |
| `transformer_encoder.layers.0.linear2.bias` | (128,) | 128 |
| `transformer_encoder.layers.0.norm1.weight` | (128,) | 128 |
| `transformer_encoder.layers.0.norm1.bias` | (128,) | 128 |
| `transformer_encoder.layers.0.norm2.weight` | (128,) | 128 |
| `transformer_encoder.layers.0.norm2.bias` | (128,) | 128 |
| **单层合计** | | **132,480** |

`in_proj_weight` 的第一维 `384 = 3×128`，正好是 Q、K、V 三块拼起来——和 LSTM 的 `1024 = 4×256` 是同一个"拼接"套路。

### 7.5 占比

| 模块 | 参数量 | 占比 |
| --- | --- | --- |
| 词嵌入 | 1,280,256 | 82.16% |
| 位置嵌入 | 12,800 | 0.82% |
| Encoder × 2 | 264,960 | 17.00% |
| 分类头 | 258 | 0.02% |
| **合计** | **1,558,274** | 100% |

### 7.6 文件体积交叉验证

```
1,558,274 × 4 B = 6,233,096 B
```

而 notebook 保存的 `transformer_model.pt` 是 **6,244,643 B**，差值 ≈ 11.5 KB——正好是 pickle / zip 的元数据开销。**参数量能反推文件大小**，这个检查在验收作业时很好用：学生交上来的 `.pt` 如果是 6.2 MB 而不是几十 MB，说明存的是 `state_dict()`，是对的。

---

## 8. 三种模型横向对照与结论

### 8.1 同一份数据、同一套超参（d=128, H=256, V=10002, C=2）

| 模型 | 词嵌入 | 主体网络 | 位置编码 | 分类头 | **合计** | fp32 体积 |
| --- | --- | --- | --- | --- | --- | --- |
| TextCNN | 1,280,256 | 153,900（3 组卷积） | — | 602 | **1,434,758** | 5.7 MB |
| LSTM | 1,280,256 | 395,264（1 层） | — | 514 | **1,676,034** | 6.7 MB |
| Transformer | 1,280,256 | 264,960（2 层） | 12,800 | 258 | **1,558,274** | 6.2 MB |

### 8.2 去掉词嵌入后，结论会"反转"

| 模型 | 非嵌入参数 | 相对 Transformer |
| --- | --- | --- |
| TextCNN | 154,502 | 0.56× |
| Transformer | 278,018 | 1.00× |
| **LSTM** | **395,778** | **1.42×** |

**LSTM 比 Transformer 多 42% 的"网络参数"**，虽然总数只多 7.6%。原因很直白：

- LSTM 每个时间步都做 `4 × (128→256 的输入投影 + 256→256 的隐层投影)`，**隐层全连接**，`H²` 项很贵（65,536/门）；
- Transformer 只有 `d²` 的投影（16,384/个），而且**层数只有 2**。

也就是说：**"Transformer 参数多"是个伪命题**。参数量由 `d`、`H`、`N`、`d_ff` 共同决定，与"架构是否新"无关。真正让大模型变大的，是 `d` 和 `N` 被推到 4096 / 96 层这种量级。

### 8.3 参数量相同 ≠ 计算量相同

以本项目（L=100）每样本前向的乘加次数（MACs）粗算：

| 模型 | 主要开销 | 量级 |
| --- | --- | --- |
| LSTM | 每步 `4H(D_in+H)`，共 L 步 | `100 × 4×256×384 ≈ 39.3 M` |
| Transformer | 每层 `4Ld² + 2L·d·d_ff`，共 N 层 | `2 × (6.55M + 6.55M) ≈ 26.2 M` |

参数差不多，计算量也差不多，**但 Transformer 的注意力是 `O(L²d)`，序列一长就爆炸**；LSTM 是 `O(L·H²)`，与序列长度线性相关。这就是"长文本用 Transformer 但要做稀疏/分块注意力"的原因。

### 8.4 一句话总结

> **参数量 = 结构决定的"容量预算"，不是"性能保证"。**
> 本项目 Transformer 1.56 M 却只拿到 76.7%，LSTM 1.68 M 拿到 81.3%——数据规模、序列长度、池化方式、超参，任何一个都比"多几十万参数"更关键。

---

## 9. 代码验证：让 PyTorch 自己报数

把下面代码贴到 notebook 末尾（或新建 cell），可以逐层打印 shape 和参数量，和手算表一一对照。

```python
def count_params(model, verbose=True):
    """逐层打印参数量，返回总数。"""
    total = 0
    for name, p in model.named_parameters():
        n = p.numel()
        total += n
        if verbose:
            print(f"{name:52s} {str(tuple(p.shape)):16s} {n:>10,}")
    if verbose:
        print("-" * 84)
        print(f"{'合计':52s} {'':16s} {total:>10,}")
        print(f"约 {total/1e6:.2f} M，fp32 约 {total*4/1024/1024:.2f} MiB")
    return total


# ---- LSTM ----
lstm_probe = SimpleLSTM(vocab_size, CONFIG["embedding_dim"],
                        CONFIG["hidden_dim"], CONFIG["output_dim"])
count_params(lstm_probe)          # 期望 1,676,034

# ---- Transformer ----
tf_probe = TransformerClassifier(
    vocab_size=vocab_size,
    embedding_dim=CONFIG["embedding_dim"],
    num_heads=CONFIG["num_heads"],
    hidden_dim=CONFIG["hidden_dim"],
    num_layers=CONFIG["num_layers"],
    output_dim=CONFIG["output_dim"],
    max_seq_len=MAX_SEQ_LEN,
)
count_params(tf_probe)            # 期望 1,558,274

# ---- 按顶层模块汇总（写报告用这个表）----
def summary_by_module(model):
    groups = {}
    for name, p in model.named_parameters():
        key = name.split(".")[0]
        groups[key] = groups.get(key, 0) + p.numel()
    total = sum(groups.values())
    for k, v in groups.items():
        print(f"{k:22s} {v:>10,}  {v/total:6.2%}")
    print(f"{'TOTAL':22s} {total:>10,}  100.00%")

summary_by_module(tf_probe)
```

**期望输出（Transformer）**：

```
embedding                               1,280,256   82.16%
pos_encoder                                12,800    0.82%
transformer_encoder                       264,960   17.00%
fc                                            258    0.02%
TOTAL                                   1,558,274  100.00%
```

> 第三方工具：`pip install torchinfo`，然后 `torchinfo.summary(model, input_size=(1, 100), dtypes=[torch.long])`，会额外给出每层输出 shape 和 FLOPs。**但作业里请先手算，再用工具核对**——顺序反了就成了"抄答案"。

---

## 10. 常见坑与易错点

| # | 坑 | 真相 |
| --- | --- | --- |
| 1 | `Embedding(padding_idx=0)` 会少参数 | **不会**。那一行仍占 `d` 个参数，只是固定为 0、不更新 |
| 2 | `max_seq_len` 变大，LSTM 参数变多 | **不会**。LSTM 与序列长度无关；只有**可学习位置嵌入** `L_max×d` 会变 |
| 3 | `num_heads` 从 4 改到 8，参数翻倍 | **不会**。`4d²+4d` 里没有 `h`；但 `d` 必须能被 `h` 整除 |
| 4 | 把 LSTM 当 RNN 算（漏乘 4） | LSTM 四个门 = RNN 的 **4 倍**；GRU 是 3 倍 |
| 5 | 多层 LSTM 第 2 层仍用 `D_in` | 第 2 层输入是 **H**（双向是 **2H**） |
| 6 | 忘了 LayerNorm 的 γ、β | 每个 LN 是 `2d`，两层 Encoder 共 `4d` |
| 7 | 忘了 bias | 小模型里 bias 能占 1% 以上，对不上账时先查它 |
| 8 | 把 Dropout / 池化 / 激活算进去 | 全是 **0 参数** |
| 9 | 用 `model.parameters()` 数 BatchNorm 的 running stats | 那是 **buffer**，不在 `parameters()` 里 |
| 10 | 参数量直接当显存 | 训练时 ≈ `16 B/参数`（权重 4 + 梯度 4 + Adam 两份动量 8），本模型 ≈ 25 MB；**激活值往往比参数更吃显存** |
| 11 | 把 `.pt` 文件大小当参数量 | 文件 = 参数量×4 + pickle/zip 头（本项目差 11.5 KB） |
| 12 | 输出层与词嵌入共享权重时重复计数 | weight tying 后 `Linear(d,V)` **不额外增加**参数 |

---

## 11. 练习

**基础题（对照第 6、7 节表格做）**

1. 把 LSTM 的 `hidden_dim` 从 256 改成 512，参数量是多少？写出每一步。
   > 参考：`4×512×(128+512+2) = 1,314,816`；总计 `1,280,256 + 1,314,816 + 1,026 = 2,596,098`（分类头 `512×2+2=1,026`）。
2. 把 Transformer 的 `hidden_dim`（`d_ff`）从 256 改成 512，参数量是多少？
   > 参考：每层 `4×128² + 2×128×512 + 512 + 9×128 = 198,272`；两层 `396,544`；总计 `1,280,256 + 12,800 + 396,544 + 258 = 1,689,858`。
3. 把 `max_seq_len` 从 100 提到 256（notebook 检查点 8 第 3 问），谁涨参数、谁不涨？
   > 参考：Transformer 的 `pos_encoder` 从 `100×128` 变 `256×128`，**+19,968**（`156×128`），总计 `1,578,242`；LSTM **完全不变**（`1,676,034`）。
4. 把 LSTM 改成 `num_layers=2`，参数量是多少？
   > 参考：第 2 层 `4×256×(256+256+2) = 526,336`；总计 `1,280,256 + 395,264 + 526,336 + 514 = 2,202,370`。

**进阶题**

5. 把 LSTM 改成双向（`bidirectional=True`，单层），参数量是多少？为什么是"正好 2 倍"？
   > 参考：`2 × 395,264 = 790,528`；总计 `2,071,298`。
6. 把 `num_heads` 从 4 改成 3（`d=128`）会怎样？先猜再运行。
   > 参考：`128 % 3 != 0`，`nn.TransformerEncoderLayer` 会抛 `AssertionError: embed_dim must be divisible by num_heads`。**参数量公式里没有 h，但结构约束里有 h。**
7. 用 `count_params()` 打印 TextCNN，验证 `1,434,758`，并解释为什么 `padding_idx=0` 没让它变小。
8. 设计一个"等参数"对照实验：让 LSTM 的参数量与 Transformer 的 1,558,274 相差不超过 1%，`hidden_dim` 该取多少？（提示：解 `4H(H+130)+514 ≈ 278,018`，得 `H≈206`；验算 `4×206×336+514 = 277,378`，差 0.23%）

**思考题**

9. 本项目中 82% 的参数在词嵌入上。若把 `max_vocab_size` 从 10000 提到 30000，Transformer 参数量变成多少？准确率会提升吗？为什么？
   > 参考：`30002×128 = 3,840,256`，总计 `4,118,274`（涨 164%）；而 OOV 只从 7.06% 降到更低，收益远小于参数代价——这正是 subword/BPE 存在的理由。
10. 参数量、计算量（FLOPs）、显存占用、推理延迟，四者之间的关系是什么？举一个"参数少但更慢"的例子。

---

## 附：公式速查卡（可打印）

```
【通用】      P = Σ (weight.numel() + bias.numel())

【Linear】    in×out + out
【Embedding】 V×d
【Conv1d】    C_out×(C_in/g)×k + C_out
【Conv2d】    C_out×(C_in/g)×kH×kW + C_out
【BN】        2C          【LN】 2d

【RNN】       H(D_in+H+2)
【GRU】       3H(D_in+H+2)
【LSTM】      4H(D_in+H+2)
【L 层 LSTM】 4H(D_in+H+2) + (L-1)·4H(2H+2)
【双向】      ×2（第 2 层起输入维度为 2H）

【MHA】       4d² + 4d
【FFN】       2·d·d_ff + d_ff + d
【Enc 层】    4d² + 2·d·d_ff + d_ff + 9d
【Dec 层】    8d² + 2·d·d_ff + d_ff + 14d
【整模型】    V·d + L_max·d + N·P_layer + (d·C + C)

【本项目 LSTM】        1,280,256 + 395,264 + 514       = 1,676,034
【本项目 Transformer】 1,280,256 + 12,800 + 264,960 + 258 = 1,558,274
【本项目 TextCNN】     1,280,256 + 153,900 + 602        = 1,434,758
```
