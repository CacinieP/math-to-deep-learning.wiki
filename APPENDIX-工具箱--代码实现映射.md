> [在线阅读版](https://caciniep.github.io/math-to-deep-learning/) · [源仓库](https://github.com/CacinieP/math-to-deep-learning) · [Wiki 首页](https://github.com/CacinieP/math-to-deep-learning/wiki/Home)

<a name="section-b583002a76756a37b5ea"></a>

# 代码实现映射

> 数学概念 → PyTorch API 对照表。看到公式不知道怎么实现？查这张表。

<a name="section-eec73272385889aff367"></a>

## 基础运算

| 数学概念 | PyTorch API | 示例 |
|---------|-------------|------|
| 矩阵乘法 $`A B`$ | `A @ B` 或 `torch.matmul(A, B)` | `h = x @ W` |
| 逐元素乘 $`\odot`$ | `*` 或 `torch.mul` | `mask * x` |
| 转置 $`A^\top`$ | `A.T` 或 `A.transpose(-1,-2)` | `Q @ K.T` |
| 内积 $`\mathbf{x}^\top\mathbf{y}`$ | `x @ y` 或 `torch.dot` | `torch.dot(x, y)` |
| 范数 $`\Vert{}\mathbf{x}\Vert{}`$ | `x.norm()` 或 `torch.norm` | `x.norm(dim=-1)` |
| 求和 $`\sum`$ | `x.sum()` | `x.sum(dim=1)` |
| 指数 $`e^x`$ | `torch.exp` 或 `x.exp()` | `torch.exp(logits)` |
| 对数 | `torch.log` | `probs.log()` |

<a name="section-f830684c231eea3e841d"></a>

## 线性代数

| 数学概念 | API | 出处 |
|---------|-----|------|
| 线性层 $`W\mathbf{x}+\mathbf{b}`$ | `nn.Linear(in, out)` | [01-神经网络基础](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--01-%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C%E5%9F%BA%E7%A1%80) |
| 特征值分解 | 对称/Hermitian 用 `torch.linalg.eigh`，一般方阵用 `eig` | [01-特征值分解→PCA](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFA-%E7%9F%A9%E9%98%B5%E5%88%86%E8%A7%A3--01-%E7%89%B9%E5%BE%81%E5%80%BC%E5%88%86%E8%A7%A3%E2%86%92PCA%E2%86%92%E8%87%AA%E7%BC%96%E7%A0%81%E5%99%A8) |
| SVD | `torch.linalg.svd` | 同上 |
| 奇异值 | `torch.linalg.svdvals` | [05-Transformer谱分析](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-04-%E4%BB%8E%E7%90%86%E8%AE%BA%E5%88%B0%E5%B7%A5%E7%A8%8B--05-Transformer%E7%9A%84%E8%B0%B1%E5%88%86%E6%9E%90) |
| 解线性方程 $`A\mathbf{x}=\mathbf{b}`$ | `torch.linalg.solve` | — |
| 逆 $`A^{-1}`$ | `torch.linalg.inv` | — |

<a name="section-95e489aaea4ebeb57498"></a>

## 激活函数

| 数学 | API | 出处 |
|------|-----|------|
| $`\text{ReLU}(x)=\max(0,x)`$ | `F.relu` / `nn.ReLU` | [01-神经网络基础](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--01-%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C%E5%9F%BA%E7%A1%80) |
| $`\sigma(x)=1/(1+e^{-x})`$ | `torch.sigmoid` | 同上 |
| $`\tanh(x)`$ | `torch.tanh` | 同上 |
| $`\text{GELU}`$ | `F.gelu` | Transformer 常用 |
| $`\text{LeakyReLU}`$ | `F.leaky_relu` | 缓解死亡 ReLU |
| softmax $`\frac{e^{z_i}}{\sum e^{z_k}}`$ | `F.softmax(x, dim)` | [04-注意力](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-04-%E4%BB%8E%E7%90%86%E8%AE%BA%E5%88%B0%E5%B7%A5%E7%A8%8B--04-%E6%B3%A8%E6%84%8F%E5%8A%9B%E6%9C%BA%E5%88%B6%E7%9A%84%E7%BA%BF%E6%80%A7%E4%BB%A3%E6%95%B0%E6%9C%AC%E8%B4%A8) |
| log-softmax | `F.log_softmax` | 数值稳定 | 

<a name="section-9a6c5c9ea0b60333ba07"></a>

## 损失函数

| 数学 | API | 出处 |
|------|-----|------|
| MSE | `nn.MSELoss()` / `F.mse_loss` | [05-损失函数](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--05-%E6%8D%9F%E5%A4%B1%E5%87%BD%E6%95%B0) |
| 交叉熵(多类) | `F.cross_entropy(logits, y)` | 同上 |
| 二元交叉熵 | `F.binary_cross_entropy_with_logits` | 同上 |
| L1 / MAE | `nn.L1Loss()` / `F.l1_loss` | 同上 |
| $`D_{\mathrm{KL}}(p\Vert{}q)`$（batch 平均） | `F.kl_div(log_q, p, reduction="batchmean")`；默认 `mean` 还除类别数 | [02-KL散度](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFE-%E4%BF%A1%E6%81%AF%E8%AE%BA--02-KL%E6%95%A3%E5%BA%A6%E2%86%92%E4%BF%A1%E6%81%AF%E7%93%B6%E9%A2%88) |
| 三元组(对比) | `nn.TripletMarginLoss` | — |

<a name="section-3e249b97990c92036048"></a>

## 优化器

| 数学 | API | 出处 |
|------|-----|------|
| SGD | `torch.optim.SGD(params, lr)` | [03-优化算法](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--03-%E4%BC%98%E5%8C%96%E7%AE%97%E6%B3%95) |
| SGD + Momentum | `optim.SGD(params, lr, momentum=0.9)` | 同上 |
| Adam | `optim.Adam(params, lr=1e-3)` | 同上 |
| AdamW(带权重衰减) | `optim.AdamW(params, lr, weight_decay)` | 同上 |
| 学习率调度 | `optim.lr_scheduler.CosineAnnealingLR` | 同上 |
| 梯度裁剪 | `nn.utils.clip_grad_norm_(params, max_norm)` | [01-数值稳定性](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-04-%E4%BB%8E%E7%90%86%E8%AE%BA%E5%88%B0%E5%B7%A5%E7%A8%8B--01-%E6%95%B0%E5%80%BC%E7%A8%B3%E5%AE%9A%E6%80%A7) |

<a name="section-1c38872ca00c35f11b5f"></a>

## 归一化

| 数学 | API | 出处 |
|------|-----|------|
| BatchNorm | `nn.BatchNorm1d/2d/3d` | [03-BatchNorm](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-04-%E4%BB%8E%E7%90%86%E8%AE%BA%E5%88%B0%E5%B7%A5%E7%A8%8B--03-BatchNorm%E7%9A%84%E7%BB%9F%E8%AE%A1%E8%A7%86%E8%A7%92) |
| LayerNorm | `nn.LayerNorm(dim)` | 同上 |
| GroupNorm | `nn.GroupNorm` | 同上 |
| 谱归一化 | `nn.utils.spectral_norm(layer)` | [05-Transformer谱分析](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-04-%E4%BB%8E%E7%90%86%E8%AE%BA%E5%88%B0%E5%B7%A5%E7%A8%8B--05-Transformer%E7%9A%84%E8%B0%B1%E5%88%86%E6%9E%90) |
| 正交初始化 | `nn.init.orthogonal_(W)` | [03-正交基→残差](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFD-%E5%87%BD%E6%95%B0%E9%80%BC%E8%BF%91--03-%E6%AD%A3%E4%BA%A4%E5%9F%BA%E2%86%92%E6%AE%8B%E5%B7%AE%E4%B8%8E%E5%8F%98%E6%8D%A2) |

<a name="section-b28111c4757820e9783e"></a>

## 正则化

| 数学 | API | 出处 |
|------|-----|------|
| 权重衰减(解耦) | `optim.AdamW(params, weight_decay=λ)`——Adam 的 weight_decay 是耦合 L2，与 AdamW 解耦不同 | [04-正则化](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--04-%E6%AD%A3%E5%88%99%E5%8C%96) |
| Dropout | `nn.Dropout(p)` | 同上 |
| 手动 L1 | `sum(p.abs().sum() for p in params)` | 同上 |

<a name="section-4da46a34d1b49cd4cd9e"></a>

## 卷积与注意力

| 数学 | API | 出处 |
|------|-----|------|
| CNN 卷积（实际计算互相关，不反转核） | `nn.Conv1d/2d` | — |
| 注意力(手写) | `F.softmax(Q@K.transpose(-2,-1)/d**0.5, dim=-1)@V` | [04-注意力机制](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-04-%E4%BB%8E%E7%90%86%E8%AE%BA%E5%88%B0%E5%B7%A5%E7%A8%8B--04-%E6%B3%A8%E6%84%8F%E5%8A%9B%E6%9C%BA%E5%88%B6%E7%9A%84%E7%BA%BF%E6%80%A7%E4%BB%A3%E6%95%B0%E6%9C%AC%E8%B4%A8) |
| 多头注意力 | `nn.MultiheadAttention` | 同上 |
| Transformer 层 | `nn.TransformerEncoderLayer` | — |
| 位置编码 | `sin/cos` 或可学 | [02-Fourier→注意力](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFD-%E5%87%BD%E6%95%B0%E9%80%BC%E8%BF%91--02-Fourier%E5%88%86%E6%9E%90%E2%86%92%E6%B3%A8%E6%84%8F%E5%8A%9B%E6%9C%BA%E5%88%B6) |

<a name="section-66936bf0be4fe8849b56"></a>

## 概率与采样

| 数学 | API | 出处 |
|------|-----|------|
| 标准正态采样 | `torch.randn(shape)` | [02-概率论](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-01-%E6%95%B0%E5%AD%A6%E5%9F%BA%E7%A1%80%E5%9B%9E%E9%A1%BE--02-%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E7%BB%9F%E8%AE%A1%EF%BC%88%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E8%A7%86%E8%A7%92%EF%BC%89) |
| 均匀采样 | `torch.rand(shape)` | 同上 |
| 伯努利采样 | `torch.bernoulli(probs)` | 同上 |
| 独立类别采样 | `torch.multinomial(probs, n, replacement=True)`；默认不放回 | 同上 |
| Gumbel-softmax | `F.gumbel_softmax` | 连续可微松弛；`hard=True` 用有偏直通梯度 |
| 重参数化(VAE) | `μ + σ*randn_like(μ)` | [01-Bayes](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFB-%E6%A6%82%E7%8E%87%E6%A8%A1%E5%9E%8B--01-Bayes%E5%AE%9A%E7%90%86%E2%86%92%E8%B4%9D%E5%8F%B6%E6%96%AF%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C) |

<a name="section-a29edf5dcb61182759d8"></a>

## 自动微分

| 操作 | API | 出处 |
|------|-----|------|
| 标记需要梯度 | `requires_grad=True` | [02-反向传播](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--02-%E5%8F%8D%E5%90%91%E4%BC%A0%E6%92%AD) |
| 反向传播 | `loss.backward()` | 同上 |
| 取梯度 | `param.grad` | 同上 |
| 不追踪梯度 | `with torch.no_grad():` | 同上 |
| detach | `x.detach()` | 切断计算图 |
| 向量–雅可比积 VJP | `torch.autograd.grad(..., grad_outputs=v)` | 反向模式 |
| 雅可比–向量积 JVP | `torch.func.jvp` | 前向模式 |

<a name="section-3d1f66800a0bad86ec8b"></a>

## 分布式与混合精度

| 操作 | API |
|------|-----|
| 混合精度前向 | `with torch.amp.autocast('cuda'):`（PyTorch 2.4+ 新 API，替代弃用的 `torch.cuda.amp.autocast`） |
| 梯度缩放 | `torch.amp.GradScaler('cuda')`（PyTorch 2.4+ 新 API，替代弃用的 `torch.cuda.amp.GradScaler`） |
| 数据并行 | `nn.DataParallel` / `DistributedDataParallel` |
| 模型保存 | `torch.save(state_dict, path)` |

━━━━━━━━━━━━━━
