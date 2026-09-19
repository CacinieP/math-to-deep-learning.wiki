> [在线阅读版](https://caciniep.github.io/math-to-deep-learning/) · [源仓库](https://github.com/CacinieP/math-to-deep-learning) · [Wiki 首页](https://github.com/CacinieP/math-to-deep-learning/wiki/Home)

<a name="section-8d0f0a3aa05349f26cbe"></a>

# MLE → 交叉熵损失

> 分类任务用交叉熵损失不是"约定俗成"，而是最大似然估计的直接结果。如果你从 MLE 出发推导，会**必然**得到交叉熵——这就是数学的必然性。

**难度**：[标准]（需要概率论 + 了解softmax）

<a name="section-4351d0b0e878365cfaa5"></a>

## 一、纯数学版

<a name="section-93cacd9d74bb60459cd9"></a>

### 1.1 最大似然估计（MLE）

假设标签在给定输入和参数后条件独立。给定数据集 $`D = \{(x_1, y_1), \ldots, (x_n, y_n)\}`$ 和参数化模型 $`p(y\vert{}x; \theta)`$：



```math
\hat{\theta}_{\text{MLE}} = \arg\max_\theta \prod_{i=1}^n p(y_i|x_i; \theta)
```



取对数（乘积变求和，不影响极值点位置）：



```math
\hat{\theta}_{\text{MLE}} = \arg\max_\theta \sum_{i=1}^n \log p(y_i|x_i; \theta)
```



取负号（最大化 → 最小化）：



```math
\hat{\theta}_{\text{MLE}} = \arg\min_\theta \underbrace{-\sum_{i=1}^n \log p(y_i|x_i; \theta)}_{\text{负对数似然 (NLL)}}
```



> 📖 MLE 的完整推导与性质：[数理统计基础详解](https://github.com/CacinieP/Mathematics-Universe/wiki/05-%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1--06-%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E5%9F%BA%E7%A1%80--%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E5%9F%BA%E7%A1%80%E8%AF%A6%E8%A7%A3#section-9b2a1f53d312d506f0e4)

<a name="section-79f84e0ef1a35cb4f9c4"></a>

### 1.2 MLE 的核心思想

**让模型分配给"真实标签"的概率尽可能大。**

- 如果模型对真实标签的预测概率是 0.99 → $`\log(0.99) \approx -0.01`$（损失很小）
- 如果模型对真实标签的预测概率是 0.01 → $`\log(0.01) = -4.6`$（损失很大）
- 如果模型对真实标签的预测概率是 0 → $`\log(0) = -\infty`$（无穷大损失）

**MLE 等价于"惩罚模型把概率给错标签"**。

---

<a name="section-93eefa83249bee20d035"></a>

## 二、从 MLE 到交叉熵

<a name="section-2d56e864e460bf812a8d"></a>

### 2.1 分类问题的似然

对于 $`C`$ 类分类，模型输出一个概率分布（通过 softmax）：



```math
p(y=c|x; \theta) = \text{softmax}(z)_c = \frac{e^{z_c}}{\sum_{j=1}^C e^{z_j}}
```



其中 $`z = Wx + b`$ 是 logits（未归一化的分数）。

**MLE 目标**：


```math
\mathcal{L}_{\text{MLE}} = -\sum_{i=1}^n \log p(y_i|x_i; \theta)
```



<a name="section-10026d8efe437f42c5fb"></a>

### 2.2 交叉熵的定义

两个概率分布 $`p`$（真实）和 $`q`$（预测）的**交叉熵**：



```math
H(p, q) = -\sum_c p(c) \log q(c)
```



在分类问题中：
- $`p`$ 是**one-hot 编码**的真实标签（$`p_c = 1`$ 对真实类别，否则 0）
- $`q`$ 是模型的 softmax 输出



```math
H(p, q) = -\sum_{c=1}^C p_c \log q_c = -\log q_{y_{\text{true}}}
```



**这正是 MLE 的负对数似然！**

```
MLE:       -Σ log p(y_i | x_i; θ)
                    ↓
交叉熵:   -Σ_c p_c log q_c    (p = one-hot, q = softmax输出)
                    ↓
                    完全等价
```

<a name="section-1740afc6f629be73322a"></a>

### 2.3 分类损失的完整推导

```python
import torch
import torch.nn.functional as F

# Step 1: 模型输出 logits（未归一化分数）
logits = model(x)  # (batch, C)

# Step 2: softmax → 概率分布
probs = F.softmax(logits, dim=-1)  # (batch, C)

# Step 3: 取真实类别的概率
true_class_probs = probs[range(batch_size), y]  # (batch,)

# Step 4: 负对数似然 = 交叉熵
nll = -torch.log(true_class_probs)  # (batch,)

# Step 5: 取平均
loss = nll.mean()
```

**这就是 `F.cross_entropy` 在内部做的事**——而且它把 softmax + NLL 合并成了一步（数值更稳定）。

<a name="section-8f194c399e5dd7a49a51"></a>

### 2.4 为什么不用 MSE

一个常见的新手问题：**"分类问题为什么不用 MSE？"**

```
MSE:   loss = (y_pred - y_true)^2
交叉熵: loss = -log(p(y_true|x))
```

假设真实标签是类别 1，模型输出（softmax后）：
- 类别 1 概率 = 0.9
- MSE 损失（one-hot [0,1,0] vs [0.1, 0.9, 0]）= $`(0-0.1)^2 + (1-0.9)^2 + (0-0)^2 = 0.02`$
- 交叉熵损失 = $`-\log(0.9) \approx 0.105`$

模型输出：
- 类别 1 概率 = 0.99
- MSE = 0.0002
- 交叉熵 = $`-\log(0.99) \approx 0.010`$

**MSE 的损失值在"已经很确定"时平方级趋零**：
- 从 0.9 → 0.99，MSE 减少了 99%（0.02 → 0.0002），损失几乎归零
- 但从 0.9 → 0.99，交叉熵只减少了约 90%（0.105 → 0.010），损失仍保留可观的量级

**等等，这不是说 MSE 更好吗？** 不——问题在于梯度：

对单个样本，令 $`p=\mathop{\mathrm{softmax}}\nolimits(z)`$、$`t`$ 为 one-hot 标签，并定义 $`L_{\rm MSE}=\frac12\sum_c(p_c-t_c)^2`$，则

```python
# 在已有 logits/probs/y 的上下文中，按样本计算（尚未除 batch）
one_hot = F.one_hot(y, num_classes=probs.size(-1)).to(probs.dtype)
grad_ce = probs - one_hot
error = probs - one_hot
grad_mse = probs * (error - (error * probs).sum(dim=-1, keepdim=True))
```

softmax 的 Jacobian 为 $`\mathop{\mathrm{diag}}\nolimits(p)-pp^T`$，不能把各类别当独立 sigmoid。关键问题是**自信但错误**的预测：MSE 额外经过接近零的 softmax Jacobian，梯度可能很小；CE 对 logits 的梯度仍为 $`p-t`$。正确且自信时两者梯度趋零都合理。MSE 用于概率预测即 Brier score，并非数学上禁止用于分类。

---

<a name="section-e9540d5840a8210d1f30"></a>

## 三、第三次应用：信息论解释

以下自然对数以 nat 为单位，换成 $`\log_2`$ 才以 bit 为单位。$`-\log_2 p(c)`$ 是理想码长，不必为整数；单符号前缀码不一定精确达到它，块编码可渐近逼近平均熵。

<a name="section-1d0f6675f8d5de0d9cb8"></a>

### 3.1 交叉熵 = 编码一个事件所需的比特数

Shannon 信息论中，事件 $`c`$ 的自信息：


```math
I(c) = -\log p(c)
```



事件 $`c`$ 的理想信息代价为 $`-\log p(c)`$ nat。

**交叉熵** $`H(p, q) = -\sum p(c)\log q(c)`$ 的含义：
- 如果真实分布是 $`p`$，但你用 $`q`$ 来编码
- 理想平均信息代价为 $`H(p,q)`$ nat
- 当 $`q = p`$ 时，$`H(p, p) = H(p) = -\sum p(c)\log p(c)`$ = 熵（最优编码）

**在分类中的含义**：
- 真实标签的 one-hot 编码 = $`p`$（我们不知道真实概率，就用 one-hot 近似）
- 模型的 softmax 输出 = $`q`$（模型的"编码方案"）
- 交叉熵 = 用模型的编码方案来表示真实标签的"信息代价"

**当模型预测很确定但预测错误时**（$`p_c = 0.99`$，真实类是别的）：
- $`-\log(0.01) \approx 4.6`$（很大的损失）
- 意味着模型需要"很多比特"才能表达这个标签——编码效率极低

<a name="section-f32c010a1727c5e06f43"></a>

### 3.2 交叉熵 vs KL 散度



```math
D_{KL}(p \| q) = \sum_c p(c) \log \frac{p(c)}{q(c)} = H(p, q) - H(p)
```



在分类问题中，$`p`$ 是 one-hot 的固定分布，所以 $`H(p)`$ 是常数（与模型无关）。



```math
\min_\theta H(p, q_\theta) = \min_\theta \left[D_{KL}(p \| q_\theta) + H(p)\right]
```



**最小化交叉熵 = 最小化 KL 散度**（因为 $`H(p)`$ 是常数）。

**直觉**：让模型的预测分布 $`q_\theta`$ 尽可能接近真实分布 $`p`$。

<a name="section-d806d05d66d323ba99ea"></a>

### 3.3 从 BCE 到 BCEWithLogits

二分类是 $`C=2`$ 的特例。用 $`y \in \{0, 1\}`$ 表示真实标签，$`p`$ 表示模型预测的正类概率：



```math
H = -y\log p - (1-y)\log(1-p)
```



这就是**二元交叉熵（BCE）**。

但直接用 softmax/sigmoid + BCE 有**数值不稳定**的问题（$`\log(0) = -\infty`$）。

**解决方案**：把 sigmoid + BCE 合并成一个操作，直接在 logits 上计算：



```math
\text{BCEWithLogits}(z, y) = \max(z, 0) - yz + \log(1 + e^{-|z|})
```



这是一个**数值稳定**的等价形式（不先形成接近 0/1 的概率；仍计算稳定的 `log1p` 项）。

```python
# 不推荐（数值不稳定）
loss = F.binary_cross_entropy(torch.sigmoid(logits), targets)

# 推荐（数值稳定，PyTorch 内部自动合并）
loss = F.binary_cross_entropy_with_logits(logits, targets)
```

---

<a name="section-4aead330954883ca2fca"></a>

## 四、完整映射图

```
┌─────────────────────────────────────────────────────────────────┐
│  纯数学                                                          │
│  MLE: θ* = argmax Σ log p(y_i | x_i; θ)                        │
│  [[Mathematics-Universe/05-概率论与数理统计/06-数理统计基础/...]] │
└────────────────────────────┬────────────────────────────────────┘
                             │ 取对数 + 取负
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  负对数似然 (NLL)                                                │
│  L(θ) = -Σ log p(y_i | x_i; θ)                                  │
└────────────────────────────┬────────────────────────────────────┘
                             │ p(y|x) = softmax(logits)
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  交叉熵损失                                                       │
│  L = -Σ_c y_c log(p_c) = -log(softmax(z)_y_true)                │
│  F.cross_entropy(logits, targets)                                 │
└────────────────────────────┬────────────────────────────────────┘
                             │ 等价关系
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  KL 散度最小化                                                    │
│  min_θ KL(one_hot || softmax(z_θ))                               │
│  "让模型预测分布贴近真实标签分布"                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

<a name="section-a419d6bcd16b0bd8cd5e"></a>

## 五、直觉总结

**MLE → 交叉熵 的推导只有三步**：

```
1. MLE 目标: max_θ Σ log p(y_i | x_i; θ)
                         ↓
2. 分类模型: p(y=c|x) = softmax(z)_c
                         ↓
3. 展开: -Σ log softmax(z_c) where c = y_true
                         ↓
                 = CrossEntropy(logits, labels)
```

**为什么这个推导很重要**：

- 如果你是从"实践"入门的，你学到的是"分类用交叉熵"
- 如果你是从"理论"入门的，你学到的是"MLE"
- **两者是同一个公式**——这让你不再需要记忆"分类用什么损失"，而是从第一性原理推导出来

**当你有新的任务时（比如标签是分布的而不是one-hot的）**，不需要问"用什么损失"，只需要：
1. 写出似然 $`p(y\vert{}x; \theta)`$
2. 取负对数 → 这就是你的损失函数

这就是 MLE 框架的威力——**任何概率模型都能自动给出损失函数**。

---

<a name="section-dfcf3d1796a90d8c0c6d"></a>

## 六、延伸阅读

<a name="section-916a0b17530c915bab5c"></a>

### 论文
- **交叉熵与分类**：最早的信息论应用到分类
- **标签平滑**：Szegedy et al. (2016) — 用 soften 的标签（而非 one-hot）减少过拟合，本质是修改 $`p(y)`$ 使其不那么极端

<a name="section-e6f04ffbaa424001e971"></a>

### 代码
- [PyTorch `F.cross_entropy`](https://pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html) — 合并 softmax + NLL + label smoothing
- [PyTorch `F.binary_cross_entropy_with_logits`](https://pytorch.org/docs/stable/generated/torch.nn.functional.binary_cross_entropy_with_logits.html) — 二分类的数值稳定版本

<a name="section-80b848411cf301d7674f"></a>

### 关联文章
- [Bayes 定理 → 贝叶斯神经网络](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFB-%E6%A6%82%E7%8E%87%E6%A8%A1%E5%9E%8B--01-Bayes%E5%AE%9A%E7%90%86%E2%86%92%E8%B4%9D%E5%8F%B6%E6%96%AF%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C)（轴线B上一篇）
- [He 初始化](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFB-%E6%A6%82%E7%8E%87%E6%A8%A1%E5%9E%8B--03-%E6%AD%A3%E6%80%81%E5%88%86%E5%B8%83%E2%86%92Xavier-He%E5%88%9D%E5%A7%8B%E5%8C%96)（轴线B第三篇）
- [KL 散度 → VAEs](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFE-%E4%BF%A1%E6%81%AF%E8%AE%BA--02-KL%E6%95%A3%E5%BA%A6%E2%86%92%E4%BF%A1%E6%81%AF%E7%93%B6%E9%A2%88)（轴线A已覆盖）

---

<a name="section-e66b0b57aab840ceec82"></a>

## 联系网络

⬆ 上游: [数理统计基础详解](https://github.com/CacinieP/Mathematics-Universe/wiki/05-%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1--06-%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E5%9F%BA%E7%A1%80--%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1%E5%9F%BA%E7%A1%80%E8%AF%A6%E8%A7%A3)（MLE 的数学推导），[随机事件与概率详解](https://github.com/CacinieP/Mathematics-Universe/wiki/05-%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1--01-%E9%9A%8F%E6%9C%BA%E4%BA%8B%E4%BB%B6%E4%B8%8E%E6%A6%82%E7%8E%87--%E9%9A%8F%E6%9C%BA%E4%BA%8B%E4%BB%B6%E4%B8%8E%E6%A6%82%E7%8E%87%E8%AF%A6%E8%A7%A3)（Bayes 公式 → KL 散度），[04-信息论](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-01-%E6%95%B0%E5%AD%A6%E5%9F%BA%E7%A1%80%E5%9B%9E%E9%A1%BE--04-%E4%BF%A1%E6%81%AF%E8%AE%BA%EF%BC%88%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E8%A7%86%E8%A7%92%EF%BC%89)（熵与交叉熵的定义）

⬇ 下游: [He 初始化](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFB-%E6%A6%82%E7%8E%87%E6%A8%A1%E5%9E%8B--03-%E6%AD%A3%E6%80%81%E5%88%86%E5%B8%83%E2%86%92Xavier-He%E5%88%9D%E5%A7%8B%E5%8C%96)（轴线B第三篇——交叉熵 + softmax 的初始化）

↔ 横联: [01-Bayes定理→贝叶斯神经网络](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFB-%E6%A6%82%E7%8E%87%E6%A8%A1%E5%9E%8B--01-Bayes%E5%AE%9A%E7%90%86%E2%86%92%E8%B4%9D%E5%8F%B6%E6%96%AF%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C)（MLE vs 贝叶斯推断的对偶关系），[05-损失函数](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--05-%E6%8D%9F%E5%A4%B1%E5%87%BD%E6%95%B0)（PART-02中的损失函数全景）

🔗 跨域: NLP（语言建模的交叉熵），推荐系统（排序损失），强化学习（策略梯度的对数似然）

━━━━━━━━━━━━━━
