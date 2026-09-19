> [在线阅读版](https://caciniep.github.io/math-to-deep-learning/) · [源仓库](https://github.com/CacinieP/math-to-deep-learning) · [Wiki 首页](https://github.com/CacinieP/math-to-deep-learning/wiki/Home)

<a name="section-8291d78d5a4c6af43b6a"></a>

# 熵 → 交叉熵损失

> 熵 $`H`$ 度量"一个分布有多不确定"，交叉熵 $`H(p,q)`$ 度量"用 $`q`$ 编码来自 $`p`$ 的数据平均要多少比特"。当 $`p`$ 是真实标签、$`q`$ 是模型预测时，最小化交叉熵就是逼模型预测逼近真实分布——这就是分类任务用交叉熵损失的全部数学。

**难度**：[标准]（需要概率分布 + 对数 + 一点编码直觉）

本文自然对数的单位为 nat；以 2 为底时才用 bit，代码采用自然对数。

<a name="section-c3bc339988894c53b1f3"></a>

## 一、纯数学版：熵与极大熵原理

<a name="section-1c4a05f2c494cca76bc5"></a>

### 1.1 Shannon 熵（信息论视角）

分布 $`p`$ 的 Shannon 熵：



```math
H(p) = -\sum_x p(x) \log p(x) = \mathbb{E}_{x \sim p}\!\left[\log \frac{1}{p(x)}\right]
```



**信息论解读**：$`\log \frac{1}{p(x)}`$ 是事件 $`x`$ 的**自信息**（小概率事件信息量大）。熵是自信息的期望——**平均不确定性**。

**例子**：
- 公平硬币 $`p=(1/2, 1/2)`$：$`H = 1`$ bit
- 偏置硬币 $`p=(0.99, 0.01)`$：$`H \approx 0.08`$ bit（几乎确定）
- 均匀分布 $`p=(1/n, \ldots, 1/n)`$：$`H = \log n`$（最大熵）

> 📖 概率与期望：[数字特征详解](https://github.com/CacinieP/Mathematics-Universe/wiki/05-%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1--04-%E6%95%B0%E5%AD%97%E7%89%B9%E5%BE%81--%E6%95%B0%E5%AD%97%E7%89%B9%E5%BE%81%E8%AF%A6%E8%A7%A3)

<a name="section-ea72fdf619945f4d4277"></a>

### 1.2 微分熵（连续情形）

对连续随机变量有密度 $`p(x)`$：



```math
h(p) = -\int p(x)\log p(x)\,dx
```



**注意**：微分熵可为负（不像离散熵恒非负），且对坐标变换敏感。KL 是交叉熵减去自身熵（不是任意两个微分熵相减），在适当可逆变换下保持不变。

<a name="section-5775d6db61e32f7274f8"></a>

### 1.3 极大熵原理

在已知约束（如均值、方差）下，**熵最大的分布**是最少先验假设的选择：

| 约束 | 极大熵分布 |
|------|-----------|
| 支集 $`[a,b]`$ | 均匀分布 |
| 均值 $`\mu`$，支集 $`\mathbb{R}_+`$ | 指数分布 |
| 均值 $`\mu`$，方差 $`\sigma^2`$ | **正态分布** |

**这解释了为什么正态分布 ubiquitous**——它是"只知道均值方差"时最诚实的假设。

> 📖 正态分布：[随机变量及其分布详解](https://github.com/CacinieP/Mathematics-Universe/wiki/05-%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1--02-%E9%9A%8F%E6%9C%BA%E5%8F%98%E9%87%8F%E5%8F%8A%E5%85%B6%E5%88%86%E5%B8%83--%E9%9A%8F%E6%9C%BA%E5%8F%98%E9%87%8F%E5%8F%8A%E5%85%B6%E5%88%86%E5%B8%83%E8%AF%A6%E8%A7%A3)

---

<a name="section-9950472539d614f73efc"></a>

## 二、交叉熵与 KL 散度

<a name="section-d15cc3883def20322471"></a>

### 2.1 交叉熵的定义

用分布 $`q`$ 编码来自 $`p`$ 的数据，其理想平均信息代价（本文单位 nat）为：



```math
H(p, q) = -\sum_x p(x) \log q(x) = \mathbb{E}_{x \sim p}\!\left[\log \frac{1}{q(x)}\right]
```



**关键不等式**：$`H(p, q) \geq H(p)`$，等号当 $`p = q`$。

<a name="section-1c07eb7624a87a969e8c"></a>

### 2.2 KL 散度：交叉熵超出熵的部分



```math
D_{\text{KL}}(p \| q) = H(p, q) - H(p) = \sum_x p(x) \log \frac{p(x)}{q(x)} \geq 0
```



**重要关系**：



```math
\boxed{H(p, q) = H(p) + D_{\text{KL}}(p \| q)}
```



<a name="section-206eac9b828e94fc49b1"></a>

### 2.3 为什么分类用交叉熵

监督分类里：
- $`p`$ = 真实标签的 one-hot 分布（$`p(y)=1`$，其余 0）
- $`q`$ = 模型预测的 softmax 分布

训练目标：让 $`q`$ 接近 $`p`$。最小化 $`D_{\text{KL}}(p \Vert{} q)`$ 即可。但 $`H(p) = 0`$（one-hot 确定分布，熵为 0），所以：



```math
D_{\text{KL}}(p \| q) = H(p, q) - \underbrace{H(p)}_{0} = H(p, q)
```



**最小化 KL = 最小化交叉熵**。这就是交叉熵损失的理论根据。

展开 one-hot 情形：



```math
H(p, q) = -\sum_c p_c \log q_c = -\log q_y
```



其中 $`y`$ 是真实类。这就是**负对数似然（NLL）**。

---

<a name="section-05e8caaaf9dbe14559f2"></a>

## 三、从熵到 softmax：为什么这个输出层

<a name="section-1bd3eedbb61b1cde187a"></a>

### 3.1 softmax 的信息论起源

给定 logits $`\mathbf z`$，熵正则目标 $`\max_{q\in\Delta}\{q^T\mathbf z+H(q)\}`$ 的解是：



```math
q_c = \frac{e^{z_c}}{\sum_k e^{z_k}}
```



若改为固定期望 logit 的极大熵约束问题，会出现由约束决定的温度乘数；温度为 1 才得到上式。

<a name="section-cc61e4bac17cdf330c63"></a>

### 3.2 交叉熵 + softmax 的优美梯度



```math
L = -\log q_y, \quad \frac{\partial L}{\partial z_c} = q_c - \mathbf{1}[c = y]
```



**梯度 = 预测误差**。错得越狠梯度越大——这就是分类任务学得快的原因。

---

<a name="section-4047e116d6961c0405d0"></a>

## 四、工程实现层：PyTorch 交叉熵

<a name="section-d969b46894d13a825a71"></a>

### 4.1 多分类（最常用）

```python
import torch
import torch.nn.functional as F

logits = torch.randn(32, 10)              # batch=32, 10 类
labels = torch.randint(0, 10, (32,))      # 真实标签
loss = F.cross_entropy(logits, labels)    # 内含 softmax + NLL, 数值稳定
```

**永远传 logits，不要传 probs**——内部用 LogSumExp 技巧保证数值稳定。

<a name="section-1e2b94fdab1109765e39"></a>

### 4.2 手写交叉熵（理解内部）

```python
import torch
import torch.nn.functional as F

def cross_entropy(logits, labels):
    log_probs = F.log_softmax(logits, dim=1)        # log q
    nll = -log_probs[range(len(labels)), labels]    # -log q_y
    return nll.mean()

# 与 F.cross_entropy 数值一致
logits = torch.randn(4, 3)
labels = torch.tensor([0, 1, 2, 1])
print(cross_entropy(logits, labels), F.cross_entropy(logits, labels))
```

<a name="section-52ee059bf8ecef87fee4"></a>

### 4.3 二分类（二元交叉熵）

```python
# 二分类: 用 sigmoid 输出 + BCE
logits = torch.randn(32)
targets = torch.randint(0, 2, (32,)).float()
loss = F.binary_cross_entropy_with_logits(logits, targets)
```

<a name="section-53ae84a7df866ad8bda0"></a>

### 4.4 带 label smoothing 的交叉熵

```python
# 把硬标签 [0,0,1,0] 软化成 [0.025, 0.025, 0.925, 0.025]
# 缓解过自信, 提升校准
logits = torch.randn(4, 4)
labels = torch.tensor([0, 1, 2, 3])
loss = F.cross_entropy(logits, labels, label_smoothing=0.1)
```

---

<a name="section-00d04e4067f4300bc013"></a>

## 五、数值稳定性：LogSumExp

直接算 $`\log\sum e^{z_k}`$ 会溢出。等价变形：



```math
\log\sum_k e^{z_k} = m + \log\sum_k e^{z_k - m}, \quad m = \max_k z_k
```



减去最大值后指数不会爆。PyTorch 的 `log_softmax` / `cross_entropy` 内部都用此技巧。

```python
# 错误写法(可能溢出)
probs = logits.exp() / logits.exp().sum()
log_probs = probs.log()

# 正确写法(数值稳定)
log_probs = F.log_softmax(logits, dim=1)
```

---

<a name="section-0577cf4e6eb65c263cc4"></a>

## 六、熵视角能解释的现象

<a name="section-937c3b6204501039ec96"></a>

### 6.1 类别不平衡：熵加权

类别加权可按类频率等设定并用验证集选择；Focal loss 用 $`(1-p_t)^\gamma`$ 降低易分样本贡献，这个因子不是 Shannon 熵。不能用 $`1/H`$ 直接处理 one-hot 标签（熵为零），也不能不经归一化就用 $`1-H`$ 当非负权重：多类熵可以大于 1。

<a name="section-a86675ebef121f5b148f"></a>

### 6.2 知识蒸馏：软标签传递类别关系

Teacher 模型输出软标签 $`q^T`$（非 one-hot，熵 $`>0`$），Student 学 $`q^T`$ 而非硬标签。**软标签的完整概率向量提供了类别之间的关系；熵只是一个不确定性标量，不能区分类别排列**（如"7 像 1"），Student 学到更丰富的结构。

<a name="section-6375ea1e0ebfffbab0cc"></a>

### 6.3 信息瓶颈：用互信息压缩

中间表示 $`\mathbf{z}`$ 应**最大化与标签的互信息** $`I(\mathbf{z}; y)`$，同时**最小化与输入的互信息** $`I(\mathbf{z}; x)`$（丢掉无关细节）。这是交叉熵损失的信息论推广。

> 📖 信息瓶颈：[02-KL散度→信息瓶颈](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFE-%E4%BF%A1%E6%81%AF%E8%AE%BA--02-KL%E6%95%A3%E5%BA%A6%E2%86%92%E4%BF%A1%E6%81%AF%E7%93%B6%E9%A2%88)

---

<a name="section-22fa13e3e537d43a3c4d"></a>

## 七、完整映射图

```
┌──────────────────────────────────────────────────────────┐
│  纯数学                                                    │
│  熵 H(p) = -Σp log p = 平均不确定性                         │
│  交叉熵 H(p,q) = -Σp log q                                 │
│  KL散度 D_KL(p‖q) = H(p,q) - H(p) ≥ 0                     │
│  [[Mathematics-Universe/05-概率论与数理统计/04-数字特征/...]] │
└──────────────────────────┬───────────────────────────────┘
                           │ p=one-hot ⇒ H(p)=0 ⇒ KL=CE
                           ▼
┌──────────────────────────────────────────────────────────┐
│  交叉熵损失                                                 │
│  分类: L = -log q_y (负对数似然)                            │
│  softmax = logit 约束下的极大熵分布                         │
│  梯度 = 预测误差 (q_c - 1[y=c])                             │
└──────────────────────────┬───────────────────────────────┘
                           │ 工程实现
                           ▼
┌──────────────────────────────────────────────────────────┐
│  PyTorch                                                   │
│  F.cross_entropy(logits, y)  ← 内含 softmax + LogSumExp    │
│  binary_cross_entropy_with_logits · label_smoothing        │
└──────────────────────────────────────────────────────────┘
```

---

<a name="section-6a4d7402754cca79b1dd"></a>

## 八、直觉总结

```
熵 H(p):     分布 p 有多不确定(公平硬币=1bit, 偏置硬币≈0)
交叉熵 H(p,q): 用 q 编码 p 的数据平均多少比特(≥H(p))
KL(p‖q):     q 比 p "多花"的比特(≥0, p=q 时为 0)

分类: p=one-hot(确定, H=0) ⇒ 最小化 KL = 最小化 CE = 最小化 NLL
      L = -log q_y, 梯度 = 预测误差, 避免额外的饱和因子
```

**交叉熵 = "你的预测分布离真实分布有多远"的比特度量。** 数学是信息论，工程是数值稳定的 softmax。

---

<a name="section-ac11d1f79a6c8d804835"></a>

## 九、延伸阅读

<a name="section-17bd88ea7176221c38e9"></a>

### 书与论文
- **Cover & Thomas**《Elements of Information Theory》——信息论圣经
- **Shannon (1948)** "A Mathematical Theory of Communication"——开山之作

<a name="section-80b848411cf301d7674f"></a>

### 关联文章
- [02-KL散度→信息瓶颈](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFE-%E4%BF%A1%E6%81%AF%E8%AE%BA--02-KL%E6%95%A3%E5%BA%A6%E2%86%92%E4%BF%A1%E6%81%AF%E7%93%B6%E9%A2%88)（KL 的深度应用）
- [03-互信息→RLHF](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFE-%E4%BF%A1%E6%81%AF%E8%AE%BA--03-%E4%BA%92%E4%BF%A1%E6%81%AF%E2%86%92RLHF)（互信息与表示学习）
- [05-损失函数](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--05-%E6%8D%9F%E5%A4%B1%E5%87%BD%E6%95%B0)（损失函数总览）

---

<a name="section-e66b0b57aab840ceec82"></a>

## 联系网络

⬆ 上游：[数字特征详解](https://github.com/CacinieP/Mathematics-Universe/wiki/05-%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1--04-%E6%95%B0%E5%AD%97%E7%89%B9%E5%BE%81--%E6%95%B0%E5%AD%97%E7%89%B9%E5%BE%81%E8%AF%A6%E8%A7%A3)（期望、熵），[随机变量及其分布详解](https://github.com/CacinieP/Mathematics-Universe/wiki/05-%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1--02-%E9%9A%8F%E6%9C%BA%E5%8F%98%E9%87%8F%E5%8F%8A%E5%85%B6%E5%88%86%E5%B8%83--%E9%9A%8F%E6%9C%BA%E5%8F%98%E9%87%8F%E5%8F%8A%E5%85%B6%E5%88%86%E5%B8%83%E8%AF%A6%E8%A7%A3)（分布）

⬇ 下游：[02-KL散度→信息瓶颈](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFE-%E4%BF%A1%E6%81%AF%E8%AE%BA--02-KL%E6%95%A3%E5%BA%A6%E2%86%92%E4%BF%A1%E6%81%AF%E7%93%B6%E9%A2%88)，[03-互信息→RLHF](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFE-%E4%BF%A1%E6%81%AF%E8%AE%BA--03-%E4%BA%92%E4%BF%A1%E6%81%AF%E2%86%92RLHF)

↔ 横联：[05-损失函数](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--05-%E6%8D%9F%E5%A4%B1%E5%87%BD%E6%95%B0)（CE 在损失家族里的位置），[02-MLE→交叉熵损失](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFB-%E6%A6%82%E7%8E%87%E6%A8%A1%E5%9E%8B--02-MLE%E2%86%92%E4%BA%A4%E5%8F%89%E7%86%B5%E6%8D%9F%E5%A4%B1)（MLE 视角）

🔗 跨域：数据压缩（Huffman、算术编码）、密码学（熵与密钥强度）、生态学（Shannon 多样性指数）

━━━━━━━━━━━━━━
