> [在线阅读版](https://caciniep.github.io/math-to-deep-learning/) · [源仓库](https://github.com/CacinieP/math-to-deep-learning) · [Wiki 首页](https://github.com/CacinieP/math-to-deep-learning/wiki/Home)

<a name="section-3c7628320e1862c213fb"></a>

# Weierstrass 逼近 → 通用近似定理

> 纯数学说：任何连续函数都能被多项式一致逼近（Weierstrass, 1885）。深度学习说：只要有一层隐单元足够宽的非线性网络，能逼近紧集上任何连续函数（Cybenko, 1989）。两者是同一条"函数逼近"思想在两个时代的回响——前者用多项式做基，后者用 sigmoid 做基。

**难度**：[标准]（需要连续性 + 一致收敛 + 一点泛函直觉）

<a name="section-a65488b7a75a9e0d4c72"></a>

## 一、纯数学版：Weierstrass 逼近定理

<a name="section-a8182e410692ab073015"></a>

### 1.1 定理陈述

**Weierstrass 第一逼近定理（1885）**：设 $`f \in C[a,b]`$（闭区间上连续函数）。则对任意 $`\varepsilon > 0`$，存在多项式 $`p`$ 使：



```math
\|f - p\|_\infty = \sup_{x \in [a,b]} |f(x) - p(x)| < \varepsilon
```



**含义**：多项式在连续函数空间中**稠密**。再"难看"的连续函数，都能被多项式一致逼近到任意精度。

> 📖 连续函数空间：[极限与连续详解](https://github.com/CacinieP/Mathematics-Universe/wiki/03-%E9%AB%98%E7%AD%89%E6%95%B0%E5%AD%A6--01-%E6%9E%81%E9%99%90%E4%B8%8E%E8%BF%9E%E7%BB%AD--%E6%9E%81%E9%99%90%E4%B8%8E%E8%BF%9E%E7%BB%AD%E8%AF%A6%E8%A7%A3)

<a name="section-7e5e02f17bf017947797"></a>

### 1.2 Bernstein 多项式构造性证明

对 $`f \in C[0,1]`$，定义 Bernstein 多项式：



```math
B_n(f)(x) = \sum_{k=0}^n f\left(\frac{k}{n}\right) \binom{n}{k} x^k (1-x)^{n-k}
```



**这其实是二项分布期望的形式**：$`B_n(f)(x) = \mathbb{E}[f(K/n)]`$，$`K \sim \text{Bin}(n, x)`$。

**证明思路**：
- $`K/n \to x`$ 依概率（大数定律）
- $`f`$ 连续 $`\Rightarrow f(K/n) \to f(x)`$
- 一致收敛来自 $`f`$ 的一致连续性 + Chebyshev 不等式

**意义**：不仅证了存在，还给了**显式构造**——概率论成了分析学的工具。

> 📖 大数定律：[大数定律与中心极限定理详解](https://github.com/CacinieP/Mathematics-Universe/wiki/05-%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1--05-%E5%A4%A7%E6%95%B0%E5%AE%9A%E5%BE%8B%E4%B8%8E%E4%B8%AD%E5%BF%83%E6%9E%81%E9%99%90%E5%AE%9A%E7%90%86--%E5%A4%A7%E6%95%B0%E5%AE%9A%E5%BE%8B%E4%B8%8E%E4%B8%AD%E5%BF%83%E6%9E%81%E9%99%90%E5%AE%9A%E7%90%86%E8%AF%A6%E8%A7%A3)

<a name="section-79ff9f1a18d16f55fbdf"></a>

### 1.3 函数空间的视角

把 $`C[a,b]`$ 看作**赋范线性空间**（上确界范数）。Weierstrass 定理说：



```math
\overline{\text{span}\{1, x, x^2, \ldots\}} = C[a,b]
```



多项式张成的子空间在 $`C[a,b]`$ 中**稠密**。这是泛函分析里"基"概念的雏形——多项式族线性张成稠密，但稠密性不等于 Schauder 基；并非每个连续函数都能以唯一的单项式级数一致展开。

> 📖 函数空间：[数值分析](https://github.com/CacinieP/Mathematics-Universe/wiki/06-%E8%B6%85%E7%BA%B2%E6%8B%93%E5%B1%95--%E6%95%B0%E5%80%BC%E5%88%86%E6%9E%90)

---

<a name="section-2046f31a15f1daa9e4ce"></a>

## 二、从多项式到神经网络：换一组"基"

<a name="section-2163be46ca62da0070d3"></a>

### 2.1 通用近似定理（Cybenko, 1989）

设 $`\sigma`$ 是**连续** sigmoidal 函数，例如 logistic sigmoid。则函数族：



```math
\mathcal{F} = \left\{ g(x) = \sum_{i=1}^N \alpha_i \sigma(w_i^\top x + b_i) : N \in \mathbb{N}, \alpha_i \in \mathbb{R}, w_i \in \mathbb{R}^d, b_i \in \mathbb{R} \right\}
```



在 $`C(K)`$（$`K \subset \mathbb{R}^d`$ 紧）中**稠密**。

**对比 Weierstrass**：
- Weierstrass 的"基"：$`\{1, x, x^2, \ldots\}`$
- Cybenko 的"基"：$`\{\sigma(w^\top x + b) : w, b\}`$

两者都说：**某种简单函数族的线性组合能逼近任何连续函数**。

<a name="section-36142108d721243061fb"></a>

### 2.2 Hahn-Banach 定理的妙用（证明核心）

Cybenko 的证明用了**泛函分析的对偶论证**：

1. 假设 $`\mathcal{F}`$ 在 $`C(K)`$ 中**不**稠密
2. 由 Hahn-Banach 定理，存在非零有界线性泛函 $`T`$ 湮灭 $`\mathcal{F}`$：$`T(g) = 0, \forall g \in \mathcal{F}`$
3. 由 Riesz 表示定理，$`T(f) = \int f\,d\mu`$（某个测度 $`\mu`$）
4. 但可以证明（用 $`\sigma`$ 的性质 + 唯一性定理）：$`T`$ 必然为零泛函——矛盾

**意义**：纯泛函分析的工具给出了神经网络表达能力的根基。

<a name="section-23d202cfeb95e131d298"></a>

### 2.3 多元与多层的推广

- **Hornik (1991)**：在有限测度的 $`L^p`$ 等适当意义下可推广到可测函数；不代表对不连续函数也能用连续网络一致逼近
- **深度分离**：对特定构造的函数族与误差度量，深层网络可比浅层网络节省指数级单元；不是对每个目标函数都成立

---

<a name="section-884f1ff6f0b31f664d59"></a>

## 三、宽度 vs 深度：逼近效率的鸿沟

<a name="section-1af17ed0392f06788785"></a>

### 3.1 单层要多少神经元

网格插值的直觉是：在固定大小的 $`d`$ 维区域上，Lipschitz 常数为 $`L`$ 的函数要控制误差 $`\varepsilon`$，网格单元数通常随下面的量级增长：



```math
N = O\left(\left(\frac{L}{\varepsilon}\right)^d\right)
```



**维数灾难**：一般函数的这种网格构造随维度很昂贵；这不是不带条件的单隐层网络最优宽度定理，结构化函数可能容易得多。

<a name="section-b758dd94dbc6e41a5197"></a>

### 3.2 深度的指数加速

一个具体构造是把 ReLU 可表示的三角形折叠函数复合 $`L`$ 次：深层网络用随 $`L`$ 线性增长的单元表示越来越多的振荡；单隐藏层 ReLU 网络只有与宽度成正比的折点，精确表示这些振荡需要指数宽度。对近似误差也有专门的深度分离结果，但必须固定函数族、输入分布及误差阈值，不能直接对任意 parity 或波形套用。参见 [Telgarsky 的构造](https://arxiv.org/abs/1509.08101)。

```
单层(宽):  ▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢▢   指数宽
深度(窄):  ▢→▢→▢→▢→▢→▢→▢→▢        线性深
```

**这就是深度学习"深"的数学理由**：深度换宽度，指数级节省参数。

---

<a name="section-075da5513fedf5b310e3"></a>

## 四、工程实现层：可视化通用近似

<a name="section-3f53fe56925e8aedcde5"></a>

### 4.1 用 ReLU 网络逼近 sin

```python
import torch
import torch.nn as nn
import numpy as np

x = torch.linspace(-np.pi, np.pi, 200).unsqueeze(1)
y = torch.sin(x)

model = nn.Sequential(
    nn.Linear(1, 64), nn.ReLU(),
    nn.Linear(64, 1)
)
opt = torch.optim.Adam(model.parameters(), lr=1e-2)
for _ in range(3000):
    loss = ((model(x) - y) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()

# 64 个 ReLU 单元就能把 sin 逼近得很好
```

<a name="section-bd560e5d89ed5652a1a3"></a>

### 4.2 观察宽度的效果

```python
import torch
import torch.nn as nn

def fit_sine(width, steps=3000):
    model = nn.Sequential(nn.Linear(1, width), nn.ReLU(), nn.Linear(width, 1))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    x = torch.linspace(-torch.pi, torch.pi, 200).unsqueeze(1)
    y = torch.sin(x)
    for _ in range(steps):
        loss = ((model(x) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return model, loss.item()

for width in [4, 16, 64, 256]:
    _, mse = fit_sine(width)
    print(f"width={width:3d}  final MSE={mse:.5f}")
# width=4:  棱角分明, 欠拟合（MSE 明显偏大）
# width=256: 几乎与 sin 重合（MSE 接近 0）
```

<a name="section-6305525274ede6d7944a"></a>

### 4.3 深度 vs 宽度的实验

```python
# 浅宽 vs 深窄（注意：两者参数量并不相同）
shallow = nn.Sequential(nn.Linear(1, 256), nn.ReLU(), nn.Linear(256, 1))   # 2 层, 256 宽, 769 参数
deep    = nn.Sequential(nn.Linear(1, 32), nn.ReLU(),
                        nn.Linear(32, 32), nn.ReLU(),
                        nn.Linear(32, 32), nn.ReLU(),
                        nn.Linear(32, 32), nn.ReLU(),
                        nn.Linear(32, 1))                                   # 5 层, 32 宽, 3265 参数
# 浅宽 769 参数 vs 深窄 3265 参数——这里只展示架构，不能用这组不同参数预算的示例证明深度省参数
```

---

<a name="section-f6b1a1506b90e65f9233"></a>

## 五、定理的边界：能逼近 ≠ 能学到

通用近似定理只说**存在性**，不保证：

1. **可学性**：梯度下降能否找到那个好的逼近？现实中常陷局部极小
2. **效率**：所需宽度可能大到不可行
3. **泛化**：逼近训练数据 ≠ 逼近真实函数（过拟合）

**这就是为什么需要深度、正则化、好的优化器**——定理给的是"理论上能"，工程要解决"实际上能"。

---

<a name="section-6dd0c6d27456bd00e2a6"></a>

## 六、完整映射图

```
┌──────────────────────────────────────────────────────────┐
│  纯数学                                                    │
│  Weierstrass: 多项式在 C[a,b] 稠密                         │
│  Bernstein: 概率构造性证明                                 │
│  泛函: 函数空间 + 稠密性 + 范数                            │
│  [[Mathematics-Universe/03-高等数学/01-极限与连续/...]]     │
└──────────────────────────┬───────────────────────────────┘
                           │ 换一组基: 多项式 → 神经元
                           ▼
┌──────────────────────────────────────────────────────────┐
│  通用近似定理 (Cybenko 1989)                               │
│  单层 sigmoid 网络在 C(K) 稠密                             │
│  证明工具: Hahn-Banach + Riesz + 测度论                    │
│  特定函数族: 深度可带来指数级参数优势                                │
└──────────────────────────┬───────────────────────────────┘
                           │ 工程实现
                           ▼
┌──────────────────────────────────────────────────────────┐
│  PyTorch                                                   │
│  ReLU 网络一致逼近紧集上的连续函数(宽度足够)                           │
│  深网络用更少参数拟合复杂函数                              │
│  ⚠ 定理只保证存在性, 不保证能学到                          │
└──────────────────────────────────────────────────────────┘
```

---

<a name="section-ad41d1093638bafc1ace"></a>

## 七、直觉总结

```
Weierstrass(1885): 任何连续函数 ≈ 多项式(基: 1, x, x², ...)
Cybenko  (1989):  任何连续函数 ≈ Σαᵢσ(wᵢ·x+bᵢ)(基: 神经元)

神经网络 = 用"神经元"做基的函数逼近器
深度 = 对特定复合函数族可显著节省表示单元
⚠ 能逼近 ≠ 能用梯度下降学到
```

**神经网络是个万能函数逼近器，这是它能工作的理论基础。** 但"理论上能"和"实际学得到"之间，横亘着优化、泛化、深度的全部工程难题。

---

<a name="section-3234fced76d40ccac8c2"></a>

## 八、延伸阅读

<a name="section-916a0b17530c915bab5c"></a>

### 论文
- **Weierstrass (1885)** "Über die analytische Darstellbarkeit sogenannter willkürlicher Functionen"
- **Cybenko (1989)** "Approximation by Superpositions of a Sigmoidal Function"——通用近似定理
- **Hornik (1991)** "Approximation Capabilities of Multilayer Feedforward Networks"
- **Telgarsky (2016)** "Benefits of Depth in Neural Networks"——深度指数优势

<a name="section-80b848411cf301d7674f"></a>

### 关联文章
- [02-Fourier分析→注意力机制](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFD-%E5%87%BD%E6%95%B0%E9%80%BC%E8%BF%91--02-Fourier%E5%88%86%E6%9E%90%E2%86%92%E6%B3%A8%E6%84%8F%E5%8A%9B%E6%9C%BA%E5%88%B6)（另一组基：三角函数）
- [03-正交基→残差与变换](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFD-%E5%87%BD%E6%95%B0%E9%80%BC%E8%BF%91--03-%E6%AD%A3%E4%BA%A4%E5%9F%BA%E2%86%92%E6%AE%8B%E5%B7%AE%E4%B8%8E%E5%8F%98%E6%8D%A2)（正交基与残差网络）
- [01-神经网络基础](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--01-%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C%E5%9F%BA%E7%A1%80)（被逼近的函数结构）

---

<a name="section-e66b0b57aab840ceec82"></a>

## 联系网络

⬆ 上游：[极限与连续详解](https://github.com/CacinieP/Mathematics-Universe/wiki/03-%E9%AB%98%E7%AD%89%E6%95%B0%E5%AD%A6--01-%E6%9E%81%E9%99%90%E4%B8%8E%E8%BF%9E%E7%BB%AD--%E6%9E%81%E9%99%90%E4%B8%8E%E8%BF%9E%E7%BB%AD%E8%AF%A6%E8%A7%A3)（连续性与一致收敛），[大数定律与中心极限定理详解](https://github.com/CacinieP/Mathematics-Universe/wiki/05-%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1--05-%E5%A4%A7%E6%95%B0%E5%AE%9A%E5%BE%8B%E4%B8%8E%E4%B8%AD%E5%BF%83%E6%9E%81%E9%99%90%E5%AE%9A%E7%90%86--%E5%A4%A7%E6%95%B0%E5%AE%9A%E5%BE%8B%E4%B8%8E%E4%B8%AD%E5%BF%83%E6%9E%81%E9%99%90%E5%AE%9A%E7%90%86%E8%AF%A6%E8%A7%A3)（Bernstein 证明）

⬇ 下游：[02-Fourier分析→注意力机制](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFD-%E5%87%BD%E6%95%B0%E9%80%BC%E8%BF%91--02-Fourier%E5%88%86%E6%9E%90%E2%86%92%E6%B3%A8%E6%84%8F%E5%8A%9B%E6%9C%BA%E5%88%B6)，[03-正交基→残差与变换](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFD-%E5%87%BD%E6%95%B0%E9%80%BC%E8%BF%91--03-%E6%AD%A3%E4%BA%A4%E5%9F%BA%E2%86%92%E6%AE%8B%E5%B7%AE%E4%B8%8E%E5%8F%98%E6%8D%A2)

↔ 横联：[01-神经网络基础](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--01-%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C%E5%9F%BA%E7%A1%80)（网络结构），[02-梯度消失爆炸的数学根源](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-04-%E4%BB%8E%E7%90%86%E8%AE%BA%E5%88%B0%E5%B7%A5%E7%A8%8B--02-%E6%A2%AF%E5%BA%A6%E6%B6%88%E5%A4%B1%E7%88%86%E7%82%B8%E7%9A%84%E6%95%B0%E5%AD%A6%E6%A0%B9%E6%BA%90)（深度的代价）

🔗 跨域：数值分析（多项式插值、样条）、信号处理（滤波器设计）

━━━━━━━━━━━━━━
