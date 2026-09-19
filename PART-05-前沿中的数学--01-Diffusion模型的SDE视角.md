> [在线阅读版](https://caciniep.github.io/math-to-deep-learning/) · [源仓库](https://github.com/CacinieP/math-to-deep-learning) · [Wiki 首页](https://github.com/CacinieP/math-to-deep-learning/wiki/Home)

<a name="section-761dc25bf115b752922e"></a>

# Diffusion 模型的 SDE 视角

> Diffusion 模型的数学骨架是**随机微分方程（SDE）**：前向过程用 SDE 把数据逐步加噪变成纯噪声，反向过程用另一个 SDE 从噪声还原数据。这条 SDE 的解是 **Ornstein-Uhlenbeck 过程**的变种——概率论里最经典的扩散过程。

**难度**：[前沿]（需要随机过程 + SDE + 概率论）

<a name="section-44008c205b759b2de7b9"></a>

## 一、纯数学：随机微分方程

<a name="section-71d1d355df752648a7b6"></a>

### 1.1 从 ODE 到 SDE

常微分方程（ODE）：$`dx/dt = f(x, t)`$——确定性轨迹。

随机微分方程（SDE）加入布朗运动 $`W_t`$：



```math
dx = f(x, t)\,dt + g(x, t)\,dW_t
```



- $`f`$：漂移项（确定性趋势）
- $`g`$：扩散项（随机扰动）
- $`W_t`$：标准布朗运动；严格地说，对 $`\Delta t>0`$，增量 $`W_{t+\Delta t}-W_t\sim\mathcal N(0,\Delta t)`$，$`dW_t`$ 是随机积分记号

> 📖 随机过程基础：[随机变量及其分布详解](https://github.com/CacinieP/Mathematics-Universe/wiki/05-%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1--02-%E9%9A%8F%E6%9C%BA%E5%8F%98%E9%87%8F%E5%8F%8A%E5%85%B6%E5%88%86%E5%B8%83--%E9%9A%8F%E6%9C%BA%E5%8F%98%E9%87%8F%E5%8F%8A%E5%85%B6%E5%88%86%E5%B8%83%E8%AF%A6%E8%A7%A3)

<a name="section-cf39532ca50906eb836f"></a>

### 1.2 Ornstein-Uhlenbeck 过程

经典 OU 过程：



```math
dx = -\theta x\,dt + \sigma\,dW_t
```



**要求 $`\theta>0`$、$`\sigma>0`$**。漂移把状态拉向 0（漂移项），同时被噪声扰动（扩散项）。**平稳分布是高斯** $`\mathcal{N}(0, \sigma^2/(2\theta))`$。

**意义**：Diffusion 模型的前向过程就是 OU 的推广——把数据分布平滑地变成标准高斯。

---

<a name="section-f2c52f34d094b7b28cea"></a>

## 二、Diffusion 的前向 SDE

<a name="section-df2b08f00d88edc6582a"></a>

### 2.1 逐渐加噪

给定数据 $`x_0 \sim q_{\text{data}}`$，前向过程定义连续加噪：



```math
dx = -\frac{1}{2}\beta(t) x\,dt + \sqrt{\beta(t)}\,dW_t
```



其中 $`\beta(t)`$ 是噪声调度（控制加噪速度）。这是 **VP-SDE**（方差保持）参数化；另一常见参数化是 **VE-SDE**：$`dx = g(t)\,dW`$，对应 score matching 的去噪解释——见 Song et al. 2021。

**性质**：
- 漂移项 $`-\frac{1}{2}\beta(t) x`$ 把信号拉向 0
- 扩散项 $`\sqrt{\beta(t)}`$ 加噪声
- $`\int_0^t\beta(s)ds\to\infty`$ 时，边缘分布趋近 $`\mathcal N(0,I)`$；有限训练终点通常只是近似纯噪声

<a name="section-d2561caf9813c6e98f21"></a>

### 2.2 离散版本（DDPM）

离散化得到 DDPM 的转移：



```math
q(x_t | x_{t-1}) = \mathcal{N}(x_t; \sqrt{1-\beta_t} x_{t-1}, \beta_t I)
```



**闭式跳步**：可以直接从 $`x_0`$ 采样任意 $`x_t`$：



```math
x_t = \sqrt{\bar\alpha_t} x_0 + \sqrt{1-\bar\alpha_t}\,\epsilon, \quad \epsilon \sim \mathcal{N}(0, I)
```



其中 $`\bar\alpha_t = \prod_{s\leq t}(1-\beta_s)`$。**这是训练时算损失的关键**。

---

<a name="section-b155f4e39965989ca05c"></a>

## 三、反向 SDE：从噪声生成数据

<a name="section-9813e585e0f63cdfea5e"></a>

### 3.1 反向扩散定理

在密度光滑、扩散系数仅依赖时间等适当条件下，前向 $`dx=f(x,t)dt+g(t)dW_t`$ 的反向过程为



```math
dx=\left[f(x,t)-g(t)^2\nabla_x\log p_t(x)\right]dt+g(t)d\bar W_t,\qquad t:T\downarrow0.
```



这里沿递减的原时间积分，$`dt<0`$。若改用递增的反向时钟 $`s=T-t`$，令 $`y_s=x_{T-s}`$，则



```math
dy_s=\left[-f(y_s,T-s)+g(T-s)^2\nabla_y\log p_{T-s}(y_s)\right]ds+g(T-s)dW_s.
```



两种时钟不能混用；状态相关扩散系数的反向公式还含额外散度项。参见 [Song et al., 2021，式 (6)](https://arxiv.org/html/2011.13456v2)。

**关键项**：$`\nabla_x \log p_t(x)`$——**分数函数**（score function），指向概率密度上升方向。

<a name="section-22b6deb2f69acd888c0b"></a>

### 3.2 用神经网络学分数

反向 SDE 需要分数函数，但解析形式未知。用网络 $`s_\theta(x, t) \approx \nabla_x \log p_t(x)`$ 逼近。

**训练目标**（分数匹配）：



```math
\mathcal{L} = \mathbb{E}_{t, x_0, \epsilon}\left[\|s_\theta(x_t, t) - \nabla_{x_t}\log p(x_t|x_0)\|^2\right]
```



**化简**：由于 $`p(x_t\vert{}x_0)`$ 是高斯，分数有闭式：



```math
\nabla_{x_t}\log p(x_t|x_0) = -\frac{\epsilon}{\sqrt{1-\bar\alpha_t}}
```



**这就是为什么 Diffusion 训练就是"预测噪声 $`\epsilon`$"**。

<a name="section-58adbe24a0586ea58fbb"></a>

### 3.3 DDPM 的等价形式

DDPM 实际训练网络 $`\epsilon_\theta`$ 预测噪声：



```math
\mathcal{L}_{\text{DDPM}} = \mathbb{E}_{t, x_0, \epsilon}\left[\|\epsilon - \epsilon_\theta(\sqrt{\bar\alpha_t}x_0 + \sqrt{1-\bar\alpha_t}\epsilon, t)\|^2\right]
```



令 $`s_\theta=-\epsilon_\theta/\sqrt{1-\bar\alpha_t}`$ 可转换参数化；分数平方误差等于噪声平方误差除以 $`1-\bar\alpha_t`$。因此还需匹配时间权重，不能把两种无权损失直接说成相等。

---

<a name="section-2bf49cc8d1492f34aa93"></a>

## 四、ODE 视角：概率流

<a name="section-751b1ae4c57db273c224"></a>

### 4.1 概率流 ODE

Fokker-Planck 方程把 SDE 转成密度的演化。匹配相同的密度演化，可构造**概率流 ODE**（不是简单删除 SDE 噪声项）：



```math
\frac{dx}{dt} = f(x,t) - \frac{1}{2}g(t)^2 \nabla_x \log p_t(x)
```



**意义**：在精确 score 和适当正则条件下，该 ODE 与 SDE 具有相同的各时刻边缘分布，但路径分布不同。采样速度取决于求解器与误差要求，随机不意味着更快。

<a name="section-824c6f982edf72f46167"></a>

### 4.2 与 Normalizing Flow 的统一

概率流 ODE 是**连续深度的 Normalizing Flow**——可逆、雅可比行列式可算。这把 Diffusion 和流模型统一在同一框架。

> 📖 流模型：[02-流模型与微分同胚](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-05-%E5%89%8D%E6%B2%BF%E4%B8%AD%E7%9A%84%E6%95%B0%E5%AD%A6--02-%E6%B5%81%E6%A8%A1%E5%9E%8B%E4%B8%8E%E5%BE%AE%E5%88%86%E5%90%8C%E8%83%9A)

---

<a name="section-fcd2f6f2d323c299bc9c"></a>

## 五、工程实现层

<a name="section-1b0f8190a22916035044"></a>

### 5.1 DDPM 训练循环

代码采用零基索引：`t=0` 对应数学公式的第一次加噪 $`x_1`$，`t=T-1` 对应 $`x_T`$；干净样本单独记为 `x0`。

```python
import torch
import torch.nn as nn

class Diffusion:
    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02):
        self.T = T
        betas = torch.linspace(beta_start, beta_end, T)
        alphas = 1 - betas
        self.betas = betas        # sample() 等处要用, 必须保存
        self.alphas = alphas
        self.alpha_bars = torch.cumprod(alphas, dim=0)  # ᾱ_t

    def q_sample(self, x0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x0)
        alpha_bars = self.alpha_bars.to(device=x0.device, dtype=x0.dtype)
        ab = alpha_bars[t.to(x0.device)].view(-1, *([1] * (x0.ndim - 1)))
        return ab.sqrt() * x0 + (1 - ab).sqrt() * noise, noise

    def loss(self, model, x0):
        t = torch.randint(0, self.T, (x0.size(0),), device=x0.device)
        xt, noise = self.q_sample(x0, t)
        pred = model(xt, t)
        return nn.functional.mse_loss(pred, noise)   # 预测噪声
```

<a name="section-c5a7917695b525823af9"></a>

### 5.2 DDPM 采样

采用固定反向方差 $`\sigma_t^2=\beta_t`$ 的版本，均值中噪声预测的系数是 $`\beta_t/\sqrt{1-\bar\alpha_t}`$，不是 $`\sqrt{\beta_t}/\sqrt{1-\bar\alpha_t}`$。参见 [Ho et al., 2020，式 (11) 与算法 2](https://arxiv.org/html/2006.11239v2)。下面独立函数传入 `Diffusion` 对象，模型应预先切为 `eval()`。

```python
@torch.no_grad()
def sample(diffusion, model, shape, device='cpu'):
    betas = diffusion.betas.to(device)
    alphas = diffusion.alphas.to(device)
    alpha_bars = diffusion.alpha_bars.to(device)
    x = torch.randn(shape, device=device)
    for t in reversed(range(diffusion.T)):
        timesteps = torch.full((shape[0],), t, device=device, dtype=torch.long)
        eps = model(x, timesteps)
        mean = (x - betas[t] / (1 - alpha_bars[t]).sqrt() * eps) / alphas[t].sqrt()
        x = mean + betas[t].sqrt() * torch.randn_like(x) if t > 0 else mean
    return x
```

---

<a name="section-6dd0c6d27456bd00e2a6"></a>

## 六、完整映射图

```
┌──────────────────────────────────────────────────────────┐
│  纯数学                                                    │
│  SDE: dx = f dt + g dW;  OU 过程;  Fokker-Planck           │
│  Anderson 反向定理: 反向 SDE 需要分数函数 ∇log p            │
│  [[Mathematics-Universe/05-概率论与数理统计/...]]           │
└──────────────────────────┬───────────────────────────────┘
                           │ 离散化 + 学分数
                           ▼
┌──────────────────────────────────────────────────────────┐
│  Diffusion 模型                                             │
│  前向: 数据→噪声(OU 变种);  反向: 噪声→数据                 │
│  训练: 预测噪声 ε ≡ 学分数函数                              │
│  采样: SDE(随机) 或 ODE(确定性, 可算似然)                 │
└──────────────────────────┬───────────────────────────────┘
                           │ 工程实现
                           ▼
┌──────────────────────────────────────────────────────────┐
│  PyTorch                                                   │
│  q_sample 闭式加噪; mse_loss(ε, ε_θ); 反向循环采样          │
└──────────────────────────────────────────────────────────┘
```

---

<a name="section-ad41d1093638bafc1ace"></a>

## 七、直觉总结

```
前向 SDE: 数据 → 噪声(OU 拉向高斯)
反向 SDE: 噪声 → 数据, 需要分数函数 ∇log p
训练:     学网络逼近分数 ≡ 预测噪声 ε
采样:     解反向 SDE(随机) 或 概率流 ODE(确定)

Diffusion = 用神经网络参数化的随机微分方程
```

**Diffusion 模型的本质是参数化的 SDE。** 数学是随机过程，工程是噪声预测网络。

---

<a name="section-3234fced76d40ccac8c2"></a>

## 八、延伸阅读

<a name="section-916a0b17530c915bab5c"></a>

### 论文
- **Song et al. (2021)** "Score-Based Generative Modeling Through SDEs"——SDE 视角的奠基
- **Ho et al. (2020)** "Denoising Diffusion Probabilistic Models"（DDPM）
- **Anderson (1982)** "Reverse-time Diffusion Equation"——反向 SDE 理论

<a name="section-80b848411cf301d7674f"></a>

### 关联文章
- [02-流模型与微分同胚](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-05-%E5%89%8D%E6%B2%BF%E4%B8%AD%E7%9A%84%E6%95%B0%E5%AD%A6--02-%E6%B5%81%E6%A8%A1%E5%9E%8B%E4%B8%8E%E5%BE%AE%E5%88%86%E5%90%8C%E8%83%9A)（概率流 ODE 统一两者）
- [01-Bayes定理→贝叶斯神经网络](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFB-%E6%A6%82%E7%8E%87%E6%A8%A1%E5%9E%8B--01-Bayes%E5%AE%9A%E7%90%86%E2%86%92%E8%B4%9D%E5%8F%B6%E6%96%AF%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C)（贝叶斯视角的 Diffusion）

---

<a name="section-e66b0b57aab840ceec82"></a>

## 联系网络

⬆ 上游：[随机变量及其分布详解](https://github.com/CacinieP/Mathematics-Universe/wiki/05-%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E6%95%B0%E7%90%86%E7%BB%9F%E8%AE%A1--02-%E9%9A%8F%E6%9C%BA%E5%8F%98%E9%87%8F%E5%8F%8A%E5%85%B6%E5%88%86%E5%B8%83--%E9%9A%8F%E6%9C%BA%E5%8F%98%E9%87%8F%E5%8F%8A%E5%85%B6%E5%88%86%E5%B8%83%E8%AF%A6%E8%A7%A3)（高斯过程），[常微分方程详解](https://github.com/CacinieP/Mathematics-Universe/wiki/03-%E9%AB%98%E7%AD%89%E6%95%B0%E5%AD%A6--07-%E5%B8%B8%E5%BE%AE%E5%88%86%E6%96%B9%E7%A8%8B--%E5%B8%B8%E5%BE%AE%E5%88%86%E6%96%B9%E7%A8%8B%E8%AF%A6%E8%A7%A3)（ODE）

⬇ 下游：[02-流模型与微分同胚](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-05-%E5%89%8D%E6%B2%BF%E4%B8%AD%E7%9A%84%E6%95%B0%E5%AD%A6--02-%E6%B5%81%E6%A8%A1%E5%9E%8B%E4%B8%8E%E5%BE%AE%E5%88%86%E5%90%8C%E8%83%9A)（ODE 视角的统一）

↔ 横联：[01-Bayes定理→贝叶斯神经网络](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFB-%E6%A6%82%E7%8E%87%E6%A8%A1%E5%9E%8B--01-Bayes%E5%AE%9A%E7%90%86%E2%86%92%E8%B4%9D%E5%8F%B6%E6%96%AF%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C)（变分视角）

🔗 跨域：统计物理（朗之万动力学）、金融（期权定价 SDE）、化学（分子动力学）

━━━━━━━━━━━━━━
