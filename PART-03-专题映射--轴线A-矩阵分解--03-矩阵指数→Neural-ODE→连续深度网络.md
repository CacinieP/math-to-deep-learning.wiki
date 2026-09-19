> [在线阅读版](https://caciniep.github.io/math-to-deep-learning/) · [源仓库](https://github.com/CacinieP/math-to-deep-learning) · [Wiki 首页](https://github.com/CacinieP/math-to-deep-learning/wiki/Home)

<a name="section-1a6e70e4fadd917c5782"></a>

# 矩阵指数 → Neural ODE → 连续深度网络

> 矩阵指数 $`e^{At}`$ 在微分方程中描述"连续演化"，在深度学习中描述"无限层网络"。ResNet → Neural ODE 的本质是：把离散层数的极限推到连续。

**难度**：[进阶]（需要微分方程 + 线性代数 + 熟悉ResNet）

<a name="section-4351d0b0e878365cfaa5"></a>

## 一、纯数学版

<a name="section-ff7ef126472074b3710d"></a>

### 1.1 从微分方程到矩阵指数

考虑一阶线性常微分方程组：



```math
\frac{d\mathbf{x}}{dt} = A\mathbf{x}
```



其中 $`A \in \mathbb{R}^{n \times n}`$ 是常系数矩阵。

**解**：


```math
\mathbf{x}(t) = e^{At}\mathbf{x}(0)
```



这里的 $`e^{At}`$ 是**矩阵指数**，定义为：



```math
e^{At} = I + At + \frac{(At)^2}{2!} + \frac{(At)^3}{3!} + \cdots = \sum_{k=0}^{\infty}\frac{(At)^k}{k!}
```



**和标量指数的类比**：

| 标量 | 矩阵 |
|------|------|
| $`e^{at}`$ | $`e^{At}`$ |
| $`\frac{d}{dt}e^{at} = ae^{at}`$ | $`\frac{d}{dt}e^{At} = Ae^{At}`$ |
| $`e^{a(t+s)} = e^{at}e^{as}`$ | $`e^{A(t+s)} = e^{At}e^{As}`$（对同一矩阵 $`A`$ 无条件成立；需要可交换条件的是 $`AB=BA\Rightarrow e^{A+B}=e^Ae^B`$（这是充分条件；单次等式不推出交换）） |

> 📖 微分方程解结构与线性代数的联系：[常微分方程详解](https://github.com/CacinieP/Mathematics-Universe/wiki/03-%E9%AB%98%E7%AD%89%E6%95%B0%E5%AD%A6--07-%E5%B8%B8%E5%BE%AE%E5%88%86%E6%96%B9%E7%A8%8B--%E5%B8%B8%E5%BE%AE%E5%88%86%E6%96%B9%E7%A8%8B%E8%AF%A6%E8%A7%A3) 和 [跨分支深层联系](https://github.com/CacinieP/Mathematics-Universe/wiki/08-%E6%95%B0%E5%AD%A6%E8%81%94%E7%B3%BB%E7%BD%91%E7%BB%9C--%E8%B7%A8%E5%88%86%E6%94%AF%E6%B7%B1%E5%B1%82%E8%81%94%E7%B3%BB#section-5033eb1d0f9d8a30b48e)

<a name="section-8cda31fc35b5e5b05ba0"></a>

### 1.2 计算矩阵指数

当 $`A`$ 可以对角化时（$`A = P\Lambda P^{-1}`$）：



```math
e^{At} = Pe^{\Lambda t}P^{-1} = P\text{diag}(e^{\lambda_1 t}, \ldots, e^{\lambda_n t})P^{-1}
```



**这意味着**：矩阵指数 = 对角化 + 逐元素指数 + 还原。

**关键性质**：

| 性质 | 公式 | 含义 |
|------|------|------|
| 导数 | $`\frac{d}{dt}e^{At} = Ae^{At} = e^{At}A`$ | 矩阵指数是方程的解 |
| 初始条件 | $`e^{A \cdot 0} = I`$ | $`t=0`$ 时是单位矩阵 |
| 乘积 | $`AB=BA\Rightarrow e^{A}e^{B}=e^{A+B}`$ | 不交换时一般不能合并，不能把充分条件写成充要条件 |
| 行列式 | $`\det(e^{At}) = e^{\text{tr}(A)t}`$ | 体积缩放因子 |
| 逆 | $`(e^{At})^{-1} = e^{-At}`$ | 可逆，逆就是负时间 |
| 特征值 | $`e^{At}`$ 的特征值 = $`e^{\lambda_i t}`$ | 每个特征值独立演化 |

<a name="section-d7e10bec7a49f56c4c45"></a>

### 1.3 手动计算示例

设 $`A = \begin{pmatrix} 0 & 1 \\ -2 & -3 \end{pmatrix}`$

**Step 1**：求特征值


```math
|\lambda I - A| = \begin{vmatrix} \lambda & -1 \\ 2 & \lambda+3 \end{vmatrix} = \lambda^2 + 3\lambda + 2 = (\lambda+1)(\lambda+2)
```




```math
\lambda_1 = -1, \lambda_2 = -2
```



**Step 2**：特征向量（代入验证 $`A\mathbf{v} = \lambda\mathbf{v}`$）
- $`\lambda_1 = -1`$：$`A\begin{pmatrix} 1 \\ -1 \end{pmatrix} = \begin{pmatrix} -1 \\ 1 \end{pmatrix} = (-1)\cdot\begin{pmatrix} 1 \\ -1 \end{pmatrix}`$，故 $`\mathbf{v}_1 = \begin{pmatrix} 1 \\ -1 \end{pmatrix}`$
- $`\lambda_2 = -2`$：$`A\begin{pmatrix} 1 \\ -2 \end{pmatrix} = \begin{pmatrix} -2 \\ 4 \end{pmatrix} = (-2)\cdot\begin{pmatrix} 1 \\ -2 \end{pmatrix}`$，故 $`\mathbf{v}_2 = \begin{pmatrix} 1 \\ -2 \end{pmatrix}`$

**Step 3**：$`P = \begin{pmatrix} 1 & 1 \\ -1 & -2 \end{pmatrix}`$, $`P^{-1} = \begin{pmatrix} 2 & 1 \\ -1 & -1 \end{pmatrix}`$

**Step 4**：


```math
e^{At} = P\begin{pmatrix} e^{-t} & 0 \\ 0 & e^{-2t} \end{pmatrix}P^{-1} = \begin{pmatrix} 2e^{-t}-e^{-2t} & e^{-t}-e^{-2t} \\ -2e^{-t}+2e^{-2t} & -e^{-t}+2e^{-2t} \end{pmatrix}
```



**验证**：$`\mathbf{x}(t) = e^{At}\mathbf{x}(0)`$ 满足 $`\dot{\mathbf{x}} = A\mathbf{x}`$。

<a name="section-8b5052114b4a6952365e"></a>

### 1.4 物理直觉：演化算符

矩阵指数 $`e^{At}`$ 描述了一个**动力系统的演化**：

```
时间 t=0:    x(0) ──初始状态
    │
    │   A 驱动的连续变换（像河流推动小船）
    ▼
时间 t:      x(t) = e^(At) x(0)  ──演化后的状态
```

- 特征值 $`\lambda < 0`$ → 该方向**衰减**（稳定方向）
- 特征值 $`\lambda > 0`$ → 该方向**增长**（不稳定方向）
- 特征值 $`\lambda = 0`$ → 该方向**不变**

> 📖 矩阵指数与微分方程的完整理论：[跨分支深层联系](https://github.com/CacinieP/Mathematics-Universe/wiki/08-%E6%95%B0%E5%AD%A6%E8%81%94%E7%B3%BB%E7%BD%91%E7%BB%9C--%E8%B7%A8%E5%88%86%E6%94%AF%E6%B7%B1%E5%B1%82%E8%81%94%E7%B3%BB#section-3d302ee14ef4f9dcf6ff)

---

<a name="section-c893679b57fc734cd78c"></a>

## 二、从微分方程到 ResNet

<a name="section-71fd78f622eb9f085fc9"></a>

### 2.1 ResNet 的残差连接

ResNet 的核心公式：



```math
\mathbf{x}_{l+1} = \mathbf{x}_l + f(\mathbf{x}_l, \theta_l)
```



其中 $`f`$ 是残差块（通常是几个卷积层/全连接层）。

**展开看**：
```
x₀ → x₀ + f(x₀) → x₀ + f(x₀) + f(x₀ + f(x₀)) → ...
```

这看起来和欧拉法求解微分方程**几乎一模一样**：



```math
\mathbf{x}(t+\Delta t) \approx \mathbf{x}(t) + \Delta t \cdot A\mathbf{x}(t)
```



**关键对应**：

| 微分方程数值求解 | 残差网络 |
|----------------|---------|
| $`\mathbf{x}_{n+1} = \mathbf{x}_n + \Delta t \cdot f(\mathbf{x}_n)`$ | $`\mathbf{x}_{l+1} = \mathbf{x}_l + f(\mathbf{x}_l)`$ |
| $`\Delta t`$（步长） | 1（每层的步长为1） |
| $`f(\mathbf{x}) = A\mathbf{x}`$（线性） | $`f(\mathbf{x}_\theta)`$（可学习的非线性） |
| 精确解：$`\mathbf{x}(t) = e^{At}\mathbf{x}(0)`$ | 递推：$`\mathbf{x}_{l+1}=\mathbf{x}_l+\Delta t f_l(\mathbf{x}_l)`$ |

<a name="section-411fa05812970977dcc8"></a>

### 2.2 ResNet 是 ODE 求解器的离散化

把 ResNet 的 $`L`$ 层展开：



```math
\mathbf{x}_{l+1}=\mathbf{x}_l+\Delta t\,f(\mathbf{x}_l,\theta_l),\qquad \mathbf{x}_L=\mathbf{x}_0+\Delta t\sum_{l=0}^{L-1}f(\mathbf{x}_l,\theta_l).
```



非线性 $`f`$ 不能与矩阵 $`I`$ 相加后作矩阵连乘；只有 $`f_l(x)=A_lx`$ 的线性情形才写成有序乘积 $`(I+\Delta t A_{L-1})\cdots(I+\Delta t A_0)x_0`$。

当层数 $`L \to \infty`$，步长 $`\Delta t \to 0`$，且 $`L \cdot \Delta t = T`$（总时间固定）：



```math
\mathbf{x}_L \to \mathbf{x}(T) = \text{ODE solver}\left(\frac{d\mathbf{x}}{dt} = f(\mathbf{x}(t), \theta(t)), \mathbf{x}(0)\right)
```



在向量场满足适当连续性、Lipschitz 条件且离散参数近似同一连续向量场时，这个极限才是对应的 Neural ODE；任意增加 ResNet 层数不自动给出该极限。

---

<a name="section-ef8a4694a2f4ba2db64f"></a>

## 三、Neural ODE：连续深度网络

<a name="section-96eda4875ead1218ad45"></a>

### 3.1 定义

Neural ODE 不把网络定义为一系列离散层，而是定义为**一个连续的动力学系统**：



```math
\frac{d\mathbf{h}(t)}{dt} = f(\mathbf{h}(t), \theta(t))
```



其中：
- $`\mathbf{h}(t)`$ 是**连续隐藏状态**（$`t`$ 是连续时间，不是层索引）
- $`f`$ 是一个神经网络（通常是小型的MLP）
- $`\theta(t)`$ 是网络的参数（可以随时间变化，但实践中通常固定）

**前向传播** = 求解这个 ODE 从 $`t_0`$ 到 $`t_1`$：


```math
\mathbf{h}(t_1) = \text{ODE solver}\left(\frac{d\mathbf{h}}{dt} = f(\mathbf{h}), \mathbf{h}(t_0) = \mathbf{x}_{\text{input}}\right)
```



<a name="section-5452583eb345bbeb7b7e"></a>

### 3.2 为什么叫"Neural ODE"

```
普通ResNet:                     Neural ODE:
Layer 1: h₁ = h₀ + f₀(h₀)      dh/dt = f(h(t))     ← 连续方程
Layer 2: h₂ = h₁ + f₁(h₁)      h(0) = x_input      ← 初始条件
Layer 3: h₃ = h₂ + f₂(h₂)      h(1) = output       ← 最终状态
    ...                              ↑
Layer L: h_L = ...          ODE solver 自动计算
                              （不需要指定层数！）
```

**核心差异**：
- ResNet：固定层数 $`L`$，每层做一次残差跳跃
- Neural ODE：固定**时间区间** $`[t_0, t_1]`$，自适应 ODE solver 根据容差决定需要多少"微步"（固定步长求解器须指定离散网格）

<a name="section-5d0166b773271b5c1727"></a>

### 3.3 PyTorch 实现

```python
import torch
import torch.nn as nn
from torchdiffeq import odeint  # pip install torchdiffeq

class ODEFunc(nn.Module):
    """定义 ODE 右侧的函数 f(h, t)"""
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, dim),
        )

    def forward(self, t, h):
        # t 是标量（当前时间），h 是状态向量
        return self.net(h)

class NeuralODE(nn.Module):
    def __init__(self, dim, t_span=(0.0, 1.0)):
        super().__init__()
        self.func = ODEFunc(dim)
        self.register_buffer("t_span", torch.tensor(t_span))  # (t_start, t_end)

    def forward(self, x):
        # 未传 method 时使用默认 dopri5；该求解器自适应选择步长
        h_final = odeint(self.func, x, self.t_span)
        return h_final[-1]  # 取最终时刻的状态

# 训练
model = NeuralODE(dim=784, t_span=(0.0, 1.0))  # MNIST: 784 → 784
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

train_loader = [(torch.randn(4, 1, 28, 28), torch.zeros(4, dtype=torch.long))]
for x, y in train_loader:
    optimizer.zero_grad()
    x_flat = x.view(x.size(0), -1)       # (batch, 784)
    x_hat = model(x_flat)                 # (batch, 784)
    loss = nn.functional.mse_loss(x_hat, x_flat)
    loss.backward()
    optimizer.step()
```

<a name="section-39cea6479a18dad6ab85"></a>

### 3.4 ODE Solver 的选择

| 求解器 | 类型 | 特点 | 适用场景 |
|--------|------|------|---------|
| Euler | 显式一阶 | 最简单，固定步长 | 教学演示 |
| RK4 | 显式四阶 | 经典，精度适中 | 小规模问题 |
| **Dormand-Prince (dopri5)** | 自适应 | **torchdiffeq 默认** | 大多数场景 |
| **Adjoint method** | 梯度计算策略（不是前向求解器） | 相对内部步数可用 $`O(1)`$ 内存；见下文限制 | 降低反向存储 |

**自适应求解器的优势**：不需要预先设定步长。在"容易变化"的区域用大步长，在"快速变化"的区域自动缩小步长。

```python
# 步长自适应的核心逻辑（以"同阶两步比较"简化演示；dopri5 用 5/4 阶嵌套估计）
import torch

def rk4_step(f, t, y, h):
    k1 = f(t, y)
    k2 = f(t + h/2, y + h*k1/2)
    k3 = f(t + h/2, y + h*k2/2)
    k4 = f(t + h, y + h*k3)
    return y + h*(k1 + 2*k2 + 2*k3 + k4)/6

def adaptive_step(f, t, y, h, tol=1e-4):
    y_h  = rk4_step(f, t, y, h)          # 一步 h
    y_h2 = rk4_step(f, t + h/2, rk4_step(f, t, y, h/2), h/2)  # 两步 h/2（更精确）
    error = (y_h - y_h2).abs().max()      # 误差估计
    if error < tol:
        return y_h2, h, h * 1.2              # 返回状态、实际接受步长、建议下步步长
    else:
        return adaptive_step(f, t, y, h/2, tol)  # 失败，减半步长重试

# 真实的 dopri5（torchdiffeq 默认）：用 5 阶与 4 阶两个嵌套估计之差做同样的误差控制
```

---

<a name="section-3c50faf11abd9581a121"></a>

## 四、反向传播的新范式：Adjoint Method

<a name="section-3027988e9ec970f51964"></a>

### 4.1 普通反向传播的问题

在标准ResNet中，反向传播需要存储**每一层的激活值**（用于计算梯度）。内存复杂度：$`O(L \cdot \text{activation\_size})`$。

对于 Neural ODE：
- 层数 = 无穷（连续时间）
- ODE solver 可能取数百到数千个微步
- **存储所有中间状态不现实**

<a name="section-5f43f831f297a30bc1cc"></a>

### 4.2 Adjoint Method：$`O(1)`$ 内存

**核心思想**：不存储正向传播的中间状态，而是**反向求解一个伴随 ODE**。

**前向**：


```math
\frac{d\mathbf{h}}{dt} = f(\mathbf{h}(t), \theta)
```



**损失**：$`\mathcal{L} = \mathcal{L}(\mathbf{h}(t_1))`$

**反向**（伴随方程）：


```math
\frac{d\mathbf{a}(t)}{dt} = -\left(\frac{\partial f}{\partial \mathbf{h}}\right)^T\mathbf{a}(t)
```



其中 $`\mathbf{a}(t) = \frac{\partial \mathcal{L}}{\partial \mathbf{h}(t)}`$ 是**伴随状态**。

**参数梯度**：


```math
\nabla_\theta\mathcal L=\int_{t_0}^{t_1}\left(\frac{\partial f}{\partial\theta}\right)^T\mathbf a(t)\,dt.
```



这里所有梯度都按列向量记，假设初始状态不依赖参数；若反向从 $`t_1`$ 积分到 $`t_0`$，积分式须加负号。

连续伴随可避免保存求解器的每个内部步；$`O(1)`$ 指相对内部步数的内存，不包括参数、请求输出及可能的检查点。反向重建存在数值误差，连续伴随梯度不一定等于离散求解器的精确梯度。

```python
# 概念性代码（torchdiffeq 内部实现）
def backward_pass(f, t_span, h_final, adj_final):
    """反向传播：求解伴随ODE"""
    # 从 t_end 反向积分到 t_start
    adj_t_span = torch.flip(t_span, [0])  # 反向时间
    adj_init = adj_final  # 最终的伴随 = 损失对最终状态的梯度

    # 求解伴随ODE（反向）
    adj_trajectory = odeint(adj_func, adj_init, adj_t_span)

    # 参数梯度（通过积分得到）
    dL_dtheta = integral_of(a_t @ df_dtheta_t)

    return dL_dtheta
```

---

<a name="section-de51d56aae5f3c50907f"></a>

## 五、Neural ODE 的实际应用

<a name="section-f022e9d9bed102a03c04"></a>

### 5.1 图像分类

标准的 ResNet 在 ImageNet 上：18层/34层/50层/101层/152层。

Neural ODE 在 ImageNet 上：
- **没有"层数"的概念**——只有时间区间 $`[0, 1]`$
- 可以通过调整ODE solver的容差（tolerance）在**精度和速度之间trade-off**
- 精度与速度需在具体数据集、求解容差和架构下比较，不能由连续深度推出与 ResNet 等效

<a name="section-1a09098772988e40be84"></a>

### 5.2 连续时间序列建模

传统 RNN 按观测索引更新，也可显式输入时间间隔；Neural ODE 可以：
- 在**任意时间点**查询连续状态（数值求解器可能用稠密输出插值）
- 处理**不规则采样**的数据（医疗记录、物理传感器）

```python
# 不规则时间序列：在每个观测时间点查询状态
observation_times = torch.tensor([0.0, 0.3, 1.2, 3.5, 7.0])  # 不均匀采样

# 直接把观测时间点作为积分节点传给 odeint，
# 返回请求时刻的数值状态（求解器内部可能使用插值）
observed = odeint(func, x0, observation_times)  # (len(observation_times), ...)
```

<a name="section-bc6a4a9b5193e779c9af"></a>

### 5.3 生成模型：CNF（连续归一化流）

Neural ODE 的一个变种——**连续归一化流**：



```math
\frac{d\mathbf{z}}{dt} = f(\mathbf{z}(t), t)
```



关键差异：$`f`$ 可以显式依赖**时间本身** $`t`$（而不仅是状态）。变换的可逆性来自 ODE 解的存在唯一性（$`f`$ 关于 $`\mathbf{z}`$ 满足 Lipschitz 条件）；$`f`$ 是否显式依赖 $`t`$ 与可逆性无关。



```math
\log p(\mathbf{z}(t_1)) = \log p(\mathbf{z}(t_0)) - \int_{t_0}^{t_1} \nabla \cdot f(\mathbf{z}(t), t) \, dt
```



- 前向：ODE 积分（生成样本）
- 反向：同样的 ODE 反向积分（计算对数似然）
- 不需要像 RealNVP 那样精心设计可逆层

---

<a name="section-440d312e2e8100dd8729"></a>

## 六、完整进化链

```
┌─────────────────────────────────────────────────────────────────┐
│  纯数学                                                          │
│  矩阵指数 e^(At) = Σ(At)^k/k!，微分方程解                         │
│  特征值分解 A = PΛP^(-1) → e^(At) = Pe^(Λt)P^(-1)               │
│  [[Mathematics-Universe/04-线性代数/05-特征值与特征向量/...]]     │
│  [[Mathematics-Universe/03-高等数学/07-常微分方程/...]]           │
└────────────────────────────┬────────────────────────────────────┘
                             │ 第一次映射：微分方程 → 数值方法
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  ResNet                                                          │
│  残差连接 x_{l+1} = x_l + f(x_l)                                │
│  本质是欧拉法求解 x' = f(x)，步长 Δt = 1                         │
│  固定向量场和总时间时，增加离散步数可提高精度                                   │
└────────────────────────────┬────────────────────────────────────┘
                             │ 第二步：取极限
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  Neural ODE                                                      │
│  连续深度网络 dh/dt = f(h(t), θ(t))                              │
│  ODE solver 自动控制精度，L→∞ 的极限                              │
│  Adjoint method：O(1) 内存反向传播                               │
└────────────────────────────┬────────────────────────────────────┘
                             │ 第三步：扩展
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│  CNF（连续归一化流）                                              │
│  可逆生成模型，通过 ODE 积分与散度估计计算对数似然                         │
│  FFJORD / TorchDiffEq / Flow Matching                            │
└─────────────────────────────────────────────────────────────────┘
```

---

<a name="section-ad41d1093638bafc1ace"></a>

## 七、直觉总结

**为什么矩阵指数能描述深度网络**？

```
离散版本（ResNet）：                     连续版本（Neural ODE）：

  h₀ --[f₀]--> h₁ --[f₁]--> h₂ --> ...  dh/dt = f(h(t))
    ↑                                    │
    每层加一个残差                        ODE solver 自动积分
    层数 L = 你手动设定                  "无限层" = 连续时间的极限

    信息：h_l = h_{l-1} + Δ·f(h_{l-1})  信息：h(t₂) = h(t₁) + ∫f(h(τ))dτ
    其中 Δ = 1（固定步长）              其中积分区间 [t₁, t₂] 固定
```

**矩阵指数在两端都出现**：
- 左端（纯数学）：$`e^{At}`$ 是微分方程的精确解
- 右端（深度学习）：当 ResNet 的残差函数 $`f`$ 是线性的（$`f(h) = Ah`$），取每层步长 $`\Delta t=1/L`$ 的 $`L`$ 层 ResNet 的线性算子为 $`(I + A/L)^L \approx e^A`$（当 $`L \to \infty`$）

**一句话总结**：ResNet 把微分方程的欧拉法搬到了神经网络中，Neural ODE 反过来把神经网络的极限形式写回了微分方程。矩阵指数 $`e^{At}`$ 是连接两端的桥梁——它既是微分方程的精确解，也是"无限层网络"的连续版本。

---

<a name="section-3234fced76d40ccac8c2"></a>

## 八、延伸阅读

<a name="section-916a0b17530c915bab5c"></a>

### 论文
- **Neural ODE**：Chen et al. (2018) "Neural Ordinary Differential Equations" — NeurIPS 最佳论文
- **Adjoint Method**：原论文的 Supplementary Material 有详细推导
- **CNF**：Chen et al. (2018) "Neural Ordinary Differential Equations"（同一篇）— 第4节
- **FFJORD**：Grathwohl et al. (2018) "FFJORD: Free-Form Continuous Dynamics for Scalable Reversible Generative Models"

<a name="section-e6f04ffbaa424001e971"></a>

### 代码
- [torchdiffeq](https://github.com/rtqichen/torchdiffeq) — 官方 ODE solver 库（PyTorch）
- [torchcde](https://github.com/patrick-kidger/torchcde) — 控制微分方程库
- [torchdyn](https://github.com/DiffEqML/torchdyn) — 连续深度模型完整工具包

<a name="section-60db1afb402244837613"></a>

### 课程
- [CS229T: Trustworthy ML](https://cs229t.stanford.edu/) — Stanford 的可信机器学习（Trustworthy ML）专题
- [NeurIPS 2018 教程](https://slideslive.com/neurips-2018) — Neural ODE 作者本人的教程

<a name="section-80b848411cf301d7674f"></a>

### 关联文章
- [特征值分解 → PCA → 自编码器](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFA-%E7%9F%A9%E9%98%B5%E5%88%86%E8%A7%A3--01-%E7%89%B9%E5%BE%81%E5%80%BC%E5%88%86%E8%A7%A3%E2%86%92PCA%E2%86%92%E8%87%AA%E7%BC%96%E7%A0%81%E5%99%A8)（轴线A上一篇）
- [SVD → 推荐系统 → 协同过滤](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFA-%E7%9F%A9%E9%98%B5%E5%88%86%E8%A7%A3--02-SVD%E2%86%92%E6%8E%A8%E8%8D%90%E7%B3%BB%E7%BB%9F%E2%86%92%E5%8D%8F%E5%90%8C%E8%BF%87%E6%BB%A4)（轴线A第二篇）
- [微分方程解 = 线性代数解结构](https://github.com/CacinieP/Mathematics-Universe/wiki/08-%E6%95%B0%E5%AD%A6%E8%81%94%E7%B3%BB%E7%BD%91%E7%BB%9C--%E8%B7%A8%E5%88%86%E6%94%AF%E6%B7%B1%E5%B1%82%E8%81%94%E7%B3%BB)（纯数学链接）

---

<a name="section-e66b0b57aab840ceec82"></a>

## 联系网络

⬆ 上游: [常微分方程详解](https://github.com/CacinieP/Mathematics-Universe/wiki/03-%E9%AB%98%E7%AD%89%E6%95%B0%E5%AD%A6--07-%E5%B8%B8%E5%BE%AE%E5%88%86%E6%96%B9%E7%A8%8B--%E5%B8%B8%E5%BE%AE%E5%88%86%E6%96%B9%E7%A8%8B%E8%AF%A6%E8%A7%A3)（微分方程分类与求解），[特征值与特征向量详解](https://github.com/CacinieP/Mathematics-Universe/wiki/04-%E7%BA%BF%E6%80%A7%E4%BB%A3%E6%95%B0--05-%E7%89%B9%E5%BE%81%E5%80%BC%E4%B8%8E%E7%89%B9%E5%BE%81%E5%90%91%E9%87%8F--%E7%89%B9%E5%BE%81%E5%80%BC%E4%B8%8E%E7%89%B9%E5%BE%81%E5%90%91%E9%87%8F%E8%AF%A6%E8%A7%A3)（矩阵指数 = 对角化后逐元素指数），[跨分支深层联系](https://github.com/CacinieP/Mathematics-Universe/wiki/08-%E6%95%B0%E5%AD%A6%E8%81%94%E7%B3%BB%E7%BD%91%E7%BB%9C--%E8%B7%A8%E5%88%86%E6%94%AF%E6%B7%B1%E5%B1%82%E8%81%94%E7%B3%BB)（矩阵指数与微分方程的联系）

⬇ 下游: 连续生成模型（CNF/Flow Matching）、神经算子（Neural Operator）

↔ 横联: [02-SVD→推荐系统](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFA-%E7%9F%A9%E9%98%B5%E5%88%86%E8%A7%A3--02-SVD%E2%86%92%E6%8E%A8%E8%8D%90%E7%B3%BB%E7%BB%9F%E2%86%92%E5%8D%8F%E5%90%8C%E8%BF%87%E6%BB%A4)（SVD的另一种推广视角：从离散到连续）

🔗 跨域: 科学计算（物理模拟、天气预测），医疗（不规则时序建模），机器人（连续控制）

━━━━━━━━━━━━━━
