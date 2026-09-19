> [在线阅读版](https://caciniep.github.io/math-to-deep-learning/) · [源仓库](https://github.com/CacinieP/math-to-deep-learning) · [Wiki 首页](https://github.com/CacinieP/math-to-deep-learning/wiki/Home)

<a name="section-80edad1665789e120c45"></a>

# 公式速查

> 深度学习中最常用的数学公式速查表。按主题组织，每条标注出处文章。

约定：向量范数取欧氏范数、矩阵范数取诱导 2-范数；梯度最陡方向指可微点且梯度非零时的欧氏局部一阶结论。概率求和式用于离散分布且期望/熵有限，$`\log`$ 为自然对数（nat）。标准化要求 $`\sigma>0`$；梯度为零时裁剪定义为不变。

<a name="section-f830684c231eea3e841d"></a>

## 线性代数

| 公式 | 含义 | 出处 |
|------|------|------|
| $`\mathbf{x}^\top\mathbf{y} = \Vert{}\mathbf{x}\Vert{}\Vert{}\mathbf{y}\Vert{}\cos\theta`$ | 内积 = 相似度 | [01-线性代数](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-01-%E6%95%B0%E5%AD%A6%E5%9F%BA%E7%A1%80%E5%9B%9E%E9%A1%BE--01-%E7%BA%BF%E6%80%A7%E4%BB%A3%E6%95%B0%EF%BC%88%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E8%A7%86%E8%A7%92%EF%BC%89) |
| $`\Vert{}\mathbf{x}\Vert{}_2 = \sqrt{\sum x_i^2}`$ | L2 范数 | 同上 |
| $`W = U\Sigma V^\top`$ | SVD 分解 | [01-特征值分解→PCA](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFA-%E7%9F%A9%E9%98%B5%E5%88%86%E8%A7%A3--01-%E7%89%B9%E5%BE%81%E5%80%BC%E5%88%86%E8%A7%A3%E2%86%92PCA%E2%86%92%E8%87%AA%E7%BC%96%E7%A0%81%E5%99%A8) |
| $`\Vert{}W\mathbf{x}\Vert{} \leq \Vert{}W\Vert{}\cdot\Vert{}\mathbf{x}\Vert{}`$ | 矩阵范数不等式 | [02-梯度消失爆炸](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-04-%E4%BB%8E%E7%90%86%E8%AE%BA%E5%88%B0%E5%B7%A5%E7%A8%8B--02-%E6%A2%AF%E5%BA%A6%E6%B6%88%E5%A4%B1%E7%88%86%E7%82%B8%E7%9A%84%E6%95%B0%E5%AD%A6%E6%A0%B9%E6%BA%90) |

<a name="section-81af6e0bdc0f8b4601f8"></a>

## 微积分与优化

| 公式 | 含义 | 出处 |
|------|------|------|
| $`\nabla f`$ 指向 $`f`$ 上升最快方向 | 梯度方向 | [03-微积分与优化](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-01-%E6%95%B0%E5%AD%A6%E5%9F%BA%E7%A1%80%E5%9B%9E%E9%A1%BE--03-%E5%BE%AE%E7%A7%AF%E5%88%86%E4%B8%8E%E4%BC%98%E5%8C%96%EF%BC%88%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E8%A7%86%E8%A7%92%EF%BC%89) |
| $`\theta_{t+1} = \theta_t - \eta\nabla L`$ | 梯度下降 | [03-优化算法](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--03-%E4%BC%98%E5%8C%96%E7%AE%97%E6%B3%95) |
| $`f(\mathbf{x}+\Delta) \approx f + \nabla f^\top\Delta + \frac12\Delta^\top H\Delta`$ | 二阶 Taylor | [02-Taylor展开](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFC-%E4%BC%98%E5%8C%96%E7%90%86%E8%AE%BA--02-Taylor%E5%B1%95%E5%BC%80%E2%86%92%E4%BA%8C%E9%98%B6%E4%BC%98%E5%8C%96) |
| $`\frac{dL}{dx} = \frac{dL}{dy}\cdot\frac{dy}{dx}`$ | 链式法则 | [01-梯度→反向传播](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFC-%E4%BC%98%E5%8C%96%E7%90%86%E8%AE%BA--01-%E6%A2%AF%E5%BA%A6%E2%86%92%E5%8F%8D%E5%90%91%E4%BC%A0%E6%92%AD) |

<a name="section-66801e8f19900e4225b7"></a>

## 概率与信息论

| 公式 | 含义 | 出处 |
|------|------|------|
| $`\mathbb{E}[X] = \sum x P(x)`$ | 期望 | [02-概率论](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-01-%E6%95%B0%E5%AD%A6%E5%9F%BA%E7%A1%80%E5%9B%9E%E9%A1%BE--02-%E6%A6%82%E7%8E%87%E8%AE%BA%E4%B8%8E%E7%BB%9F%E8%AE%A1%EF%BC%88%E6%9C%BA%E5%99%A8%E5%AD%A6%E4%B9%A0%E8%A7%86%E8%A7%92%EF%BC%89) |
| $`H(p) = -\sum p\log p`$ | Shannon 熵 | [01-熵→交叉熵](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFE-%E4%BF%A1%E6%81%AF%E8%AE%BA--01-%E7%86%B5%E2%86%92%E4%BA%A4%E5%8F%89%E7%86%B5%E6%8D%9F%E5%A4%B1) |
| $`H(p,q) = -\sum p\log q`$ | 交叉熵 | 同上 |
| $`D_{\text{KL}}(p\Vert{}q) = \sum p\log\frac{p}{q} \geq 0`$ | KL 散度 | [02-KL散度](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFE-%E4%BF%A1%E6%81%AF%E8%AE%BA--02-KL%E6%95%A3%E5%BA%A6%E2%86%92%E4%BF%A1%E6%81%AF%E7%93%B6%E9%A2%88) |
| $`I(X;Y) = H(Y) - H(Y\mid X)`$ | 互信息 | [03-互信息](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFE-%E4%BF%A1%E6%81%AF%E8%AE%BA--03-%E4%BA%92%E4%BF%A1%E6%81%AF%E2%86%92RLHF) |

<a name="section-9a6c5c9ea0b60333ba07"></a>

## 损失函数

| 损失 | 公式 | 用途 | 出处 |
|------|------|------|------|
| MSE | $`\frac{1}{N}\sum(y-\hat y)^2`$ | 回归(高斯噪声) | [05-损失函数](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--05-%E6%8D%9F%E5%A4%B1%E5%87%BD%E6%95%B0) |
| 交叉熵 | $`-\log\hat p_y`$ | 分类 | 同上 |
| Focal | $`-(1-\hat p_y)^\gamma\log\hat p_y`$ | 类别不平衡 | 同上 |
| Huber | 分段平方/线性 | 稳健回归 | 同上 |

<a name="section-3572ccd6d25318fd756d"></a>

## 神经网络核心

| 公式 | 含义 | 出处 |
|------|------|------|
| $`\mathbf{h}_{l} = \sigma(W_l\mathbf{h}_{l-1}+\mathbf{b}_l)`$ | 一层前向 | [01-神经网络基础](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--01-%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C%E5%9F%BA%E7%A1%80) |
| $`\bar{\mathbf{h}}_{l-1} = W_l^\top\bar{\mathbf{z}}_l`$ | 反向传梯度 | [02-反向传播](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--02-%E5%8F%8D%E5%90%91%E4%BC%A0%E6%92%AD) |
| $`\text{Attn} = \text{softmax}(QK^\top/\sqrt{d_k})V`$ | 注意力 | [04-注意力机制](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-04-%E4%BB%8E%E7%90%86%E8%AE%BA%E5%88%B0%E5%B7%A5%E7%A8%8B--04-%E6%B3%A8%E6%84%8F%E5%8A%9B%E6%9C%BA%E5%88%B6%E7%9A%84%E7%BA%BF%E6%80%A7%E4%BB%A3%E6%95%B0%E6%9C%AC%E8%B4%A8) |
| $`\mathbf{h}_{l+1} = \mathbf{h}_l + f_l(\mathbf{h}_l)`$ | 残差 | [03-正交基→残差](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-03-%E4%B8%93%E9%A2%98%E6%98%A0%E5%B0%84--%E8%BD%B4%E7%BA%BFD-%E5%87%BD%E6%95%B0%E9%80%BC%E8%BF%91--03-%E6%AD%A3%E4%BA%A4%E5%9F%BA%E2%86%92%E6%AE%8B%E5%B7%AE%E4%B8%8E%E5%8F%98%E6%8D%A2) |

<a name="section-b28111c4757820e9783e"></a>

## 正则化

| 方法 | 公式 | 出处 |
|------|------|------|
| L2 | $`L + \lambda\Vert{}\theta\Vert{}_2^2`$ | [04-正则化](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--04-%E6%AD%A3%E5%88%99%E5%8C%96) |
| L1 | $`L + \lambda\Vert{}\theta\Vert{}_1`$ | 同上 |
| Dropout | 训练时随机置零概率 $`p`$ | 同上 |

<a name="section-3e249b97990c92036048"></a>

## 优化器

| 优化器 | 更新规则 | 出处 |
|--------|---------|------|
| SGD | $`\theta\leftarrow\theta-\eta g_t`$，$`g_t`$ 为随机 batch 梯度 | [03-优化算法](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-02-%E6%B7%B1%E5%BA%A6%E5%AD%A6%E4%B9%A0%E6%A0%B8%E5%BF%83--03-%E4%BC%98%E5%8C%96%E7%AE%97%E6%B3%95) |
| Momentum | $`v \leftarrow \beta v + \nabla L;\ \theta \leftarrow \theta - \eta v`$ | 同上 |
| Adam | $`\theta \mathrel{-}= \eta\hat m/(\sqrt{\hat v}+\epsilon)`$ | 同上 |

<a name="section-c4d0d5b5844ed1345bb3"></a>

## 数值稳定

| 技巧 | 公式 | 出处 |
|------|------|------|
| LogSumExp | $`\log\sum e^{z_k} = m + \log\sum e^{z_k-m}`$ | [01-数值稳定性](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-04-%E4%BB%8E%E7%90%86%E8%AE%BA%E5%88%B0%E5%B7%A5%E7%A8%8B--01-%E6%95%B0%E5%80%BC%E7%A8%B3%E5%AE%9A%E6%80%A7) |
| 稳定 softmax | $`\frac{e^{z_i-m}}{\sum e^{z_k-m}}`$ | 同上 |
| 梯度裁剪 | $`\nabla \leftarrow \min(1, \tau/\Vert{}\nabla\Vert{})\nabla`$ | 同上 |

<a name="section-1c38872ca00c35f11b5f"></a>

## 归一化

| 方法 | 公式 | 出处 |
|------|------|------|
| BatchNorm | $`\tilde x = \gamma\frac{x-\mu_B}{\sqrt{\sigma_B^2+\epsilon}}+\beta`$ | [03-BatchNorm](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-04-%E4%BB%8E%E7%90%86%E8%AE%BA%E5%88%B0%E5%B7%A5%E7%A8%8B--03-BatchNorm%E7%9A%84%E7%BB%9F%E8%AE%A1%E8%A7%86%E8%A7%92) |
| LayerNorm | 对特征维归一化 | 同上 |
| 标准化 | $`\frac{X-\mu}{\sigma}`$ | 同上 |

<a name="section-ff9135fb75779c7c160d"></a>

## 前沿

| 公式 | 含义 | 出处 |
|------|------|------|
| 变量替换 $`p_X(x)=p_Z(f^{-1}(x))\,\lvert\det J_{f^{-1}}(x)\rvert`$ | 流模型基础 | [02-流模型](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-05-%E5%89%8D%E6%B2%BF%E4%B8%AD%E7%9A%84%E6%95%B0%E5%AD%A6--02-%E6%B5%81%E6%A8%A1%E5%9E%8B%E4%B8%8E%E5%BE%AE%E5%88%86%E5%90%8C%E8%83%9A) |
| 反向 SDE $`dx=[f-g^2\nabla\log p_t]dt+g\,d\bar W_t`$（$`t`$ 递减） | Diffusion 采样 | [01-Diffusion](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-05-%E5%89%8D%E6%B2%BF%E4%B8%AD%E7%9A%84%E6%95%B0%E5%AD%A6--01-Diffusion%E6%A8%A1%E5%9E%8B%E7%9A%84SDE%E8%A7%86%E8%A7%92) |
| 图拉普拉斯 $`L = D - A`$ | GNN 谱基础 | [03-GNN](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-05-%E5%89%8D%E6%B2%BF%E4%B8%AD%E7%9A%84%E6%95%B0%E5%AD%A6--03-%E5%9B%BE%E7%A5%9E%E7%BB%8F%E7%BD%91%E7%BB%9C%E7%9A%84%E8%B0%B1%E5%9B%BE%E7%90%86%E8%AE%BA) |
| 缩放律 $`L = E + A/N^\alpha + B/D^\beta`$ | 大模型规划 | [04-缩放定律](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-05-%E5%89%8D%E6%B2%BF%E4%B8%AD%E7%9A%84%E6%95%B0%E5%AD%A6--04-%E5%A4%A7%E8%AF%AD%E8%A8%80%E6%A8%A1%E5%9E%8B%E7%9A%84%E7%BC%A9%E6%94%BE%E5%AE%9A%E5%BE%8B) |
| DPO 损失 $`-\log\sigma(\beta\Delta\log p)`$ | $`\Delta\log p=\log\frac{\pi(y_w\mid x)}{\pi_{\rm ref}(y_w\mid x)}-\log\frac{\pi(y_l\mid x)}{\pi_{\rm ref}(y_l\mid x)}`$ | [05-RLHF](https://github.com/CacinieP/math-to-deep-learning/wiki/PART-05-%E5%89%8D%E6%B2%BF%E4%B8%AD%E7%9A%84%E6%95%B0%E5%AD%A6--05-RLHF%E7%9A%84%E5%8D%9A%E5%BC%88%E8%AE%BA%E8%A7%86%E8%A7%92) |

━━━━━━━━━━━━━━
