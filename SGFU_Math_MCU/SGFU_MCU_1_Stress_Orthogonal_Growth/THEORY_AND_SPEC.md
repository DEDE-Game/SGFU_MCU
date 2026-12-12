# SGFU_MCU_1：应力倒逼与正交约束增长单元（SGFU + DOCGM）数学推导与实验规范

## 一、 理论基石与问题重述

本最小闭环单元（MCU-1）旨在合并并严格化《基于应力倒逼机制的结构演化机制》与《知识生长探索模型（DOCGM）》的核心假说：
> **核心命题**：一个具备有限表达能力的计算结构，应当能够在不依赖人工预设专家特征掩码的前提下，仅由“结构表达力瓶颈”触发拓扑生长，并在函数空间的正交补方向上逐步扩张基函数集合，直至逼近数据的贝叶斯不可约误差下界。

早期原型将“应力”定义为参数梯度的指数滑动平均 $\|\nabla W\|$，将“正交约束”停留在概念层面。本文件通过严格数学推导证明原有判据的失效边界，并给出具备充要条件的修正数学体系与直接可解析验证的最小实验规范。

---

## 二、 原理论的数学缺陷证明

设未知目标映射为 $Y = f^*(X) + \epsilon$，其中 $X \sim P_X$ 为输入随机变量，观测噪声 $\epsilon$ 满足 $\mathbb{E}[\epsilon \mid X] = 0$ 且 $\mathrm{Var}(\epsilon \mid X) = \sigma_\epsilon^2$。设当前结构包含参数 $\theta \in \Theta_k$，产生预测 $\hat{f}_k(X; \theta)$，平方损失为 $\ell(\theta; X, Y) = \frac{1}{2}(Y - \hat{f}_k(X; \theta))^2$。

### 定理 2.1（梯度模长判据的两类逻辑谬误）
以瞬时梯度模长的滑动均值 $S_t = \gamma S_{t-1} + (1 - \gamma)\|\nabla_\theta \ell(\theta; X_t, Y_t)\|_2$ 作为结构分裂判据存在不可消除的 I 类与 II 类错误：

1. **I 类错误（纯噪声下的假阳性裂变）**：  
   假设当前结构已完全包含真值函数（即存在 $\theta^*$ 使得 $\hat{f}_k(X; \theta^*) \equiv f^*(X)$，结构完全充足）。在参数收敛于 $\theta^*$ 后，单样本随机梯度为：
   $$\nabla_\theta \ell(\theta^*; X, Y) = -\epsilon \cdot \nabla_\theta \hat{f}_k(X; \theta^*)$$
   其期望平方范数为：
   $$\mathbb{E}_{X,\epsilon}\left[\|\nabla_\theta \ell(\theta^*; X, Y)\|_2^2\right] = \sigma_\epsilon^2 \cdot \mathbb{E}_X\left[\|\nabla_\theta \hat{f}_k(X; \theta^*)\|_2^2\right] > 0$$
   因此，只要观测噪声 $\sigma_\epsilon^2$ 足够大，$S_t$ 将持续高于固定阈值，迫使结构在完全不需要扩张时发生无限误分裂（把偶然不确定性误判为认知结构赤字）。

2. **II 类错误（真实瓶颈稳态下的假阴性停滞）**：  
   假设真实函数为非线性 $f^*(X)$，而当前结构仅能表达线性空间（例如二维 $\mathrm{XOR}$ 或分段函数）。当参数优化到达全局最优线性解 $\theta_{\text{lin}}^* = \arg\min_\theta \mathbb{E}[\ell(\theta; X, Y)]$ 时，一阶必要性条件给出：
   $$\mathbb{E}_{X, Y}\left[\nabla_\theta \ell(\theta_{\text{lin}}^*; X, Y)\right] = 0$$
   在批量平均或小步长阻尼下，梯度期望消失。当结构恰恰触及表达能力天花板并停留在局部极值/鞍点时，基于期望梯度的应力反而衰减至零，导致该分裂时无法分裂。

---

## 三、 修正理论的严谨数学推导（充要条件建立）

将 DOCGM 的“未解释正交信息方向”与 SGFU 的“结构裂变”在希尔伯特函数空间 $L^2(\mathcal{X}, P_X)$ 中严格统一起来。

### 3.1 空间定义与残差分解
设第 $k$ 阶段结构张成的假设子空间为 $\mathcal{F}_k \subset L^2(\mathcal{X}, P_X)$。函数空间内积与范数定义为：
$$\langle u, v \rangle_{L^2} = \mathbb{E}_{X \sim P_X}[u(X)v(X)], \qquad \|u\|_{L^2} = \sqrt{\langle u, u \rangle_{L^2}}$$
定义第 $k$ 阶段收敛后的经验预测为 $\hat{f}_k \in \mathcal{F}_k$，总残差为：
$$r_k(X, Y) = Y - \hat{f}_k(X) = \underbrace{\big(f^*(X) - \hat{f}_k(X)\big)}_{\text{结构逼近赤字 } \Delta_k(X)} + \epsilon$$

### 3.2 结构裂变的数学充要条件

#### 条件一（参数稳态必要性 — 排除未收敛瞬态）
只有当现有拓扑内的参数无法再通过连续优化降低风险时，才允许改变拓扑：
$$\left\|\mathbb{E}_{X,Y}\left[\nabla_\theta \ell(\theta_k; X, Y)\right]\right\|_2 \le \delta_{\text{stat}}$$
且经验损失在滑动时间窗 $W$ 内的斜率满足 $|\mathcal{L}_t - \mathcal{L}_{t-W}| / W \le \delta_{\text{plateau}}$。

#### 条件二（函数空间正交非零与统计显著性 — 排除纯噪声误触发）
设候选新增基函数族为 $\mathcal{G} = \{g_\psi : \mathcal{X} \to \mathbb{R} \mid \psi \in \Psi\}$（如门控残差基元 $g_\psi(x) = \sigma(w_g^T x + b_g)\tanh(w_t^T x + b_t)$）。对任意 $g \in \mathcal{G}$，将其对已有基函数子空间 $\mathcal{F}_k$ 做正交投影 $\Pi_{\mathcal{F}_k} g$，得到正交新方向（DOCGM 新约束支路）：
$$g_\perp = g - \Pi_{\mathcal{F}_k} g, \qquad \langle g_\perp, \phi \rangle_{L^2} = 0 \quad (\forall \phi \in \mathcal{F}_k)$$
其中注意：**正交性施加在输出函数 $g_\perp(X)$ 的分布内积上，而非权重向量 $w_t$ 上**。

#### 样本拆分（Sample Splitting）解决选择性推断（Post-Selection Inference）漏洞
由于 $\mathcal{G}$ 为连续参数族（拥有无限个候选方向 $\psi \in \Psi$），若在同一批样本上既执行极大化搜索 $\sup_{g \in \mathcal{G}}$ 又套用单点正态分位数 $z_{1-\alpha}$，会因过拟合有限样本噪声（Rademacher 复杂度效应）导致虚高假阳性率，且 Bonferroni 校正在连续族上失效。

因此必须将缓冲区独立拆分为互不相交的**方向搜索集 $D_1$（样本量 $N_1$）**与**假设检验集 $D_2$（样本量 $N_2$）**：
1. **在 $D_1$ 上搜索候选方向**：
   $$g^* = \arg\max_{g \in \mathcal{G}} \hat{\rho}_{k, D_1}(g), \qquad \hat{\rho}_{k, D}(g) := \frac{\left|\frac{1}{|D|}\sum_{i \in D} r_{k,i} \, g_\perp(x_i)\right|}{\sqrt{\frac{1}{|D|}\sum_{i \in D} g_\perp(x_i)^2}}$$
2. **在独立集 $D_2$ 上评估无偏统计量与尺度无关相关比**：
   因 $g^*$ 完全由 $D_1$ 确定，与 $D_2$ 上的独立噪声 $\epsilon_{D_2}$ 统计独立，故在原假设 $H_0: \Delta_k(X) \equiv 0$（残差纯为独立噪声，此时 $\hat{\sigma}_{\text{res}, D_2} \to \sigma_\epsilon$）下，无量纲相关比 $\hat{\gamma}_{D_2}(g^*) := \frac{\hat{\rho}_{k, D_2}(g^*)}{\hat{\sigma}_{\text{res}, D_2}} \in [0, 1]$ 严格满足单次检验渐近分布 $|\mathcal{N}(0, 1/N_2)|$。

由此得出数学上严格合法的**真结构瓶颈检验判据**：
$$\hat{\gamma}_{D_2}(g^*) > \frac{z_{1 - \alpha}}{\sqrt{N_2}}$$

**充分性与必要性边界说明**：
1. **防误分裂必要性滤网**：在纯噪声原假设 $H_0$ 下，样本拆分保证了误触发概率严格受控于 $\mathbb{P}(\text{False Fission} \mid H_0) \le \alpha$，彻底消除了原方案的 I 类错误。
2. **风险下降充分性**：一旦检验集 $D_2$ 通过该判据（注意在存在大结构赤字 $\Delta_k$ 时，$\hat{\sigma}_{\text{res}, D_2} = \sqrt{\mathrm{Var}(\Delta_k) + \sigma_\epsilon^2}$ 仅作保守分母，能通过即确保结构信号显著），按 $g_\perp^*$ 扩张必然在群体期望上严格降低风险。
3. **非凸搜索局限注释**：由于在非线性族 $\mathcal{G}$ 中全局求取 $\arg\max$ 属非凸优化，在对称鞍点任务（如 $\mathrm{XOR}$）中单起点一阶梯度可能搜索失败而返回 $\hat{\gamma}_{D_2} \approx 0$。故该判据在局部搜索下**充分但非绝对必要**，工程上必须辅以多起点随机采样或二阶相互作用探针（如 $x_a x_b$ 二次基探测）以突破对称鞍点。

### 3.3 定理 3.1（正交增长的严格风险下降保证）
若条件一与条件二同时满足，且新分支以正交分量 $g_\perp^*$ 加入系统构成 $\mathcal{F}_{k+1} = \mathcal{F}_k \oplus^\perp \mathrm{span}\{g_\perp^*\}$，取解析最优门控振幅 $\alpha^* = \frac{\langle r_k, g_\perp^* \rangle_{L^2}}{\|g_\perp^*\|_{L^2}^2}$，则总体期望均方误差严格减少：
$$\mathbb{E}\left[(Y - \hat{f}_{k+1}(X))^2\right] = \mathbb{E}\left[(Y - \hat{f}_k(X))^2\right] - \frac{\langle \Delta_k, g_\perp^* \rangle_{L^2}^2}{\|g_\perp^*\|_{L^2}^2} < \mathbb{E}\left[(Y - \hat{f}_k(X))^2\right]$$
当且仅当 $\Delta_k(X) \equiv 0$ 时，期望误差达到贝叶斯理论极小值 $\sigma_\epsilon^2$，此时统计量不再突破 $\tau_{\text{noise}}$，结构自动停止生长。

### 3.4 基于真实风险下降的节点贡献度与凋亡准则
废弃原工程中与误差无关的输出能量比值 `contribution_score`。每个正交分支 $j$ 的真实边际贡献定义为移除该分支后的风险增量（由一阶泰勒或正交投影严格给出）：
$$C_j = \mathbb{E}\left[\left(\hat{f}(X) - \hat{f}_{-j}(X)\right)^2\right] - 2\mathbb{E}\left[r(X,Y)\left(\hat{f}(X) - \hat{f}_{-j}(X)\right)\right]$$
在正交基下简并简化为 $C_j = \|\alpha_j g_{\perp, j}\|_{L^2}^2$。当新增分支对损失缩减贡献小于复杂度惩罚项 $\lambda_{\text{MDL}}$（信息准则）时触发凋亡剪枝。

---

## 四、 最小实验构建需要与数学直接验证解

### 4.1 架构与工程修正需求（剥离无关耦合）
1. **移除跨语义直连**：禁止默认将原始输入 $x_i$ 直接加到预测输出通道 $y_i$ 上，基础预测从常数偏置或纯基函数线性组合起步。
2. **明确分离两级优化阶段**：设置局部收敛判定器，严禁在权重未达平稳态时触发裂变；设置样本缓冲区估算相关比统计量，严禁用未归一化的瞬时梯度范数作为分裂信号。
3. **无先验初始化**：禁用一切按输入下标写死的 `dim_mask` 硬编码规则，候选基函数须在全输入维度上搜索残差最大相关方向。
4. **严格的样本拆分检验机制**：残差方向搜索集 $D_1$ 与统计显著性检验集 $D_2$ 必须在样本索引上物理隔离，严禁在同一批数据上既搜索最优 $g^*$ 又做假设检验。
5. **非凸对称鞍点破除策略**：候选函数搜索必须支持多起点随机扰动初始化或二阶交叉基探针，防止在靶场 1C（$\mathrm{XOR}$）对称残差面上局部梯度为零导致搜索失效。

### 4.2 最小测试集与精确数学验证解（3 组闭合靶场）

| 实验组别 | 数学模型构造 | 理论解析基线与最优解 | 必须通过的验证判据 |
| :--- | :--- | :--- | :--- |
| **靶场 1A：分段非线性的真实瓶颈** | $X \sim \mathcal{U}[-1, 1]$，$Y = 2X + 1.5\max(0, X - 0.3) + \epsilon$，$\sigma_\epsilon = 0.01$ | 单线性模型最优解析解 $\text{MSE}_{\text{lin}}^* \approx 0.0354$；真实贝叶斯下界 $\sigma_\epsilon^2 = 10^{-4}$ | 1. 初始单元先收敛至 $\approx 0.0354$ 后才触发裂变；<br>2. 生长后测试误差 $\text{MSE} \le 3 \times 10^{-4}$；<br>3. 节点数不超过 $4$。 |
| **靶场 1B：高噪声线性反例（防误触发）** | $X \sim \mathcal{U}[-1, 1]$，$Y = 2X + \epsilon$，$\sigma_\epsilon = 0.5$ | 线性最优即为全局最优，理论噪声下界 $\sigma_\epsilon^2 = 0.25$ | **核心证伪检查**：尽管样本梯度方差极大，64 随机种子中 **$\ge 95\%$ 的运行过程节点数保持为 $1$（0 误裂变）**。 |
| **靶场 1C：二维正交奇偶交互（XOR 鞍点）** | $X \in \mathbb{R}^2 \sim \mathcal{U}[-1,1]^2$，$Y = \mathrm{sign}(X_1 X_2) + \epsilon$ | 任意线性组合预期 $\text{MSE}_{\text{lin}}^* = 1.0$ 且 $\mathbb{E}[\nabla W_{\text{lin}}] = 0$ | 克服梯度期望为 $0$ 的停滞盲区，成功检测到二次交叉残差信号并分裂出正交非线性分支，使测试 $\text{MSE} < 0.05$。 |

### 4.3 对照组要求
需同步对照：**静态同等最终参数量的 `ResidualMLP`** 与 **随机时间点裂变基线**，在样本效率、最终稳态参数量（MDL 紧凑性）与过拟合度上进行定量优劣判定。