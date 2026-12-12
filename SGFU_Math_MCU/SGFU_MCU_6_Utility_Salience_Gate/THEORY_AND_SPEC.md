# SGFU_MCU_6：价值/生存效用门控（Utility / Salience Gate）数学推导与实验规范

## 一、 理论基石与问题定位

在 `MCU-1` 与 `MCU-5` 中，系统通过样本拆分的无量纲相关比统计量 $Z_t$ 成功免疫了**纯随机白噪声**。然而在开放世界“无差别连续学习”中，存在另一类更具欺骗性的干扰源——**结构化垃圾信号（Noisy TV / Irrelevant Predictable Structure）**：
* 设观测包含多个独立特征流 $x = (x_{\text{rel}}, x_{\text{tv}})$，目标预测为 $y = (y_{\text{rel}}, y_{\text{tv}})$，而智能体的生存/任务回报函数 $U(y)$ 仅依赖于 $y_{\text{rel}}$，对 $y_{\text{tv}}$ 完全不敏感（$\frac{\partial U}{\partial y_{\text{tv}}} \equiv 0$）。
* 若 $y_{\text{tv}} = \sin(7 x_{\text{tv}})$ 具有确定性高阶非线性规律，纯预测误差驱动的 `MCU-1/5` 会测出极高的 $Z$-分数，从而把有限的代谢配额和分支容量浪费在拟合毫无价值的电视雪花规律上。

**核心命题**：结构生长与情景记忆写入不仅需要**统计可预测性（$Z > z_{\text{crit}}$）**，还必须同时受控于**行为/生存效用敏感度（Utility Salience）**。

---

## 二、 严谨数学推导

### 2.1 效用加权风险与显著性统计量
设当前结构预测为 $\hat{y}(x)$，任务/生存效用函数为 $U(\hat{y}, y^*)$（或由 TD-Error / 策略价值函数 $V$ 诱导）。定义局部**效用敏感度权重**：
$$w_{\text{util}}(x_i) := \left\|\frac{\partial U(\hat{y}, y^*)}{\partial \hat{y}}\right\|_2^2 \Big|_{x_i} + \varepsilon_u$$
（注：在多通道/多维预测 $y \in \mathbb{R}^m$ 中，对第 $c$ 通道赋予独立敏感度 $w_{\text{util}, c} = |\partial U / \partial \hat{y}_c|$，避免一个无关通道的高残差掩盖或误导整体生长。）

将 `MCU-1` 公理 1 的残差替换为**效用加权残差** $\tilde{r}_i = \sqrt{w_{\text{util}}(x_i)} \cdot \big(y_i - \hat{y}(x_i)\big)$，在独立拆分窗 $(D_1, D_2)$ 上计算：
1. 在 $D_1$ 上搜索使效用加权相关度最大的正交候选探针 $g^*$；
2. 在独立留出集 $D_2$ 上评估效用显著性 $Z_{\text{util}}$ 与边际效用增益 $\Delta U_g$：
   $$Z_{\text{util}}(g^*) = \sqrt{|D_2|}\,\frac{\left|\frac{1}{|D_2|}\sum_{i\in D_2} \tilde{r}_i g_\perp^*(x_i)\right|}{\sqrt{\frac{1}{|D_2|}\sum_{i\in D_2} \tilde{r}_i^2 + \varepsilon_r}\cdot\sqrt{\frac{1}{|D_2|}\sum_{i\in D_2} g_\perp^*(x_i)^2 + \varepsilon_g}}$$

### 2.2 充要判据与定理 6.1（Noisy TV 免疫定理）
$$\text{Utility\_Fission\_Trigger} \iff \big(Z_{\text{util}}(g^*) > z_{\text{crit}}\big) \;\land\; \big(\Delta \widehat{U}_{D_2}(g^*) > \mu_{\text{cost}}\big)$$
**定理 6.1**：当某一子通道（如 $x_{\text{tv}}$）虽具备任意高确定性结构复杂度、但其效用敏感度满足 $\mathbb{E}[w_{\text{util}, \text{tv}}] = 0$ 时，该通道诱导的 $\tilde{r}_{\text{tv}} \equiv 0$，其对效用总风险的一阶与二阶边际贡献严格为零，因而**在任何噪声或复杂度下均保持零分支生长**；仅当残差同时满足“可被正交解释”且“提升生存/任务效用”时才触发分裂。

---

## 三、 最小实验靶场与防作弊验证规范（$N = 64$ 种子）

### 3.1 防作弊工程约束
1. **禁止硬编码通道掩码**：模型不知道哪一维输入是 $x_{\text{rel}}$ 还是 $x_{\text{tv}}$，仅能从交互反馈的效用信号 $U$ 中自主估计敏感度权重 $w_{\text{util}}$。
2. **必须包含动态切换对照**：在阶段转换后将原本无关的 $x_{\text{tv}}$ 变为效用相关通道（$U$ 依赖反转），检验门控并非写死屏蔽，而是随效用信号动态开放生长。

### 3.2 双靶场判据（要求产率 $Y(\phi) \ge 85\%$）
| 靶场 | 构造方式 | 对照组 | 通关判据 |
| :--- | :--- | :--- | :--- |
| **靶场 6A：Noisy TV 抗干扰皿** | 通道 1：$y_1 = 2x_1 + 1.5\max(0, x_1-0.3)$（效用权重 $1.0$）；<br>通道 2：$y_2 = \sin(7 x_2) + 0.5\cos(11 x_2)$（高复杂度，效用权重 $0.0$） | 无效用门控的纯预测误差 `MCU-1/5`（预期在通道 2 疯狂分裂） | 1. 通道 1 成功生长并达到效用误差 $< 3\times 10^{-4}$；<br>2. 通道 2 **零误生长率 $\ge 95\%$**；<br>3. 最终总参数量显著低于无门控对照组。 |
| **靶场 6B：效用反转动态开放皿** | Phase 1 仅通道 1 有用；Phase 2 突然反转，仅通道 2 决定生存回报 $U$ | 固定冻结掩码基线 | Phase 2 反转后快速感知 $\partial U / \partial \hat{y}_2$ 上升并解除抑制，自主生长拟合 $\sin(7x_2)$，效用恢复产率 $\ge 85\%$。 |