# SGFU_MCU_5：信息节周期校准、代谢修剪与持续学习稳态单元数学推导与实验规范

## 一、 理论基石与问题定位

在完成 MCU-1（精准正交生长）、MCU-2（正交直和隔离）、MCU-3（函数重心迁移与冲突分叉）与 MCU-4（门控记忆与真模型主动探测）的原子级验证后，面向“**具备持续学习并不断进行自我校准的类生物认知引擎**”这一终极目标，原顶层理论群（《指导思想》《基于动态中心偏置的自生长智能架构》《基于应力倒逼机制的结构演化机制》《GPT对于记忆的解释》）中尚有三项决定系统能否长期存活的核心机制未经过最小闭环校验：

1. **信息节（睡眠-觉醒双相重整）与去偏置语义巩固**：在连续非平稳任务流 $\mathcal{T}_1 \to \mathcal{T}_2 \to \dots$ 中，单纯在线更新必然导致灾难性遗忘或重心漂移；而 MCU-3 在 Phase 2（Target 3D）实证遗留了一个明确缺陷——`FuncDistill` 仍存在 `4.441e-03` 的残余遗忘，原因在于未在“信息节”内对共享函数与任务特异偏置执行**零均值规范化隔离**与**核心定式冻结（Core Freezing）**。
2. **代谢能耗剪枝（Metabolic Pruning）与结构复杂度守恒**：随持续学习推进，临时任务或局部过渡规律会触发 MCU-1 不断生长出新分支。若缺乏基于边际风险与计算能耗比的凋亡清理机制，系统参数将无界膨胀并引发高方差过拟合与算力枯竭。
3. **焦虑驱动的动态信息节节律调控（抗睡眠瘫痪边界）**：《指导思想》提出“焦虑高时加快信息节校准，稳定时放缓”。但若直接以原始瞬时误差 $\|\mathcal{L}_t\|$ 充当焦虑源，一旦外部环境突发纯白噪声方差跃迁（物理规律并未改变），系统将陷入无休止的误校准瘫痪（类似 MCU-1 中 `Naive ||grad||` 在 1B 靶场 100% 误分裂的致命缺陷）。

本最小闭环单元（MCU-5）严格推导**清醒适应—信息节重整闭环**的数学充要条件，并构建具备**解析紧凑下界、帕累托最优代价前沿与双反例证伪控制**的验证靶场。

---

## 二、 子机制 A：Wake-Sleep 信息节校准、零偏巩固与代谢凋亡

### 2.1 双相系统动力学与结构自由能泛函
设连续数据流由分段平稳且存在结构重现与演变的环境序列 $\{E_m\}_{m=1}^M$ 构成。系统状态 $\mathcal{S}_t = (\mathcal{C}_{\text{frozen}},\, f_{\text{core}},\, \mathcal{B}_{\text{plastic}},\, \mathcal{M}_{\text{epi}})$ 包含四个解耦部件：
* $\mathcal{C}_{\text{frozen}}$：**定式固件库**（已通过稳定性与正交贡献检验、参数冻结的多中心锚点骨干，支持余弦/功能冲突分叉）；
* $f_{\text{core}}(\cdot; \theta_c)$：**共享语义中心模型**（继承并吸收跨任务不变物理骨架，对应“拟态 $\to$ 定式”沉淀路径）；
* $\mathcal{B}_{\text{plastic}} = \{g_j\}_{j=1}^{K_t}$：**清醒期可塑泛化分支池**（按 MCU-1 样本拆分正交判据按需生长，配备各自特异偏置槽 $b_e$）；
* $\mathcal{M}_{\text{epi}}$：**有界容量情景摘要池**（固定上限 $N_{\text{mem}}$ 的蓄水池/关键惊喜度回放缓存，存留跨阶段代表性状态输入 $x$ 与稳态目标行为响应）。

定义系统全局**代谢自由能泛函**：
$$\mathcal{F}_{\text{meta}}(\mathcal{S}) = \underbrace{\mathbb{E}_{(x, y) \sim \mathcal{D}_{\text{hist}} \cup \mathcal{D}_{\text{curr}}}\left[\big(\hat{y}(x; \mathcal{S}) - y\big)^2\right]}_{\text{持续学习全史期望风险}} + \mu_{\text{cost}} \cdot \underbrace{\big(|P(f_{\text{core}})| + \sum_{j \in \mathcal{B}_{\text{plastic}}} |P(g_j)|\big)}_{\text{活跃代谢参数规模}}$$
其中 $\mu_{\text{cost}} > 0$ 为单位活跃参数的代谢维持成本。

### 2.2 信息节四重校准算子的充要设计
每次进入信息节（Sleep/Reorganization Phase），系统暂停在线激进探索，在独立校准留出集与情景回放池 $\mathcal{M}_{\text{epi}}$ 上依次执行以下四步不可交换的数学算子：

1. **算子 I：任务特异偏置剥离与零均值函数空间蒸馏（修正 MCU-3 残余遗忘）**  
   设当前周期模型预测可分解为共享函数项与任务特异常数偏置项 $\hat{y}_e(x) = f_{\text{shared}}(x) + b_e$。在向中心语义模型 $f_{\text{core}}$ 回写前，必须在探针分布 $P_{\text{probe}}$ 上显式执行**零均值规范化**：
   $$\tilde{f}_{\text{curr}}(x) = f_{\text{shared}}(x) - \mathbb{E}_{z \sim P_{\text{probe}}}[f_{\text{shared}}(z)]$$
   随后进行**函数输出空间中心蒸馏**（若新周期规范函数与所有既有定式中心余弦冲突 $\max_k \cos(\tilde{f}_{\text{curr}}, \tilde{f}_{\text{frozen}}^{(k)}) < \tau_{\text{cos}}$，则触发 MCU-3 式安全分叉新建中心槽，否则按平滑步长 $\eta_c \in (0, 1)$ 联合情景回放集蒸馏吸收）：
   $$\min_{\theta_c} \; (1 - \eta_c)\,\mathbb{E}_{x \sim \mathcal{M}_{\text{epi}}}\!\left[\big\| f_{\text{core}}(x; \theta_c) - f_{\text{core}}^{\text{prev}}(x) \big\|_2^2\right] + \eta_c\,\mathbb{E}_{x \sim P_{\text{probe}}}\!\left[\big\| f_{\text{core}}(x; \theta_c) - \tilde{f}_{\text{curr}}(x) \big\|_2^2\right]$$
   **定理 5.1（无漂移零偏巩固定理）**：当且仅当共享函数中心满足 $\mathbb{E}_{P_{\text{probe}}}[f_{\text{core}}] = 0$ 且历史经验通过 $\mathcal{M}_{\text{epi}}$ 函数输出锚定约束时，任务 $E_2$ 的常数偏置漂移 $\Delta b = b_{E_2} - b_{E_1}$ 与局部曲率扰动不会向 $f_{\text{core}}$ 泄漏，从而将 MCU-3 遗留的常数偏移遗忘压制至 $O(\sigma_{\epsilon}^2 / N_{\text{cal}})$。

2. **算子 II：边际风险—代谢能耗比凋亡剪枝（奥卡姆剃刀实现）**  
   在独立校准集 $\mathcal{D}_{\text{cal}}$ 上，计算每个可塑分支 $g_j \in \mathcal{B}_{\text{plastic}}$ 被切除后的精确边际风险增量：
   $$\Delta R_j = \widehat{\mathrm{MSE}}_{\mathcal{D}_{\text{cal}}}\big(\mathcal{S} \setminus \{g_j\}\big) - \widehat{\mathrm{MSE}}_{\mathcal{D}_{\text{cal}}}(\mathcal{S})$$
   执行代谢准入判定：
   $$\text{Prune}(g_j) \iff \Delta R_j < \mu_{\text{cost}} \cdot |P(g_j)|$$
   **物理语义**：包含两类必然被剪枝的冗余结构——① 已被算子 I 成功蒸馏吸收进 $f_{\text{core}}$ 的分支（此时 $\Delta R_j \to 0$）；② 仅服务于已失效旧瞬态干扰环境 $E_{\text{temp}}$ 的过期分支（回归稳态后 $\Delta R_j \le 0$）。唯有仍承担不可替代正交残差解释力的分支才保留存活。

3. **算子 III：定式固化与核心冻结（Core Freezing）**  
   对连续 $M_{\text{freeze}}$ 个信息节均保持高净贡献（$\Delta R_j > \tau_{\text{freeze}} \cdot \mu_{\text{cost}} |P(g_j)|$）且已稳定融入核心的功能子空间，将其标记为**定式态（Formal / Frozen）**并锁定参数梯度（$\nabla \theta_{\text{frozen}} \equiv 0$），仅允许后续环境通过微调残差分支与任务偏置槽 $b_e$ 适应，彻底根除长期长程记忆被冲毁的风险。

4. **算子 IV：情景摘要池重要性保真更新**  
   采用蓄水池采样（Reservoir Sampling）结合阶段边界关键帧锚定更新 $\mathcal{M}_{\text{epi}}$，防止新任务数据把早期任务在 $\mathcal{M}_{\text{epi}}$ 中的表征挤出归零。

---

## 三、 子机制 B：尺度不变焦虑势能与信息节动态节律自调控

### 3.1 原始误差触发的“睡眠瘫痪”反例证明
设流式任务在第 $t$ 窗口满足 $y_t = f_t^*(x_t) + \epsilon_t$，$\epsilon_t \sim \mathcal{N}(0, \sigma_{n,t}^2)$。
* 若采用朴素原始误差作为焦虑指标 $A_t^{\text{naive}} = \mathrm{EMA}(\mathcal{L}_t)$：当环境规律 $f_t^* \equiv f^*$ 完全不变、仅观测噪声方差突增（$\sigma_{n,t}: 0.02 \to 0.30$，即噪声方差放大 $225\times$）时，$A_t^{\text{naive}}$ 将发生剧烈尖峰并持续越过校准阈值，迫使系统在无结构赤字期反复中断运行进入休眠重整（**睡眠瘫痪 / Chatter**）。

### 3.2 尺度不变无偏焦虑势能（衔接 MCU-1 公理 1）
为实现“只对结构性分布漂移加速校准，对纯粹高噪声保持镇定”，必须在最近时间窗拆分 $W = (W_1, W_2)$ 上构造**噪声方差尺度不变的残差可解释度统计量**：
1. 在 $W_1$ 上对当前模型残差 $r_1 = y_{W_1} - \hat{y}_{W_1}$ 搜索最优单正交残差探针 $g^* \in \mathcal{G}$（与输入特征空间及已有结构正交）；
2. 在独立留出后半窗 $W_2$ 上计算无量纲相关比 $\hat{\gamma}_{W_2}$ 与高斯标准化 $z$ 统计量：
   $$\hat{\gamma}_{W_2} = \frac{\big|\frac{1}{|W_2|}\sum_{i \in W_2} r_i g_{\perp}^*(x_i)\big|}{\sqrt{\frac{1}{|W_2|}\sum_{i \in W_2} r_i^2 + \varepsilon_r}\cdot \sqrt{\frac{1}{|W_2|}\sum_{i \in W_2} g_{\perp}^*(x_i)^2 + \varepsilon_g}}, \qquad Z_t = \sqrt{|W_2|} \cdot \hat{\gamma}_{W_2}$$
3. **定理 5.2（噪音免疫与漂移敏感性）**：
   * 在纯随机噪声无论放大多少倍的阶段（$\mathbb{E}[r \mid x] = 0$），由于分子与分母均同阶线性正比于 $\sigma_{n,t}$，$Z_t$ 的渐近分布恒为半正态 $|\mathcal{N}(0, 1)|$，与噪声幅度 $\sigma_{n,t}$ **严格尺度无关**；
   * 一旦发生真实物理规律突变或结构漂移（$\Delta f(x) \neq 0$），$Z_t$ 按 $O(\sqrt{|W_2|} \cdot \frac{\|\Delta f\|_{L^2}}{\sigma_{n,t}})$ 迅速越过显著界 $z_{1-\alpha}$。
4. **焦虑势能与自适应节律映射**：
   $$A_t = (1 - \gamma_A) A_{t-1} + \gamma_A \cdot \max\big(0,\, Z_t - z_{\text{crit}}\big)$$
   $$\Delta \tau_{\text{sec}}(A_t) = \text{clamp}\left(\Delta \tau_{\max} - (\Delta \tau_{\max} - \Delta \tau_{\min}) \cdot \sigma\big(\kappa(A_t - A_{\text{mid}})\big),\, \Delta \tau_{\min},\, \Delta \tau_{\max}\right)$$
   当且仅当距离上次信息节经过 $\Delta \tau \ge \Delta \tau_{\text{sec}}(A_t)$ 时触发一次信息节；系统由此自动实现：**稳态期低频省能耗，突变期高频快自愈，高噪期零误触不瘫痪**。

### 3.3 帕累托最优总代价判据
定义在含突变与高噪干扰的长流 $t = 1 \dots T_{\text{stream}}$ 上的总综合代价：
$$\mathcal{J}_{\text{total}} = \sum_{t=1}^{T_{\text{stream}}} \mathrm{MSE}_t^{\text{online}} + C_{\text{sec}} \cdot N_{\text{sec}}$$
其中 $C_{\text{sec}} > 0$ 为每次触发信息节中断与计算的固定周期开销，$N_{\text{sec}}$ 为总触发次数。自适应节律模型必须在 $\mathcal{J}_{\text{total}}$ 上同时严格低于固定高频基线（$N_{\text{sec}}$ 过多）与固定低频基线（突变期 $\sum \mathrm{MSE}_t$ 过高），形成帕累托支配（Pareto Dominance）。

---

## 四、 最小实验构建约束与数学直接验证解

### 4.1 工程构造必需约束（反作弊与因果闭环）
1. **禁止全量无限重放缓冲**：情景摘要池严格限制容量 $N_{\text{mem}} = 128$（远小于全流总样本数 $N_{\text{stream}} > 10000$），逼迫系统必须通过信息节算子 I 将规律压缩固化入共享骨干参数与冻结结构，杜绝靠保存全部历史数据集作弊。
2. **强制跨任务零样本回测**：任务从 $E_1 \to E_2 \to E_3 \to E_1^{\text{revisit}}$ 切换时，必须在切换到 $E_1^{\text{revisit}}$ 的**第 0 步（未经任何新梯度更新前）**立即评估对 $E_1$ 和 $E_2$ 的测试误差，彻底封堵“靠快速微调假装没遗忘”的伪持续学习。
3. **无人工阶段标签提示**：在靶场 5B 的非平稳流中，严禁向模型传入“当前处于阶段 I/II/III”或当前噪声方差 $\sigma_{n,t}$ 的真实标签；模型仅能从流式样本 $(x_t, y_t)$ 内部计算 $Z_t$ 与 $A_t$。
4. **强制因果损毁（Lesion）接口**：
   * `LESION_NO_CONSOLIDATE`：保留情景池但不执行信息节函数蒸馏与核心冻结；
   * `LESION_NO_PRUNE`：执行信息节蒸馏但锁死 $\mu_{\text{cost}} = 0$（关闭代谢剪枝）；
   * `CONTROL_NAIVE_ANXIETY`：替换 $Z_t$ 为未扣除噪声方差的原始损失触发器。

### 4.2 双靶场验证表与解析判据（统一 $N = 64$ 独立随机种子）

| 测试靶场 | 关键参数与理论解析边界 | 直接数学验证指标与通关判据（$N=64$, $Y(\phi) \ge 85\%$） |
| :--- | :--- | :--- |
| **靶场 5A：非平稳循环流信息节校准皿**<br>*(Wake-Sleep Consolidation & Metabolic Pruning)* | 流序列：$E_1$（基准非线性核心 $+ b_1$）$\to E_2$（同物理核心 $+ b_2$ 与微扰）$\to E_3$（引入瞬态高阶正交项 $h_{\text{temp}}$）$\to E_1^{\text{revisit}}$（恢复 $E_1$，$h_{\text{temp}}$ 消失）；附加冲突核检验 $E_{\text{conflict}} = -f_{\text{core}}^*$；观测底噪 $\sigma_\epsilon = 0.02$（$\sigma_\epsilon^2 = 4\times 10^{-4}$）；理论最小充分结构节点数为 $K^*$ | 1. **零样本抗遗忘**：流末回归 $E_1$（更新前）与 $E_2$ 零样本测试误差 $\mathrm{MSE}_{E_1,\text{after}} \le 1.5\times 10^{-3}$、$\mathrm{MSE}_{E_2,\text{after}} \le 2.5\times 10^{-3}$（显著击败无信息节纯在线基线 $\ge 10\times$，并消除 MCU-3 常数偏移残余遗忘）；<br>2. **代谢紧凑性与精简回缩**：在 $E_3$ 阶段按需生长以适配 $h_{\text{temp}}$（$\mathrm{MSE}_{E_3} < 2\times 10^{-3}$），回归 $E_1^{\text{revisit}}$ 经过信息节后，过期瞬态分支凋亡剪枝率 $\ge 90\%$，最终活跃参数规模收敛至理论最小充分规模的 $1.3\times$ 以内（明显低于关闭剪枝基线）；<br>3. **冲突安全分叉**：面对 $E_{\text{conflict}}$ 触发多中心分叉，不发生均值塌缩（$E_1 + E_{\text{conflict}}$ 联合误差 $< 2\times 10^{-3}$）；<br>4. **因果损毁校验**：`LESION_NO_CONSOLIDATE` 导致 $E_1$ 遗忘跳回高误差区；`NaiveReset` 清零基线无法保留 $E_1, E_2$；`LESION_NO_PRUNE` 导致代谢自由能 $\mathcal{F}_{\text{meta}}$ 显著恶化。 |
| **靶场 5B：尺度不变焦虑节律与高噪免疫皿**<br>*(Dynamic Rhythm & Anti-Chatter Control)* | 三段无提示流（每段 $T_k = 1200$ 步）：<br>• **Phase I（稳态低噪期）**：$\sigma_n = 0.02$，规律不变；<br>• **Phase II（结构漂移期）**：底层算子发生非光滑非线性突变，$\sigma_n = 0.02$；<br>• **Phase III（高白噪反例期）**：结构恢复/稳定，但观测噪声跃迁 $10\times$ 至 $\sigma_n = 0.20$（$\sigma_n^2 = 0.04$） | 1. **阶段 II 快速自愈**：突变后在线遗憾显著低于 `Fixed_LowFreq` 基线（降幅 $\ge 40\%$），触发动态加速校准；<br>2. **阶段 III 高噪声零误触免疫**：`CONTROL_NAIVE_ANXIETY` 在 Phase III 误触发率高企导致无效校准次数暴增（睡眠瘫痪率 $\ge 90\%$）；而尺度不变 `Adaptive_NoiseAware_Section` 在 Phase III 的误触发抑制率 $\ge 95\%$；<br>3. **帕累托总代价支配**：自适应节律模型在总综合代价 $\mathcal{J}_{\text{total}} = \sum \mathrm{MSE}_t + C_{\text{sec}} N_{\text{sec}}$ 上同时严格优于 `Fixed_LowFreq`、`Fixed_HighFreq` 与 `Naive_RawError` 三组基线（胜率产率 $Y(\phi) \ge 85\%$）。 |