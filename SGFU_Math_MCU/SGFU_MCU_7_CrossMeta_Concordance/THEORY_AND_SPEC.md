# SGFU_MCU_7：跨元协和（Cross-Meta Concordance）与母子拓扑重整数学推导与实验规范

## 一、 理论基石与问题定位

在现实开放世界的学习流中，智能体接触知识的顺序往往是**自底向上、先窄后宽**的：
1. **先学子样本空间 $\Omega_{\text{sub}}$**：智能体在局部受限域内学习，由于缺少全局参照，系统会把局部规律与全局共性混在一起，固化为当前的“核心（Core）”。
2. **后遇母空间 $\Omega_{\text{mother}} \supset \Omega_{\text{sub}}$**：当视野扩大到整个母空间时，系统发现过去奉为核心的结构其实只是母规律在 $\Omega_{\text{sub}}$ 上的**特例**（即 $f_{\text{sub}}(x) = f_{\text{mother}}(x) + \Delta_{\text{sub}}(x)$）。

**现有 `MCU-3 / MCU-5` 的局限**：
* 若执行**定式冻结（MCU-5 算子 III）**，旧核心锁死，无法吸收更简洁通用的母规律；
* 若执行**冲突分叉（MCU-3/5）**，母规律会作为平级兄弟 `core_slot[1]` 与 `core_slot[0]` 并列存在——造成**知识层级错乱（母子变平级）**、参数冗余翻倍，且丢失“母干 $\to$ 子枝”的联想迁移通路。

**核心命题（跨元协和）**：系统必须在信息节期间具备**关联发现与拓扑重构能力**——当检测到新接触的母规律能够以更低全局描述长度涵盖旧子核心时，**打破平级并列，将旧核心解冻降级为附着在母核心之下的条件差值分支，将母规律升位为新的上位核心，并重组联想路由通路**。

---

## 二、 严谨数学推导

### 2.1 非对称包含关系（Subsumption）的形式化判据
设已有冻结核心 $f_{\text{old}}$ 在历史子域 $\Omega_{\text{sub}}$ 上训练得到，当前系统在更广域 $\Omega_{\text{mother}}$（包含 $\Omega_{\text{sub}}$ 与新区域 $\Omega_{\text{ext}} = \Omega_{\text{mother}} \setminus \Omega_{\text{sub}}$）上发现候选项 $f_{\text{cand}}$。

定义**跨元包含度判据（区别于对称余弦冲突）**：
1. **广域简约性**：$f_{\text{cand}}$ 在 $\Omega_{\text{mother}}$ 上的全局自由能低于继续维持局部外推或新建独立大网络的代价；
2. **子域差值可压缩性（母子可分解性）**：在子域 $\Omega_{\text{sub}}$ 的情景回放样本 $\mathcal{M}_{\text{sub}}$ 上，定义差值残差：
   $$\Delta_{\text{sub}}(x) := f_{\text{old}}(x) - f_{\text{cand}}(x), \qquad x \in \Omega_{\text{sub}}$$
   若残差模型描述长度 $|P(\Delta_{\text{sub}})| + |P(f_{\text{cand}})|$ 严格小于平级双核心 $|P(f_{\text{old}})| + |P(f_{\text{cand}})|$ 且存在显著共享投影（$\langle f_{\text{old}}, f_{\text{cand}} \rangle_{L^2(\Omega_{\text{sub}})} > 0$ 且 $\Delta_{\text{sub}}$ 在 $\Omega_{\text{ext}}$ 上门控关断），则判定 **$f_{\text{cand}}$ 为上位母元，$f_{\text{old}}$ 为下位子元**。

### 2.2 信息节第五算子：母升子降（Core Promotion & Residual Demotion）
当触发跨元协和重构时，信息节执行三步不可交换的拓扑重写：
1. **核心升位（Promotion）**：
   $$f_{\text{core}}^{\text{new}} \longleftarrow f_{\text{cand}}$$
   （若旧核心处于冻结态，仅在满足母子包含度验证后执行**受控解冻替换**，并锁定母核心在 $\Omega_{\text{mother}}$ 上的全局不变性。）
2. **子元降级与差值重参数化（Demotion）**：
   将原 $f_{\text{old}}$ 改写为挂接在母核心之下的条件门控子分支 $g_{\text{sub}}(x) \approx \sigma(w_g^T x + b_g)\,\Delta_{\text{sub}}(x)$，使其仅在 $\Omega_{\text{sub}}$ 内激活输出 $\Delta_{\text{sub}}(x)$，而在 $\Omega_{\text{ext}}$ 内门控闭合归零。
3. **联想通路重组（Associative Re-wiring）**：
   重建路由映射：
   $$\hat{y}(x) = f_{\text{core}}^{\text{new}}(x) + \sum_{k} \mathbb{I}_{\text{gate}, k}(x)\, g_{\text{sub}, k}(x)$$
   使得未来遇到 $\Omega_{\text{mother}}$ 中任意新子域 $\Omega_{\text{sub2}}$ 时，可直接复用 $f_{\text{core}}^{\text{new}}$ 仅生长轻量差值支路，而无需重新发现母规律。

**定理 7.1（层级重整的 MDL 与零遗忘定理）**：在无损差值重构条件下，$\forall x \in \Omega_{\text{sub}}$，$f_{\text{core}}^{\text{new}}(x) + g_{\text{sub}}(x) \equiv f_{\text{old}}(x) + O(\varepsilon_{\text{fit}})$，子域记忆零退化；同时由于母干已被抽提至唯一上位核心，后续多子域扩增的参数增长复杂度由平级分叉的 $O(K \cdot |P_{\text{core}}|)$ 降为 $O(|P_{\text{core}}| + K \cdot |P_{\Delta}|)$。

---

## 三、 最小实验靶场与防作弊验证规范（$N = 64$ 种子）

### 3.1 逆向课程与防作弊约束
1. **强制“先子后母”逆序**：阶段 1 严禁暴露 $\Omega_{\text{ext}}$ 样本，逼迫模型在子域内冻结局部混合核心；
2. **禁止保留全部历史子域全集**：仅允许使用有界情景摘要 $\mathcal{M}_{\text{sub}}$（$N_{\text{mem}} \le 128$）完成差值重参数化。

### 3.2 验证靶场判据（要求产率 $Y(\phi) \ge 85\%$）
| 靶场 | 数学构造 | 对照组 | 通关判据 |
| :--- | :--- | :--- | :--- |
| **靶场 7A：逆序母子重构皿** | • **Phase 1（子域 $\Omega_{\text{sub}}=[0.2, 1.0]$）**：$y = 2\tanh(1.5x) + 0.8\sin(5x)$（学完并冻结为局部核心）；<br>• **Phase 2（母域 $\Omega_{\text{mother}}=[-1.0, 1.0]$）**：在 $[-1.0, 0.2)$ 暴露纯母规律 $y = 2\tanh(1.5x)$；<br>• **Phase 3（新子域 $\Omega_{\text{sub2}}=[-1.0, -0.2]$）**：引入新局部特例 $2\tanh(1.5x) - 0.6\cos(4x)$ | 1. **永冻核心基线**：冻结后无法修正母域；<br>2. **平级分叉基线**：保留双平行核心，不发生母升子降 | 1. Phase 2 触发跨元协和：母规律升位为唯一 `Mother Core`，原冻结核心降级为带门控的 $\Delta_{\text{sub}}$ 分支；<br>2. 全域（含 $\Omega_{\text{sub}}$ 回测）MSE $< 1.5\times 10^{-3}$；<br>3. Phase 3 仅生长轻量差值支路即可适配，总活跃参数显著低于平级分叉基线。 |
| **靶场 7B：伪包含反例（防误重构）** | Phase 1 与 Phase 2 为真正互斥冲突规律（$y_1 = 2\tanh(1.5x)$ vs $y_2 = -2\tanh(1.5x)$，非母子关系） | 强制合并基线 | 正确拒绝母升子降，退回 `MCU-3` 冲突分叉，保持双核心不塌缩（双域 MSE $< 2\times 10^{-3}$）。 |