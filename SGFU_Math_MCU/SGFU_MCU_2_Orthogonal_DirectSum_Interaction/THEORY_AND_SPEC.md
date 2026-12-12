# SGFU_MCU_2：正交直和与低秩跨空间交互单元数学推导与实验规范

## 一、 理论基石与核心问题

本最小闭环单元（MCU-2）锚定《正交多空间信息表示与转码框架（正交直和计算规则）》，核心旨在解决该文档第 12–17 节提出的关键开放问题：
> **核心问题**：单纯的正交直和 $H = \bigoplus_{i=1}^n{}^\perp V_i$ 在线性代数上等价于特征拼装与分块对角计算，能够严格隔离异构空间但**自身无法产生跨空间协同计算**；而引入全张量积 $V_i \otimes V_j$ 会导致维数灾难。系统如何在保持各空间几何结构无损与局部计算零干扰的同时，以低复杂度实现有意义的跨空间交互并产生优于普通拼接网络的表示/泛化能力？

---

## 二、 严谨数学推导

### 2.1 正交直和嵌入与算子迁移的代数恒等式
设有 $n$ 个异构内积空间 $(V_i, \langle \cdot, \cdot \rangle_i)$，维度为 $d_i$。构造统一希尔伯特计算空间为外直和：
$$H = V_1 \oplus^\perp V_2 \oplus^\perp \cdots \oplus^\perp V_n, \qquad \dim(H) = \sum_{i=1}^n d_i$$
定义等距嵌入算子 $T_i : V_i \to H$ 与正交投影算子 $P_i : H \to V_i$，满足：
1. **等距保范性**：$\langle T_i x, T_i y \rangle_H = \langle x, y \rangle_i \implies \|T_i x\|_H = \|x\|_i$；
2. **互正交与双正交解耦**：$P_i T_j = \delta_{ij} I_{V_i}$，且统一编码 $\Phi(x_1,\dots,x_n) = \sum_{i=1}^n T_i x_i$ 满足唯一无损可逆解码 $x_i = T_i^{-1} (T_i P_i \Phi) = P_i \Phi$。

对于每个子空间的内部计算规则（算子）$A_i : V_i \to V_i$，定义其在统一空间上的迁移算子：
$$\widetilde{A}_i := T_i A_i P_i : H \to H, \qquad \widetilde{A}_{\text{intra}} := \sum_{i=1}^n \widetilde{A}_i$$

#### 定理 2.1（局部算子跨空间零干扰定理）
在统一表示 $X = \sum_{j=1}^n T_j x_j$ 下，子空间内部协同运算满足严格独立性：
$$P_k \left(\widetilde{A}_{\text{intra}}(X)\right) = \sum_{i=1}^n P_k T_i A_i P_i \left(\sum_{j=1}^n T_j x_j\right) = \sum_{i=1}^n \delta_{ki} A_i x_i = A_k x_k$$
由此直接推得跨空间敏感度矩阵（雅可比矩阵）的严格零泄漏恒等式：
$$\frac{\partial \big(P_k \widetilde{A}_{\text{intra}}(X)\big)}{\partial x_j} \equiv \mathbf{0} \quad (\forall j \neq k)$$
这意味着对空间 $j$ 的任意分布漂移或大扰动，绝不会污染空间 $k$ 的内部推演规则。

### 2.2 纯直和的表达力缺陷与跨空间耦合的必要性

#### 命题 2.2（纯直和映射的加性不可分下界）
若一个预测目标 $y = F(x_1, x_2)$ 在局部存在非零二阶混合偏导数（Cross-Derivative），即存在集合 $\Omega$ 使得：
$$\left\|\frac{\partial^2 F(x_1, x_2)}{\partial x_1 \partial x_2}\right\|_F > 0 \quad ((x_1, x_2) \in \Omega)$$
则任何仅由直和叠加构成的函数类 $F_{\text{add}}(x_1, x_2) = g_1(P_1 X) + g_2(P_2 X)$ 其混合二阶偏导数恒为零，无法逼近该耦合项，存在严格的不可约逼近误差下界。

### 2.3 低秩双线性跨空间桥接（规避张量积维数爆炸）
为了在保持直和基底无损的同时引入交互算子 $C : T_i(V_i) \times T_j(V_j) \to H$，考虑全张量积交互空间 $V_1 \otimes V_2$ 上的双线性映射 $\mathcal{B}(x_1, x_2) = \mathcal{W} \times_1 x_1 \times_2 x_2$（其中三阶张量 $\mathcal{W} \in \mathbb{R}^{d_{\text{out}} \times d_1 \times d_2}$ 的参数量为 $O(d_1 d_2 d_{\text{out}})$，在多空间组合时呈指数爆炸 $\prod_i d_i$）。

引入**秩-$R$ CP 分解双线性交互算子（Low-Rank Bilinear Interaction）**：
$$C_R(T_1 x_1, T_2 x_2) := \sum_{r=1}^{R} \big(\langle u_r, P_1 X \rangle_1 \cdot \langle v_r, P_2 X \rangle_2\big) \, w_r$$
其中 $u_r \in V_1$，$v_r \in V_2$，$w_r \in H_{\text{out}}$。

#### 定理 2.3（低秩复杂度与交互完备性边界）
1. **参数复杂度缩减**：算子 $C_R$ 的参数规模为 $O(R(d_1 + d_2 + d_{\text{out}}))$，仅随各空间维度线性增长，彻底消除乘积爆炸。
2. **表达完备性条件**：任意耦合强度矩阵 $M \in \mathbb{R}^{d_1 \times d_2}$ 所诱导的双线性映射，当且仅当交互秩满足 $R \ge \mathrm{rank}(M)$ 时，存在精确重构使逼近误差为零。
3. **总计算闭环形式**：统一空间演化算子扩展为“直和内算子 $+$ 受控低秩跨空间桥接”：
   $$Y_{\text{out}}(X) = \sum_{i=1}^n T_i A_i P_i X + \sum_{i < j} C_{R, ij}(T_i P_i X, T_j P_j X)$$

### 2.4 组合分布外（OOD）泛化优势证明与归纳偏置适用边界

#### 2.4.1 多项式/双线性外推机制及归纳偏置限定
记标准拼接 MLP 为 $f_{\text{MLP}}([x_1; x_2]) = W_2 \sigma(W_1 [x_1; x_2] + b_1)$。当目标满足线性内算子与低秩双线性交叉时，若训练支撑集仅覆盖局部正象限，MLP 因隐层激活函数在未见象限的非线性折弯而失效；而正交直和 + 低秩双线性模型因与真值函数处于同构多项式空间，在各子空间满秩覆盖下满足精确全局外推。

**严谨边界声明**：必须明确指出，仅凭纯线性 $A_1, A_2$ 的外推测试只证明了“结构在归纳偏置恰好匹配双线性目标族时的优势”；一旦跨空间耦合为强非线性（如碰撞判据 $\|x_1 - x_2\| < \delta$ 或 $\sin(x_1^T x_2)$），纯双线性结构将出现不可约表达赤字。

#### 2.4.2 剥离线性外推红利的严格检验：L 型支撑集非线性组合泛化定理
为证明正交直和在**非线性子空间算子**下依然具备非平凡组合优势，构造 **L 型训练支撑集（L-Shaped Compositional Support）**：
$$\mathcal{S}_{\text{train}} = \big(\mathcal{X}_1^{\text{all}} \times \mathcal{X}_2^{+}\big) \cup \big(\mathcal{X}_1^{+} \times \mathcal{X}_2^{\text{all}}\big), \qquad \mathcal{S}_{\text{test-OOD}} = \mathcal{X}_1^{-} \times \mathcal{X}_2^{-}$$
其中 $\mathcal{X}_i^{\text{all}} = \mathcal{X}_i^+ \cup \mathcal{X}_i^-$（如 $[-1, -0.2]^2 \cup [0.2, 1]^2$）。在此设定下：
* **边缘分布完备**：训练期系统已见过 $\mathcal{X}_1^-$ 与 $\mathcal{X}_2^-$ 的全部分段非线性域（不依赖线性外推假设），即使 $A_1(x_1), A_2(x_2)$ 为非线性函数（如 $A_1(x_1) = \sin(x_1)$），也可分别在 $\mathcal{X}_1^{\text{all}} \times \mathcal{X}_2^+$ 和 $\mathcal{X}_1^+ \times \mathcal{X}_2^{\text{all}}$ 内被充分拟合。
* **联合象限缺失**：共同负象限 $\mathcal{X}_1^- \times \mathcal{X}_2^-$ 从未在训练集中共同出现。拼接 MLP 将 $(x_1, x_2)$ 混入同一非线性超平面，因联合激活区域未被训练样本约束而在 $\mathcal{S}_{\text{test-OOD}}$ 出现系统性偏差；而正交直和 + 双线性桥接在各自子空间独立辨识非线性 $A_1, A_2$ 及投影矢量 $u_r, v_r$，在未见联合象限仍能达到**零组合泛化误差**。

---

## 三、 实验构建需要与数学直接验证解

### 3.1 工程构造必需约束
1. **显式子空间投影门控**：嵌入映射 $T_i$ 与解码投影 $P_i$ 必须满足正交条件（如分块等距矩阵或经 QR/Gram-Schmidt 维持正交性），严禁任意线性层混叠后直接声明正交直和。
2. **可开关交互通道**：必须支持关闭交互项 $C_R \equiv 0$（退化为纯直和基准）与开启低秩交互项 $R = 1, 2, 4$ 进行消融比较。
3. **禁止使用通用非线性黑盒替换 $C_R$**：如果跨空间融合直接接入深层 MLP，将会破坏代数分解性并退化回普通多模态拼接网络。

### 3.2 最小测试模型与直接数学验证解
构建最小二空间耦合系统：$V_1 = \mathbb{R}^2$，$V_2 = \mathbb{R}^2$，嵌入空间 $H = \mathbb{R}^4$，分三套靶场进行梯度验证与边界测绘：
* **靶场 2A（双线性基础系统）**：$y = A_1 x_1 + A_2 x_2 + (u_{\text{true}}^T x_1)(v_{\text{true}}^T x_2)$；
* **靶场 2B（非线性内算子 L 型组合系统）**：$y = \tanh(W_1 x_1) + \sin(W_2 x_2) + (u_{\text{true}}^T x_1)(v_{\text{true}}^T x_2)$，仅在 L 型联合支撑集训练；
* **靶场 2C（非双线性强耦合边界反例）**：$y = A_1 x_1 + A_2 x_2 + \sin\big(3(u_{\text{true}}^T x_1)(v_{\text{true}}^T x_2)\big)$，用于测绘低秩双线性近似的表达上限。

| 验证维度与性质分类 | 数学验证公式 / 测试方法 | 直接解析真值与通过标准 |
| :--- | :--- | :--- |
| **1. 等距与无损性（实现校验）** | $\varepsilon_{\text{iso}} = \max_i \| \langle T_i x, T_i y \rangle_H - \langle x, y \rangle_i \|$；$\varepsilon_{\text{rec}} = \max_i \|P_i \Phi(x) - x_i\|_2$（注：此为代数实现正确性单元测试） | 机器浮点精度下 $\varepsilon_{\text{iso}} < 10^{-12}$，$\varepsilon_{\text{rec}} < 10^{-12}$。 |
| **2. 零干扰隔离性（实现校验）** | 对 $x_1$ 施加 $10^3$ 倍幅值阶跃扰动，测量纯直和通道 $P_2 \widetilde{A}_{\text{intra}} X$ 的变化量 | $\Delta (P_2 \widetilde{A}_{\text{intra}} X) \equiv 0$，雅可比混合块严格为零。 |
| **3. 跨空间交互必要性（靶场 2A）** | 对比纯直和（$C_R = 0$）与梯度训练的秩-$1$ 交互模型（$R = 1$）在完整分布下的误差 | 纯直和误差卡死在 $\mathrm{Var}[(u_{\text{true}}^T x_1)(v_{\text{true}}^T x_2)]$ 解析下界；$R=1$ 误差 $< 10^{-8}$。 |
| **4. L 型非线性组合 OOD 优势（靶场 2B）** | 仅在 L 型支撑集 $\mathcal{S}_{\text{train}}$ 训练，在未见共同负象限 $\mathcal{S}_{\text{test-OOD}} = [-1, -0.2]^2 \times [-1, -0.2]^2$ 上与参数量 $\ge$ 本模型的 4 层 `ResidualMLP` 对比 | 剥离线性外推红利后，本结构在 $\mathcal{S}_{\text{test-OOD}}$ 的误差保持在子空间拟合基线（$< 10^{-4}$），显著优于联合拼接 `ResidualMLP` 的组合外推误差。 |
| **5. 适用边界测绘（靶场 2C 反例）** | 固定 $A_1, A_2$ 为线性且交互为双线性 $R=1$，测试在强非线性跨空间耦合下是否如命题 2.2 预期出现不可约误差 | 实测存在非零误差下界（对应高阶泰勒耦合残余），诚实界定纯双线性交互的理论边界，需交由 MCU-1 生长非线性跨空间基元接管。 |