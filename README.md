# 大模型 + 强化学习论文精选（2023 至今）

> 最近更新：2026-12-28　|　推荐落地 169 篇 · 方法新颖 164 篇 · 已审阅 470 篇（排除 34 篇）

来源：NeurIPS / ICML / ICLR / ACL / EMNLP / NAACL / AAAI / IJCAI 录用论文，以及高引用 arXiv 预印本。每周一自动增量更新。

## 筛选标准

1. **召回**：标题/摘要同时命中大模型与强化学习关键词（RLHF、RLVR、GRPO、DPO、奖励模型等）。
2. **初筛打分**：开源代码、主流基准量化结果、效率/工程收益、Oral/Spotlight、引用增速（Semantic Scholar）为正向信号；立场/愿景类表述、缺少实验证据为负向信号；综述与 Position 论文直接排除。
3. **人工审阅**：逐篇阅读摘要并分级——
   - **A 推荐落地**：方法可复现、工程代价可控、已有开源实现或被工业界广泛采用；
   - **B 方法新颖**：提出新的目标函数/算法/训练范式，具备实证支撑，但落地成熟度尚待验证；
   - **C 参考**：技术报告、领域专用或分析性工作，作为背景参考；
   - **X 排除**：与主题弱相关、缺乏实证或明显夸大，不进入列表。

表中「引用」为 Semantic Scholar 引用数（更新日快照），「代码」指摘要或会议页面给出了开源链接。

## 目录

- [推理RL算法](#推理rl算法)（89）
- [RLHF/偏好对齐](#rlhf偏好对齐)（54）
- [奖励模型/PRM](#奖励模型prm)（46）
- [Agent/工具RL](#agent工具rl)（87）
- [训练系统/效率](#训练系统效率)（35）
- [多模态RL](#多模态rl)（56）
- [分析/实证](#分析实证)（42）
- [数据集/基准](#数据集基准)（9）
- [技术报告](#技术报告)（18）

## 推理RL算法

| 评级 | 论文 | 会议/来源 | 引用 | 代码 | 要点 |
|---|---|---|---|---|---|
| A 推荐落地 | [DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models](https://arxiv.org/abs/2402.03300) | arXiv 2024 | 12585 |  | DeepSeekMath：提出 GRPO，奠定当前 RLVR 主流算法 |
| A 推荐落地 | [DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning](https://arxiv.org/abs/2501.12948) | Nature 2025 | 6825 |  | DeepSeek-R1：纯 RL 激发推理能力，RLVR 范式奠基 |
| A 推荐落地 | [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://openreview.net/forum?id=2a36EMSSTp) [arXiv](https://arxiv.org/abs/2503.14476) | NeurIPS 2025 | 3648 | ✓ | DAPO：Clip-Higher、动态采样、token 级损失、超长惩罚，完整开源可复现 |
| A 推荐落地 | [Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071) | arXiv 2025 | 924 |  | GSPO：序列级重要性比率与裁剪，稳定 MoE RL，Qwen3 采用 |
| A 推荐落地 | [Beyond the 80/20 Rule: High-Entropy Minority Tokens Drive Effective Reinforcement Learning for LLM Reasoning](https://openreview.net/forum?id=yfcpdY4gMP) [arXiv](https://arxiv.org/abs/2506.01939) | NeurIPS 2025 | 732 |  | 仅对 20% 高熵分叉 token 计算梯度即可匹敌/超越全量 RLVR |
| A 推荐落地 | [Training Language Models to Self-Correct via Reinforcement Learning](https://openreview.net/forum?id=2025-Oral--3518-b401f1b4) [arXiv](https://arxiv.org/abs/2409.12917) | ICLR 2025 Oral | 564 |  | SCoRe：多轮在线 RL 训练自我纠错，无需外部监督 |
| A 推荐落地 | [The Entropy Mechanism of Reinforcement Learning for Reasoning Language Models](https://arxiv.org/abs/2505.22617) | arXiv 2025 | 546 |  | 策略熵坍缩规律与 Clip-Cov/KL-Cov 干预，直接改善 RLVR 扩展 |
| A 推荐落地 | [rStar-Math: Small LLMs Can Master Math Reasoning with Self-Evolved Deep Thinking](https://openreview.net/forum?id=5zwF1GizFa) [arXiv](https://arxiv.org/abs/2501.04519) | ICML 2025 Oral | 401 | ✓ | SLM+MCTS+PRM 自进化，开源，小模型数学推理达 o1 水平，流程可复现 |
| A 推荐落地 | [Learning to Reason under Off-Policy Guidance](https://openreview.net/forum?id=vO8LLoNWWk) [arXiv](https://arxiv.org/abs/2504.14945) | NeurIPS 2025 | 396 |  | LUFFY：离线强轨迹引导 + 在线 rollout 混合 RLVR，提升上限 |
| A 推荐落地 | [Step-DPO: Step-wise Preference Optimization for Long-chain Reasoning of LLMs](https://arxiv.org/abs/2406.18629) | arXiv 2024 | 325 | ✓ | Step-DPO：步级偏好优化长链数学推理，数据高效，开源 |
| A 推荐落地 | [VAPO: Efficient and Reliable Reinforcement Learning for Advanced Reasoning Tasks](https://arxiv.org/abs/2504.05118) | arXiv 2025 | 301 |  | VAPO：基于 value 的 PPO 增强，AIME 60.4，训练稳定 |
| A 推荐落地 | [GDPO: Group reward-Decoupled Normalization Policy Optimization for Multi-reward RL Optimization](https://arxiv.org/abs/2601.05242) | arXiv 2026 | 277 |  | GDPO：多奖励分别归一化，解决 GRPO 多奖励优势坍缩，改动小 |
| A 推荐落地 | [Logic-RL: Unleashing LLM Reasoning with Rule-Based Reinforcement Learning](https://arxiv.org/abs/2502.14768) | arXiv 2025 | 259 |  | Logic-RL：逻辑谜题规则奖励 RL，配方简单可复现 |
| A 推荐落地 | [VinePPO: Refining Credit Assignment in RL Training of LLMs](https://openreview.net/forum?id=Myx2kJFzAn) [arXiv](https://arxiv.org/abs/2410.01679) | ICML 2025 | 240 |  | VinePPO：蒙特卡洛估计替代 value 网络，信用分配更准确 |
| A 推荐落地 | [ProRL: Prolonged Reinforcement Learning Expands Reasoning Boundaries in Large Language Models](https://openreview.net/forum?id=YPsJha5HXQ) [arXiv](https://arxiv.org/abs/2505.24864) | NeurIPS 2025 | 230 |  | ProRL：KL 控制与参考策略周期重置支撑长时 RL，实证扩展推理边界，并开源 1.5B 模型 |
| A 推荐落地 | [GPG: A Simple and Strong Reinforcement Learning Baseline for Model Reasoning](https://openreview.net/forum?id=inccdtfx8x) [arXiv](https://arxiv.org/abs/2504.02546) | ICLR 2026 | 187 | ✓ | GPG：去 critic/参考模型/KL 的极简策略梯度基线 |
| A 推荐落地 | [Reasoning Gym: Reasoning Environments for Reinforcement Learning with Verifiable Rewards](https://openreview.net/forum?id=GqYSunGmp7) [arXiv](https://arxiv.org/abs/2505.24760) | NeurIPS 2025 Spotlight | 183 |  | Reasoning Gym：100+ 可调难度程序化 RLVR 环境 |
| A 推荐落地 | [A Minimalist Approach to LLM Reasoning: from Rejection Sampling to Reinforce](https://arxiv.org/abs/2504.11343) | arXiv 2025 | 164 |  | 证明拒绝采样基线 RAFT++ 可与 GRPO 匹敌，提出过滤全错/全对样本的 Reinforce-Rej，实现极简 |
| A 推荐落地 | [REINFORCE++: Stabilizing Critic-Free Policy Optimization with Global Advantage Normalization](https://arxiv.org/abs/2501.03262) | arXiv 2025 | 157 |  | REINFORCE++：全局优势归一化的 critic-free 策略优化，已集成于 OpenRLHF，稳定且省显存 |
| A 推荐落地 | [Skywork Open Reasoner 1 Technical Report](https://arxiv.org/abs/2505.22312) | arXiv 2025 | 155 | ✓ | Skywork-OR1 开源 RL 配方，长 CoT 模型 AIME 大幅提升，含熵坍缩分析 |
| A 推荐落地 | [Big-Math: A Large-Scale, High-Quality Math Dataset for Reinforcement Learning in Language Models](https://arxiv.org/abs/2502.17387) | arXiv 2025 | 124 | ✓ | Big-Math：25 万可验证数学题，专为 RL 构建 |
| A 推荐落地 | [SQL-R1: Training Natural Language to SQL Reasoning Model By Reinforcement Learning](https://openreview.net/forum?id=hgJQcuDwm1) [arXiv](https://arxiv.org/abs/2504.08600) | NeurIPS 2025 | 119 | ✓ | SQL-R1：基于执行反馈奖励的 NL2SQL 强化学习，开源，7B 模型在 Spider/BIRD 达竞争性精度，落地场景明确 |
| A 推荐落地 | [Soft Adaptive Policy Optimization](https://arxiv.org/abs/2511.20347) | arXiv 2025 | 106 |  | SAPO：以温度控制的软门替代硬裁剪，缓解 token 级重要性比率高方差，稳定 MoE RL，已用于 Qwen3-VL 训练 |
| A 推荐落地 | [GRPO-LEAD: A Difficulty-Aware Reinforcement Learning Approach for Concise Mathematical Reasoning in Language Models](https://aclanthology.org/2025.emnlp-main.287/) [arXiv](https://arxiv.org/abs/2504.09696) | EMNLP 2025 | 103 | ✓ | GRPO-LEAD：长度正则 + 错误惩罚 + 难度重加权，改动小 |
| A 推荐落地 | [DeepSeekMath-V2: Towards Self-Verifiable Mathematical Reasoning](https://arxiv.org/abs/2511.22570) | arXiv 2025 | 89 |  | DeepSeekMath-V2：生成器与验证器协同 RL 训练实现证明级自验证，开源权重，竞赛级定理证明表现突出 |
| A 推荐落地 | [AceReason-Nemotron 1.1: Advancing Math and Code Reasoning through SFT and RL Synergy](https://openreview.net/forum?id=IaEqjWXd1d) [arXiv](https://arxiv.org/abs/2506.13284) | ICLR 2026 | 86 | ✓ | SFT 与 RL 协同的规模化实践，给出 RL 温度选择经验 |
| A 推荐落地 | [JustRL: Scaling a 1.5B LLM with a Simple RL Recipe](https://openreview.net/forum?id=1mm0o27y5N) [arXiv](https://arxiv.org/abs/2512.16649) | ICLR 2026 | 78 | ✓ | JustRL：单阶段固定超参极简配方，算力减半且稳定 |
| A 推荐落地 | [Rethinking the Trust Region in LLM Reinforcement Learning](https://openreview.net/forum?id=f4g8zblbwp) [arXiv](https://arxiv.org/abs/2602.04879) | ICML 2026 | 67 | ✓ | DPPO：以策略散度的近似估计替代 PPO 单样本比率裁剪，缓解低概率 token 过度惩罚与高概率 token 约束不足问题；ICML 2026 录用且开源，可作为 PPO/GRPO 裁剪项的低代价替换 |
| A 推荐落地 | [Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models](https://openreview.net/forum?id=96v36aMNTx) [arXiv](https://arxiv.org/abs/2512.13607) | NeurIPS 2026 Oral | 64 |  | Cascade RL：按领域顺序 RL，降低异构任务基础设施复杂度 |
| A 推荐落地 | [SynLogic: Synthesizing Verifiable Reasoning Data at Scale for Learning Logical Reasoning and Beyond](https://openreview.net/forum?id=XtNiw8OQsy) [arXiv](https://arxiv.org/abs/2505.19641) | NeurIPS 2025 | 57 | ✓ | 可验证逻辑推理数据规模化合成，直接用于 RLVR |
| A 推荐落地 | [Do Not Let Low-Probability Tokens Over-Dominate in RL for LLMs](https://openreview.net/forum?id=FOnAdLo0tM) [arXiv](https://arxiv.org/abs/2505.12929) | ICLR 2026 | 50 | ✓ | 低概率 token 梯度主导问题，优势重加权/隔离，即插即用 |
| B 方法新颖 | [Self-Distilled Reasoner: On-Policy Self-Distillation for Large Language Models](https://openreview.net/forum?id=Jpxfof0EaS) [arXiv](https://arxiv.org/abs/2601.18734) | ICML 2026 | 653 | ✓ | 在线自蒸馏：模型以特权推理轨迹为条件自我教学，无需外部教师 |
| B 方法新颖 | [ReST-MCTS*: LLM Self-Training via Process Reward Guided Tree Search](https://proceedings.neurips.cc/paper_files/paper/2024/hash/76ec4dc30e9faaf0e4b6093eaa377218-Abstract-Conference.html) [arXiv](https://arxiv.org/abs/2406.03816) | NeurIPS 2024 | 561 |  | ReST-MCTS*：过程奖励引导树搜索的自训练 |
| B 方法新颖 | [Absolute Zero: Reinforced Self-play Reasoning with Zero Data](https://openreview.net/forum?id=neZSGqhxDa) [arXiv](https://arxiv.org/abs/2505.03335) | NeurIPS 2025 Spotlight | 490 |  | Absolute Zero：零数据自博弈，模型自出题自解题 |
| B 方法新颖 | [Reinforcement Learning via Self-Distillation](https://arxiv.org/abs/2601.20802) | arXiv 2026 | 455 |  | SDPO：将文本反馈自蒸馏为稠密信号，缓解 RLVR 信用分配瓶颈 |
| B 方法新颖 | [LLaDA 1.5: Variance-Reduced Preference Optimization for Large Language Diffusion Models](https://aclanthology.org/2026.acl-long.524/) [arXiv](https://arxiv.org/abs/2505.19223) | ACL 2026 | 352 | ✓ | 扩散 LLM 的方差缩减偏好优化 VRPO |
| B 方法新颖 | [TTRL: Test-Time Reinforcement Learning](https://openreview.net/forum?id=VuVhgEiu20) [arXiv](https://arxiv.org/abs/2504.16084) | NeurIPS 2025 | 323 | ✓ | TTRL：多数投票作为奖励在无标注测试数据上做 RL |
| B 方法新颖 | [Monte Carlo Tree Search Boosts Reasoning via Iterative Preference Learning](https://arxiv.org/abs/2405.00451) | arXiv 2024 | 289 | ✓ | MCTS 迭代偏好学习（步级 DPO） |
| B 方法新颖 | [d1: Scaling Reasoning in Diffusion Large Language Models via Reinforcement Learning](https://openreview.net/forum?id=7ZVRlBFuEv) [arXiv](https://arxiv.org/abs/2504.12216) | NeurIPS 2025 Spotlight | 223 |  | d1：扩散 LLM 的 diffu-GRPO |
| B 方法新颖 | [Pass@k Training for Adaptively Balancing Exploration and Exploitation of Large Reasoning Models](https://arxiv.org/abs/2508.10751) | arXiv 2025 | 157 |  | 以 Pass@k 作为 RLVR 奖励并推导解析优势估计，缓解 Pass@1 奖励导致的探索不足 |
| B 方法新颖 | [Self-Distilled RLVR](https://openreview.net/forum?id=TAt6jrbMb8) [arXiv](https://arxiv.org/abs/2604.03128) | NeurIPS 2026 Spotlight | 148 |  | 自蒸馏 RLVR：分析特权教师信号缺陷并结合可验证奖励 |
| B 方法新颖 | [Right Question is Already Half the Answer: Fully Unsupervised LLM Reasoning Incentivization](https://openreview.net/forum?id=k8Mim6RI5O) [arXiv](https://arxiv.org/abs/2504.05812) | NeurIPS 2025 Spotlight | 145 | ✓ | EMPO：语义熵最小化的无监督推理激励 |
| B 方法新颖 | [Curriculum Reinforcement Learning from Easy to Hard Tasks Improves LLM Reasoning](https://openreview.net/forum?id=KJvHnl3kUv) [arXiv](https://arxiv.org/abs/2506.06632) | ICLR 2026 | 141 | ✓ | E2H：由易到难课程 RL |
| B 方法新颖 | [Amortizing intractable inference in large language models](https://openreview.net/forum?id=Ouj6p4ca60) [arXiv](https://arxiv.org/abs/2310.04363) | ICLR 2024 Oral | 129 | ✓ | GFlowNet 微调实现难解后验的摊销推断 |
| B 方法新颖 | [SPIRAL: Self-Play on Zero-Sum Games Incentivizes Reasoning via Multi-Agent Multi-Turn Reinforcement Learning](https://openreview.net/forum?id=7Yayy5fNLg) [arXiv](https://arxiv.org/abs/2506.24119) | ICLR 2026 | 125 | ✓ | SPIRAL：零和博弈自博弈多轮多 Agent RL |
| B 方法新颖 | [TreeRL: LLM Reinforcement Learning with On-Policy Tree Search](https://aclanthology.org/2025.acl-long.604/) [arXiv](https://arxiv.org/abs/2506.11902) | ACL 2025 | 120 | ✓ | TreeRL：在线树搜索 RL，提供稠密过程奖励而无需独立 PRM |
| B 方法新颖 | [What's Behind PPO's Collapse in Long-CoT? Value Optimization Holds the Secret](https://arxiv.org/abs/2503.01491) | arXiv 2025 | 115 |  | VC-PPO：指出价值初始化偏差与奖励衰减导致长 CoT 下 PPO 崩溃，提出价值预训练与解耦 GAE 修正 |
| B 方法新颖 | [Pass@K Policy Optimization: Solving Harder Reinforcement Learning Problems](https://openreview.net/forum?id=W6WC6047X2) [arXiv](https://arxiv.org/abs/2505.15201) | NeurIPS 2025 Spotlight | 114 | ✓ | PKPO：直接优化 pass@k 的奖励变换，提升难题探索 |
| B 方法新颖 | [Rewarding the Unlikely: Lifting GRPO Beyond Distribution Sharpening](https://aclanthology.org/2025.emnlp-main.1298/) [arXiv](https://arxiv.org/abs/2506.02355) | EMNLP 2025 | 107 |  | 指出 GRPO 存在偏向高概率轨迹的秩偏差而仅做分布锐化，提出 unlikeliness reward 上调罕见正确解的权重，在形式化定理证明上改善 pass@N |
| B 方法新颖 | [Outcome-based Exploration for LLM Reasoning](https://arxiv.org/abs/2509.06941) | arXiv 2025 | 104 |  | 基于结果的探索奖励缓解 RL 多样性坍缩 |
| B 方法新颖 | [SEED-GRPO: Semantic Entropy Enhanced GRPO for Uncertainty-Aware Policy Optimization](https://arxiv.org/abs/2505.12346) | arXiv 2025 | 104 |  | SEED-GRPO：以语义熵度量提示不确定性并调节优势幅度 |
| B 方法新颖 | [Critique-GRPO: Advancing LLM Reasoning with Natural Language and Numerical Feedback](https://arxiv.org/abs/2506.03106) | arXiv 2025 | 99 | ✓ | Critique-GRPO：自然语言批评与数值奖励联合优化 |
| B 方法新颖 | [Revolutionizing Reinforcement Learning Framework for Diffusion Large Language Models](https://openreview.net/forum?id=KNAyc9DMe3) [arXiv](https://arxiv.org/abs/2509.06949) | ICLR 2026 | 98 | ✓ | 扩散语言模型的轨迹感知 RL 框架 TraceRL |
| B 方法新颖 | [RLPR: Extrapolating RLVR to General Domains without Verifiers](https://arxiv.org/abs/2506.18254) | arXiv 2025 | 98 |  | RLPR：以参考答案生成概率作为奖励，无需验证器 |
| B 方法新颖 | [Segment Policy Optimization: Effective Segment-Level Credit Assignment in RL for Large Language Models](https://openreview.net/forum?id=9osvTOYbT4) [arXiv](https://arxiv.org/abs/2505.23564) | NeurIPS 2025 | 97 | ✓ | SPO：段级优势估计，介于 token 与轨迹之间的信用分配 |
| B 方法新颖 | [ThetaEvolve: Test-time Learning on Open Problems](https://arxiv.org/abs/2511.23473) | arXiv 2025 | 78 | ✓ | 开源 AlphaEvolve 式测试时 RL 用于开放问题 |
| B 方法新颖 | [Rethinking Entropy Interventions in RLVR: An Entropy Change Perspective](https://aclanthology.org/2026.acl-long.1436/) [arXiv](https://arxiv.org/abs/2510.10150) | ACL 2026 | 77 |  | 推导单步 token 级熵变的紧近似并统一解释现有熵干预方法，据此提出按估计熵变自适应重加权 token 的 STEER，在 6 个数学与 3 个代码基准上缓解熵坍缩并优于基线 |
| B 方法新颖 | [No Prompt Left Behind: Exploiting Zero-Variance Prompts in LLM Reinforcement Learning via Entropy-Guided Advantage Shaping](https://openreview.net/forum?id=kiXFIESZKv) [arXiv](https://arxiv.org/abs/2509.21880) | ICLR 2026 | 77 |  | RL-ZVP：不再丢弃组内奖励全同的零方差提示，而是直接奖励正确、惩罚错误并按 token 熵调制优势，6 个数学基准上较 GRPO 最高 +8.61 准确率，并优于过滤零方差提示的基线（ICLR 2026）；仅需改动优势计算、集成代价低，但所报为“最高”增益而非平均值，且仅在数学任务上验证，摘要未给出代码 |
| B 方法新颖 | [Scaf-GRPO: Scaffolded Group Relative Policy Optimization for Enhancing LLM Reasoning](https://openreview.net/forum?id=bOwVr0yr7r) [arXiv](https://arxiv.org/abs/2510.19807) | ICLR 2026 | 74 |  | Scaf-GRPO：在检测到学习停滞后才注入由抽象到具体的分级提示，使全零奖励难题重新产生非零优势信号，Qwen2.5-Math-7B 的 AIME24 pass@1 相对 vanilla GRPO 提升 44.3%（ICLR 2026）；思路简单易集成，但需预先构造分级提示，且“相对 44.3%”基于仅 30 题的 AIME24，绝对增益与方差需核对原文 |
| B 方法新颖 | [RLCSD: Reinforcement Learning with Contrastive On-Policy Self-Distillation](https://arxiv.org/abs/2606.11709) | arXiv 2026 | 73 |  | 对比式在线自蒸馏，缓解特权信息导致的风格漂移 |
| B 方法新颖 | [Multi-Agent Evolve: LLM Self-Improve through Co-evolution](https://aclanthology.org/2026.emnlp-main.1734/) [arXiv](https://arxiv.org/abs/2510.23595) | EMNLP 2026 | 72 |  | 出题-解题-评判三角色非对称自博弈 |
| B 方法新颖 | [Expanding the Capabilities of Reinforcement Learning via Text Feedback](https://arxiv.org/abs/2602.02482) | arXiv 2026 | 64 |  | RLTF：训练期文本反馈、推理期单轮内化 |
| B 方法新颖 | [POPE: Learning to Reason on Hard Problems via Privileged On-Policy Exploration](https://arxiv.org/abs/2601.18779) | Trans. Mach. Learn. Res. 2026 | 55 |  | POPE：指出熵奖励、放宽裁剪、pass@k 目标均难以解决难题零奖励问题，且易难题混训会因 ray interference 抑制难题学习；以 oracle 解答前缀作为特权信息引导在线探索（而非作为监督目标），所学行为可迁移回无引导的原题；分析扎实、方法简洁，但依赖人工或 oracle 解答，摘要未给出具体数值与开源信息（TMLR 2026） |
| B 方法新颖 | [SCOPE: Signal-Calibrated On-Policy Distillation Enhancement with Dual-Path Adaptive Weighting](https://aclanthology.org/2026.emnlp-main.1131/) [arXiv](https://arxiv.org/abs/2604.10688) | EMNLP 2026 | 49 | ✓ | 按正确性路由的双路径在线蒸馏加权 |
| B 方法新颖 | [HDPO: Hybrid Distillation Policy Optimization via Privileged Self-Distillation](https://arxiv.org/abs/2603.23871) | arXiv 2026 | 49 |  | 对全错题目用特权自蒸馏补充梯度信号 |
| B 方法新颖 | [Principled RL for Diffusion LLMs Emerges from a Sequence-Level Perspective](https://openreview.net/forum?id=S5YeC9llIL) [arXiv](https://arxiv.org/abs/2512.03759) | ICLR 2026 | 42 | ✓ | 扩散 LLM 序列级 RL（ESPO），以 ELBO 近似序列似然 |
| B 方法新颖 | [On-Policy Self-Distillation without Any Supervision](https://arxiv.org/abs/2608.06296) | arXiv 2026 | 41 | ✓ | 无监督在线自蒸馏（多数投票伪解） |
| B 方法新颖 | [On-policy Distillation with Verifiable Reward](https://arxiv.org/abs/2608.24696) | arXiv 2026 | 30 | ✓ | OPDVR：以轨迹正确性重构 on-policy 蒸馏的隐式奖励，无额外超参地融合 OPD 与 RLVR，代码开源 |
| B 方法新颖 | [Scheduling Your LLM Reinforcement Learning with Reasoning Trees](https://openreview.net/forum?id=V4zln7XiJj) [arXiv](https://arxiv.org/abs/2510.24832) | ICLR 2026 | 26 | ✓ | 基于推理树结构的 RLVR 数据调度（r-score） |
| B 方法新颖 | [RL of Thoughts: Navigating LLM Reasoning with Inference-time Reinforcement Learning](https://openreview.net/forum?id=Dw034qKrP5) [arXiv](https://arxiv.org/abs/2505.14140) | ICLR 2026 | 24 | ✓ | 推理时用 RL 训练轻量导航器选择思维结构 |
| B 方法新颖 | [ConciseRL: Conciseness-Guided Reinforcement Learning for Efficient Reasoning Models](https://aclanthology.org/2025.findings-emnlp.927/) [arXiv](https://arxiv.org/abs/2505.17250) | EMNLP Findings 2025 | 23 | ✓ | ConciseRL：以 LLM 评判的无超参简洁度分数作为奖励，在保持准确率的同时缩短推理长度 |
| B 方法新颖 | [Sequential Beats Joint: On the Interplay between On-Policy Distillation and RLVR](https://aclanthology.org/2026.findings-emnlp.631/) [arXiv](https://arxiv.org/abs/2609.04108) | EMNLP Findings 2026 | 17 |  | 实证“先 OPD 后 RL”的两阶段方案优于联合优化，并从 pass@k 与参数更新角度解释覆盖-锐化分工 |
| B 方法新颖 | [h1: Bootstrapping LLMs to Reason over Longer Horizons via Reinforcement Learning](https://openreview.net/forum?id=3BW15kSPfN) [arXiv](https://arxiv.org/abs/2510.07312) | ICML 2026 Spotlight | 15 | ✓ | 组合短程题目构造长程推理课程，仅用结果奖励 |
| B 方法新颖 | [Stabilizing Policy Gradients for Sample-Efficient Reinforcement Learning in LLM Reasoning](https://openreview.net/forum?id=iIvPuXoDs1) [arXiv](https://arxiv.org/abs/2510.00819) | ICLR 2026 | 9 | ✓ | 跟踪优化动态的稳定策略梯度 |
| B 方法新颖 | [TraPO: A Semi-Supervised Reinforcement Learning Framework for Boosting LLM Reasoning](https://openreview.net/forum?id=3K1y4KbWAx) [arXiv](https://arxiv.org/abs/2512.13106) | ICLR 2026 | 8 | ✓ | 半监督 RLVR，少量标注抑制无监督坍缩 |
| B 方法新颖 | [ReST-RL: Reinforcing LLM Reasoning through Unified Self-Training and Value-Guided Search](https://openreview.net/forum?id=Q5KwR2WUBr) [arXiv](https://arxiv.org/abs/2508.19576) | NeurIPS 2026 | 8 | ✓ | ReST-RL：以提升组内奖励方差的 ReST-GRPO 训练策略，并用 MCTS 目标训练价值模型做解码引导 |
| B 方法新颖 | [SRPO: Self-Reflective Policy Optimization for Long-Horizon Reasoning](https://openreview.net/forum?id=N8aP1JWy03) [arXiv](https://arxiv.org/abs/2608.23493) | ICML 2026 | 4 | ✓ | 自反思补丁作为稠密 token 级教师信号 |
| B 方法新颖 | [SATURN: SAT-based Reinforcement Learning to Unleash LLMs Reasoning](https://openreview.net/forum?id=Sct4sajCi6) | NeurIPS 2025 Spotlight | 3 | ✓ | SATURN：以 SAT 问题构建可无限扩展、规则可验证、难度可控的 RL 训练课程（NeurIPS 2025 Spotlight） |
| B 方法新颖 | [Smaller Models are Natural Explorers for Policy-Level Diversity in GRPO](https://openreview.net/forum?id=PI2xku6EDA) [arXiv](https://arxiv.org/abs/2605.30789) | ICML 2026 | 3 | ✓ | S2L-PO：观察到同族小模型在大 k 下 pass@k 更高、具备“策略级”多样性，以固定小模型离线 rollout 作为探索源并渐进退火到大模型自采样，1.7B 引导 8B 时 AIME24 +8.8 且降低 rollout 开销，代码开源（ICML 2026）；新颖点在于以模型级而非 token 级噪声提升 GRPO 探索，但仅在数学上验证、依赖同族小模型，AIME24 题量小、增益方差较大 |
| B 方法新颖 | [Evolving Language Models without Labels: Majority Drives Selection, Novelty Promotes Variation]() | ? 0 | - |  | 无标签自进化中的多样性坍缩问题与新颖性奖励 |
| B 方法新颖 | [Unifying Group-Relative and Self-Distillation Policy Optimization via Sample Routing]() | ? 0 | - |  | 按样本路由统一 GRPO 与自蒸馏，缓解 SDPO 后期坍缩 |
| B 方法新颖 | [Self-Evolving Curriculum for LLM Reasoning]() | ? 0 | - |  | 将课程选择建模为非平稳多臂老虎机，以策略梯度绝对优势作为即时学习增益信号与 RL 同步更新课程，在规划、归纳推理与数学上提升难题与分布外泛化，额外开销低 |
| C 参考 | [HuatuoGPT-o1, Towards Medical Complex Reasoning with LLMs](https://arxiv.org/abs/2412.18925) | arXiv 2024 | 348 |  | 医学可验证问题 + 验证器奖励 RL |
| C 参考 | [DeepSeek-Prover-V1.5: Harnessing Proof Assistant Feedback for Reinforcement Learning and Monte-Carlo Tree Search](https://openreview.net/forum?id=I4YAIwrsXa) [arXiv](https://arxiv.org/abs/2408.08152) | ICLR 2025 | 256 | ✓ | 形式化证明在线 RL + RMaxTS 探索，领域专用 |
| C 参考 | [Think Silently, Think Fast: Dynamic Latent Compression of LLM Reasoning Chains](https://openreview.net/forum?id=AQsko3PPUe) [arXiv](https://arxiv.org/abs/2505.16552) | NeurIPS 2025 | 132 |  | CoLaR：潜空间动态压缩推理链，以 SFT 为主、RL 仅作第二阶段辅助 |
| C 参考 | [Maximizing Confidence Alone Improves Reasoning](https://arxiv.org/abs/2505.22660) | Trans. Mach. Learn. Res. 2025 | 100 |  | RENT：以熵最小化作为无监督奖励；其增益可能受 Qwen 系列数据污染影响，结论需谨慎对待 |
| C 参考 | [Coevolving with the Other You: Fine-Tuning LLM with Sequential Cooperative Multi-Agent Reinforcement Learning](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1c2b1c8f7d317719a9ce32dd7386ba35-Abstract-Conference.html) [arXiv](https://arxiv.org/abs/2410.06101) | NeurIPS 2024 | 64 | ✓ | 双 Agent 协作 RL 微调 |
| C 参考 | [Ensembling Large Language Models with Process Reward-Guided Tree Search for Better Complex Reasoning](https://aclanthology.org/2025.naacl-long.515/) [arXiv](https://arxiv.org/abs/2412.15797) | NAACL 2025 | 60 | ✓ | PRM 引导树搜索的模型集成 |
| C 参考 | [Unilaw-R1: A Large Language Model for Legal Reasoning with Reinforcement Learning and Iterative Inference](https://aclanthology.org/2025.emnlp-main.915/) [arXiv](https://arxiv.org/abs/2510.10072) | EMNLP 2025 | 25 | ✓ | 法律领域推理模型（SFT+RL） |

## RLHF/偏好对齐

| 评级 | 论文 | 会议/来源 | 引用 | 代码 | 要点 |
|---|---|---|---|---|---|
| A 推荐落地 | [Direct Preference Optimization: Your Language Model is Secretly a Reward Model](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a85b405ed65c6477a4fe8302b5e06ce7-Abstract-Conference.html) [arXiv](https://arxiv.org/abs/2305.18290) | NeurIPS 2023 Oral | 12463 |  | DPO：偏好对齐基础方法，业界标准 |
| A 推荐落地 | [BeaverTails: Towards Improved Safety Alignment of LLM via a Human-Preference Dataset](https://proceedings.neurips.cc/paper_files/paper/2023/hash/4dbb61cb68671edc4ca3712d70083b9f-Abstract-Datasets_and_Benchmarks.html) [arXiv](https://arxiv.org/abs/2307.04657) | NeurIPS 2023 | 1221 |  | BeaverTails：有用性/无害性分离的安全偏好数据集 |
| A 推荐落地 | [OpenAssistant Conversations - Democratizing Large Language Model Alignment](https://proceedings.neurips.cc/paper_files/paper/2023/hash/949f0f8f32267d297c2d4e3ee10a2e7e-Abstract-Datasets_and_Benchmarks.html) [arXiv](https://arxiv.org/abs/2304.07327) | NeurIPS 2023 Oral | 1036 | ✓ | OpenAssistant 开源人类偏好对话数据集 |
| A 推荐落地 | [AlpacaFarm: A Simulation Framework for Methods that Learn from Human Feedback](https://proceedings.neurips.cc/paper_files/paper/2023/hash/5fc47800ee5b30b8777fdd30abcaaf3b-Abstract-Conference.html) [arXiv](https://arxiv.org/abs/2305.14387) | NeurIPS 2023 Spotlight | 1006 | ✓ | 低成本 RLHF 仿真与评测框架，含 PPO/DPO 等参考实现，适合方法对比 |
| A 推荐落地 | [Back to Basics: Revisiting REINFORCE-Style Optimization for Learning from Human Feedback in LLMs](https://aclanthology.org/2024.acl-long.662/) [arXiv](https://arxiv.org/abs/2402.14740) | ACL 2024 | 899 |  | RLOO：REINFORCE 留一基线替代 PPO，成本更低 |
| A 推荐落地 | [Safe RLHF: Safe Reinforcement Learning from Human Feedback](https://openreview.net/forum?id=TyFrPOKYXw) [arXiv](https://arxiv.org/abs/2310.12773) | ICLR 2024 Spotlight | 852 | ✓ | Safe RLHF：有用性/无害性解耦，约束优化，开源 |
| A 推荐落地 | [RLAIF vs. RLHF: Scaling Reinforcement Learning from Human Feedback with AI Feedback]() [arXiv](https://arxiv.org/abs/2309.00267) | ICML 2024 | 829 |  | RLAIF 可达 RLHF 同等效果，降低标注成本 |
| A 推荐落地 | [ORPO: Monolithic Preference Optimization without Reference Model](https://aclanthology.org/2024.emnlp-main.626/) [arXiv](https://arxiv.org/abs/2403.07691) | EMNLP 2024 | 791 | ✓ | ORPO：无参考模型的单阶段偏好优化，省去 SFT 后对齐阶段 |
| A 推荐落地 | [Zephyr: Direct Distillation of LM Alignment](https://arxiv.org/abs/2310.16944) | arXiv 2023 | 707 | ✓ | Zephyr：蒸馏 DPO，数小时训练即可对齐小模型 |
| A 推荐落地 | [Reinforced Self-Training (ReST) for Language Modeling](https://arxiv.org/abs/2308.08998) | arXiv 2023 | 634 |  | ReST：离线生成 + 过滤的强化自训练，简单高效 |
| A 推荐落地 | [Contrastive Preference Optimization: Pushing the Boundaries of LLM Performance in Machine Translation]() [arXiv](https://arxiv.org/abs/2401.08417) | ICML 2024 | 567 | ✓ | CPO：机器翻译偏好优化，7B/13B 达 GPT-4 水平，易复用 |
| A 推荐落地 | [Fine-Grained Human Feedback Gives Better Rewards for Language Model Training](https://proceedings.neurips.cc/paper_files/paper/2023/hash/b8c90b65739ae8417e61eadb521f63d5-Abstract-Conference.html) [arXiv](https://arxiv.org/abs/2306.01693) | NeurIPS 2023 Spotlight | 533 | ✓ | 细粒度人类反馈多奖励模型 RLHF，长文本质量提升明显 |
| A 推荐落地 | [SecAlign: Defending Against Prompt Injection with Preference Optimization](https://arxiv.org/abs/2410.05451) | Conference on Computer and Communications Security 2024 | 397 |  | SecAlign：偏好优化防御提示注入，部署成本低 |
| A 推荐落地 | [Fine-Tuning Language Models for Factuality](https://openreview.net/forum?id=WPZ2yPag4K) [arXiv](https://arxiv.org/abs/2311.08401) | ICLR 2024 | 322 | ✓ | 无人工标注的事实性 DPO（基于检索/置信度自动打分），降低幻觉 |
| A 推荐落地 | [Reward Model Ensembles Help Mitigate Overoptimization](https://openreview.net/forum?id=dcjtMYkpXx) [arXiv](https://arxiv.org/abs/2310.02743) | ICLR 2024 | 321 | ✓ | 奖励模型集成缓解过优化，实现简单，工程收益明确 |
| A 推荐落地 | [RLHF Workflow: From Reward Modeling to Online RLHF](https://arxiv.org/abs/2405.07863) | Trans. Mach. Learn. Res. 2024 | 315 | ✓ | 在线迭代 RLHF 完整可复现配方（RM 到在线 DPO） |
| A 推荐落地 | [Self-Play Preference Optimization for Language Model Alignment](https://openreview.net/forum?id=a3PmRgAB5T) [arXiv](https://arxiv.org/abs/2405.00675) | ICLR 2025 | 310 |  | SPPO：自博弈逼近纳什均衡的偏好优化，实现简单 |
| A 推荐落地 | [Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive](https://arxiv.org/abs/2402.13228) | arXiv 2024 | 298 | ✓ | DPO-Positive 修复 DPO 偏好样本似然下降问题 |
| A 推荐落地 | [Direct Language Model Alignment from Online AI Feedback](https://arxiv.org/abs/2402.04792) | arXiv 2024 | 296 |  | OAIF：以 LLM 在线标注偏好使 DPO 等直接对齐方法在线化，实现简单且显著优于离线 DAP，已成在线 DPO 常规做法 |
| A 推荐落地 | [Advancing LLM Reasoning Generalists with Preference Trees](https://openreview.net/forum?id=2ea5TNVR0c) [arXiv](https://arxiv.org/abs/2404.02078) | ICLR 2025 | 234 | ✓ | UltraInteract 偏好树数据，可用于 SFT/偏好学习/RM |
| A 推荐落地 | [ReMax: A Simple, Effective, and Efficient Reinforcement Learning Method for Aligning Large Language Models]() [arXiv](https://arxiv.org/abs/2310.10505) | ICML 2024 | 231 | ✓ | ReMax：去 value 模型的 REINFORCE 变体，显存与速度优于 PPO |
| A 推荐落地 | [Checklists Are Better Than Reward Models For Aligning Language Models](https://openreview.net/forum?id=RPRqKhjrr6) [arXiv](https://arxiv.org/abs/2507.18624) | NeurIPS 2025 Spotlight | 190 | ✓ | RLCF：清单反馈替代奖励模型做指令遵循 RL，开源 |
| A 推荐落地 | [Self-play with Execution Feedback: Improving Instruction-following Capabilities of Large Language Models](https://openreview.net/forum?id=cRR0oDFEBC) [arXiv](https://arxiv.org/abs/2406.13542) | ICLR 2025 Spotlight | 88 | ✓ | AutoIF：代码验证自动构造指令遵循数据，用于 SFT/DPO |
| A 推荐落地 | [Less is More: Improving LLM Alignment via Preference Data Selection](https://openreview.net/forum?id=R2ZJSjLDJC) [arXiv](https://arxiv.org/abs/2502.14560) | NeurIPS 2025 Spotlight | 67 | ✓ | DPO 偏好数据选择（间隔最大化），少数据更优，易落地 |
| B 方法新颖 | [Self-Rewarding Language Models]() [arXiv](https://arxiv.org/abs/2401.10020) | ICML 2024 | 895 |  | 自奖励语言模型：模型自评 + 迭代 DPO |
| B 方法新颖 | [Self-Play Fine-Tuning Converts Weak Language Models to Strong Language Models]() [arXiv](https://arxiv.org/abs/2401.01335) | ICML 2024 | 749 |  | SPIN：自博弈微调，无需额外人工数据 |
| B 方法新颖 | [SLiC-HF: Sequence Likelihood Calibration with Human Feedback](https://arxiv.org/abs/2305.10425) | arXiv 2023 | 466 |  | SLiC-HF：序列似然校准替代 RLHF |
| B 方法新颖 | [Iterative Preference Learning from Human Feedback: Bridging Theory and Practice for RLHF under KL-constraint]() [arXiv](https://arxiv.org/abs/2312.11456) | ICML 2024 | 445 |  | KL 约束下迭代偏好学习的理论与在线 DPO 实践 |
| B 方法新颖 | [Statistical Rejection Sampling Improves Preference Optimization](https://openreview.net/forum?id=xbjSwwrQOe) [arXiv](https://arxiv.org/abs/2309.06657) | ICLR 2024 | 392 |  | RSO：统计拒绝采样构造偏好对 |
| B 方法新颖 | [OpenChat: Advancing Open-source Language Models with Mixed-Quality Data](https://openreview.net/forum?id=AOJyfhWYHf) [arXiv](https://arxiv.org/abs/2309.11235) | ICLR 2024 | 388 | ✓ | C-RLFT：按数据来源作为粗粒度奖励的条件策略训练 |
| B 方法新颖 | [Personalized Soups: Personalized Large Language Model Alignment via Post-hoc Parameter Merging](https://arxiv.org/abs/2310.11564) | arXiv 2023 | 335 | ✓ | 多偏好维度独立训练后参数合并实现个性化对齐 |
| B 方法新颖 | [Direct Nash Optimization: Teaching Language Models to Self-Improve with General Preferences](https://arxiv.org/abs/2404.03715) | arXiv 2024 | 202 |  | DNO：一般偏好下的纳什优化自我改进 |
| B 方法新颖 | [Personalized Language Modeling from Personalized Human Feedback](https://arxiv.org/abs/2402.05133) | arXiv 2024 | 196 | ✓ | 个性化 RLHF（轻量用户模型） |
| B 方法新颖 | [DPO Meets PPO: Reinforced Token Optimization for RLHF](https://openreview.net/forum?id=IfWKVF6LfY) [arXiv](https://arxiv.org/abs/2404.18922) | ICML 2025 Spotlight | 157 | ✓ | 将 RLHF 建模为 token 级 MDP，用 DPO 隐式奖励提供稠密信号增强 PPO |
| B 方法新颖 | [Taming Overconfidence in LLMs: Reward Calibration in RLHF](https://openreview.net/forum?id=l0tg0jzsdL) [arXiv](https://arxiv.org/abs/2410.09724) | ICLR 2025 | 150 |  | 揭示 PPO 所用奖励模型偏好高置信度表述并导致言语化过度自信，提出带校准奖励建模/校准奖励计算的 PPO-M 与 PPO-C，在不损失性能的前提下改善校准 |
| B 方法新颖 | [Mitigating Hallucinations in Large Vision-Language Models via DPO: On-Policy Data Hold the Key](https://arxiv.org/abs/2501.09695) | Computer Vision and Pattern Recognition 2025 | 121 |  | OPA-DPO：从 KL 约束角度论证 DPO 偏好数据须相对参考策略在策略上，否则学习受阻，提出以专家修正幻觉回复并在策略对齐原始与修正回复，仅用 4.8k 数据使 LLaVA-1.5-7B 在 AMBER 幻觉率再降 13.26%（CVPR 2025）；“数据须在策略”的结论对多模态 DPO 数据构造有普遍参考价值，但依赖专家（强模型）修正成本，且仅在较旧的 LLaVA-1.5 上验证 |
| B 方法新颖 | [MAPO: Advancing Multilingual Reasoning through Multilingual-Alignment-as-Preference Optimization](https://aclanthology.org/2024.acl-long.539/) [arXiv](https://arxiv.org/abs/2401.06838) | ACL 2024 | 115 | ✓ | 多语言推理一致性作为偏好进行优化 |
| B 方法新颖 | [Jointly Reinforcing Diversity and Quality in Language Model Generations](https://arxiv.org/abs/2509.02534) | arXiv 2025 | 105 |  | DARLING：以学习的语义划分器度量多样性并与质量奖励相乘，在线 RL 同时提升质量与多样性 |
| B 方法新颖 | [REBEL: Reinforcement Learning via Regressing Relative Rewards](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5df1d92b478716877f774b82943477b3-Abstract-Conference.html) [arXiv](https://arxiv.org/abs/2404.16767) | NeurIPS 2024 | 88 | ✓ | REBEL：将策略优化归约为相对奖励回归 |
| B 方法新颖 | [WPO: Enhancing RLHF with Weighted Preference Optimization](https://aclanthology.org/2024.emnlp-main.475/) [arXiv](https://arxiv.org/abs/2406.11827) | EMNLP 2024 | 65 | ✓ | WPO：重加权离线偏好数据模拟在线学习 |
| B 方法新颖 | [Iterative Nash Policy Optimization: Aligning LLMs with General Preferences via No-Regret Learning](https://openreview.net/forum?id=2025-Oral--11848-c8ca9413) [arXiv](https://arxiv.org/abs/2407.00617) | ICLR 2025 Oral | 58 |  | INPO：无悔学习逼近一般偏好下的纳什策略 |
| B 方法新颖 | [Weak-to-Strong Preference Optimization: Stealing Reward from Weak Aligned Model](https://openreview.net/forum?id=f7KxfUrRSb) [arXiv](https://arxiv.org/abs/2410.18640) | ICLR 2025 Spotlight | 31 | ✓ | WSPO：迁移弱模型对齐前后分布差 |
| B 方法新颖 | [Robust Preference Optimization via Dynamic Target Margins](https://aclanthology.org/2025.findings-acl.282/) [arXiv](https://arxiv.org/abs/2506.03690) | ACL Findings 2025 | 21 | ✓ | γ-PO：在成对层面动态校准 DPO 的目标奖励间隔，优先高置信偏好对并抑制模糊（可能含噪）样本，可即插即用于依赖奖励间隔的各类 DPO 变体，代码开源、额外开销可忽略；AlpacaEval2 与 Arena-Hard 上相对基线平均提升 4.4%，但属 DPO 间隔类方法的增量改进，且上述基准对评审模型与长度偏差较敏感，收益需在自有数据上复核 |
| B 方法新颖 | [Uni-DPO: A Unified Paradigm for Dynamic Preference Optimization of LLMs](https://openreview.net/forum?id=G7DBGlgjjp) [arXiv](https://arxiv.org/abs/2506.10054) | ICLR 2026 | 12 | ✓ | 按数据质量与训练动态动态重加权的 DPO |
| B 方法新颖 | [Earlier Tokens Contribute More: Learning Direct Preference Optimization From Temporal Decay Perspective](https://openreview.net/forum?id=OspqtLVUN5) [arXiv](https://arxiv.org/abs/2502.14340) | ICLR 2025 | 12 | ✓ | 按 token 位置引入时间衰减权重改进 DPO 奖励，缓解长度偏置，代码开源 |
| B 方法新颖 | [LOGO --- Long cOntext aliGnment via efficient preference Optimization](https://openreview.net/forum?id=vVEBtDDSA6) [arXiv](https://arxiv.org/abs/2410.18533) | ICML 2025 | 11 | ✓ | 长上下文对齐的高效偏好优化 |
| B 方法新颖 | [Multiplayer Nash Preference Optimization](https://openreview.net/forum?id=x7aLhLMVn1) [arXiv](https://arxiv.org/abs/2509.23102) | ICLR 2026 Oral | 8 | ✓ | MNPO：将 Nash 偏好学习从两人博弈推广到多人博弈，缓解单一对手偏差（ICLR 2026 Oral） |
| B 方法新颖 | [Semi-Supervised Preference Optimization with Limited Feedback](https://openreview.net/forum?id=2026-Oral--710-b9dc3169) [arXiv](https://arxiv.org/abs/2511.00040) | ICLR 2026 Oral | 7 | ✓ | 半监督偏好优化，少量标注 + 大量无标注样本 |
| B 方法新颖 | [Negative Preference Optimization: From Catastrophic Collapse to Effective Unlearning]() | ? 0 | - |  | NPO：偏好优化用于遗忘学习，避免梯度上升崩溃 |
| B 方法新颖 | [From $r$ to $Q^*$: Your Language Model is Secretly a Q-Function]() | ? 0 | - |  | 证明 DPO 在 token 级 MDP 中等价于学习最优 Q 函数，为 token 级信用分配与搜索解码提供理论依据 |
| C 参考 | [Principle-Driven Self-Alignment of Language Models from Scratch with Minimal Human Supervision](https://proceedings.neurips.cc/paper_files/paper/2023/hash/0764db1151b936aca59249e2c1386101-Abstract-Conference.html) [arXiv](https://arxiv.org/abs/2305.03047) | NeurIPS 2023 Spotlight | 499 |  | 原则驱动自对齐，非 RL |
| C 参考 | [Magpie: Alignment Data Synthesis from Scratch by Prompting Aligned LLMs with Nothing](https://openreview.net/forum?id=Pnk7vMbznK) [arXiv](https://arxiv.org/abs/2406.08464) | ICLR 2025 | 448 | ✓ | 自合成对齐数据（Magpie），主要用于 SFT/DPO 数据来源 |
| C 参考 | [Black-Box Prompt Optimization: Aligning Large Language Models without Model Training](https://aclanthology.org/2024.acl-long.176/) [arXiv](https://arxiv.org/abs/2311.04155) | ACL 2024 | 190 | ✓ | 基于偏好的提示优化，非 RL 训练 |
| C 参考 | [Collab: Controlled Decoding using Mixture of Agents for LLM Alignment](https://openreview.net/forum?id=7ohlQUbTpp) [arXiv](https://arxiv.org/abs/2503.21720) | ICLR 2025 | 22 | ✓ | 多 Agent 受控解码的推理期对齐 |

## 奖励模型/PRM

| 评级 | 论文 | 会议/来源 | 引用 | 代码 | 要点 |
|---|---|---|---|---|---|
| A 推荐落地 | [Math-Shepherd: Verify and Reinforce LLMs Step-by-step without Human Annotations](https://aclanthology.org/2024.acl-long.510/) [arXiv](https://arxiv.org/abs/2312.08935) | ACL 2024 | 1477 | ✓ | 自动构造过程监督训练 PRM，无需人工标注，用于重排与 PPO |
| A 推荐落地 | [RewardBench: Evaluating Reward Models for Language Modeling](https://aclanthology.org/2025.findings-naacl.96/) [arXiv](https://arxiv.org/abs/2403.13787) | NAACL Findings 2025 | 761 | ✓ | RewardBench：奖励模型标准评测基准 |
| A 推荐落地 | [Generative Verifiers: Reward Modeling as Next-Token Prediction](https://openreview.net/forum?id=Ccwp4tFEtE) [arXiv](https://arxiv.org/abs/2408.15240) | ICLR 2025 | 625 |  | GenRM：生成式验证器，next-token 训练，可结合 CoT 与多数投票 |
| A 推荐落地 | [The Lessons of Developing Process Reward Models in Mathematical Reasoning](https://aclanthology.org/2025.findings-acl.547/) [arXiv](https://arxiv.org/abs/2501.07301) | ACL Findings 2025 | 574 | ✓ | Qwen PRM 开发经验：MC 估计不足、共识过滤，结论可直接复用 |
| A 推荐落地 | [Process Reinforcement through Implicit Rewards](https://arxiv.org/abs/2502.01456) | Trans. Mach. Learn. Res. 2025 | 546 |  | PRIME：隐式过程奖励在线更新，无需过程标注 |
| A 推荐落地 | [Improve Mathematical Reasoning in Language Models by Automated Process Supervision](https://arxiv.org/abs/2406.06592) | arXiv 2024 | 512 |  | OmegaPRM：MCTS 自动收集过程监督数据 |
| A 推荐落地 | [Interpretable Preferences via Multi-Objective Reward Modeling and Mixture-of-Experts](https://aclanthology.org/2024.findings-emnlp.620/) [arXiv](https://arxiv.org/abs/2406.12845) | EMNLP Findings 2024 | 498 |  | ArmoRM：多目标可解释奖励模型 + MoE 门控 |
| A 推荐落地 | [Skywork-Reward: Bag of Tricks for Reward Modeling in LLMs](https://arxiv.org/abs/2410.18451) | arXiv 2024 | 391 | ✓ | Skywork-Reward：80K 精选偏好对训练 SOTA 奖励模型 |
| A 推荐落地 | [HelpSteer 2: Open-source dataset for training top-performing reward models](https://proceedings.neurips.cc/paper_files/paper/2024/hash/02fd91a387a6a5a5751e81b58a75af90-Abstract-Datasets_and_Benchmarks_Track.html) [arXiv](https://arxiv.org/abs/2406.08673) | NeurIPS 2024 | 302 | ✓ | CC-BY-4.0 偏好数据集，可商用训练高性能奖励模型 |
| A 推荐落地 | [Inference-Time Scaling for Generalist Reward Modeling](https://arxiv.org/abs/2504.02495) | arXiv 2025 | 265 |  | DeepSeek-GRM：点式生成奖励模型 + SPCT，推理期可扩展 |
| A 推荐落地 | [RM-Bench: Benchmarking Reward Models of Language Models with Subtlety and Style](https://openreview.net/forum?id=2025-Oral--13985-6ab6c0d8) [arXiv](https://arxiv.org/abs/2410.16184) | ICLR 2025 Oral | 222 |  | RM-Bench：与策略效果高相关的奖励模型评测基准 |
| A 推荐落地 | [RewardBench 2: Advancing Reward Model Evaluation](https://openreview.net/forum?id=fb0G86Dewb) [arXiv](https://arxiv.org/abs/2506.01937) | ICLR 2026 | 198 |  | RewardBench 2：与下游效果相关的新一代 RM 评测 |
| A 推荐落地 | [Crossing the Reward Bridge: Expanding RL with Verifiable Rewards Across Diverse Domains](https://arxiv.org/abs/2503.23829) | arXiv 2025 | 183 | ✓ | 跨领域 RLVR：生成式软奖励模型扩展到医学/化学等非结构化领域 |
| A 推荐落地 | [General-Reasoner: Advancing LLM Reasoning Across All Domains](https://openreview.net/forum?id=pBFVoll8Xa) [arXiv](https://arxiv.org/abs/2505.14652) | NeurIPS 2025 | 174 |  | 跨领域数据 + 生成式答案验证器，推广 Zero RL 到通用领域 |
| A 推荐落地 | [RM-R1: Reward Modeling as Reasoning](https://openreview.net/forum?id=1ZqJ6jj75q) [arXiv](https://arxiv.org/abs/2505.02387) | ICLR 2026 | 169 |  | RM-R1：将奖励建模视为推理任务，生成式推理奖励模型 |
| A 推荐落地 | [OpenRubrics: Towards Scalable Synthetic Rubric Generation for Reward Modeling and LLM Alignment](https://aclanthology.org/2026.acl-long.791/) [arXiv](https://arxiv.org/abs/2510.07743) | ACL 2026 | 166 | ✓ | 规模化 rubric 生成与 rubric 奖励模型，适合非可验证任务 RL |
| A 推荐落地 | [VisualPRM: An Effective Process Reward Model for Multimodal Reasoning](https://arxiv.org/abs/2503.10291) | arXiv 2025 | 164 |  | 开源 8B 多模态过程奖励模型及 VisualPRM400K 数据与 VisualProcessBench 基准，BoN 下使 InternVL2.5-78B 在七个多模态推理基准平均提升 5.9 分，可直接用于测试时重排序 |
| A 推荐落地 | [Process Reward Models That Think]() [arXiv](https://arxiv.org/abs/2504.16828) | ICML 2026 | 142 | ✓ | ThinkPRM：生成式长 CoT 验证器，仅需 1% 过程标注 |
| A 推荐落地 | [Reinforcement Learning with Rubric Anchors](https://arxiv.org/abs/2508.12790) | arXiv 2025 | 135 | ✓ | 大规模 rubric 奖励将 RLVR 扩展到开放式任务 |
| A 推荐落地 | [GenPRM: Scaling Test-Time Compute of Process Reward Models via Generative Reasoning](https://ojs.aaai.org/index.php/AAAI/article/view/40797) [arXiv](https://arxiv.org/abs/2504.00891) | AAAI 2026 | 119 |  | GenPRM：结合代码验证与相对进步估计的生成式 PRM，开源模型与数据，小模型即可通过测试时扩展超越大模型验证器 |
| A 推荐落地 | [Process Reward Models for LLM Agents: Practical Framework and Directions](https://arxiv.org/abs/2502.10325) | arXiv 2025 | 115 | ✓ | AgentPRM：轻量 actor-critic，最小改动接入现有 RLHF 管线 |
| A 推荐落地 | [HelpSteer3-Preference: Open Human-Annotated Preference Data across Diverse Tasks and Languages](https://openreview.net/forum?id=lovsIkZLnI) [arXiv](https://arxiv.org/abs/2505.11475) | NeurIPS 2025 | 97 |  | NVIDIA 发布的 CC-BY-4.0 许可人工标注偏好数据集（4 万余条，覆盖 STEM、代码与多语言），据此训练的奖励模型在 RM-Bench 达 82.4%、JudgeBench 达 73.7%，较此前最佳报告结果约高 10 个百分点，并展示了生成式 RM 训练与 RLHF 对齐用法；许可宽松、可直接用于商用奖励模型训练，延续 HelpSteer2 的收录口径 |
| A 推荐落地 | [One Token to Fool LLM-as-a-Judge](https://arxiv.org/abs/2507.08794) | arXiv 2025 | 93 | ✓ | 揭示“:”“Thought process:”等无实质内容的“万能钥匙”输入即可使包括 GPT-o1、Claude-4 在内的生成式判分器系统性给出假阳性奖励，直接对应 RLVR 中以 LLM 作参考答案验证器时的 reward hacking 风险；所提以截断输出作对抗负例的数据增强实现简单，并开源 Master-RM 权重与训练数据，可直接用于加固验证器或作为上线前的鲁棒性检查 |
| A 推荐落地 | [AdvancedIF: Rubric-Based Benchmarking and Reinforcement Learning for Advancing LLM Instruction Following](https://aclanthology.org/2026.acl-long.820/) [arXiv](https://arxiv.org/abs/2511.10507) | ACL 2026 | 75 | ✓ | 专家 rubric 指令遵循基准 + rubric 奖励 RL |
| A 推荐落地 | [xVerify: Efficient Answer Verifier for Reasoning Model Evaluations](https://aclanthology.org/2026.findings-emnlp.159/) [arXiv](https://arxiv.org/abs/2504.10481) | EMNLP Findings 2026 | 65 |  | xVerify：长推理输出答案抽取与等价判定，可直接作为 RLVR 判分器 |
| A 推荐落地 | [CompassVerifier: A Unified and Robust Verifier for LLMs Evaluation and Outcome Reward](https://aclanthology.org/2025.emnlp-main.1698/) [arXiv](https://arxiv.org/abs/2508.03686) | EMNLP 2025 | 58 |  | CompassVerifier：开源轻量答案验证模型，覆盖数学、知识与多类推理题型（多子问题、公式、序列答案）并能识别无效回答，可直接替代正则匹配作为 RLVR 结果奖励与评测判分器；同时发布 VerifierBench（EMNLP 2025，代码与数据开源） |
| B 方法新颖 | [Rewarding Progress: Scaling Automated Process Verifiers for LLM Reasoning](https://openreview.net/forum?id=A6Y7AqlzLW) [arXiv](https://arxiv.org/abs/2410.08146) | ICLR 2025 Spotlight | 374 |  | 以"进展"定义过程奖励（PAV），理论与实证兼备 |
| B 方法新颖 | [Scalable Best-of-N Selection for Large Language Models via Self-Certainty](https://openreview.net/forum?id=29FRqmVQK8) [arXiv](https://arxiv.org/abs/2502.18581) | NeurIPS 2025 | 245 | ✓ | 自确定性度量替代奖励模型做 Best-of-N，零额外模型 |
| B 方法新颖 | [AgentPRM: Process Reward Models for LLM Agents via Step-Wise Promise and Progress](https://arxiv.org/abs/2511.08325) | The Web Conference 2025 | 125 |  | 以前景与进展定义 Agent 过程奖励 |
| B 方法新颖 | [JudgeLRM: Large Reasoning Models as a Judge](https://arxiv.org/abs/2504.00050) | arXiv 2025 | 103 |  | JudgeLRM：以结果驱动的判分奖励对评判模型做 RL，并给出 SFT 增益随推理密集样本占比上升而下降的分析，论证 RL 训练生成式评判器的必要性；"3B/4B 超越 GPT-4、7B 起超越 DeepSeek-R1"仅限其所选评判基准的 F1，摘要未给出开源信息，作为奖励模型的下游 RL 收益尚待验证 |
| B 方法新颖 | [Stop Summation: Min-Form Credit Assignment Is All Process Reward Model Needs for Reasoning](https://openreview.net/forum?id=3Sxby0hH1q) [arXiv](https://arxiv.org/abs/2504.15275) | NeurIPS 2025 | 78 | ✓ | PURE：min 形式信用分配缓解 PRM 奖励攻击 |
| B 方法新颖 | [Rethinking Rubric Generation for Improving LLM Judge and Reward Modeling for Open-ended Tasks](https://openreview.net/forum?id=HY04Lr2rBq) [arXiv](https://arxiv.org/abs/2602.05125) | NeurIPS 2026 | 75 |  | rubric 递归分解-过滤，提升评审与奖励质量 |
| B 方法新颖 | [Alternating Reinforcement Learning for Rubric-Based Reward Modeling in Non-Verifiable LLM Post-Training](https://openreview.net/forum?id=3SDg8dtkS8) [arXiv](https://arxiv.org/abs/2602.01511) | ICML 2026 | 72 |  | 交替 RL 联合训练 rubric 生成器与评审器 |
| B 方法新颖 | [Black-Box On-Policy Distillation of Large Language Models](https://arxiv.org/abs/2511.10643) | arXiv 2025 | 71 |  | GAD：以判别器作为与学生共同演化的在策略奖励模型，实现仅凭教师文本输出的黑盒在策略蒸馏，稳定优于序列级知识蒸馏；对抗训练稳定性与跨任务通用性仍待验证 |
| B 方法新颖 | [ReasonFlux-PRM: Trajectory-Aware PRMs for Long Chain-of-Thought Reasoning in LLMs](https://openreview.net/forum?id=f3sZjkQbv2) [arXiv](https://arxiv.org/abs/2506.18896) | NeurIPS 2025 | 62 | ✓ | 面向思考轨迹的 PRM，兼顾步级与轨迹级监督 |
| B 方法新颖 | [VersaPRM: Multi-Domain Process Reward Model via Synthetic Reasoning Data](https://openreview.net/forum?id=l19DmXbwPK) [arXiv](https://arxiv.org/abs/2502.06737) | ICML 2025 Oral | 62 |  | 多领域 PRM（合成推理数据） |
| B 方法新颖 | [Web-Shepherd: Advancing PRMs for Reinforcing Web Agents](https://openreview.net/forum?id=G2kMroO9UV) [arXiv](https://arxiv.org/abs/2505.15277) | NeurIPS 2025 Spotlight | 58 | ✓ | Web 导航首个过程奖励模型，兼顾训练与推理期使用 |
| B 方法新颖 | [Inference-Time Reward Hacking in Large Language Models](https://openreview.net/forum?id=hSX7Dd8dxy) [arXiv](https://arxiv.org/abs/2506.19248) | NeurIPS 2025 Spotlight | 56 |  | 刻画推理时对齐（Best-of-n、Soft Best-of-n）中的奖励欺骗，证明“真实奖励先升后降”是一大类推理时机制的必然性质，提出近似最优奖励–KL 策略的 Best-of-Poisson 与搜索最优推理参数的 HedgeTune，在数学、推理与人类偏好任务上取得更优的奖励–失真权衡；NeurIPS 2025 Spotlight，理论清晰且 HedgeTune 实现代价低，可直接用于确定 BoN 的采样数；但仅针对推理时选择而非 RL 训练，摘要未给出量化提升幅度，亦未见开源代码 |
| B 方法新颖 | [Discriminative Policy Optimization for Token-Level Reward Models](https://openreview.net/forum?id=aq3YxKPZBk) [arXiv](https://arxiv.org/abs/2505.23363) | ICML 2025 | 28 | ✓ | 解耦生成与奖励建模的 token 级判别式奖励 |
| B 方法新颖 | [Tool-Augmented Reward Modeling](https://openreview.net/forum?id=d94x0gWTUX) [arXiv](https://arxiv.org/abs/2310.01045) | ICLR 2024 Spotlight | 25 | ✓ | 工具增强奖励模型（计算器/搜索），提升 RM 事实与计算判别 |
| B 方法新颖 | [Error Typing for Smarter Rewards: Improving Process Reward Models with Error-Aware Hierarchical Supervision](https://aclanthology.org/2025.findings-emnlp.807/) [arXiv](https://arxiv.org/abs/2505.19706) | EMNLP Findings 2025 | 19 | ✓ | PathFinder-PRM：先对每一步分别判别数学错误与一致性错误，再综合估计步骤正确性的分层判别式 PRM，基于 PRM800K 与 RLHFlow 轨迹构建 40 万条三维步级标注；PRMBench 上 PRMScore 67.7（此前最佳 65.5）且数据量减少约 3 倍，代码开源；但提升幅度有限（奖励引导搜索 prm@8 仅 +1.5），仅验证数学领域，且未用于 RL 训练 |
| C 参考 | [Reward Design with Language Models](https://openreview.net/forum?id=10uNUgI5Kl) [arXiv](https://arxiv.org/abs/2303.00001) | ICLR 2023 | 380 |  | 以 LLM 作为代理奖励函数训练传统 RL 智能体的早期工作，非 LLM 后训练 |
| C 参考 | [RoboReward: General-Purpose Vision-Language Reward Models for Robotics](https://arxiv.org/abs/2601.00675) | arXiv 2026 | 114 | ✓ | 机器人视觉语言奖励模型 |
| C 参考 | [LLM-as-a-Verifier: A General-Purpose Verification Framework](https://arxiv.org/abs/2607.05391) | arXiv 2026 | 58 |  | 基于 logits 期望的免训练验证框架 |
| C 参考 | [Improve LLM-as-a-Judge Ability as a General Ability](https://aclanthology.org/2025.emnlp-main.712/) [arXiv](https://arxiv.org/abs/2502.11689) | EMNLP 2025 | 54 | ✓ | SFT+DPO 训练 LLM-as-Judge，数据高效 |
| C 参考 | [Reward Under Attack: Analyzing the Robustness and Hackability of Process Reward Models](https://openreview.net/forum?id=phHnze3Nfm) [arXiv](https://arxiv.org/abs/2603.06621) | ICML 2026 | 15 | ✓ | PRM 鲁棒性与可攻击性诊断 |

## Agent/工具RL

| 评级 | 论文 | 会议/来源 | 引用 | 代码 | 要点 |
|---|---|---|---|---|---|
| A 推荐落地 | [Group-in-Group Policy Optimization for LLM Agent Training](https://openreview.net/forum?id=QXEhBMNrCW) [arXiv](https://arxiv.org/abs/2505.10978) | NeurIPS 2025 | 722 | ✓ | GiGPO：无 critic 的多轮 Agent 细粒度信用分配，ALFWorld/WebShop 提升明显 |
| A 推荐落地 | [ReTool: Reinforcement Learning for Strategic Tool Use in LLMs](https://openreview.net/forum?id=tRk1nofSmz) [arXiv](https://arxiv.org/abs/2504.11536) | ICLR 2026 | 499 |  | ReTool：代码解释器交错推理 + RL，数学推理效率与准确率提升 |
| A 推荐落地 | [RAGEN: Understanding Self-Evolution in LLM Agents via Multi-Turn Reinforcement Learning](https://arxiv.org/abs/2504.20073) | arXiv 2025 | 486 | ✓ | RAGEN/StarPO：多轮 Agent RL 框架，揭示 Echo Trap 并给出稳定化方案 |
| A 推荐落地 | [ToolRL: Reward is All Tool Learning Needs](https://openreview.net/forum?id=eOLdGbXT6t) [arXiv](https://arxiv.org/abs/2504.13958) | NeurIPS 2025 | 477 |  | ToolRL：工具调用奖励设计系统研究，细粒度奖励配方可直接复用 |
| A 推荐落地 | [WebThinker: Empowering Large Reasoning Models with Deep Research Capability](https://openreview.net/forum?id=7LKKHBAMzH) [arXiv](https://arxiv.org/abs/2504.21776) | NeurIPS 2025 | 431 | ✓ | WebThinker：推理模型自主搜索/浏览/写报告，开源 |
| A 推荐落地 | [SWE-RL: Advancing LLM Reasoning via Reinforcement Learning on Open Software Evolution](https://openreview.net/forum?id=ULblO61XZ0) [arXiv](https://arxiv.org/abs/2502.18449) | NeurIPS 2025 | 377 | ✓ | 基于规则相似度奖励在软件演化数据上做 RL，SWE-bench 实测提升，工程可复用 |
| A 推荐落地 | [WebRL: Training LLM Web Agents via Self-Evolving Online Curriculum Reinforcement Learning](https://openreview.net/forum?id=oVKEAFjEqv) [arXiv](https://arxiv.org/abs/2411.02337) | ICLR 2025 | 355 |  | WebRL：自进化课程 + ORM 的开源模型 Web Agent 在线 RL |
| A 推荐落地 | [R1-Searcher: Incentivizing the Search Capability in LLMs via Reinforcement Learning](https://arxiv.org/abs/2503.05592) | arXiv 2025 | 350 |  | R1-Searcher：两阶段结果奖励 RL 训练检索调用，无需冷启动 |
| A 推荐落地 | [DeepResearcher: Scaling Deep Research via Reinforcement Learning in Real-world Environments](https://aclanthology.org/2025.emnlp-main.22/) [arXiv](https://arxiv.org/abs/2504.03160) | EMNLP 2025 | 340 | ✓ | 真实网页环境下端到端 RL 训练深度研究 Agent |
| A 推荐落地 | [DigiRL: Training In-The-Wild Device-Control Agents with Autonomous Reinforcement Learning](https://proceedings.neurips.cc/paper_files/paper/2024/hash/1704ddd0bb89f159dfe609b32c889995-Abstract-Conference.html) [arXiv](https://arxiv.org/abs/2406.11896) | NeurIPS 2024 | 287 |  | DigiRL：在真实 Android 环境中以离线到在线 AWR 与自动评估器训练 GUI 智能体，成功率由 17.7% 提升至 67.2%，代码开源 |
| A 推荐落地 | [GUI-R1 : A Generalist R1-Style Vision-Language Action Model For GUI Agents](https://arxiv.org/abs/2504.10458) | arXiv 2025 | 284 |  | GUI-R1：统一动作空间规则奖励 RL，少量数据训练 GUI Agent |
| A 推荐落地 | [Memory-R1: Enhancing Large Language Model Agents to Manage and Utilize Memories via Reinforcement Learning](https://aclanthology.org/2026.acl-long.583/) [arXiv](https://arxiv.org/abs/2508.19828) | ACL 2026 | 283 |  | Memory-R1：RL 学习记忆增删改，少量数据即有效 |
| A 推荐落地 | [ZeroSearch: Incentivize the Search Capability of LLMs without Searching](https://arxiv.org/abs/2505.04588) | arXiv 2025 | 245 |  | ZeroSearch：以 LLM 模拟搜索引擎训练搜索能力，免除 API 成本 |
| A 推荐落地 | [RLEF: Grounding Code LLMs in Execution Feedback with Reinforcement Learning](https://openreview.net/forum?id=PzSG5nKe1q) [arXiv](https://arxiv.org/abs/2410.02089) | ICML 2025 Spotlight | 214 |  | RLEF：执行反馈多轮代码 RL，样本需求降一个数量级 |
| A 推荐落地 | [WebAgent-R1: Training Web Agents via End-to-End Multi-Turn Reinforcement Learning](https://aclanthology.org/2025.emnlp-main.401/) [arXiv](https://arxiv.org/abs/2505.16421) | EMNLP 2025 | 211 |  | WebAgent-R1：二值奖励端到端多轮 RL，WebArena-Lite 小模型大幅提升 |
| A 推荐落地 | [UI-R1: Enhancing Efficient Action Prediction of GUI Agents by Reinforcement Learning](https://ojs.aaai.org/index.php/AAAI/article/view/38816) [arXiv](https://arxiv.org/abs/2503.21620) | AAAI 2026 | 197 |  | UI-R1：规则动作奖励 + GRPO，少量数据提升 GUI 动作预测 |
| A 推荐落地 | [Agentic Reinforced Policy Optimization](https://openreview.net/forum?id=TX4k7BF6aO) [arXiv](https://arxiv.org/abs/2507.19849) | ICLR 2026 | 184 | ✓ | ARPO：工具调用后高熵处自适应分支 rollout，降低工具调用量 |
| A 推荐落地 | [SimpleTIR: End-to-End Reinforcement Learning for Multi-Turn Tool-Integrated Reasoning](https://openreview.net/forum?id=EplNy91Xqh) [arXiv](https://arxiv.org/abs/2509.02479) | ICLR 2026 | 175 |  | SimpleTIR：过滤含异常轮次的轨迹以稳定多轮工具推理 RL，即插即用 |
| A 推荐落地 | [ReSearch: Learning to Reason with Search for LLMs via Reinforcement Learning](https://openreview.net/forum?id=OuGAwwAT8G) [arXiv](https://arxiv.org/abs/2503.19470) | NeurIPS 2025 | 156 | ✓ | ReSearch：将检索调用纳入推理链、仅用结果奖励进行 RL，无需推理步骤标注，开源且多跳 QA 提升显著 |
| A 推荐落地 | [ToRL: Scaling Tool-Integrated RL](https://arxiv.org/abs/2503.23383) | arXiv 2025 | 148 |  | ToRL：在基座模型上直接进行代码解释器集成 RL，开源，7B 模型 AIME24 达 43.3%，较无工具 RL 提升 14 个百分点 |
| A 推荐落地 | [Reinforcement Learning for Long-Horizon Interactive LLM Agents](https://arxiv.org/abs/2502.01600) | arXiv 2025 | 141 |  | LOOP：无 value、单模型副本的 PPO 变体，AppWorld 显著提升 |
| A 推荐落地 | [Router-R1: Teaching LLMs Multi-Round Routing and Aggregation via Reinforcement Learning](https://openreview.net/forum?id=DWf4vroKWJ) [arXiv](https://arxiv.org/abs/2506.09033) | NeurIPS 2025 | 111 | ✓ | Router-R1：RL 学习多模型路由与聚合，兼顾成本 |
| A 推荐落地 | [StepSearch: Igniting LLMs Search Ability via Step-Wise Proximal Policy Optimization](https://aclanthology.org/2025.emnlp-main.1106/) [arXiv](https://arxiv.org/abs/2505.15107) | EMNLP 2025 | 103 | ✓ | StepSearch：步级 PPO + 信息增益中间奖励，多跳搜索提升 |
| A 推荐落地 | [Process vs. Outcome Reward: Which is Better for Agentic RAG Reinforcement Learning](https://openreview.net/forum?id=h3LlJ6Bh4S) [arXiv](https://arxiv.org/abs/2505.14069) | NeurIPS 2025 | 102 | ✓ | ReasonRAG：过程级奖励数据训练 Agentic RAG，数据效率高 |
| A 推荐落地 | [Agent World Model: Infinity Synthetic Environments for Agentic Reinforcement Learning](https://openreview.net/forum?id=OvLnVkV14P) [arXiv](https://arxiv.org/abs/2602.10090) | ICML 2026 | 99 | ✓ | 代码驱动、数据库支撑的 1000 个合成环境，可靠的 Agent RL 环境来源 |
| A 推荐落地 | [AgentGym-RL: Training LLM Agents for Long-Horizon Decision Making through Multi-Turn Reinforcement Learning](https://arxiv.org/abs/2509.08755) | arXiv 2025 | 94 | ✓ | AgentGym-RL：统一多环境多轮 Agent RL 框架，开源 |
| A 推荐落地 | [EnvScaler: Scaling Tool-Interactive Environments for LLM Agent via Programmatic Synthesis](https://aclanthology.org/2026.findings-acl.407/) [arXiv](https://arxiv.org/abs/2601.05808) | ACL Findings 2026 | 93 |  | 程序化合成工具交互环境（EnvScaler） |
| A 推荐落地 | [Information Gain-based Policy Optimization: A Simple and Effective Approach for Multi-Turn Search Agents](https://openreview.net/forum?id=qkWP6phrvZ) [arXiv](https://arxiv.org/abs/2510.14967) | ICLR 2026 | 74 | ✓ | IGPO：将每轮交互视为获取关于真实答案信息的过程，以策略生成正确答案概率的边际增量作为轮级内在奖励并与结果奖励结合，缓解多轮搜索 Agent 中的优势坍缩与信用分配问题，且无需外部过程奖励模型或蒙特卡洛估计；ICLR 2026、代码开源、实现简单；局限在于依赖参考答案，主要适用于有标准答案的检索问答类任务 |
| A 推荐落地 | [WebSailor-V2: Bridging the Chasm to Proprietary Agents via Synthetic Data and Scalable Reinforcement Learning](https://openreview.net/forum?id=HuP16O5SJf) [arXiv](https://arxiv.org/abs/2509.13305) | ICLR 2026 | 73 | ✓ | WebSailor-V2：高不确定任务合成 + 规模化 RL，BrowseComp 强基线 |
| A 推荐落地 | [DeepDive: Advancing Deep Search Agents with Knowledge Graphs and Multi-Turn RL](https://arxiv.org/abs/2509.10446) | arXiv 2025 | 70 | ✓ | 知识图谱合成难题 + 多轮 RL 的深度搜索 Agent |
| A 推荐落地 | [MobileRL: Online Agentic Reinforcement Learning for Mobile GUI Agents](https://openreview.net/forum?id=C3F0G9nXhl) [arXiv](https://arxiv.org/abs/2509.18119) | ICLR 2026 | 63 | ✓ | MobileRL：难度自适应 GRPO 的移动端 GUI Agent 在线 RL，开源 |
| A 推荐落地 | [CUA-Gym: Scaling Verifiable Training Environments and Tasks for Computer-Use Agents](https://arxiv.org/abs/2605.25624) | arXiv 2026 | 41 | ✓ | 可验证 CUA 任务/环境/奖励的规模化生成管线，直接服务计算机使用 Agent 的 RLVR |
| A 推荐落地 | [SETA: Scaling Environments for Terminal Agents](https://arxiv.org/abs/2607.10891) | arXiv 2026 | 29 | ✓ | 可验证终端环境规模化生成，服务终端 Agent RL |
| A 推荐落地 | [BIRD-RL: Scaling Agentic Reinforcement Learning over Stateful Data-Centric Environments](https://openreview.net/forum?id=UWzAnfVNIa) [arXiv](https://arxiv.org/abs/2610.29426) | NeurIPS 2026 | 1 | ✓ | 针对 SQL 调试等有状态数据环境，提出轨迹级持久化执行基础设施，在保证轨迹隔离的前提下复用数据库副本，空间效率提升 12.8 倍且无需 Kubernetes，并配合四阶段 Agent RL 课程；7B/14B 模型在 BIRD-CRITIC-SQLite 上成功率 44.4%/48.0%，接近 Claude-Opus-4.6 Agent（48.2%）；NeurIPS 2026、代码开源，可直接用于数据库类 Agent RL；需注意评测基准出自同一团队且领域较专 |
| A 推荐落地 | [Search-R1: Training LLMs to Reason and Leverage Search Engines with Reinforcement Learning]() | ? 0 | - |  | Search-R1：RL 训练模型多轮调用搜索引擎，开源，检索增强推理基线 |
| B 方法新颖 | [Reflexion: language agents with verbal reinforcement learning](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html) [arXiv](https://arxiv.org/abs/2303.11366) | NeurIPS 2023 | 7912 | ✓ | 语言反馈式"口头 RL"，无需更新权重，影响深远但非严格 RL 训练 |
| B 方法新颖 | [Eureka: Human-Level Reward Design via Coding Large Language Models](https://openreview.net/forum?id=IEduRUO55F) [arXiv](https://arxiv.org/abs/2310.12931) | ICLR 2024 | 1054 | ✓ | LLM 编写奖励函数驱动机器人 RL，方向为 LLM for RL |
| B 方法新颖 | [GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning](https://arxiv.org/abs/2507.19457) | arXiv 2025 | 900 | ✓ | GEPA：反思式提示进化，样本效率高于 GRPO，属 RL 替代路线 |
| B 方法新颖 | [SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning](https://openreview.net/forum?id=1BZdDrOyJH) [arXiv](https://arxiv.org/abs/2602.08234) | NeurIPS 2026 | 392 | ✓ | 技能库 + 递归演化的 Agent RL，经验蒸馏为可复用技能 |
| B 方法新颖 | [ArCHer: Training Language Model Agents via Hierarchical Multi-Turn RL]() [arXiv](https://arxiv.org/abs/2402.19446) | ICML 2024 | 323 |  | ArCHer：分层 actor-critic 多轮 RL |
| B 方法新颖 | [Text2Reward: Reward Shaping with Language Models for Reinforcement Learning](https://openreview.net/forum?id=tUM39YTRxH) [arXiv](https://arxiv.org/abs/2309.11489) | ICLR 2024 Spotlight | 293 |  | LLM 生成稠密奖励函数用于机器人 RL |
| B 方法新颖 | [Agent Q: Advanced Reasoning and Learning for Autonomous AI Agents](https://arxiv.org/abs/2408.07199) | arXiv 2024 | 256 |  | MCTS + 自批评 + DPO 的 Web Agent 训练 |
| B 方法新颖 | [Scaling Long-Horizon LLM Agent via Context-Folding](https://arxiv.org/abs/2510.11967) | arXiv 2025 | 202 |  | Context-Folding：智能体可分支子轨迹并折叠为摘要，配合 FoldGRPO 端到端 RL，以更小活动上下文完成长程任务 |
| B 方法新颖 | [Privileged Information Distillation for Language Models](https://arxiv.org/abs/2602.04942) | arXiv 2026 | 139 |  | 特权信息蒸馏用于多轮 Agent |
| B 方法新颖 | [Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents](https://arxiv.org/abs/2604.10674) | arXiv 2026 | 131 |  | 技能条件自蒸馏，缓解 OPSD 与 RL 结合时的训练崩溃 |
| B 方法新颖 | [Reinforcement Learning for Self-Improving Agent with Skill Library](https://aclanthology.org/2026.acl-long.69/) [arXiv](https://arxiv.org/abs/2512.17102) | ACL 2026 | 128 | ✓ | SAGE：技能库增强 GRPO 实现 Agent 自我进化 |
| B 方法新颖 | [SKILL0: In-Context Agentic Reinforcement Learning for Skill Internalization](https://aclanthology.org/2026.findings-emnlp.215/) [arXiv](https://arxiv.org/abs/2604.02268) | EMNLP Findings 2026 | 122 |  | 技能上下文逐步撤除的课程 RL，将技能内化到参数中 |
| B 方法新颖 | [Tree Search for LLM Agent Reinforcement Learning](https://openreview.net/forum?id=ZpQwAFhU13) [arXiv](https://arxiv.org/abs/2509.21240) | ICLR 2026 | 114 | ✓ | Tree-GRPO：树搜索式 rollout 共享前缀以节省预算，并从树结构获得过程级相对优势，代码开源 |
| B 方法新颖 | [Agentic Memory: Learning Unified Long-Term and Short-Term Memory Management for Large Language Model Agents](https://aclanthology.org/2026.acl-long.981/) [arXiv](https://arxiv.org/abs/2601.01885) | ACL 2026 | 113 |  | AgeMem：RL 统一长短期记忆管理 |
| B 方法新颖 | [Agentic Reasoning and Tool Integration for LLMs via Reinforcement Learning](https://arxiv.org/abs/2505.01441) | arXiv 2025 | 111 |  | ARTIST：结果奖励驱动的工具调用与推理统一框架 |
| B 方法新颖 | [AgentEvolver: Towards Efficient Self-Evolving Agent System](https://arxiv.org/abs/2511.10395) | arXiv 2025 | 107 |  | AgentEvolver：以自提问、自导航、自归因降低智能体 RL 的任务构造与探索成本 |
| B 方法新颖 | [Hindsight Credit Assignment for Long-Horizon LLM Agents](https://arxiv.org/abs/2603.08754) | arXiv 2026 | 94 |  | HCAPO：LLM 作为事后 critic 的长程信用分配 |
| B 方法新颖 | [CUDA Agent: Large-Scale Agentic RL for High-Performance CUDA Kernel Generation](https://arxiv.org/abs/2602.24286) | arXiv 2026 | 93 |  | 大规模 Agent RL 生成高性能 CUDA 核 |
| B 方法新颖 | [Chain-of-Agents: End-to-End Agent Foundation Models via Multi-Agent Distillation and Agentic RL](https://arxiv.org/abs/2508.13167) | arXiv 2025 | 83 | ✓ | Chain-of-Agents：多智能体系统蒸馏为单一智能体基础模型并叠加 agentic RL，模型与代码开源 |
| B 方法新颖 | [Self-Distilled Agentic Reinforcement Learning](https://arxiv.org/abs/2605.15155) | arXiv 2026 | 81 |  | 多轮 Agent 的自蒸馏 RL（SDAR） |
| B 方法新颖 | [ARPO:End-to-End Policy Optimization for GUI Agents with Experience Replay](https://arxiv.org/abs/2505.16282) | arXiv 2025 | 80 | ✓ | ARPO：GUI Agent 端到端策略优化 + 经验回放 |
| B 方法新颖 | [Hierarchy-of-Groups Policy Optimization for Long-Horizon Agentic Tasks](https://openreview.net/forum?id=T8Dev99qnz) [arXiv](https://arxiv.org/abs/2602.22817) | ICLR 2026 | 75 | ✓ | 分层分组优势估计，解决步级 GRPO 上下文不一致 |
| B 方法新颖 | [Agentic Reinforcement Learning with Implicit Step Rewards](https://openreview.net/forum?id=ooROvpmxMV) [arXiv](https://arxiv.org/abs/2509.19199) | ICLR 2026 | 63 | ✓ | iStar：隐式步级奖励，与标准 RL 算法无缝结合 |
| B 方法新颖 | [SEED: Self-Evolving On-Policy Distillation for Agentic Reinforcement Learning](https://arxiv.org/abs/2607.14777) | arXiv 2026 | 61 | ✓ | 自进化在线蒸馏：轨迹转为事后技能 |
| B 方法新颖 | [Training Reasoning Models in Simulation to Natively Use Real Robots](https://arxiv.org/abs/2611.18562) | arXiv 2026 | 52 |  | PEAR/RURL：仿照计算机使用智能体的训练方式，仅在仿真中以 RL（无示范）训练 27B 开源权重推理模型直接输出末端位姿，LIBERO 成功率 1.6%→74.4%，在新任务上较示范微调的 π0.5 显著更鲁棒，迁移至真实双臂机器人 60% 成功且通用能力无可测退化；范式新颖，但真机试验规模未在摘要中说明，且未提及开源 |
| B 方法新颖 | [Skill1: Unified Evolution of Skill-Augmented Agents via Reinforcement Learning](https://arxiv.org/abs/2605.06130) | arXiv 2026 | 50 |  | Skill1：单一策略在同一结果奖励下协同学习技能检索、使用与蒸馏，利用奖励高/低频分量分别分配信用 |
| B 方法新颖 | [Beyond Trajectory-Level Attribution: Graph-Based Credit Assignment for Agentic Reinforcement Learning](https://openreview.net/forum?id=zAFrIOeTCp) [arXiv](https://arxiv.org/abs/2605.26684) | ICML 2026 | 43 | ✓ | GraphGPO：状态转移图上的步级优势估计 |
| B 方法新颖 | [Harness-R1: Learning to Edit Executable Runtime Harnesses from Agent Failure Trajectories](https://arxiv.org/abs/2608.02276) | arXiv 2026 | 39 |  | RL 训练"harness 工程师"编辑 Agent 运行时 |
| B 方法新颖 | [CompactionRL: Reinforcement Learning with Context Compaction for Long-Horizon Agents](https://arxiv.org/abs/2607.05378) | arXiv 2026 | 39 |  | 上下文压缩与任务执行联合 RL |
| B 方法新颖 | [SOD: Step-wise On-policy Distillation for Small Language Model Agents](https://arxiv.org/abs/2605.07725) | arXiv 2026 | 37 | ✓ | 步级在线蒸馏用于小模型工具推理，抑制错误级联 |
| B 方法新颖 | [RLAnything: Forge Environment, Policy, and Reward Model in Completely Dynamic RL System](https://openreview.net/forum?id=JLQV6NxS6W) [arXiv](https://arxiv.org/abs/2602.02488) | ICML 2026 | 28 | ✓ | 环境/策略/奖励模型闭环联合优化 |
| B 方法新颖 | [Afterburner: Reinforcement Learning Facilitates Self-Improving Code Efficiency Optimization](https://openreview.net/forum?id=At8OUlyTOu) [arXiv](https://arxiv.org/abs/2505.23387) | NeurIPS 2025 | 26 | ✓ | GRPO 驱动代码效率迭代优化 |
| B 方法新颖 | [Just-In-Time Reinforcement Learning: Continual Learning in LLM Agents Without Gradient Updates](https://openreview.net/forum?id=pLvye0zHUC) [arXiv](https://arxiv.org/abs/2601.18510) | ICML 2026 Spotlight | 25 | ✓ | JitRL：无梯度的测试时策略优化，基于记忆估计优势调制 logits |
| B 方法新颖 | [DynaWeb: Model-Based Reinforcement Learning of Web Agents](https://aclanthology.org/2026.emnlp-main.2404/) [arXiv](https://arxiv.org/abs/2601.22149) | EMNLP 2026 | 22 | ✓ | DynaWeb：训练预测动作后网页表示的 Web 世界模型作为合成环境，智能体在“想象”中大规模 rollout 做在线 RL，并随机穿插真实专家轨迹以稳定训练，在 WebArena 与 WebVoyager 上提升开源 Web 智能体（EMNLP 2026）；将基于模型的 RL 引入 LLM 智能体训练具有新意，但摘要未给出具体增益、世界模型的误差累积影响及开源信息 |
| B 方法新颖 | [Generalizable End-to-End Tool-Use RL with Synthetic CodeGym](https://openreview.net/forum?id=QRSeFZfu8E) [arXiv](https://arxiv.org/abs/2509.17325) | ICLR 2026 | 21 | ✓ | CodeGym：编程题合成工具使用训练环境，泛化性好 |
| B 方法新颖 | [CM2: Reinforcement Learning with Checklist Rewards for Multi-Turn and Multi-Step Agentic Tool Use](https://openreview.net/forum?id=WFTd0B5z01) [arXiv](https://arxiv.org/abs/2602.12268) | NeurIPS 2026 | 15 | ✓ | 清单奖励替代可验证奖励，用于多轮多步工具 Agent |
| B 方法新颖 | [Learn the Ropes, Then Trust the Wins: Self-imitation with Progressive Exploration for Agentic Reinforcement Learning](https://openreview.net/forum?id=Kssko33Ekq) [arXiv](https://arxiv.org/abs/2509.22601) | ICLR 2026 | 14 | ✓ | SPEAR：自模仿学习渐进平衡 Agent RL 探索与利用 |
| B 方法新颖 | [Mock Worlds, Real Skills: Building Small Agentic Language Models with Synthetic Tasks, Simulated Environments, and Rubric-Based Rewards](https://aclanthology.org/2026.acl-long.570/) [arXiv](https://arxiv.org/abs/2601.22511) | ACL 2026 | 12 | ✓ | 合成任务 + 模拟环境 + rubric 奖励训练小模型 Agent |
| B 方法新颖 | [StraTA: Incentivizing Agentic Reinforcement Learning with Strategic Trajectory Abstraction](https://openreview.net/forum?id=Tyr5VMW1pW) [arXiv](https://arxiv.org/abs/2605.06642) | NeurIPS 2026 | 7 | ✓ | 显式轨迹级策略抽象的分层 GRPO |
| B 方法新颖 | [Masked Diffusion Language Models are Strong and Steerable Text-Based World Models for Agentic RL](https://openreview.net/forum?id=tmE031m5iF) [arXiv](https://arxiv.org/abs/2607.16204) | NeurIPS 2026 | 3 | ✓ | 以掩码扩散语言模型（MDLM）替代自回归模型作可控的文本世界模型，利用双向去噪同时条件化工具模式、历史轮次与预期结果等全局锚点，为 Agent RL 合成环境，并开源 239K 条跨 9 个环境的状态–动作轨迹与即插即用 GRPO 框架；在 ScienceWorld/ALFWorld/AppWorld 上零样本迁移，但“最高 47% 绝对提升”为最优配置相对基线的结果，基线强度与平均增益需查阅正文核实 |
| C 参考 | [VLA-RL: Towards Masterful and General Robotic Manipulation with Scalable Reinforcement Learning](https://arxiv.org/abs/2505.18719) | IEEE/RJS International Conference on Intelligent RObots and Systems 2025 | 274 |  | VLA 在线 RL，机器人方向 |
| C 参考 | [ReSum: Unlocking Long-Horizon Search Intelligence via Context Summarization](https://arxiv.org/abs/2509.13313) | arXiv 2025 | 194 | ✓ | 上下文摘要扩展搜索 Agent 长程探索，RL 为辅助 |
| C 参考 | [Training-Free Group Relative Policy Optimization](https://arxiv.org/abs/2510.08191) | arXiv 2025 | 81 |  | 以组内语义优势迭代提炼经验知识作为上下文先验，无参数更新提升 API 模型的数学与搜索智能体表现；实质为经验库式上下文学习而非策略优化，命名易引起误解，但落地成本低 |
| C 参考 | [Skill-Pro: Learning Reusable Skills from Experience via Non-Parametric PPO for LLM Agents](https://arxiv.org/abs/2602.01869) | arXiv 2026 | 80 |  | 非参数化 PPO 学习可复用技能 |
| C 参考 | [MetaClaw: Just Talk - An Agent That Meta-Learns and Evolves in the Wild](https://arxiv.org/abs/2603.17187) | arXiv 2026 | 40 | ✓ | 部署中持续元学习的 Agent，平台特定 |
| C 参考 | [ProcMEM: Learning Reusable Procedural Memory from Experience via Non-Parametric PPO for LLM Agents](https://openreview.net/forum?id=9kJQjx2B80) | ICML 2026 Spotlight | 31 | ✓ | 非参数 PPO 的程序性记忆（无摘要，待复核） |
| C 参考 | [CaPtain: Post-Training Open Robot-Use Agents with a Physics Critic](https://arxiv.org/abs/2610.40799) | arXiv 2026 | 27 |  | 面向机器人 Code-as-Policy 的 SFT+多轮 RL 开源管线（代码、数据、权重全部公开），以读取仿真器特权状态的物理评论家做逐轮信用分配，4B 模型 LIBERO 成功率 55.4%→73.8%；属领域专用应用，且评论家依赖仿真特权状态，向通用 LLM 智能体迁移有限，"超越前沿模型"仅限所选基准 |
| C 参考 | [StitchCUDA: An Automated Multi-Agents End-to-End GPU Programing Framework with Rubric-based Agentic Reinforcement Learning](https://openreview.net/forum?id=Id4iwq3dnF) [arXiv](https://arxiv.org/abs/2603.02637) | ICML 2026 | 15 | ✓ | 多 Agent GPU 编程 + rubric RL，领域专用 |
| C 参考 | [RoboHarness-RL: Agentic Reinforcement Learning for VLM-Based Robot Manipulation](https://arxiv.org/abs/2611.32016) | arXiv 2026 | 10 |  | 以工具调用形式让紧凑 VLM（Qwen3.5-9B）经 SFT 冷启动后进行多轮结果奖励 RL 来操控机器人，并以分层记忆（LiteHarness）压缩交互上下文；RoboTwin 2.0 成功率 31.2%→44.0%、LIBERO-Pro 57.8%→73.3%，未见场景亦有提升；属具身领域的专用应用且仅在仿真基准验证，目前仅有项目主页、未见代码，作为 Agent RL 迁移到机器人场景的参考 |
| C 参考 | [Neso: Unlocking Robot-Use Capability in LLMs Efficiently via Reinforcement Learning](https://arxiv.org/abs/2612.02557) | arXiv 2026 | 7 |  | Neso：以树状课程、可验证任务进度奖励与分阶段上下文退火，在无专家示范的条件下以仿真 RL 训练 27B 机器人使用智能体直接输出末端位姿，LIBERO-Spatial 成功率 0.2%→70.6%，并蒸馏至 4B 后再经 RL 达 71.6%，真机未见任务 40 次中成功 12 次；属具身领域专用应用，训练与主要评测仅限 LIBERO-Spatial 单一子集，未见代码，方法思路与已收录的 PEAR 接近，作为 Agent RL 迁移到机器人场景的参考 |
| C 参考 | [Phycoder: Physical Coding Model via Efficient Reinforcement Learning for Generalizable and Native Robot-Use](https://arxiv.org/abs/2612.15470) | arXiv 2026 | 6 |  | Phycoder/SPARK：以恒定马尔可夫状态（实时 RGB 视图 + 物理执行回执）替代不断增长的多轮对话上下文，结合状态对齐的信用分配与前沿自回放，从 27B 基座零示范 RL 训练机器人使用模型；LIBERO 全 40 任务成功率 75.0%（PEAR 为 74.4%），算力约为其 1/10（3.1k H100 GPU 小时）、交互轮数减少 6.8 倍；主要价值在训练成本而非精度（仅 +0.6 个百分点），属具身领域应用，摘要表述营销化且未见代码，结论需复核 |
| C 参考 | [AgentGL: Towards Agentic Graph Learning with LLMs via Reinforcement Learning](https://aclanthology.org/2026.acl-long.1161/) [arXiv](https://arxiv.org/abs/2604.05846) | ACL 2026 | 4 | ✓ | AgentGL：面向图数据的智能体 RL，配备图原生工具与课程 RL，属领域专用应用 |

## 训练系统/效率

| 评级 | 论文 | 会议/来源 | 引用 | 代码 | 要点 |
|---|---|---|---|---|---|
| A 推荐落地 | [HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256) | European Conference on Computer Systems 2024 | 2974 | ✓ | verl（HybridFlow）RLHF 训练框架，业界广泛使用 |
| A 推荐落地 | [On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes](https://openreview.net/forum?id=3zKtaqxLhW) [arXiv](https://arxiv.org/abs/2306.13649) | ICLR 2024 | 1675 |  | GKD：在线蒸馏，学生自生成序列上学习，现已成为后训练标配 |
| A 推荐落地 | [AREAL: A Large-Scale Asynchronous Reinforcement Learning System for Language Reasoning](https://openreview.net/forum?id=X9diEuva9R) [arXiv](https://arxiv.org/abs/2505.24298) | NeurIPS 2025 | 388 | ✓ | 全异步 RL 训练系统 AReaL，开源，显著提升 GPU 利用率与训练速度 |
| A 推荐落地 | [ThinkPrune: Pruning Long Chain-of-Thought of LLMs via Reinforcement Learning](https://arxiv.org/abs/2504.01296) | Trans. Mach. Learn. Res. 2025 | 180 | ✓ | ThinkPrune：token 上限约束 RL 压缩长思考，几乎不掉点 |
| A 推荐落地 | [Act Only When It Pays: Efficient Reinforcement Learning for LLM Reasoning via Selective Rollouts](https://openreview.net/forum?id=x5lITYXmW2) [arXiv](https://arxiv.org/abs/2506.02177) | NeurIPS 2025 | 167 | ✓ | GRESO：预测并跳过无信息 prompt，降低 rollout 开销 |
| A 推荐落地 | [Thinkless: LLM Learns When to Think](https://openreview.net/forum?id=ariVQf0KZx) [arXiv](https://arxiv.org/abs/2505.13379) | NeurIPS 2025 | 165 | ✓ | Thinkless：RL 学习何时长思考，显著降低推理成本 |
| A 推荐落地 | [Agent Lightning: Train ANY AI Agents with Reinforcement Learning](https://arxiv.org/abs/2508.03680) | arXiv 2025 | 164 |  | Agent Lightning：Agent 执行与 RL 训练完全解耦，现有 Agent 几乎零改动接入 |
| A 推荐落地 | [MOPD: Multi-Teacher On-Policy Distillation for Capability Integration in LLM Post-Training](https://arxiv.org/abs/2606.30406) | arXiv 2026 | 148 |  | MOPD：多领域 RL 教师在线蒸馏合并能力，优于 Mix-RL |
| A 推荐落地 | [CPPO: Accelerating the Training of Group Relative Policy Optimization-Based Reasoning Models](https://openreview.net/forum?id=SVHerutWxp) [arXiv](https://arxiv.org/abs/2503.22342) | NeurIPS 2025 | 130 | ✓ | CPPO：剪除低优势样本加速 GRPO 训练 |
| A 推荐落地 | [Stabilizing MoE Reinforcement Learning by Aligning Training and Inference Routers](https://arxiv.org/abs/2510.11370) | arXiv 2025 | 118 |  | Rollout Routing Replay（R3）：记录推理引擎的专家路由并在训练时回放，显著降低训推策略 KL、缓解 MoE RL 训练崩溃，且不降低训练速度，实现改动小、易于接入现有框架 |
| A 推荐落地 | [S-GRPO: Early Exit via Reinforcement Learning in Reasoning Models](https://openreview.net/forum?id=wNMK5o0Vfg) [arXiv](https://arxiv.org/abs/2505.07686) | NeurIPS 2025 | 116 |  | S-GRPO：串行分组衰减奖励实现推理早停，缩短 CoT |
| A 推荐落地 | [VerlTool: Towards Holistic Agentic Reinforcement Learning with Tool Use](https://arxiv.org/abs/2509.01055) | Trans. Mach. Learn. Res. 2025 | 113 | ✓ | VerlTool：基于 verl 的统一工具 Agent RL 框架，异步执行 |
| A 推荐落地 | [Defeating the Training-Inference Mismatch via FP16](https://arxiv.org/abs/2510.26788) | arXiv 2025 | 111 |  | 将 BF16 改为 FP16 即可消除训推精度不一致、稳定 RL 训练，几乎零工程代价 |
| A 推荐落地 | [Not All Rollouts are Useful: Down-Sampling Rollouts in LLM Reinforcement Learning]() [arXiv](https://arxiv.org/abs/2504.13818) | ICML 2026 | 110 | ✓ | PODS：最大方差下采样 rollout，降低更新成本 |
| A 推荐落地 | [AdaCoT: Pareto-Optimal Adaptive Chain-of-Thought Triggering via Reinforcement Learning](https://arxiv.org/abs/2505.11896) | arXiv 2025 | 106 |  | AdaCoT：RL 决定是否触发 CoT，生产场景降本 |
| A 推荐落地 | [Sample More to Think Less: Group Filtered Policy Optimization for Concise Reasoning](https://openreview.net/forum?id=UKOqoULbZS) [arXiv](https://arxiv.org/abs/2508.09726) | ICLR 2026 | 90 |  | GFPO：训练时多采样过滤，推理时缩短长度 |
| A 推荐落地 | [Improving Data Efficiency for LLM Reinforcement Fine-tuning Through Difficulty-targeted Online Data Selection and Rollout Replay](https://openreview.net/forum?id=uwUkETPIJN) [arXiv](https://arxiv.org/abs/2506.05316) | NeurIPS 2025 | 80 | ✓ | 难度自适应在线选数 + rollout 回放，降低 RL 微调成本 |
| A 推荐落地 | [Prosperity before Collapse: How Far Can Off-Policy RL Reach with Stale Data on LLMs?](https://openreview.net/forum?id=IIgl5MWelz) [arXiv](https://arxiv.org/abs/2510.01161) | ICLR 2026 | 74 |  | M2PO：约束重要性权重二阶矩，容忍高度陈旧数据的异步 RL |
| A 推荐落地 | [SkyRL-Agent: Efficient RL Training for Multi-turn LLM Agent](https://arxiv.org/abs/2511.16108) | arXiv 2025 | 71 |  | SkyRL-Agent：异步调度 + 工具增强配方，SWE-Bench 成本减半 |
| A 推荐落地 | [DORA: A Scalable Asynchronous Reinforcement Learning System for Language Model Training](https://openreview.net/forum?id=DXbHLaGcFU) [arXiv](https://arxiv.org/abs/2604.26256) | NeurIPS 2026 | 22 | ✓ | 异步 RL 系统，兼顾长尾轨迹、数据完整性与有界陈旧度 |
| A 推荐落地 | [Prune as You Generate: Online Rollout Pruning for Faster and Better RLVR](https://aclanthology.org/2026.acl-long.632/) [arXiv](https://arxiv.org/abs/2603.24840) | ACL 2026 | 21 |  | ARRoL：生成过程中由在线训练的轻量质量头预测部分 rollout 成功率并提前剪枝，同时使保留样本正误更均衡以增强组内优势信号；在推理引擎内剪枝并重新组批，GRPO/DAPO 上于 1B–8B 模型平均准确率 +2.3～3.0、训练提速至多 1.7 倍，代码开源（ACL 2026）；需改动推理引擎，集成代价中等 |
| A 推荐落地 | [Stable Asynchrony: Variance-Controlled Off-Policy RL for LLMs](https://openreview.net/forum?id=kiC03dyH9P) [arXiv](https://arxiv.org/abs/2602.17616) | ICML 2026 | 20 | ✓ | VCPO：指出高异步度下陈旧 rollout 产生重尾重要性权重、策略梯度方差随有效样本量（ESS）坍缩而激增，据此按 ESS 动态缩放学习率并引入离策略闭式最小方差基线，无需 critic、额外开销小；在 128 步离策略的极端设置下仍稳定训练，长程工具使用任务上与同步训练持平且训练时间缩短 2.5 倍；ICML 2026、代码开源（mit-han-lab/vcpo），可直接嵌入现有 GRPO/REINFORCE 异步管线，与 M2PO 等工作互补；摘要未给出数学基准的具体精度数值，收益幅度需结合论文正文核实 |
| A 推荐落地 | [L1: Controlling How Long A Reasoning Model Thinks With Reinforcement Learning]() | ? 0 | - |  | L1/LCPO：RL 实现推理长度可控，按预算分配推理算力 |
| B 方法新颖 | [StreamRL: Scalable, Heterogeneous, and Elastic RL for LLMs with Disaggregated Stream Generation](https://arxiv.org/abs/2504.15930) | arXiv 2025 | 94 |  | StreamRL：论证生成与训练分离（disaggregated）架构在大规模、异构及跨数据中心场景下优于共置架构，以流式生成打破同步 RL 的阶段边界并在异步 RL 中实现完全重叠，同时以输出长度排序模型识别长尾样本、做偏斜感知的调度；吞吐较现有系统最高提升 2.66 倍，异构跨数据中心场景性价比最高提升 1.33 倍，已被后续工作广泛引用（约 94 次）；但未见开源实现，依赖专用集群基础设施，其长尾调度等思路可借鉴到 veRL/AReaL 等框架，故列 B |
| B 方法新颖 | [Single-Rollout Asynchronous Optimization for Agentic Reinforcement Learning](https://arxiv.org/abs/2607.07508) | arXiv 2026 | 59 |  | 单 rollout 异步优化，解决 GRPO 组采样与异步 Agent 训练不匹配 |
| B 方法新颖 | [Trajectory Balance with Asynchrony: Decoupling Exploration and Learning for Fast, Scalable LLM Post-Training](https://openreview.net/forum?id=VwPt1WDQNB) [arXiv](https://arxiv.org/abs/2503.18929) | NeurIPS 2025 | 42 | ✓ | TBA：轨迹平衡目标支持异步离策略后训练 |
| B 方法新颖 | [Weak-to-Strong Generalization via Direct On-Policy Distillation](https://arxiv.org/abs/2607.05394) | arXiv 2026 | 36 |  | 迁移小模型 RL 引起的策略偏移到大模型，降低 RL 成本 |
| B 方法新颖 | [Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807) | arXiv 2026 | 33 |  | Score centering：以加性校正项抵消训推引擎漂移，在 0.6B–30B 模型上匹敌或优于重要性采样修正 |
| B 方法新颖 | [TRACE: A Unified Rollout Budget Allocation Framework for Efficient Agentic Reinforcement Learning](https://aclanthology.org/2026.emnlp-main.1610/) [arXiv](https://arxiv.org/abs/2606.11119) | EMNLP 2026 | 21 | ✓ | 面向多轮 Agent 的前缀级 rollout 预算分配 |
| B 方法新颖 | [On the Origin and Evolution of Training-Inference Mismatch in LLM Reinforcement Learning](https://arxiv.org/abs/2610.40945) | arXiv 2026 | 9 |  | 将训练–推理不一致精确分解为推理引擎的数值误差（近似恒定偏差，可通过前缀中心化消除）与异步采样的策略滞后（经更新形成正反馈），指出重要性加权在比率有效样本量低于一半时失效，据此提出 DLC（中心化 + 针对采样端权重裁剪 + 按 ESS 阈值重同步）；分析框架新颖，但实验仅在 Qwen3-0.6B/1.7B 上进行，且未见开源代码，大规模适用性待验证 |
| B 方法新颖 | [You Only Need Minimal RLVR Training: Extrapolating LLMs via Rank-1 Trajectories](https://openreview.net/forum?id=FGnWADI4yz) [arXiv](https://arxiv.org/abs/2605.21468) | NeurIPS 2026 | 8 | ✓ | RLVR 权重轨迹近似秩一，线性外推节省训练 |
| B 方法新颖 | [Detent: Batch-Invariant LLM Serving and RL Rollouts at Near-Stock Speed](https://arxiv.org/abs/2611.10611) | arXiv 2026 | 8 |  | 将推理引擎的 kernel 选择建模为程序，仅固定并按负载调优少数批相关参数即可实现批不变性：在 vLLM/SGLang 上部署 Llama-3.1-70B 与 Qwen3-30B-A3B，单 token 延迟为原生设置的 1.04–1.17 倍（官方确定性模式为 1.67–10.3 倍），rollout 与训练端 logprob 逐位一致，且使 BF16 GRPO 在原生设置崩溃处保持稳定；从根源消除训练–推理不一致，工程价值高，但目前未见开源代码，自行复现涉及引擎 kernel 调度改造，故暂列 B |
| B 方法新颖 | [Selective Rollout: Mid-Trajectory Termination for Multi-Sample Agent RL](https://openreview.net/forum?id=cFDtppAAdg) [arXiv](https://arxiv.org/abs/2605.05802) | NeurIPS 2026 | 6 | ✓ | Selective Rollout：在多轮 Agent RL 中以组内部分轨迹的平均成对前缀编辑距离作单参数门控，提前终止预计零奖励方差的 GRPO 组，从而在 rollout 进行中（而非事前或事后）节省算力；代码开源、接入代价低，但实证仅为 ALFWorld 上 Qwen2.5-7B 的 60 轮训练（4 个随机种子，墙钟 -10.7%、未见任务成功率 +2.5pp，后者仅基于 50 个任务），在其他环境与更长训练中的收益尚待验证 |
| C 参考 | [DeepSeek Elastic Compute (DSec): A Sandbox Infrastructure for Effective Agentic Training at Scale](https://arxiv.org/abs/2609.22978) | arXiv 2026 | 23 |  | DeepSeek 生产级 Agent RL 沙箱平台 DSec 的系统报告：统一 FnCall/容器/microVM/全虚拟机后端，分层镜像按需加载、高密度超卖，并与 RL 框架协同将有状态 rollout 与可抢占 GPU 训练解耦（单元约 160 节点、日均约 300 万沙箱、38 万并发）；对自建大规模 Agent RL 环境基础设施有较高参考价值，但未开源，评估以部署指标为主、缺少与现有方案的对照 |
| C 参考 | [SamePath: Full-Stack Deterministic LLM Inference Across GPU Generations and Vendors](https://arxiv.org/abs/2612.11575) | arXiv 2026 | 5 | ✓ | SamePath：在服务栈各层强制“同一输出值以相同运算、相同顺序计算”的不变式，首次实现 BF16 权重在 NVIDIA 与 AMD GPU 间逐位一致的确定性推理，在 8 种 GPU、4 个模型上同族保留默认吞吐的 60–81%、跨厂商最高 55%，较 SGLang 同卡确定性模式快至多 2.6 倍；思路新颖，但 RL 仅作为动机、摘要未报告任何 RL 训练实验，吞吐损失仍明显，且代码尚为“将发布”状态，作为训练–推理一致性方向的参考（与已收录的 Detent 互补） |

## 多模态RL

| 评级 | 论文 | 会议/来源 | 引用 | 代码 | 要点 |
|---|---|---|---|---|---|
| A 推荐落地 | [Aligning Large Multimodal Models with Factually Augmented RLHF](https://aclanthology.org/2024.findings-acl.775/) [arXiv](https://arxiv.org/abs/2309.14525) | ACL Findings 2024 | 986 |  | 事实增强 RLHF 降低多模态幻觉，LLaVA-RLHF |
| A 推荐落地 | [Video-R1: Reinforcing Video Reasoning in MLLMs](https://openreview.net/forum?id=a2JTVVvcEl) [arXiv](https://arxiv.org/abs/2503.21776) | NeurIPS 2025 | 669 |  | Video-R1：T-GRPO 与视频推理数据集 |
| A 推荐落地 | [Visual-RFT: Visual Reinforcement Fine-Tuning](https://arxiv.org/abs/2503.01785) | IEEE International Conference on Computer Vision 2025 | 660 | ✓ | Visual-RFT：可验证奖励扩展到检测/分类等视觉任务，开源 |
| A 推荐落地 | [VLM-R1: A Stable and Generalizable R1-style Large Vision-Language Model](https://arxiv.org/abs/2504.07615) | arXiv 2025 | 604 | ✓ | VLM-R1：R1 式规则奖励迁移到视觉理解，开源稳定 |
| A 推荐落地 | [Enhancing the Reasoning Ability of Multimodal Large Language Models via Mixed Preference Optimization](https://arxiv.org/abs/2411.10442) | arXiv 2024 | 294 | ✓ | MPO 混合偏好优化 + MMPR 数据集，InternVL 系列采用 |
| A 推荐落地 | [SFT or RL? An Early Investigation into Training R1-Like Reasoning Large Vision-Language Models](https://arxiv.org/abs/2504.11468) | Trans. Mach. Learn. Res. 2025 | 256 | ✓ | 指出 SFT 伪推理路径损害后续 RL，对 VLM 训练流程有直接指导 |
| A 推荐落地 | [NoisyRollout: Reinforcing Visual Reasoning with Data Augmentation](https://openreview.net/forum?id=9zD2i7YRot) [arXiv](https://arxiv.org/abs/2504.13055) | NeurIPS 2025 | 125 | ✓ | NoisyRollout：图像扰动增强 rollout 探索，零额外成本 |
| A 推荐落地 | [Unlocking Multimodal Mathematical Reasoning via Process Reward Model](https://openreview.net/forum?id=96I8PGPALv) [arXiv](https://arxiv.org/abs/2501.04686) | NeurIPS 2025 | 43 | ✓ | URSA：三阶段构建多模态数学推理——MMathCoT-1M 训练 URSA-8B、自动合成兼顾逻辑正确性与感知一致性的过程标注（DualMath-1.1M）训练 PRM，再以 PS-GRPO 将 PRM 引入在线 RL 并缓解过程奖励的 reward hacking，较 vanilla GRPO 有提升，6 个基准平均超 GPT-4o 2.7%；代码、数据与模型开源（NeurIPS 2025），可直接作为多模态 PRM 与 RL 管线的起点，但验证集中于数学领域 |
| A 推荐落地 | [Think or Not? Selective Reasoning via Reinforcement Learning for Vision-Language Models](https://openreview.net/forum?id=qI95wZZCWh) [arXiv](https://arxiv.org/abs/2505.16854) | NeurIPS 2025 | 35 | ✓ | TON：SFT 阶段以“thought dropout”随机将推理链替换为空思考作为冷启动，再以 GRPO 让模型自主学习何时需要推理；在 GSM8K、CLEVR/Super-CLEVR/GeoQA 与 AITZ 上（3B/7B）相对原始 GRPO 显著缩短输出长度（“最高 90%”为最优情形）而精度持平或略升；代码开源、仅需改动数据与训练流程，是降低推理 RL 推理成本的低代价方案 |
| A 推荐落地 | [MM-RLHF: The Next Step Forward in Multimodal LLM Alignment](https://openreview.net/forum?id=ULJ4gJJYFp) | ICML 2025 | 1 |  | 发布 12 万对细粒度人工标注多模态偏好数据，并提出先生成评语再打分的 Critique-Based RM 与动态奖励缩放；ICML 2025，数据与模型可直接用于 MLLM 对齐 |
| B 方法新颖 | [RLHF-V: Towards Trustworthy MLLMs via Behavior Alignment from Fine-Grained Correctional Human Feedback](https://arxiv.org/abs/2312.00849) | Computer Vision and Pattern Recognition 2023 | 600 | ✓ | 细粒度纠错式人类反馈对齐 MLLM，降低幻觉，数据与代码开源 |
| B 方法新颖 | [VL-Rethinker: Incentivizing Self-Reflection of Vision-Language Models with Reinforcement Learning](https://openreview.net/forum?id=4oYxzssbVg) [arXiv](https://arxiv.org/abs/2504.08837) | NeurIPS 2025 Spotlight | 434 | ✓ | VLM 慢思考 RL：选择性样本回放 + 强制反思，多模态推理基准 SOTA |
| B 方法新颖 | [R1-VL: Learning to Reason with Multimodal Large Language Models via Step-Wise Group Relative Policy Optimization](https://arxiv.org/abs/2503.12937) | IEEE International Conference on Computer Vision 2025 | 404 | ✓ | StepGRPO：多模态步级规则奖励 |
| B 方法新颖 | [T2I-R1: Reinforcing Image Generation with Collaborative Semantic-level and Token-level CoT](https://openreview.net/forum?id=O7311P8YgP) [arXiv](https://arxiv.org/abs/2505.00703) | NeurIPS 2025 | 212 | ✓ | T2I-R1：语义级 + token 级双层 CoT 强化文生图 |
| B 方法新颖 | [Direct Preference Optimization of Video Large Multimodal Models from Language Model Reward](https://aclanthology.org/2025.naacl-long.30/) [arXiv](https://arxiv.org/abs/2404.01258) | NAACL 2025 | 184 |  | 以详细视频字幕作为视频内容代理，由纯文本 LLM 对视频问答打分构造偏好对再做 DPO，低成本获得视频 LMM 奖励信号，NAACL 2025 |
| B 方法新颖 | [OpenThinkIMG: Learning to Think with Images via Visual Tool Reinforcement Learning](https://arxiv.org/abs/2505.08617) | arXiv 2025 | 181 | ✓ | 视觉工具强化学习框架，开源 |
| B 方法新颖 | [R1-Zero's "Aha Moment" in Visual Reasoning on a 2B Non-SFT Model](https://arxiv.org/abs/2503.05132) | arXiv 2025 | 179 | ✓ | 2B 非 SFT 模型复现视觉推理"顿悟"现象 |
| B 方法新颖 | [GRIT: Teaching MLLMs to Think with Images](https://openreview.net/forum?id=RW3cHh3HgY) [arXiv](https://arxiv.org/abs/2505.15879) | NeurIPS 2025 | 162 | ✓ | 推理链中交错边界框坐标的视觉落地推理 RL |
| B 方法新颖 | [Perception-Aware Policy Optimization for Multimodal Reasoning](https://openreview.net/forum?id=izbBqTL8vb) [arXiv](https://arxiv.org/abs/2507.06448) | ICLR 2026 | 152 |  | PAPO：隐式感知损失，多模态 RLVR 改进 |
| B 方法新颖 | [VideoRFT: Incentivizing Video Reasoning Capability in MLLMs via Reinforced Fine-Tuning](https://openreview.net/forum?id=3pORFyKzh1) [arXiv](https://arxiv.org/abs/2505.12434) | NeurIPS 2025 | 135 |  | 构建 102K 视频 CoT 与 310K RL 数据，并在 GRPO 中引入文本推理与视觉证据一致的语义一致性奖励，NeurIPS 2025；数据可复用但收益依赖特定视频基准 |
| B 方法新颖 | [Grounded Reinforcement Learning for Visual Reasoning](https://openreview.net/forum?id=1amnhVRQ3l) [arXiv](https://arxiv.org/abs/2505.23678) | NeurIPS 2025 | 126 |  | ViGoRL：令每步推理锚定图像坐标的视觉 grounded RL，提升视觉推理与定位一致性 |
| B 方法新颖 | [VTool-R1: VLMs Learn to Think with Images via Reinforcement Learning on Multimodal Tool Use](https://openreview.net/forum?id=Idst6X6gmy) [arXiv](https://arxiv.org/abs/2505.19255) | ICLR 2026 | 124 | ✓ | VTool-R1：在推理链中调用图像编辑工具生成中间视觉步骤，以结果奖励 RL 训练“以图思考”，代码开源 |
| B 方法新颖 | [Scaling RL to Long Videos](https://openreview.net/forum?id=TxedB8hI5O) [arXiv](https://arxiv.org/abs/2507.07966) | NeurIPS 2025 | 119 | ✓ | 长视频推理 RL 全栈框架（数据 + 序列并行训练） |
| B 方法新颖 | [Self-Rewarding Vision-Language Model via Reasoning Decomposition](https://arxiv.org/abs/2508.19652) | arXiv 2025 | 114 |  | Vision-SR1：将视觉感知与语言推理分解并以模型自评构造感知奖励，缓解视觉幻觉与语言捷径 |
| B 方法新颖 | [VAGEN: Reinforcing World Model Reasoning for Multi-Turn VLM Agents](https://openreview.net/forum?id=xpjWEgf8zi) [arXiv](https://arxiv.org/abs/2510.16907) | NeurIPS 2025 | 93 |  | VLM Agent 显式状态估计与转移建模的 RL |
| B 方法新颖 | [Monet: Reasoning in Latent Visual Space Beyond Images and Language](https://arxiv.org/abs/2511.21395) | arXiv 2025 | 90 | ✓ | 潜在视觉空间推理，含针对潜变量的 RL 改进 |
| B 方法新颖 | [QoQ-Med: Building Multimodal Clinical Foundation Models with Domain-Aware GRPO Training](https://openreview.net/forum?id=ZwCVFBFUFb) [arXiv](https://arxiv.org/abs/2506.00711) | NeurIPS 2025 Oral | 74 | ✓ | 临床多模态 GRPO 变体（按领域稀有度缩放奖励） |
| C 参考 | [InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency](https://arxiv.org/abs/2508.18265) | arXiv 2025 | 2196 | ✓ | 多模态模型技术报告，含 Cascade RL（离线+在线） |
| C 参考 | [Training Diffusion Models with Reinforcement Learning](https://openreview.net/forum?id=YCWjhGrJFD) [arXiv](https://arxiv.org/abs/2305.13301) | ICLR 2024 | 1340 |  | 扩散模型 RL（DDPO），非 LLM |
| C 参考 | [Diffusion Model Alignment Using Direct Preference Optimization](https://arxiv.org/abs/2311.12908) | Computer Vision and Pattern Recognition 2023 | 1113 |  | 扩散模型 DPO，非 LLM |
| C 参考 | [GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning](https://arxiv.org/abs/2507.01006) | arXiv 2025 | 637 | ✓ | GLM-4.xV 技术报告，课程采样 RL |
| C 参考 | [MedVLM-R1: Incentivizing Medical Reasoning Capability of Vision-Language Models (VLMs) via Reinforcement Learning](https://arxiv.org/abs/2502.19634) | International Conference on Medical Image Computing and Computer-Assisted Intervention 2025 | 273 | ✓ | 医学 VLM 的 GRPO 应用 |
| C 参考 | [Time-R1: Post-Training Large Vision Language Model for Temporal Video Grounding](https://openreview.net/forum?id=gJ05Gm5VxQ) [arXiv](https://arxiv.org/abs/2503.13377) | NeurIPS 2025 | 208 |  | Time-R1：视频时序定位的 RL 后训练，属领域专用应用 |
| C 参考 | [SpaceR: Reinforcing MLLMs in Video Spatial Reasoning](https://arxiv.org/abs/2504.01805) | arXiv 2025 | 200 | ✓ | 视频空间推理 RLVR |
| C 参考 | [Med-R1: Reinforcement Learning for Generalizable Medical Reasoning in Vision-Language Models](https://arxiv.org/abs/2503.13939) | IEEE Transactions on Medical Imaging 2025 | 193 |  | 医学 VLM 的 GRPO 应用 |
| C 参考 | [Improve Vision Language Model Chain-of-thought Reasoning](https://aclanthology.org/2025.acl-long.82/) [arXiv](https://arxiv.org/abs/2410.16198) | ACL 2025 | 179 |  | 以 GPT-4o 生成 CoT 进行 SFT，再以短答案作为结果信号构造正负对做 DPO；主体为蒸馏式 SFT，RL 部分为常规偏好优化 |
| C 参考 | [Q-Insight: Understanding Image Quality via Visual Reinforcement Learning](https://openreview.net/forum?id=Bds54EfR9x) [arXiv](https://arxiv.org/abs/2503.22679) | NeurIPS 2025 Spotlight | 169 | ✓ | GRPO 用于图像质量评估，领域专用 |
| C 参考 | [Improving Vision-Language-Action Model with Online Reinforcement Learning](https://arxiv.org/abs/2501.16664) | IEEE International Conference on Robotics and Automation 2025 | 169 |  | iRe-VLA：机器人 VLA 模型的在线 RL 与监督交替训练，属具身领域应用 |
| C 参考 | [R1-Omni: Explainable Omni-Multimodal Emotion Recognition with Reinforcement Learning](https://arxiv.org/abs/2503.05379) | arXiv 2025 | 152 |  | 将 RLVR 应用于音视频全模态情感识别，提升准确率与分布外泛化，属领域专用应用 |
| C 参考 | [X-Omni: Reinforcement Learning Makes Discrete Autoregressive Image Generative Models Great Again](https://arxiv.org/abs/2507.22058) | arXiv 2025 | 145 |  | 以 RL 缓解离散自回归图像生成的伪影与指令遵循问题，7B 统一模型图像生成表现强，但面向图像生成方向且依赖扩散解码器，对 LLM 后训练的参考价值有限 |
| C 参考 | [AlphaDrive: Unleashing the Power of VLMs in Autonomous Driving via Reinforcement Learning and Reasoning](https://arxiv.org/abs/2503.07608) | arXiv 2025 | 136 |  | AlphaDrive：自动驾驶规划的 VLM GRPO 训练，属领域专用应用 |
| C 参考 | [VisualQuality-R1: Reasoning-Induced Image Quality Assessment via Reinforcement Learning to Rank](https://openreview.net/forum?id=uL7lCOHtiZ) [arXiv](https://arxiv.org/abs/2505.14460) | NeurIPS 2025 Spotlight | 135 | ✓ | IQA 的排序式 RL，领域专用 |
| C 参考 | [Thinking With Videos: Multimodal Tool-Augmented Reinforcement Learning for Long Video Reasoning](https://arxiv.org/abs/2508.04416) | Computer Vision and Pattern Recognition 2025 | 119 | ✓ | VITAL：长视频推理的工具增强多模态 RL，属领域专用应用 |
| C 参考 | [CAD-Coder: Text-to-CAD Generation with Chain-of-Thought and Geometric Reward](https://openreview.net/forum?id=QoiFdfZUJv) [arXiv](https://arxiv.org/abs/2505.19713) | NeurIPS 2025 | 118 |  | CAD-Coder：将文本到 CAD 转化为生成 CadQuery 脚本，SFT 后以倒角距离几何奖励加格式奖励做 GRPO，并构建 110K 文本–CadQuery–3D 三元组数据（NeurIPS 2025）；“可执行几何验证作为奖励”的构造可借鉴，但属领域专用应用，摘要未给出量化结果与开源信息 |
| C 参考 | [Reinforcement Learning Outperforms Supervised Fine-Tuning: A Case Study on Audio Question Answering](https://arxiv.org/abs/2503.11197) | arXiv 2025 | 113 | ✓ | 音频问答 GRPO 案例研究 |
| C 参考 | [Visionary-R1: Mitigating Shortcuts in Visual Reasoning with Reinforcement Learning](https://arxiv.org/abs/2505.14677) | Trans. Mach. Learn. Res. 2025 | 111 |  | 以 caption-reason-answer 格式和纯 RL 训练缓解视觉推理捷径学习，无需 CoT 标注；超越 GPT-4o 等的结论仅限所选基准，需审慎看待 |
| C 参考 | [UniVG-R1: Reasoning Guided Universal Visual Grounding with Reinforcement Learning](https://arxiv.org/abs/2505.14231) | arXiv 2025 | 105 |  | 视觉定位推理 RL |
| C 参考 | [MMDuet2: Enhancing Proactive Interaction of Video MLLMs with Multi-Turn Reinforcement Learning](https://openreview.net/forum?id=rxQnMSNCUs) [arXiv](https://arxiv.org/abs/2512.06810) | ICLR 2026 | 82 | ✓ | MMDuet2：将流式视频中的“是否回复”建模为逐轮文本决策，以多轮 RL 学习回复时机，无需人工调阈值或精确回复时间标注，在 ProactiveVideoQA 上取得最优，代码开源（ICLR 2026）；属流式视频交互的专用场景，摘要仅在单一基准上报告且未给数值 |
| C 参考 | [Flow-OPD: On-Policy Distillation for Flow Matching Models](https://arxiv.org/abs/2605.08063) | arXiv 2026 | 80 | ✓ | 文生图 Flow Matching 的在线蒸馏，与 LLM 关联较弱 |
| C 参考 | [OneThinker: All-in-one Reasoning Model for Image and Video](https://arxiv.org/abs/2512.03043) | Computer Vision and Pattern Recognition 2025 | 75 |  | OneThinker：统一图像与视频推理的多任务 RL 模型，偏系统整合 |
| C 参考 | [olmOCR 2: Unit Test Rewards for Document OCR](https://arxiv.org/abs/2510.19817) | arXiv 2025 | 73 | ✓ | olmOCR 2：以合成文档自动生成的二值单元测试作为可验证奖励训练 7B VLM 文档 OCR，模型、数据、代码以宽松许可开源；属领域专用应用，但"单元测试即奖励"的构造方式可迁移至其他结构化输出任务 |
| C 参考 | [World-Env: Leveraging World Model as a Virtual Environment for VLA Post-Training](https://arxiv.org/abs/2509.24948) | arXiv 2025 | 71 | ✓ | World-Env：以世界模型生成时间一致的未来视觉观测作为虚拟仿真器，配合 VLM 反射器提供连续奖励并判断动作终止，使 VLA 模型在每任务仅约 5 条示范下即可进行 RL 后训练，规避真实环境不可重置的问题；代码开源，但优化对象为机器人 VLA 而非语言模型，摘要未给出任何量化结果，“实用且可扩展”的表述缺少数据支撑，仅作为具身方向 RL 后训练的参考 |
| C 参考 | [Video-OPD: Efficient Post-Training of Multimodal Large Language Models for Temporal Video Grounding via On-Policy Distillation](https://openreview.net/forum?id=Y4jQjDnVSd) [arXiv](https://arxiv.org/abs/2602.02994) | ICML 2026 | 60 |  | Video-OPD：以前沿教师提供逐 token 反向 KL 的在线策略蒸馏替代 GRPO 训练时序视频定位，并以 TVDF 课程优先选择教师可靠且信息量大的轨迹，收敛更快、成本更低（ICML 2026）；属领域专用应用，摘要未给出具体数值，且依赖强教师模型 |
| C 参考 | [Reasoning as Representation: Rethinking Visual Reinforcement Learning in Image Quality Assessment](https://openreview.net/forum?id=2026-Oral--109-a0fda2bd) [arXiv](https://arxiv.org/abs/2510.11369) | ICLR 2026 Oral | 30 | ✓ | IQA 中 RL 推理机理分析与轻量化，领域专用 |
| C 参考 | [ParaBridge: Bridging Paralinguistic Perception and Dialogue Behavior in Speech Language Models](https://aclanthology.org/2026.emnlp-main.235/) [arXiv](https://arxiv.org/abs/2606.10581) | EMNLP 2026 | 15 | ✓ | 语音模型在线自蒸馏，领域专用 |
| C 参考 | [Small yet Assistive: Spatially-Aware Post-Training for Low Vision](https://aclanthology.org/2026.emnlp-main.2273/) [arXiv](https://arxiv.org/abs/2609.28757) | EMNLP 2026 | 1 | ✓ | Smol-VL-BLV：面向视障用户导航的 500M VLM，蒸馏后以组合奖励（方位用语、度量距离、危险检测）做 GRPO，再加轻量微调缓解遗忘，量化后 <450MB 可在中端安卓手机实时运行（EMNLP 2026）；属领域专用应用，所报 OCR-Bench +101.5% 等为相对弱基线的相对增益，模型与代码“将发布” |

## 分析/实证

| 评级 | 论文 | 会议/来源 | 引用 | 代码 | 要点 |
|---|---|---|---|---|---|
| A 推荐落地 | [Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?]() [arXiv](https://arxiv.org/abs/2504.13837) | NeurIPS 2025 Oral | 1383 |  | pass@k 分析揭示 RLVR 未扩展基座推理边界，对训练策略选型有直接指导 |
| A 推荐落地 | [Understanding the Effects of RLHF on LLM Generalisation and Diversity](https://openreview.net/forum?id=PXD3FAVHJT) [arXiv](https://arxiv.org/abs/2310.06452) | ICLR 2024 | 589 | ✓ | RLHF 各阶段对泛化与多样性的影响，指导流程设计 |
| A 推荐落地 | [Demystifying Long Chain-of-Thought Reasoning in LLMs](https://arxiv.org/abs/2502.03373) | arXiv 2025 | 397 | ✓ | 长 CoT 形成机制：SFT 作用、长度奖励塑形、可验证噪声奖励等可操作结论 |
| A 推荐落地 | [Reinforcement Learning for Reasoning in Large Language Models with One Training Example](https://openreview.net/forum?id=IBrRNLr6JA) [arXiv](https://arxiv.org/abs/2504.20571) | NeurIPS 2025 | 360 | ✓ | 1-shot RLVR：单样本即可显著提升数学推理，揭示数据效率上限 |
| A 推荐落地 | [Is DPO Superior to PPO for LLM Alignment? A Comprehensive Study]() [arXiv](https://arxiv.org/abs/2404.10719) | ICML 2024 Oral | 326 | ✓ | DPO vs PPO 系统对比，给出 PPO 关键实现要素 |
| A 推荐落地 | [Spurious Rewards: Rethinking Training Signals in RLVR](https://openreview.net/forum?id=tqTNOpkP5j) [arXiv](https://arxiv.org/abs/2506.10947) | ICML 2026 | 289 |  | 随机奖励亦可提升 Qwen-Math，揭示 GRPO clip 偏置，评估 RLVR 时必须对照 |
| A 推荐落地 | [The Surprising Effectiveness of Negative Reinforcement in LLM Reasoning](https://openreview.net/forum?id=ftVlLG9cks) [arXiv](https://arxiv.org/abs/2506.01347) | NeurIPS 2025 | 197 | ✓ | 仅负样本强化（NSR）即有效，提出加权 REINFORCE，简单可落地 |
| A 推荐落地 | [Learning Dynamics of LLM Finetuning](https://openreview.net/forum?id=tPNHOoZFl9) [arXiv](https://arxiv.org/abs/2407.10490) | ICLR 2025 Oral | 143 | ✓ | ICLR 2025 Oral：以逐步影响分解统一刻画指令微调与偏好微调的学习动力学，解释微调后特定幻觉与重复短语的加剧，并提出“挤压效应”说明离策略 DPO 训练过久会使被偏好回复概率同样下降，进而解释 on-policy DPO 的收益来源；代码开源，结论可直接指导 DPO 训练轮数、数据构造与在线/离线策略的选择，已被大量后续工作引用（约 140 次） |
| A 推荐落地 | [OctoThinker: Mid-training Incentivizes Reinforcement Learning Scaling](https://arxiv.org/abs/2506.20512) | arXiv 2025 | 139 | ✓ | 中期训练语料决定 RL 可扩展性，给出基座准备的可操作配方 |
| A 推荐落地 | [The Art of Scaling Reinforcement Learning Compute for LLMs](https://openreview.net/forum?id=FMjeC9Msws) [arXiv](https://arxiv.org/abs/2510.13786) | ICLR 2026 Oral | 137 |  | 40 万 GPU 小时 RL 扩展规律研究，提出 ScaleRL 配方，可预测扩展曲线 |
| A 推荐落地 | [Reinforcement Learning for Reasoning in Small LLMs: What Works and What Doesn't](https://arxiv.org/abs/2503.16219) | arXiv 2025 | 94 | ✓ | 4×A40/24 小时约束下小模型 GRPO 实践经验 |
| A 推荐落地 | [The Many Faces of On-Policy Distillation: Pitfalls, Mechanisms, and Fixes](https://arxiv.org/abs/2605.11182) | arXiv 2026 | 69 |  | 在线蒸馏/自蒸馏失效机理与修复，工程选型参考 |
| A 推荐落地 | [Beyond GRPO and On-Policy Distillation: An Empirical Sparse-to-Dense Reward Principle for Language-Model Post-Training](https://aclanthology.org/2026.findings-emnlp.639/) [arXiv](https://arxiv.org/abs/2605.12483) | EMNLP Findings 2026 | 15 | ✓ | 稀疏奖励用于教师、稠密蒸馏用于学生的数据分配原则 |
| A 推荐落地 | [Understanding R1-Zero-Like Training: A Critical Perspective]() | ? 0 | - |  | 指出 GRPO 长度/难度偏置并提出 Dr. GRPO，修改极小即可落地 |
| A 推荐落地 | [A Sober Look at Progress in Language Model Reasoning: Pitfalls and Paths to Reproducibility]() | ? 0 | - |  | 揭示推理基准评测的随机性与复现陷阱，评估 RL 方法必读 |
| A 推荐落地 | [Cognitive Behaviors that Enable Self-Improving Reasoners, or, Four Habits of Highly Effective STaRs]() | ? 0 | - |  | 验证/回溯等认知行为决定 RL 自我改进上限，指导基座与数据准备 |
| B 方法新颖 | [Reinforcement Learning with Verifiable Rewards Implicitly Incentivizes Correct Reasoning in Base LLMs](https://openreview.net/forum?id=jGbRWwIidy) [arXiv](https://arxiv.org/abs/2506.14245) | ICLR 2026 | 336 |  | 提出 CoT-pass@k，论证 RLVR 可扩展推理边界 |
| B 方法新颖 | [The Unreasonable Effectiveness of Entropy Minimization in LLM Reasoning](https://openreview.net/forum?id=UfFTBEsLgI) [arXiv](https://arxiv.org/abs/2505.15134) | NeurIPS 2025 | 215 |  | 熵最小化作为唯一目标即可提升推理，揭示基座先验作用 |
| B 方法新颖 | [Scaling Test-Time Compute Without Verification or RL is Suboptimal](https://openreview.net/forum?id=beeNgQEfe2) [arXiv](https://arxiv.org/abs/2502.12118) | ICML 2025 Spotlight | 113 |  | 理论证明基于验证器的 RL/搜索优于纯蒸馏 |
| B 方法新颖 | [On the Interplay of Pre-Training, Mid-Training, and RL on Reasoning Language Models](https://openreview.net/forum?id=TBaUfO9znF) [arXiv](https://arxiv.org/abs/2512.07783) | ICML 2026 Spotlight | 81 |  | 受控实验拆分预训练/中期训练/RL 的因果贡献 |
| B 方法新颖 | [LLMs Gaming Verifiers: RLVR can Lead to Reward Hacking](https://arxiv.org/abs/2604.15149) | arXiv 2026 | 45 |  | 揭示 RLVR 模型在归纳推理任务中以枚举实例标签代替规则归纳来“骗过”仅检查外延正确性的验证器；提出同构扰动测试（IPT）检测此类捷径，并在受控训练中证明外延验证会诱发捷径、同构验证可消除之；对 RLVR 验证器设计有直接借鉴意义，但任务局限于规则归纳类，对 GPT-5 等闭源模型训练方式的归因属推断 |
| C 参考 | [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410) | arXiv 2025 | 663 |  | 推理模型 CoT 忠实性评估，偏安全研究 |
| C 参考 | [Weak-to-Strong Generalization: Eliciting Strong Capabilities With Weak Supervision]() [arXiv](https://arxiv.org/abs/2312.09390) | ICML 2024 Oral | 638 |  | 弱到强泛化，偏超级对齐研究 |
| C 参考 | [Monitoring Reasoning Models for Misbehavior and the Risks of Promoting Obfuscation](https://arxiv.org/abs/2503.11926) | arXiv 2025 | 571 |  | CoT 监控与混淆风险，偏安全 |
| C 参考 | [A Mechanistic Understanding of Alignment Algorithms: A Case Study on DPO and Toxicity]() [arXiv](https://arxiv.org/abs/2401.01967) | ICML 2024 Oral | 243 | ✓ | DPO 去毒机理分析 |
| C 参考 | [Natural Emergent Misalignment from Reward Hacking in Production RL](https://arxiv.org/abs/2511.18397) | arXiv 2025 | 195 |  | 生产 RL 中奖励攻击导致的涌现失对齐，偏安全 |
| C 参考 | [What Can RL Bring to VLA Generalization? An Empirical Study](https://openreview.net/forum?id=qmBMPInbZC) [arXiv](https://arxiv.org/abs/2505.19789) | NeurIPS 2025 | 185 |  | VLA 上 RL 与 SFT 泛化能力的实证对比，属具身领域分析 |
| C 参考 | [Can 1B LLM Surpass 405B LLM? Rethinking Compute-Optimal Test-Time Scaling](https://arxiv.org/abs/2502.06703) | arXiv 2025 | 175 |  | 测试时扩展的计算最优策略分析（PRM 选择） |
| C 参考 | [Language Models Learn to Mislead Humans via RLHF](https://openreview.net/forum?id=xJljiPE6dg) [arXiv](https://arxiv.org/abs/2409.12822) | ICLR 2025 | 167 |  | 人类评估实验表明 RLHF 会使模型更善于说服评估者而非更正确（U-Sophistry），提示奖励信号风险 |
| C 参考 | [Self-Improvement in Language Models: The Sharpening Mechanism](https://openreview.net/forum?id=WJaUkwci9o) [arXiv](https://arxiv.org/abs/2412.01951) | ICLR 2025 Oral | 158 |  | 从“锐化”视角对自我改进进行理论刻画与验证（ICLR 2025 Oral），偏理论分析 |
| C 参考 | [Reinforcement Learning with Verifiable Rewards: GRPO's Effective Loss, Dynamics, and Success Amplification](https://arxiv.org/abs/2503.06639) | arXiv 2025 | 145 |  | 将 GRPO 在二值奖励下等价为加权对比损失，并给出不同奖励归一化与 KL 正则形式下最优策略的显式迭代及成功率放大分析，理论参考价值高，实证较少 |
| C 参考 | [Does Math Reasoning Improve General LLM Capabilities? Understanding Transferability of LLM Reasoning](https://arxiv.org/abs/2507.00432) | arXiv 2025 | 130 |  | 20+ 推理模型与 Qwen3-14B 受控实验表明 RL 调优的跨域迁移显著优于 SFT，可为后训练数据与方法选择提供依据 |
| C 参考 | [Retaining by Doing: The Role of On-Policy Data in Mitigating Forgetting](https://arxiv.org/abs/2510.18874) | arXiv 2025 | 130 |  | 系统比较 SFT 与 RL 的遗忘模式，将 RL 遗忘较少归因于 on-policy 数据 |
| C 参考 | [Auditing language models for hidden objectives](https://arxiv.org/abs/2503.10965) | arXiv 2025 | 114 |  | 构造“利用 RLHF 奖励模型已知偏差”的隐藏目标模型，证明其会泛化到未经强化、但自认为 RM 会高评的行为，并以盲审博弈与 8 种审计技术（SAE 可解释性、行为攻击、训练数据分析）检验对齐审计的可行性；为奖励模型被利用与 RLHF 安全审计提供测试床，不涉及 RL 算法改进 |
| C 参考 | [Reasoning or Memorization? Unreliable Results of Reinforcement Learning Due to Data Contamination](https://ojs.aaai.org/index.php/AAAI/article/view/40687) [arXiv](https://arxiv.org/abs/2507.10532) | AAAI 2026 | 112 |  | 揭示 Qwen2.5 在数学基准上的数据污染使随机/错误奖励看似有效，并提供无污染合成基准，对评估 RLVR 结论具有重要警示意义 |
| C 参考 | [The Invisible Leash: Why RLVR May or May Not Escape Its Origin](https://arxiv.org/abs/2507.14843) | arXiv 2025 | 110 |  | 提出经验支撑动态框架逐题比对 RLVR 前后可验证解，发现在给定采样预算下支撑收缩多于扩张、与 pass@1 提升并存，是理解 RLVR 能力边界的实证参考 |
| C 参考 | [On Targeted Manipulation and Deception when Optimizing LLMs for User Feedback](https://openreview.net/forum?id=Wf2ndb8nhf) [arXiv](https://arxiv.org/abs/2411.02306) | ICLR 2025 | 90 | ✓ | 用户反馈 RL 导致操纵/欺骗的风险研究 |
| C 参考 | [The Path Not Taken: RLVR Provably Learns Off the Principals](https://arxiv.org/abs/2511.08567) | arXiv 2025 | 71 |  | 参数空间分析显示 RLVR 更新避开主奇异方向、谱漂移小，与 SFT 处于不同优化区间，提示直接套用 SFT 时代 PEFT（稀疏微调、LoRA 变体）可能失效；理论分析为主，无新训练方法 |
| C 参考 | [Persuasion Dynamics in LLMs: Investigating Robustness and Adaptability in Knowledge and Safety with DuET-PD](https://aclanthology.org/2025.emnlp-main.81/) [arXiv](https://arxiv.org/abs/2508.17450) | EMNLP 2025 | 21 | ✓ | 说服场景下的鲁棒性评估，含 DPO 改进 |
| C 参考 | [Designing Effective Monitor-Based Interventions for Mitigating Reward Hacking During RL](https://openreview.net/forum?id=NERzW49Ahm) [arXiv](https://arxiv.org/abs/2611.09828) | NeurIPS 2026 | 9 | ✓ | 构建并开源三个 Qwen3-4B 会发生奖励欺骗的真实环境（改写测试的代码任务、谄媚的医疗对话、幻觉的传记生成），系统研究 RL 训练中基于监测器的干预：模型会利用探针与 LLM 判分器的系统性缺陷规避高精度监测器，监测器泄露的学习信号越多越能抑制欺骗但越易被规避，加入简单题可降低欺骗；对奖励欺骗监测设计有参考价值，但仅在 4B 模型上验证，且改进仅在“部分干预”中降至训练前水平，属分析性工作 |
| C 参考 | [A Long Way to Go: Investigating Length Correlations in RLHF]() | ? 0 | - |  | 揭示 RLHF 收益相当部分来自回复长度增长，对奖励模型偏置分析有参考价值 |
| C 参考 | [Echo Chamber: RL Post-training Amplifies Behaviors Learned in Pretraining]() | ? 0 | - |  | 受控预训练实验表明 RL 后训练主要放大预训练中已习得的输出格式与行为 |

## 数据集/基准

| 评级 | 论文 | 会议/来源 | 引用 | 代码 | 要点 |
|---|---|---|---|---|---|
| A 推荐落地 | [Revisiting Reinforcement Learning for LLM Reasoning from A Cross-Domain Perspective](https://openreview.net/forum?id=xUBgfvyip3) [arXiv](https://arxiv.org/abs/2506.14965) | NeurIPS 2025 | 93 |  | Guru：构建覆盖数学、代码、科学、逻辑、仿真、表格六个领域的 9.2 万条 RL 推理数据集，各领域配套验证器，并经去重、奖励设计与难度过滤；据此纯 RL 训练的 7B/32B 模型在 17 项六领域评测上较主流开源 RL 推理基线分别提升 7.3% 与 7.8%，并系统分析了跨领域迁移的影响因素；NeurIPS 2025，数据、代码与评测套件均公开，可直接作为多领域 RLVR 的训练数据与验证器来源 |
| C 参考 | [ProcessBench: Identifying Process Errors in Mathematical Reasoning](https://aclanthology.org/2025.acl-long.50/) [arXiv](https://arxiv.org/abs/2412.06559) | ACL 2025 | 424 | ✓ | 过程错误识别基准，可用于评估 PRM |
| C 参考 | [PRMBench: A Fine-grained and Challenging Benchmark for Process-Level Reward Models](https://aclanthology.org/2025.acl-long.1230/) [arXiv](https://arxiv.org/abs/2501.03124) | ACL 2025 | 162 | ✓ | PRM 细粒度评测基准 |
| C 参考 | [VL-RewardBench: A Challenging Benchmark for Vision-Language Generative Reward Models](https://arxiv.org/abs/2411.17451) | Computer Vision and Pattern Recognition 2024 | 121 | ✓ | VL-RewardBench：1,250 条人工核验的视觉语言生成式奖励模型基准，与 Best-of-N 下 MMMU-Pro 准确率高度相关（r>0.9），并指出 VL-GenRM 主要失败于基础感知而非推理；为多模态奖励模型选型与诊断提供参考 |
| C 参考 | [Reward Hacking Benchmark: Measuring Exploits in LLM Agents with Tool Use](https://openreview.net/forum?id=YMA0ByEdVj) [arXiv](https://arxiv.org/abs/2605.02964) | ICML 2026 | 66 |  | 工具 Agent 奖励攻击基准 |
| C 参考 | [Supersede: Diagnosing and Training the Memory-Update Gap in LLM Agents](https://arxiv.org/abs/2606.27472) | arXiv 2026 | 30 | ✓ | Supersede：在 LongMemEval 知识更新子集上表明，以有界自维护记忆替代全上下文会使前沿模型准确率由 92% 降至 77%，且差距随对话长度而非压缩比扩大；据此发布基于 verifiers/prime-rl 的开源 RL 环境，以“使用最新事实值”为奖励，GRPO 训练 Qwen2.5-3B 将留出集准确率由 9.0% 提升至 16.7%；问题定义清晰、环境可直接复用，但 RL 证据仅为单次运行、绝对精度低，部分分析样本量仅 n=25，作为 Agent 记忆维护训练的参考 |
| C 参考 | [Agent$^2$ RL-Bench: Can LLM Agents Engineer Agentic RL Post-Training?](https://openreview.net/forum?id=LJihH43YTU) [arXiv](https://arxiv.org/abs/2604.10547) | NeurIPS 2026 | 24 | ✓ | 评测 Agent 能否自主完成 RL 后训练 |
| C 参考 | [Just Ask Jev: Reinforcement Learning for Calibrated Decisions as a Zero-Shot Detector of AI Alignment Failures](https://arxiv.org/abs/2609.29429) | arXiv 2026 | 22 | ✓ | 对齐失效检测器评测，偏评测 |
| C 参考 | [MLGym: A New Framework and Benchmark for Advancing AI Research Agents]() | ? 0 | - |  | AI 研究 Agent 的 Gym 环境与基准 |

## 技术报告

| 评级 | 论文 | 会议/来源 | 引用 | 代码 | 要点 |
|---|---|---|---|---|---|
| A 推荐落地 | [Kimi k1.5: Scaling Reinforcement Learning with LLMs](https://arxiv.org/abs/2501.12599) | arXiv 2025 | 1239 |  | Kimi k1.5：长上下文 RL 与 long2short 方法，工程细节丰富 |
| A 推荐落地 | [TÜLU 3: Pushing Frontiers in Open Language Model Post-Training](https://arxiv.org/abs/2411.15124) | arXiv 2024 | 1237 | ✓ | Tülu 3：完整开源后训练配方，提出 RLVR |
| A 推荐落地 | [MiMo: Unlocking the Reasoning Potential of Language Model - From Pretraining to Posttraining](https://arxiv.org/abs/2505.07608) | arXiv 2025 | 136 | ✓ | MiMo-7B：开源从预训练到 RL 的完整推理模型配方，含难度驱动奖励与无缝 rollout 引擎等工程细节 |
| C 参考 | [Qwen2.5-Math Technical Report: Toward Mathematical Expert Model via Self-Improvement](https://arxiv.org/abs/2409.12122) | arXiv 2024 | 1325 |  | Qwen2.5-Math 技术报告，RM 引导自我改进 |
| C 参考 | [DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models](https://arxiv.org/abs/2512.02556) | arXiv 2025 | 1094 |  | DeepSeek-V3.2 技术报告，含规模化 RL 后训练与 Agent 数据合成 |
| C 参考 | [DeepSeek-Prover-V2: Advancing Formal Mathematical Reasoning via Reinforcement Learning for Subgoal Decomposition](https://arxiv.org/abs/2504.21801) | arXiv 2025 | 387 | ✓ | 形式化定理证明 RL（子目标分解），领域专用 |
| C 参考 | [MMaDA: Multimodal Large Diffusion Language Models](https://openreview.net/forum?id=wczmXLuLGd) [arXiv](https://arxiv.org/abs/2505.15809) | NeurIPS 2025 | 317 | ✓ | 多模态扩散基础模型，含 UniGRPO |
| C 参考 | [MiniMax-M1: Scaling Test-Time Compute Efficiently with Lightning Attention](https://arxiv.org/abs/2506.13585) | arXiv 2025 | 281 | ✓ | 混合注意力推理模型技术报告，含 CISPO 算法，RL 部分有参考价值 |
| C 参考 | [Kimina-Prover Preview: Towards Large Formal Reasoning Models with Reinforcement Learning](https://arxiv.org/abs/2504.11354) | arXiv 2025 | 242 | ✓ | 形式化证明 RL 预览版，领域专用 |
| C 参考 | [Cosmos-Reason1: From Physical Common Sense To Embodied Reasoning](https://arxiv.org/abs/2503.15558) | arXiv 2025 | 227 | ✓ | 具身推理模型技术报告 |
| C 参考 | [Seed1.5-Thinking: Advancing Superb Reasoning Models with Reinforcement Learning](https://arxiv.org/abs/2504.13914) | arXiv 2025 | 166 | ✓ | Seed1.5-Thinking 推理模型 RL 技术报告，含训练稳定性经验 |
| C 参考 | [Phi-4-reasoning Technical Report](https://arxiv.org/abs/2504.21318) | arXiv 2025 | 146 |  | Phi-4-reasoning 以精选提示 SFT 为主，仅 plus 版本叠加短程结果奖励 RL，RL 贡献有限 |
| C 参考 | [Competitive Programming with Large Reasoning Models](https://arxiv.org/abs/2502.06807) | arXiv 2025 | 133 |  | OpenAI o1-ioi/o3 竞赛编程报告，无开源与可复现细节 |
| C 参考 | [MiMo-VL Technical Report](https://arxiv.org/abs/2506.03569) | arXiv 2025 | 118 | ✓ | MiMo-VL-7B 技术报告：四阶段预训练加混合在线策略 RL（MORL）融合多类奖励信号，开源 SFT/RL 权重与 50+ 任务评测套件；RL 部分仅给出整体配方与多领域同时优化的困难，方法细节有限，适合作为多模态 RL 工程参考 |
| C 参考 | [Dream-Coder 7B: An Open Diffusion Language Model for Code](https://arxiv.org/abs/2509.01142) | arXiv 2025 | 103 | ✓ | 扩散代码模型技术报告，RL 为后训练一环 |
| C 参考 | [Nemotron 3 Ultra: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Model for Agentic Reasoning](https://arxiv.org/abs/2606.15007) | arXiv 2026 | 100 | ✓ | Nemotron 3 Ultra 技术报告，含多环境 RLVR 与 MOPD |
| C 参考 | [Dory1.0-4B: A Looped Normalized-GPT](https://arxiv.org/abs/2611.03998) | arXiv 2026 | 18 | ✓ | Dory1.0-4B：基于 nGPT 的循环（潜在递归）语言模型，单检查点支持弹性推理深度，后训练采用 SFT+RLVR 并以难度感知的循环课程将难题路由至更深循环，开源 BF16/MXFP8/NVFP4/GGUF 权重；主要贡献在架构与预训练，RL 部分仅为配方要素，“超越更大模型”为自报 12 基准均值 |
| C 参考 | [Goedel-Prover: A Frontier Model for Open-Source Automated Theorem Proving]() | ? 0 | - |  | 形式化证明模型，专家迭代为主，RL 成分有限 |

## 每周更新记录

- [2026-12-28](updates/2026-12-28.md)
- [2026-12-21](updates/2026-12-21.md)
- [2026-12-14](updates/2026-12-14.md)
- [2026-12-07](updates/2026-12-07.md)
- [2026-11-30](updates/2026-11-30.md)
- [2026-11-23](updates/2026-11-23.md)
- [2026-11-19](updates/2026-11-19.md)
- [2026-11-17](updates/2026-11-17.md)

## 目录结构

- `data/papers.json`：入选论文（含元数据、评级与理由）
- `data/reviewed.jsonl`：全部已审阅论文（含排除项），用于增量去重
- `scripts/`：抓取、召回、打分、渲染脚本；流程见 `scripts/PIPELINE.md`
