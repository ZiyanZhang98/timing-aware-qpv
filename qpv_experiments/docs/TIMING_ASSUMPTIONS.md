# QPV Timing 研究：假设与参数台账

科学假设版本：2026-09-08；命名与路径于 2026-10-07 更新。适用 `enreditto_timing/`；两验证者 stage-1 基线保持原有语义。
研究范围是同步与时序不确定性、诚实可靠性、危险区域以及条件安全界之间的关系。
以下均是未获得进一步指定时所作的开发选择，不应在论文中写成实测事实。
运行参数、具体 f 表、软件版本和源文件 SHA-256 另存每次实验的 `manifest.json`。

## 1. 协议和边界

- 主线采用三验证者、四输入 `Q, X0, X1, X2` 的 f-BB84。V0 发送 Q 与 X0，V1/V2 分别发送 X1/X2；三条返回信道独立传播。
- INFOCOM 本地文稿 `QPV_simulation/enhanced_position_verification.pdf` Definition III.1 使用 EPR 对及 V0 保留半对的测量。本实现采用等价的**理想 BB84 prepare-and-measure 表示**：可信验证者先选 bit 和基，V0 制备相应态。只在本实验的理想 X/Z 测量、理想源、可信预协调和无设备侧信道条件下用于复现诚实相关性及时间线；没有仿真 EPR 源、保留半对的器件延迟，也不据此自动移植 EPR 安全证明。
- 每份输入长度默认 n=2。f 是 64 项公开真值表：32 个 0 和 32 个 1，用固定种子 1729 打乱。f 可通过配置显式替换；最大 n=6 是内存开销限制。全表平衡**不等于**对任一缺失份额仍隐藏基，也不提供通信复杂度/纠缠资源界。此小表只验证协议和时序，不能代入论文的密码学安全常数。
- bit 和三份输入由可信验证者预协调，逐轮独立选取；预协调发生在计时实验前。P 只能获得信道到达的 qubit/份额，不获得期望答案。观察器仅在运行结束后分析 trace。
- 坐标单位 m，时间 ns，速度 m/s。默认 V0=(-1000,0)、V1=(1000,0)、V2=(0,1500)、P=(0,500)，是合成的不等边三角形，不声称复刻 INFOCOM 的某个实测拓扑。
- 默认诚实链路为直线长度、2e8 m/s、无额外固定延迟、准确链路标定；输入与返回各有独立配置，可设实际/估计不一致。路径不得短于几何距离。
- 信道无损、无量子噪声、无纠缠攻击、无侧信道；这是为了隔离 timing 机制，不是完整硬件数字孪生。原有 REST/checkpoint 引擎不参与此实验。

## 2. 时间线与 device latency

默认目标到达 T0=20000 ns，轮间隔 1000 ns，所有输入预定相对 offset=0。
每轮独立处理资源，允许流水和乱序，无共享探测器排队/dead time、无跨轮存储纠缠。

```text
c = max(a_X0, a_X1, a_X2)
classical_ready = c + pre
measurement = max(a_Q, classical_ready)
response_ready = measurement + post
response_arrival_j = response_ready + actual_return_delay_j
```

- `pre_ns=20`，`post_ns=10`，`processing_budget_ns=30`：纯合成开发基线。pre 包含份额到齐后的函数计算与测量设置；post 包含从测量结果产生到发包的电子学/编码延迟。测量投影本身为瞬时事件。pre 能与 qubit 飞行/等待并行，不能无条件加在最后一个输入到达后。
- 默认量子存储理想且无容量限制，`memory_ns=null`；可设有限存储时长，自 Q 到达起计时。超过寿命后本地 discard，本轮不返回答案，计 abort。边界恰好等于寿命可测量。
- 可设置 `pre_jitter_ns` / `post_jitter_ns`：实际时长为均值加独立均匀分布 `[-jitter,+jitter]`，要求最小值非负。默认都是 0；它们是明确的合成器件不确定性，主实验不额外扫描。
- P 的设备计时器按理想物理 ns 运行。verifier clocks 单独失准；未额外引入 P 时钟误差，以避免把器件时长漂移重复计入。
- 默认 W_sync=10 ns，仅定义观察指标：`max(a_m-o_m)-min(a_m-o_m)>W_sync`。pre/post 不直接并入 arrival spread；它们影响测量就绪、存储需求和返回期限。统计窗不是探测门，也不是回复 slack。
- 默认回复额外 slack=0。名义 deadline 为 `T + processing_budget + calibrated_return_delay + slack`。设置 input offsets 不会自动移动 deadline，避免意外放宽安全窗。
- 数值比较容差绝对 1e-7 ns，仅用于浮点误差。存储 expiry 事件排在寿命边界之后 1e-7 ns，以保持同刻测量可用；不是物理余量。

## 3. 时钟、触发误差与时间戳

`C_i(t)=(1+drift_ppm*1e-6)t+offset_ns`；默认真实时钟与估计时钟均理想。
配置真实 `clocks` 和控制器所知 `clock_estimates`，不得混淆两者。
发送在估计时钟给出的本地 setpoint 触发，模拟器以真实时钟逆映射得到物理事件时间。
只有仿真器知道这一逆映射；控制器不会直接读取真实 offset 来偷偷补偿。

- 发送触发 jitter 是逆映射后的物理 ns 扰动；Q 和 X0 虽共享 V0 时钟，默认触发误差仍独立，代表独立发送通道。`common_delay_ns` 单独给所有发射加同一位移。
- `input_delays_ns` 支持确定性的有符号位移；时钟 offset 亦可正可负。实际事件若落到 t<0 会拒绝配置/实现，不截断 Gaussian 尾部，也不偷偷重采样。
- 主随机模型 iid：每个输入每轮独立 N(0, sigma²) 触发 jitter。主扫 sigma=[0,2,5,10,20,40] ns。不是从 NIST/Nature 的硬件数据拟合得到。
- 持续性对照 AR(1)：每输入独立过程，rho=0.9，初值为平稳 N(0,sigma²)，创新标准差 sigma*sqrt(1-rho²)。对照 sigma=10 ns（默认 strength 列表中间值）。与 iid 相同边缘方差，不要求有限样本 unsync 完全相同。
- 同 unsync 对照：每轮独立 Bernoulli(0.1)，只在故障轮延迟 X2；幅度分别 20/80 ns，使用相同随机序列。默认 W=10 ns 时失同步轮次完全相同，但偏差幅度不同。参数 `fault_probability` 是故障发生概率，**不是输入 unsync_rate**。
- timestamp noise 仅加入验证者收到响应时的本地读数，默认 0，可设独立 Gaussian。它不改变真实到达或 arrival unsync，但影响是否过期。几何采用该轮实际比较阈值的物理逆映射 `C^-1(local_deadline - timestamp_error)`，不是含糊地将所有噪声直接相加。
- 真实时钟/触发误差/时间戳对攻击者的可观测性不在当前安全证明中假设为已知；逐轮几何是事后物理可行性，不是攻击者事先选择位置的能力。
- 无 PTP/WR 报文和 servo、失锁检测或真实 OS/FPGA wall-clock 延迟。offset/drift 是同步后残余时钟模型接口。

## 4. 两个实验与统计方法

A：固定 W、处理预算、回复 deadline，扫描触发 jitter，记录 unsync、spread、honest acceptance、逐轮 danger area。
AR(1) 与 20/80 ns 故障对照属于 A 的小型机制检查，不独立扩张为实验项目。
B：同一误差模型和评估输入，使用独立校准样本选择额外回复 slack，之后冻结；不改变 W。

- 默认每点 8 个独立区块 × 200 轮；每区块从相同 T0 开始并重置一次仿真，每区块内部连续运行，无逐轮 reset。
- 默认 base seed=7；评估种子 7..14，校准种子 100007..100014。跨 sigma/A-B 使用公共随机数以形成配对对照；不同区块独立。程序固定并导出所有种子。
- 校准目标 0.99；使用所有校准轮所需额外 slack 的第 ceil(q*N) 个次序统计量。每轮取三验证者需求最大值并截到不小于 0。
- 缺失、错误、不一致轮在校准时需求视为无穷大；若目标分位达到这些轮，报告 `unattainable_by_slack`，不删掉坏轮或继续声称恢复成功。Infinity 不写入 JSON。
- B 使用全新模拟运行，但评估的 seed/误差/实际挑战与 A 配对相同。校准不读取评估轮，B 在评估中不自适应调窗。
- 经验 0.99 分位不是 99% 可靠性的认证；评估率可低于目标。输出区块均值、极值和独立区块均值标准误；图中误差条为 ±1 标准误，**不是**轮级 iid 置信区间，也不是 T3 条件界。
- 分类顺序：任一缺失/过期/不一致 → a；否则任一错误 → w；否则 c。预留 l 表示全体一致且及时的显式 loss 符号，当前无光子损耗模型，l 恒为 0。存储超时不冒充显式及时 loss。
- arrival missing 的同步指标应为 null，并报告 coverage；当前无损通道通常 coverage=1，即使存储超时仍然能观察所有输入的到达。
- 开发级默认样本数用于机制复现及回归，不是投稿时自动充分的统计功效。论文若需更精细误差条，应预先选择样本量并保留区块结构。

## 5. T2 几何与实际攻击

对每轮真实发送 s_m 和实际物理 deadline D_j：
`M(z)=min_j[D_j-d_out_j(z)] - max_m[s_m+d_in_m(z)] - tau_A`。

- 威胁是单点汇聚所有四输入后测量、再向三验证者回传的攻击。独立直线路径允许同时使用、无损且理想无限存储，不要求诚实设备的 pre/post 成本。
- 默认攻击速度精确 c=299792458 m/s；tau_A=0 ns。诚实光纤速度和攻击者真空速度不同，因此理想同步时也可能有显著可行区域。这是保守威胁设定，不应将全部区域归因于同步误差。
- 攻击实现使用真实 QuantumChannel/ClassicalChannel，将 P 角色移到候选点；发送时间和验证者 deadline 从诚实轮 replay，角色仅消费到达输入。原生执行中量子测量后等待 tau_A，保证总响应时间为 `max(input_arrival)+tau_A`。
- 默认排除以声明位置为中心的半径 10 m 合法区域；这是合成容差，不是文献给出的认证定位精度。
- 面积采用 [-1500,1500] × [-500,2000] m 有限方框、25 m 网格的单元中心求积。输出网格频率及是否触边；触边提示区域可能被截断。不把网格阴性作为连续空间空集证明，也不把面积转换成攻击位置先验概率。
- 单元中心法对半径 10 m 小圆的刻画较粗，误差通过 50/25/12.5/6.25 m 网格收敛对照暴露。开发报告会给出差异；需要精细合法区域轮廓时应降低 pitch。
- 边界验证沿四个射线做二分，比较边界内外 1 cm 两点的解析 margin 与实际原生攻击。验证对象是该单点模型，不能覆盖分布式量子攻击。
- danger frequency 是固定位置在逐轮物理约束下可行的频率；逐轮可变位置的面积不是固定攻击部署的成功率。

## 6. T1–T5 的对齐与未作的推断

| 定理 | 软件产物 | 实验用途 / 限制 |
|---|---|---|
| T1 | offset-adjusted spread、unsync、pre/measurement/post 事件、诚实结果分类、独立校准 | A/B 的运行机制；经验分位和平均率不代替 every-history envelope |
| T2 | 实际 s/D、margin、area、位置频率、原生单点攻击回放 | A/B 的几何代价；只适用文档威胁 |
| T3 | 明确 `not_certified`、`soundness_bound=null`，无证书时全 outcome simplex 的支持函数 `max(scores)` | 当前缺少三验证者 cut + 函数/资源 + 条件历史证书，不输出虚假 security gap |
| T4 | `ConditionalEnvelope` + `finite_round_bounds` | 外部每历史上下界给定后计算；支持有符号 score、calibration 和 hard-abort 预算。测试用解析 fixture 不是实验安全认证 |
| T5 | `design` 给 N、阈值和回代总错误预算 | 理论计算器；不另设一套 Monte Carlo 实验。必须 a<h 且剩余预算为正 |

T3 证书引用字符串仅记录调用者提供的前提，不自动验证该证明。默认仿真完全不调用认证计算器。
T4/T5 对应的是区块 score 判决；当前逐轮 c rate 不是某个已实现 score 聚合判决的区块安全率。
没有把 unsync rate、网格可行率或被测试攻击的均值直接写成通用 soundness bound。

## 7. 数据来源与复现

- 当前输出全部合成；没有从 NIST slides 图形采样，也没有把 Nature Physics 论文结果曲线解释为时间戳序列。
- Nature 的器件均值可以在另有明确接口划分和引用后作为参数量级；它们不足以指定联合延迟分布、相关性或尾界。因此本次默认值刻意保留为合成 20/10 ns，不冒充该论文硬件复现。
- 未来实测数据可接 `run(config, replay=plans)`，schema 见 `representative_A_fixed.json` 的 plans。每轮需真实发送、局部截止读数、timestamp error/标定方式、对应物理 deadline、pre/post，且保持原序列相关性；程序验证时刻非负及局部/物理截止一致性。
- 该 replay 接口面向经过标定的模拟事件计划，不会自动从不完整实验 CSV 推断未知时钟误差或硬件延迟。只有结果率而无这些时序量的数据不满足输入契约。
- trace 含源/到达事件和 packet id，用于审计因果性。角色隔离是实现纪律，非任意恶意 Python 插件的安全沙箱。
