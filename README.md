# 四分类 SSVEP · Aug_FB_LDA

从 `ssvep_online` 的本地提交 `448e618` 提取的独立实验项目。四个目标使用同频相位编码，仅训练和测试 Aug_FB_LDA。

## 实验流程

```text
采集就绪 → 按空格开始训练 → 训练 → DRAIN 收尾 → 黑屏、独立进程拟合 LDA
→ 模型归档并释放训练数据 → 拟合进程退出 → 安装轻量模型 → 检查实时跟随
→ 按空格开始测试 → 0.5 s 预热 → 一轮测试 → 保存结果
```

训练、测试前都显示目标轮廓及 `PRESS SPACE TO START`。连接、拟合和追赶数据期间的提前按键被丢弃，提示界面出现后需重新按空格。

| 项目 | 默认设置 |
|---|---|
| 目标数 / 算法 | 4 / Aug_FB_LDA |
| 训练 | 10 个 block，每个 block 四个目标各一次、随机顺序 |
| 训练 trial 时长 | 固定 5 s；共 40 个 trial、200 s 刺激 |
| 训练数据取窗 | 提示切换后跳过 1 s；样本不足时最多补 2 个完整 block |
| 测试 | 每类 8 次，共 32 个完整 trial |
| 测试 trial 时长 | 独立均匀采样 3–5 s |
| 测试预热 | 0.5 s；不计入第一个正式 trial 的时长 |
| 重参考 | 默认关闭，可通过配置中的 `enable_rereference` 显式开启 |
| EEG 输入 | 零基通道 `[0, 2, 3, 4, 5, 6]`；参考通道配置为 `[1, 7]` |
| 采样 / 窗长 | 2000 Hz / 200 个原始采样点，二倍降采样 |
| 刺激频率 | 10 Hz；四个相位为 0、π/2、π、3π/2 |

测试序列在运行前一次性生成：每类名额相等、相邻目标不同，并检查每一步之后仍存在合法的剩余排列。测试顺序跨整个序列随机，不要求每四次覆盖四类。候选选择按剩余名额加权；合法完整序列之间并非等概率。随机种子、序列和时长写入结果，支持复核。

正式测试在第 32 个 trial 完整呈现后结束。计划刺激总时长为 96–160 s，均值约 128 s；实际软件换帧时间会增加少量时长。窗口关闭或异常中断时保留已呈现与已完成次数，并标记未完成。

## 启动

在 PowerShell 中：

```powershell
cd D:\experiment\ssvep_online_lda
uv sync --locked
uv run --locked python .\online_experiment.py --config .\online_config.json
```

`online_config.json` 对应 120 Hz 显示器。600 Hz 显示器使用：

```powershell
uv run --locked python .\online_experiment.py --config .\online_config_600hz.json
```

脚本核对实际显示器刷新率与配置。通过 `--device-name` 指定 SDK 中的设备名称。运行时按 Esc 可退出。

解码窗长通过所加载 JSON 配置中的 `window_ms` 设置，单位为毫秒，默认 `100`。例如改为 `"window_ms": 500` 后，程序在 2000 Hz 下自动换算成 `window_size=1000` 个原始采样点，训练与在线预测共同使用该窗长，需重新训练模型。当前二倍降采样配置要求窗长为正的 2 ms 整数倍，并满足训练 trial 的取窗长度约束。

兼容旧配置中的 `window_size`（原始采样点数）；当 `window_ms` 非空时优先使用它。运行输出的 `config.json` 会同时保存实际 `window_ms` 和换算后的 `window_size`。若通过旧字段修改已保存的配置，应删除或置空其中的 `window_ms`。

更改测试量时设置每类次数，例如每类 12 次，共 48 次：

```powershell
uv run --locked python .\online_experiment.py --config .\online_config.json --test-trials-per-target 12
```

`--training-blocks` 可调整训练 block 数。训练 5 s 和测试 3–5 s 为本版本协议约束。固定总测试秒数、两分类及算法选择入口已移除。

## 算法与反馈

保留因果滤波器组、上升沿对齐取窗和模型选择规则。每个刺激目标的上升沿对应一个模型组。配置项 `lda_score_mode` 可选 `in_sample` 或 `oof`，只改变第二层收缩 LDA 的训练分数来源；两种方式的在线预测结构相同，测试时冻结全部参数。

两个示例配置当前使用 `"lda_score_mode": "in_sample"`：每频带在全部校准 epochs 上拟合第一层 LDA，并对同一批 epochs 打分来训练第二层；这些第一层模型直接用于在线预测。默认四组、十频带共拟合 44 次。切换为 `"lda_score_mode": "oof"` 时，使用按 segment 分组的折外分数训练第二层，再全量拟合供在线使用的第一层，5 折共拟合 244 次。省略该字段时仍默认 OOF，以兼容此前版本配置。当前模式会写入配置和 `training.json` 的 `stacking`；in-sample 的 `n_splits=0`、`segment_folds=[]`。

OOF 模式下 `lda_oof_folds` 默认为 5。先按类别对完整 segment 分层分折，再将折号映射到 epochs；同一 segment 的全部 epochs 在所有频带、上升沿模型组中共享同一个折号。每类至少需要 5 个有效训练 segment，各上升沿组的每折都必须覆盖全部类别，且该折的训练部分每类至少有 2 个 epochs。不满足时沿用补充 block 流程，达到上限仍不足则报错，不回退到 in-sample。`seed` 控制可复现的分折，`training.json` 的 `stacking` 保存方法、折数和 segment 到 fold 的映射。OOF 分数用于第二层训练，不是独立的最终准确率评估。in-sample 不执行分折，仅检查每类每上升沿组的最小 epoch 数。

OOF 会增加拟合耗时，在线预测结构保持不变。实时实验采用独立进程拟合，原解码进程在 FIT 阶段继续逐批读取和因果滤波，保持滤波状态、采样索引和降采样相位连续。等待阶段的数据用于更新滤波状态，不加入训练，也不能混入正式测试的有效窗口。

训练 epochs 在收集时写入 `fit_input/` 中的分块内存映射文件；DRAIN 确认训练尾部已处理后封存索引，拟合进程只读这些文件。进程间不传输完整训练数组或 sklearn 模型。DRAIN 仍保留原训练边界检查；CATCHUP 仍检查解码延迟稳定达标，不再用于补读整个拟合期间的数据。

拟合仍使用同一套收缩 LDA；导出的 `inference_model.npz` 保存各层的权重、截距和类别顺序。预测使用相同的线性打分和二层组合，不保留推理不需要的协方差等训练对象。导出前后核验分数和类别，并验证保存后重新加载的模型。只有完成归档、释放训练文件、拟合进程正常退出且解码进程安装模型后，才允许进入测试准备。完整 sklearn 模型默认仍归档，保存过程发生在 FIT 阶段。

| 参数 | 当前值 | 作用 |
|---|---|---|
| `fit_timeout_seconds` | `600.0` | FIT 阶段的总等待上限，包含封存、拟合、导出、归档、清理、退出和模型安装；不只是 LDA 计算时间 |
| `fit_threads` | `1` | 限制拟合进程的 BLAS/OpenMP 计算线程；不设置 CPU 亲和性或操作系统优先级 |
| `save_full_model` | `true` | 保存完整 `frozen_model.joblib`；设为 `false` 时只保存轻量推理模型和训练报告 |
| `fit_shutdown_seconds` | `5.0` | 退出/超时后允许拟合进程协作退出的时间；单次原生计算不能及时返回时再终止进程 |
| `ring_seconds` | `120.0` | 采集到解码之间的环形缓冲容量；已与拟合超时解耦，先保留旧值做实机验证 |

`ring_seconds` 不设置固定解码延迟。程序现在仅要求其大于一个窗长加 1 s；这只是配置下限，实机合适值应根据最大积压和资源占用确定。FIT 阶段也监测持续积压，超限会中止并记录错误，不会静默跳过数据或重置滤波器。`training.json` 的 `fit_seconds` 现为纯拟合时间；各阶段总耗时使用 `fit_lifecycle.json` 计算。600 s 是初始等待上限，需根据真实 500 ms 负载验证，OOF 尤其应单独测量。

生命周期只在关键节点写共享时间戳，每次 LDA 拟合结束更新计数；主进程每 100 ms 检查一次拟合进程是否退出，结束时保存日志。没有增加逐帧文件写入。训练临时文件正常完成后删除；中断时在相关进程停止后清理已知临时文件，保留错误日志和已完成的模型文件。

MAT 回放的 `--replay-train-segments` 默认取 `training_blocks * task_m`（当前为 40）；OOF 模式训练段每类至少 5 个，两种模式都必须留下独立测试段。训练数据不足时直接报错。

完整离线拟合计时可运行 `python benchmark_fitting.py RUN_DIRECTORY --output NEW_OUTPUT_DIRECTORY --lda-score-mode in_sample`，默认完成全部拟合并保存模型，不受在线 FIT 阶段超时或环形缓冲区约束。它读取原始记录，不连接放大器，不修改原始配置；报告分别记录拟合及模型保存时间。`--max-fit-calls N` 仅用于部分测量后外推。

训练与预热显示空心红色提示框；正式测试显示累计正确时间进度。保留全时段准确率、排除目标切换后 1 s 的准确率，以及逐帧反馈独立核算。

## 主进程 GC 策略

`Config` 与两个示例 JSON 默认使用 `"gc_policy": "stimulus_paused"`。命令行可覆盖：

```powershell
uv run --locked python .\online_experiment.py --config .\online_config.json --gc-policy stimulus_paused
uv run --locked python -m unittest test_gc_runtime test_timing_diagnostics -v
```

三个策略与 frequency 框架采用相同语义：`default` 不主动回收或暂停；`precollect` 仅在首次训练提示前完整回收一次；`stimulus_paused` 在首次训练前和测试前分别完整回收，并在刺激期间暂停主进程自动 GC。命令行、配置快照及 `gc_policy.json` 都记录实际策略。

采集、解码、拟合进程全部启动，且数据就绪后，主进程执行训练前准备；随后重新检查数据新鲜度，才显示并接受开始提示。训练内 cue/block 切换不回收。第一张 DRAIN 非刺激画面交换完成后恢复运行前的 GC 开关；样本不足时，每次追加训练第一帧绘制前再次暂停，不增加主动回收。拟合进程退出、模型安装后，在首次 CATCHUP 完整回收并重新计算稳定就绪等待时间。WAIT_TEST 就绪失效退回 CATCHUP 不重复回收。WARMUP 与 ONLINE 连续保持暂停。

退出时先尝试清屏交换，再恢复原始 GC 开关；外层 `finally` 在清理或报告异常时仍恢复并尝试保存策略记录。原始 GC 已关闭时保持关闭。策略只由显示主进程执行，工作进程的 GC 行为和拟合进程的显式清理保持不变。

`gc_policy.json` 保存原始/恢复开关、阈值、策略检查点、主动回收耗时、GC 计数/统计和主进程内存采样；关闭详细时序诊断时仍保存。`gc_events.json` 补充原生线程 ID、调度阶段、回收开始/结束时的已呈现阶段、最近交换时间及 GC 开关/统计。已呈现时间是软件 swap 返回时间，不代表光电测量。

`timing_diagnostics_summary.json` 的 `long_interval_count_by_scope` 分别统计 `stimulus`（连续刺激）、`transition`（进入/退出刺激）及 `non_stimulus`（非刺激）。原有总数保留全部长间隔；CATCHUP 回收导致的间隔不计入刺激内部统计。120 Hz、100/500 ms 实机验证应对照同条件基线，检查刺激期间 GC、长帧、主进程内存、采集连续性、解码积压和预测/反馈。模拟测试验证软件边界，不能替代实机显示时序验收。

与 frequency 共通的是三种策略、两次准备边界、首张 DRAIN 交换后恢复、CATCHUP 稳定计时重置、工作进程隔离及基础日志格式。LDA 增加的追加训练暂停接口用于它的 DRAIN→TRAIN 分支。frequency 后续应同步默认配置、退出时清屏/恢复顺序、外层恢复与记录保障、已呈现阶段诊断和长间隔分类；本次只修改 LDA。

## 测试和结果

```powershell
uv run --locked python -m unittest discover -v
uv run --locked python .\online_experiment.py --config .\online_config.json --simulate --headless
uv run --locked python .\verify_protocol_run.py .\online_results\YOUR_RUN
uv run --locked python .\verify_feedback_run.py .\online_results\YOUR_RUN
```

无硬件模拟使用合成 EEG，并自动模拟两次空格输入；仍按完整 trial 时长运行。它用于验证软件流程、日志和计数。真实显示时序与放大器连接需在实际设备上核验。

默认输出到 `online_results/`：

- `test_plan.json`：运行前的测试序列、持续时间与随机种子。
- `summary.json`：实验是否完成、各类呈现/完成数量、单轮测试准确率和实际起止时间。
- `events.json`、`frames.csv`：实际阶段、提示切换及软件换帧时间。
- `training.json`：训练计数、取窗索引、LDA 分数模式和纯拟合时间。
- `inference_model.npz`：带任务标识和配置校验的轻量推理模型；`frozen_model.joblib` 为可选的完整模型归档。
- `fit_result.json`：拟合配置、线程池实际线程数、模型拟合计数及训练报告。
- `fit_lifecycle.json`：封存、拟合、导出验证、归档、训练存储释放、进程退出、模型加载/安装及测试准备时间；异常时未完成节点为 `null`。
- `predictions.json`、`feedback_*.json`：预测发布与反馈核算记录。
- 采集文件及诊断文件：用于复核数据连续性与软件运行时序。

`verify_protocol_run.py` 直接从事件核对时长、目标平衡、相邻目标、预生成计划与空格等待顺序；未完整结束的实验不通过完整协议核验。

项目中的 `validation_report.json` 保留早期验证记录；独立拟合架构的验证见 `fit_architecture_validation.json`。运行数据、模型和虚拟环境由 `.gitignore` 排除。

本次验证通过 82 项自动化测试，以及 100/500 ms 的缩小模型完整模拟协议和反馈核验；另验证协作取消和原生计算期间强制终止后的清理。使用已有真实 EEG 重建 5,613 个训练窗口，对 500 ms、6 通道、10 频带、in-sample 的完整负载执行 44 次拟合，同时持续送入模拟等待阶段数据：纯拟合 322.95 s，模型归档 10.69 s，请求到安装共 334.55 s，轻量模型加载/校验/安装约 18.36 ms。测试环形缓冲仅 2 s，FIT 中持续处理 3,346 批数据，日志记录的批处理后最大积压为 0；新旧拟合模型的权重完全相同。该结果验证完整计算负载下的数据处理，不替代放大器、真实显示和新被试准确率测试，也不代表重复测量后的延迟上限。

实机验证先保持 `fit_threads=1`、`ring_seconds=120`、`save_full_model=true`，分别完成 100 ms 和 500 ms 的全通道、全频带、完整训练及测试。检查 FIT 阶段的 `decoder_batches.csv` 是否持续消费且索引连续、积压是否稳定，核对生命周期中进程退出早于模型安装和测试准备。检查训练阶段映射文件写入、完整模型归档时的内存/磁盘压力，以及正式测试的首条有效预测、发布延迟、丢弃陈旧预测数和长帧。内存映射训练文件需要本地磁盘空间，500 ms 下还应同时预留完整模型和记录文件的空间。

然后重复试验确定 FIT 总耗时余量和 `fit_timeout_seconds`；仅在单线程确实过慢且采集/滤波时序有余量时比较 `fit_threads=2`。是否保留完整模型归档、是否缩小环形缓冲区应分别验证，不同时调整。另需验证放大器断连、FIT 中退出和故意短超时后的进程退出、错误日志及临时文件清理。硬件刺激时序、光电时序及真实 EEG 准确率不由 headless 模拟验证。

## 显示启动异常：四条件对照

新增 `--display-only`：不启动采集、解码或拟合进程。保留同一窗口、训练cue序列、绘制函数、主循环、GC策略和空格开始操作；默认40段、约200秒的训练画面完成后，呈现空白收尾帧并退出。不生成EEG、模型、预测或准确率。

新增 `--waiting-sleep-ms`（默认0）：只改变训练前等待循环末尾的额外休眠，必须为有限非负数。0表示完全跳过休眠调用，不调用 `sleep(0)`。两种条件的绘制API顺序相同，测试前等待流程不变。未增加预热。无窗口模拟没有垂直同步，参数为0时仍使用10 ms轮询休眠；`run_options.json` 的 `effective_waiting_sleep_ms` 记录实际值。

`--display-only` 不能与 `--simulate`、`--headless` 或离线回放同时使用。正式对照不使用模拟EEG或无窗口模式。

在项目目录打开PowerShell，先定义四组共同参数：

```powershell
$common = @('--config', '.\online_config_600hz.json', '--training-blocks', '10', '--gc-policy', 'stimulus_paused', '--timing-diagnostics')

# A：完整空采，等待每轮额外休眠10 ms
.\.venv\Scripts\python.exe .\online_experiment.py @common --waiting-sleep-ms 10

# B：仅显示，等待每轮额外休眠10 ms
.\.venv\Scripts\python.exe .\online_experiment.py @common --display-only --waiting-sleep-ms 10

# C：完整空采，等待不额外休眠
.\.venv\Scripts\python.exe .\online_experiment.py @common --waiting-sleep-ms 0

# D：仅显示，等待不额外休眠
.\.venv\Scripts\python.exe .\online_experiment.py @common --display-only --waiting-sleep-ms 0
```

配置固定为600 Hz、100 ms，四组使用相同训练序列种子。每次只执行一场，结束后再运行下一场。不指定 `--output` 会自动创建唯一结果目录；指定时必须是尚不存在的目录。A/C继续完成原有拟合、等待测试与在线测试，B/D在训练显示结束后退出。

建议每组3次，共12场：第一轮 A→B→C→D；第二轮 C→D→A→B；第三轮 B→A→D→C。记录条件、运行顺序及输出目录，尽量保持场间休息时间一致。每场在开始提示首次出现后约10秒按空格；A/C测试前按原流程操作。“总等待约10秒”和“每轮休眠10 ms”是两个不同量。

A/B、C/D比较后台处理负载；A/C、B/D比较等待休眠。第一轮先不改变其他显示设置，不加入预热。

新增输出：

- `run_options.json`：保存 `display_only`、`waiting_sleep_ms` 和模拟/无窗口标志；与算法 `config.json` 分开，保持旧配置和回放兼容。
- `waiting_frame_timing.csv`：训练前等待的清屏、提示绘制、swap、事件处理和实际休眠时间戳。使用内存缓冲，结束后写入。
- `waiting_timing_summary.json`：等待帧间隔、clear/swap/休眠耗时及提示出现到空格接受的时间。
- `summary.json`：增加 `display_only`、`waiting_sleep_ms`、`train_wait_seconds`；仅显示summary不包含模型/测试准确率。

等待诊断随 `--timing-diagnostics` 开关控制，单独保存，不混入训练帧日志或刺激长帧统计。600 Hz时刺激长帧阈值仍为软件相邻swap返回间隔大于2.5 ms。比较训练0–5、5–10、10–20秒和20秒后的平均帧率、长帧比例及clear/swap耗时。仅显示结果直接查看 `timing_diagnostics_summary.json`，不要对其运行EEG回放或反馈准确率校验。

软件验证：

```powershell
.\.venv\Scripts\python.exe -m unittest test_display_only test_online_experiment test_timing_diagnostics test_gc_runtime test_pipeline_diagnostics -v
```

新增测试使用虚拟时钟和显示替身，检查两种等待条件、无工作进程、训练cue/亮度、关闭和异常保存、GC恢复及诊断开关。软件测试不证明600 Hz实机时序改善，需按上述四条件复测。
