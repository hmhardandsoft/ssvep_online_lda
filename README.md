# 四分类 SSVEP · Aug_FB_LDA

从 `ssvep_online` 的本地提交 `448e618` 提取的独立实验项目。四个目标使用同频相位编码，仅训练和测试 Aug_FB_LDA。

## 实验流程

```text
采集就绪 → 按空格开始训练 → 训练 → 黑屏拟合 LDA → 模型冻结并追上实时数据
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

OOF 会增加拟合耗时，在线预测结构保持不变。配置中的 `fit_timeout_seconds` 默认 90 秒，`training.json` 记录实际 `fit_seconds`。如增加拟合超时，还需让 `ring_seconds > fit_timeout_seconds + 5`，以满足数据缓冲约束。

MAT 回放的 `--replay-train-segments` 默认取 `training_blocks * task_m`（当前为 40）；OOF 模式训练段每类至少 5 个，两种模式都必须留下独立测试段。训练数据不足时直接报错。

完整离线拟合计时可运行 `python benchmark_fitting.py RUN_DIRECTORY --output NEW_OUTPUT_DIRECTORY --lda-score-mode in_sample`，默认完成全部拟合并保存模型，不受在线 FIT 阶段超时或环形缓冲区约束。它读取原始记录，不连接放大器，不修改原始配置；报告分别记录拟合及模型保存时间。`--max-fit-calls N` 仅用于部分测量后外推。

训练与预热显示空心红色提示框；正式测试显示累计正确时间进度。保留全时段准确率、排除目标切换后 1 s 的准确率，以及逐帧反馈独立核算。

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
- `training.json`、`frozen_model.joblib`：训练计数、取窗索引和唯一的 LDA 模型组。
- `predictions.json`、`feedback_*.json`：预测发布与反馈核算记录。
- 采集文件及诊断文件：用于复核数据连续性与软件运行时序。

`verify_protocol_run.py` 直接从事件核对时长、目标平衡、相邻目标、预生成计划与空格等待顺序；未完整结束的实验不通过完整协议核验。

项目中的 `validation_report.json` 记录本次开发验证结果。运行数据、模型和虚拟环境由 `.gitignore` 排除。
