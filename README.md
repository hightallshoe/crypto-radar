# crypto-radar

本地优先的加密货币永续合约异动雷达与 **24 天实证研究（4,308 条信号）**——严格检验「1m K线 / Top-5 盘口失衡初筛 + 本地 35B 视觉大模型读图终审」相比纯数学基线是否能产生扣费后的正期望 Alpha。

> **实证结论（2026-12-07 ~ 2026-12-30）**：**未通过成本闸门（无显著扣费后正期望 Alpha），不建议用于实盘交易。**  
> 本项目已按「负结果研究案例 + 可复现实验框架」开源归档：它成功在投入实盘资金前，用大样本与 2×2 归因拆解证伪了早期小样本的幸存者偏差。

完整报告：[docs/evaluation_report.md](docs/evaluation_report.md) · 修复前后质量对比：[docs/bugfix_comparison_report.md](docs/bugfix_comparison_report.md) · 架构图：[docs/architecture.html](docs/architecture.html)

---

## 核心评估结果速览

基于 `data/market.db`（只读 `klines_1m` 精确回溯，往返手续费 + 滑点假设 **10 bps**，冻结期 `since_ts=1796884893`）：

| 指标 | 结果 | 解读 |
| :--- | :--- | :--- |
| 数据覆盖 | 24 天，30,707 根 1m K 线/币种，4,308 条信号（冻结期 3,847 / 已研判 3,546） | 足以证伪 1h/4h 粗粒度期望 |
| 冻结期 VLM 方向性（1h） | `n=1,473`，WR `51.3%`，均值 `+0.040%`，`t_day=+1.09`，**净 `-0.060%`** | 按自然日聚类后不显著，扣费为负 |
| 冻结期 VLM 方向性（4h） | `n=1,456`，WR `47.9%`，均值 `-0.048%`，**净 `-0.148%`** | `1h→4h` 系统性回吐（`-0.088%`, `t=-2.71`） |
| 非重叠 1h（`conf >= 7`） | `n=79`，WR `46.8%`，均值 `+0.094%`，**净累计 `-0.43%`** | 全部方向性 669 笔净累计 `-56.99%` |
| 冻结期实盘推送（`notified=1`） | 23 条：1h WR `47.8%`（`+0.060%`），4h WR `40.0%`（`-0.212%`） | 早期两笔 2R 属小样本偏差 |
| VLM 与 `sign(OBI)` 一致率 | **`1,377 / 1,377 (100.0%)`** | VLM 从未反向纠偏，仅做二值放行 |
| 2×2 归因（控制 `past_60m`） | 顺势桶 VLM 放行 `+0.070%` vs 拒绝 `+0.050%`；逆势桶均约 `-0.02%` | 所谓过滤增益主要来自 1 行趋势对齐 |
| Walk-Forward H1→H2（LogReg） | 仅数学特征 OOS Top-30% `-0.109%`；含 VLM `-0.051%` | `confidence` 回归权重为负（`-0.1061`） |
| `vol_funding` 触发次数 | **0 / 4,308**（配置阈值 `0.0005`，实测最大 `0.000262`） | 静态阈值在低费率周期失效 |
| `trap_risk` 分布（方向性） | `medium` 占 **`98.8%`**（1,462 / 1,479） | 风险分档坍缩，缺乏区分度 |

---

## 系统架构与模块说明

两阶段漏斗：**纯数学高召回初筛 → 960×480 双联诊断图 → 本地 VLM（OpenAI 兼容接口）研判 → SQLite WAL 持久化与精确回溯评估**。

| 文件 | 职责 |
| :--- | :--- |
| `collector.py` | Bybit V5 永续合约 WebSocket 采集（`kline.1`、`orderbook.50`、`tickers`），支持 SQLite 启动预热与 REST 断点回补 |
| `detector.py` | 纯数学异常检测：滚动 MAD-Z、Top-5 OBI、放量 + 资金费率共振与每币种冷却期 |
| `plotter.py` | 无头 Matplotlib 绘制 960×480 双联图（1m K线 / MA20 / 布林带 / VWAP + Top-20 买卖盘累计深度阶梯） |
| `analyzer.py` | 支持 `direct`（OpenAI 兼容 `/v1/chat/completions`）与可选 `hermes` CLI 后端；事件循环级 `asyncio.Lock` 串行化；`load_config` 自动合并 gitignored `config.local.yaml` |
| `db.py` | SQLite（WAL + `threading.Lock`）存储 `klines_1m` 与 `signals`，提供精确历史价查询 `price_at()` |
| `run_radar.py` | 主控进程，支持实时分析与采样模式（`analyzer.enabled: false`），后台非阻塞派发并每 60s 回填 1h/4h 收益 |
| `batch_analyze.py` | 采样模式离线批处理回填脚本，支持断点续跑、`--max-hours` 夜间窗口与连续失败熔断 |
| `evaluate.py` | **只读**离线统计评估脚本，一键复现全部指标、2×2 归因、SL/TP 模拟与 Walk-Forward 验证 |
| `nightly_batch.sh` / `nightly_scheduler.py` | 可通过环境变量参数化的用户态夜间批处理调度脚本 |
| `MEMORY.md` | 注入给 VLM 的 6 条研判准则 |

---

## 快速开始

### 1. 安装依赖

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 2. 配置（支持本地覆盖，不污染公共配置）

`config.yaml` 提供安全的公共默认值（`dry_run: true`，`target: telegram`）。个人 Telegram Chat/Thread ID 或本地开关请放在 gitignored 的 `config.local.yaml` 中（加载 `config.yaml` 时自动深度合并），或通过环境变量 `RADAR_TELEGRAM_TARGET` 覆盖：

```yaml
# config.local.yaml (gitignored)
telegram:
  target: telegram:<your_chat_id>:<your_thread_id>
analyzer:
  enabled: false   # true = 实时 AI 研判；false = 采样模式
  dry_run: false   # true = 仅打印简报，不推送
```

### 3. 运行雷达（干跑冒烟 / 采样模式）

```bash
# 12 秒干跑冒烟测试
.venv/bin/python run_radar.py --dry-run --smoke-test 12

# 正式运行（采样模式或实时模式由 config.yaml / config.local.yaml 控制）
.venv/bin/python run_radar.py

# 采样模式离线批处理回填
.venv/bin/python batch_analyze.py --max-hours 8
```

### 4. 运行只读统计评估与单元测试

```bash
# 评估本地 SQLite（严格只读 mode=ro）
.venv/bin/python evaluate.py --db data/market.db --since-ts 1796884893 --fee-bps 10

# 运行全部单元测试
.venv/bin/python -m unittest discover -s tests -p "test_*.py" -v
```

### 可选环境变量（夜间调度）

| 变量 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `RADAR_PROJ` | 脚本所在目录 | 项目根目录 |
| `RADAR_REQUIRED_VOLUME` | 空（不校验） | 可选挂载卷路径校验 |
| `RADAR_MODEL_START_CMD` | 空（不自动启动） | 模型未就绪时执行的启动命令 |
| `RADAR_PORT` / `RADAR_TARGET_MODEL` | `8000` / `local/qwen` | 本地模型服务端口与标识 |
| `RADAR_NIGHTLY_HOUR` / `RADAR_NIGHTLY_MINUTE` | `0` / `30` | 每日触发时间 |
| `NIGHTLY_BATCH_MAX_HOURS` | `8` | 单晚最大运行时长（小时） |

---

## 关键经验与研究启示

1. **时间尺度对齐是前提**：Top-5 OBI 属于毫秒~秒级微结构特征，经过慢速本地 VLM 推理去预测 1h~4h 涨跌天然存在信息衰减错配。
2. **必须设置 1 行纯数学基线与成本闸门**：不控制趋势混杂因子、不去重叠按日聚类、不扣除手续费+滑点，很容易把偶然漂移误判为模型 Alpha。
3. **LLM 更适合做「研究员」而非「扳机」**：将交易触发交给可回测验证的机械规则，让大模型负责状态分类、异常归因与复盘报告。

## 免责声明

本项目及其评估报告仅用于量化工程与实证研究交流，不构成任何投资或交易建议。数据文件（`data/market.db` 与诊断图 `data/charts/`）不包含在仓库内。

## License

MIT License — see [LICENSE](LICENSE).
