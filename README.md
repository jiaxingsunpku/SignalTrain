# SignalTrain

基于深度强化学习的**交通信号控制（Traffic Signal Control, TSC）训练、仿真与可视化平台**。

SignalTrain 以开源基准库 [LibSignal](https://github.com/DaRL-LibSignal/LibSignal) 的精简版为训练内核，结合 [SUMO](https://www.eclipse.org/sumo/) 微观交通仿真器，用强化学习 / 启发式算法优化路口信号配时，缓解路网拥堵；并通过一套 Flask Web 平台完成训练管理、模型对比、可视化监控和持续学习。

---

## 目录

- [核心特性](#核心特性)
- [系统架构](#系统架构)
- [目录结构](#目录结构)
- [环境依赖](#环境依赖)
- [快速开始](#快速开始)
- [支持的算法与路网](#支持的算法与路网)
- [配置说明](#配置说明)
- [相关文档](#相关文档)

---

## 核心特性

- **多算法支持**：CoLight（图注意力 GNN，默认）、PPO、MaxPressure、FixedTime，启发式与深度 RL 基线齐备。
- **可插拔架构**：`Registry` 注册表 + `Interface` 适配，新增算法 / 世界 / 数据集无需改动既有代码。
- **SUMO 集成**：支持 `libsumo`（高速无界面）与 `traci`（可视化）两种接口。
- **Web 运营平台**：训练启停、模型管理、多算法对比实验、实时路网可视化。
- **持续学习**：接收推理端真实交通数据 → 离线更新模型参数 → 回推，形成闭环。
- **解耦设计**：`adapter` 标准接口层隔离 Dashboard 与训练内核，便于替换 / 扩展训练框架。

---

## 系统架构

三大模块 + 一层适配，依赖方向单向收敛：

```
┌─────────────────────────────────────────────────────────────┐
│  dashboard/   Flask Web 平台（前端 + API + 工具控制器）        │
│  训练管理 · 模型管理 · 对比实验 · 实时可视化 · 持续学习         │
└───────────────────────────┬─────────────────────────────────┘
                            │ 仅依赖抽象标准接口
┌───────────────────────────▼─────────────────────────────────┐
│  adapter/     标准接口 + 配置/路网格式转换（解耦层）           │
│  StandardArgs / StandardSimulation / StandardSolver / Interface│
└───────────────────────────┬─────────────────────────────────┘
                            │ 包装 trainer 的 Env/World/Agent
┌───────────────────────────▼─────────────────────────────────┐
│  trainer/     RL 训练内核（LibSignal 精简版 + SUMO）           │
│  TSCEnv · World(SUMO) · Agent · Trainer · Generator · Metrics │
└─────────────────────────────────────────────────────────────┘
```

**端到端流程：**

```
原始路网(.net.xml)/OD流量
  → tools 转换 + NetworkDataLoader 解析 → 标准网络数据(缓存)
  → Dashboard 配参数 → adapter 转 LibSignal 参数
  → TSCTrainer 建 World/Agent/Env → SUMO 仿真 + RL 决策循环
  → Metrics 指标 + 模型存入 data/output_data
  → Dashboard 实时展示(路口热力/曲线) + 模型管理/对比
  → (持续学习) 推理端真实数据回流 → 离线更新参数 → 回推
```

---

## 目录结构

```
SignalTrain/
├── trainer/                  # 核心 RL 训练框架（LibSignal 精简版）
│   ├── run.py                # 训练/测试命令行入口（Runner）
│   ├── test_colight.py       # 加载指定 epoch 模型做测试/可视化
│   ├── environment.py        # TSCEnv：Gym 环境包装
│   ├── world/world_sumo.py   # SUMO 适配层（World / Intersection）
│   ├── agent/                # 智能体：colight_pytorch_agent / ppo_pfrl / maxpressure / fixedtime
│   ├── trainer/tsc_trainer.py# 训练主循环（episode/step、模型保存、指标聚合）
│   ├── generator/            # 观察/奖励生成器（车道车数、相位、压力等）
│   ├── common/               # registry / interface / utils / metrics / converter
│   ├── dataset/              # onfly 经验数据集（LMDB 缓存）
│   ├── task/task.py          # TSCTask：驱动 train/test
│   ├── tools/                # OD→路线、固定/动态车流生成工具
│   ├── configs/              # sim/(SUMO .cfg) + agents/tsc/(算法 YAML)
│   └── data/                 # raw_data/(原始路网) + output_data/(模型/日志)
│
├── adapter/                  # 标准接口与格式转换层
│   ├── standard_interface.py # 4 个抽象接口定义
│   ├── libsignal_adapter.py  # 将 trainer 包装为标准接口
│   ├── config_converter.py   # Dashboard 配置 ↔ LibSignal 参数
│   └── network_data_loader.py# 解析 .net.xml → Dashboard 网络数据
│
├── dashboard/                # Flask Web 平台
│   ├── server.py             # 主服务（Flask + CORS，端口 8080）
│   ├── start.sh              # 启动脚本（自动激活 conda 环境 traffic）
│   ├── config.json           # 服务器/地图/UI/TDengine 配置
│   ├── inference_config.json # 推理模式参数组
│   ├── simulation_manager.py # 仿真启停管理
│   ├── dashboard_tools/      # 6 个工具控制器：训练/模型/对比/持续学习/数据
│   ├── integration/          # 集成层：仿真 ↔ 智能体 ↔ 路口管理
│   ├── continual_learning/   # 持续学习数据目录（incoming/updates/push_records）
│   ├── static/ + templates/  # 前端（HTML/JS/CSS）
│   └── experiments/          # 对比实验输出
│
├── cache/                    # 路网数据缓存
└── debug_logs/               # 调试日志
```

---

## 环境依赖

- **Python** 3.8+
- **SUMO**（必须设置 `SUMO_HOME` 环境变量；提供 `libsumo` / `traci` / `sumolib`）
- **PyTorch** + **PyTorch Geometric** + **torch_scatter**（CoLight 图神经网络）
- **PFRL**（PPO 实现）
- **Gym**、**NumPy**、**LMDB**、**PyYAML**
- **Flask** + **Flask-CORS**（Dashboard）

项目使用名为 `traffic` 的 conda 环境（`start.sh` 会自动激活）。当前仓库未附 `requirements.txt`，建议按上述清单在 `traffic` 环境中安装。

```bash
# 安装 SUMO 后设置（路径按实际为准）
export SUMO_HOME=/path/to/sumo

# Dashboard 最小依赖
pip install flask flask-cors
```

---

## 快速开始

### 1. 训练 / 测试（trainer）

```bash
cd trainer

# 设置 SUMO 环境
export SUMO_HOME=/path/to/sumo

# 默认：CoLight + SUMO + 81 路网
python run.py

# 指定算法、路网、实验前缀、随机种子
python run.py --agent colight_pytorch_agent --network ezhou --prefix exp1 --seed 42

# 启发式基线（无需训练）
python run.py --agent maxpressure --network 81
python run.py --agent fixedtime  --network 81

# 加载已训练模型做可视化测试（traci + SUMO-GUI）
python test_colight.py --epoch 130 --steps 3600 --gui
```

运行前 `run.py` 会校验 `configs/sim/<net>.cfg` 与 `data/raw_data/<net>/` 下的 `.net.xml`、`.sumocfg`、`.rou.xml` 是否齐全。
训练产物输出到 `trainer/data/output_data/tsc/sumo_<agent>/<network>/<prefix>/`。

**主要命令行参数（`run.py`）：**

| 参数 | 默认值 | 说明 |
|---|---|---|
| `-a, --agent` | `colight_pytorch_agent` | 算法：`colight_pytorch_agent` / `ppo_pfrl` / `maxpressure` / `fixedtime` |
| `-n, --network` | `81` | 路网：`81` / `ezhou` / `manhattan` |
| `-w, --world` | `sumo` | 仿真器（固定 sumo） |
| `-d, --dataset` | `onfly` | 数据集类型 |
| `--interface` | `libsumo` | `libsumo`（快）/ `traci`（可视化） |
| `--prefix` | `test` | 实验前缀（输出目录名） |
| `--seed` | `None` | 随机种子 |
| `--ngpu` | `0` | 使用的 GPU 编号 |

### 2. 启动 Web 平台（dashboard）

```bash
cd dashboard

# 自动激活 conda traffic 环境，从 config.json 读取默认参数
./start.sh

# 指定地址 / 端口 / 地图 / 调试模式
./start.sh --host 0.0.0.0 --port 8080 --map ezhou --debug
```

启动后访问 `http://localhost:8080`。

---

## 支持的算法与路网

**算法**（`trainer/configs/agents/tsc/`）：

| 算法 | 类型 | 说明 |
|---|---|---|
| `colight_pytorch_agent` | 深度 RL（默认） | 图注意力 GNN，编码路网拓扑、多头注意力消息传递 |
| `ppo_pfrl` | 深度 RL | 基于 PFRL 的 PPO/IPPO |
| `maxpressure` | 启发式基线 | 基于车流压力，无需训练 |
| `fixedtime` | 基线 | 固定相位周期 |

**路网**（`trainer/data/raw_data/` 与 `trainer/configs/sim/`）：`81`、`ezhou`、`manhattan`。

---

## 配置说明

- **训练配置**：`trainer/configs/agents/tsc/*.yml`（`base.yml` 为公共基类，各算法继承）；`trainer/configs/sim/*.cfg` 为 SUMO 仿真配置。
- **Dashboard 配置**：`dashboard/config.json`
  - `server`：监听地址（默认 `0.0.0.0:8080`）
  - `map`：默认地图（`ezhou`）、缓存目录、网络数据文件名
  - `dashboard`：UI 显示选项（边/节点/路口/拥堵可视化等）
  - `tdengine`：时序数据库地址（`localhost:6060`，用于交通数据存储，部分功能为框架占位）
- **推理配置**：`dashboard/inference_config.json`（推理模式参数组）

---

## 相关文档

- [dashboard/系统架构描述.md](dashboard/系统架构描述.md) — 顶层架构与设计理念
- [dashboard/技术架构文档.md](dashboard/技术架构文档.md) — 技术细节、API、数据流
- [dashboard/产品功能报告.md](dashboard/产品功能报告.md) — 产品功能与使用场景
- [dashboard/持续学习功能说明.md](dashboard/持续学习功能说明.md) — 持续学习设计
- [adapter/README.md](adapter/README.md) — 适配层使用与扩展指南
- [AGENTS.md](AGENTS.md) — 面向 AI 编码助手的工程约定与上手指南
