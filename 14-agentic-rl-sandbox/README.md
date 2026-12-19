# 14-agentic-rl-sandbox

RL-14《Agentic RL 沙箱并发调度：容器冷启动、工具超时与千并发环境池容量账》配套 CPU 模拟器与单元测试。仅依赖 Python 3.10+ 标准库，共用 `common/rl_specs.py` 中的硬件与模型基线。

## 文件说明

| 文件 | 作用 | 环境 |
|---|---|---|
| `sim_sandbox_pool.py` | 模拟四类沙箱启动技术耗时、重尾工具超时拐点、Little 定律千并发环境池容量与成本账、同步栅栏对比异步超发调度 | CPU |
| `test_sandbox_pool.py` | 13 项单元测试，覆盖冷启动排序、超时吞吐拐点、容量缩放、异步超发与 CLI 冒烟 | CPU |

## 运行命令

```bash
cd 14-agentic-rl-sandbox
python3 -m unittest test_sandbox_pool.py -v
python3 sim_sandbox_pool.py --scenario all
```

## 单场景命令

```bash
python3 sim_sandbox_pool.py --scenario coldstart
python3 sim_sandbox_pool.py --scenario timeout
python3 sim_sandbox_pool.py --scenario pool
python3 sim_sandbox_pool.py --scenario hetero
```
