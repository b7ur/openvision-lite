# OpenVision-Lite

面向汽配行业表面缺陷检测的开源、零代码工业视觉无监督质检 MVP。

## 功能特性

- **纯良品无监督训练**：仅需提供良品图目录（无需 NG 缺陷图），基于 `anomalib`（Apache 2.0）支持 `Padim` / `PatchCore` 一键训练与良品分布分数标定。
- **多工件模型管理**：按工件与算法名持久化至 `workspace/models/<model_id>/`，重启后可在推理页下拉切换。
- **实时推理与热力图定位**：支持手动上传或模拟相机循环抓拍，输出 OK/NG 判定、0~1 归一化异常分数、推理耗时（ms）与叠加缺陷热力图，并自动留存 NG 图像到 `workspace/results/`。
- **PLC TCP 联动**：采用短连接发送 `OK,<score>\n` / `NG,<score>\n`，带超时与异常隔离；预留海康 MVS 相机与西门子 S7 / 三菱 MC 通信扩展接口。
- **开源协议合规**：不使用 `ultralytics`（AGPL-3.0）或 GPL 协议依赖。

## 目录结构

```text
openvision-lite/
├── README.md
├── requirements.txt
├── app.py                     # Gradio 零代码 Web 界面
├── core/
│   ├── camera.py              # BaseCamera / MockFolderCamera / HikvisionCamera 预留桩
│   ├── engine.py              # Anomalib 训练、标定、推理与热力图封装
│   └── plc_comm.py            # BasePlcClient / TCPPlcClient / S7 & MC 预留桩
├── scripts/
│   ├── gen_mock_data.py       # 模拟汽配金属垫片数据集生成脚本
│   └── mock_plc_server.py     # 模拟 PLC TCP 接收服务端
└── workspace/
    ├── datasets/              # 数据集目录
    ├── models/                # 已训练模型与标定参数
    └── results/               # NG 检出留存图与记录
```

## 快速启动

已内置 Python 3.11 + CUDA 12.4 虚拟环境（`.venv`）。

1. **（可选）生成模拟数据集**：
   ```powershell
   .\.venv\Scripts\python.exe scripts\gen_mock_data.py
   ```
2. **（可选）启动模拟 PLC 服务端**（监听 `127.0.0.1:9000`）：
   ```powershell
   .\.venv\Scripts\python.exe scripts\mock_plc_server.py
   ```
3. **启动 Web 界面**：
   ```powershell
   .\.venv\Scripts\python.exe app.py
   ```
   浏览器访问：`http://127.0.0.1:7860`

## 开源许可

本项目采用 [Apache License 2.0](./LICENSE) 开源许可。

## 相关项目

如果你的制造工厂或汽配企业有出海获客或外贸独立站优化需求，也可以了解同一作者开发的工具与服务：
- **硅格拓客（国内企业外贸买家数据直投 & 独立站 GEO/SEO 服务）**：https://www.playwithworld.cn
- **Toply（外贸真实买家筛选 & Toply SEO 57 项 MCP 工具自助站）**：https://www.2000m.net
