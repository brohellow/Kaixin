# 开心 · Kaixin

为 Minecraft 学习基础动作选择的本地小模型。配套模组是 [方舟助手 CraftPilot](https://github.com/brohellow/CraftPilot)。两个项目独立发布，方舟可以选用其他模型。这里包含真人操作和游戏轨迹，请保持仓库私有。

最新实验版 [开心自然生存 2026-12-27](models/natural-field-20261227/README.md) · [本轮实测与训练报告](docs/开心-自然生存训练结果-20261227.md)

原有服务仍可使用 [开心生存 v3](models/survival-v3/README.md)。新候选默认只做本地决策回放和评分。

## 从这里开始

|我想查看|入口|
|---|---|
|当前动作排序模型|[Kaixin 基础权重](models/basics-v1/candidate/policy.json) · [实机旁路对照](models/basics-v1/candidate/replay.md)|
|玩家习惯与急跑实验|[第一次真人示范报告](models/player-v1/3fabe83b5e21/真人示范训练报告.md) · [权重和指标](models/player-v1/3fabe83b5e21/)|
|早期原型和历次训练|[初代模型](models/policy-v0/) · [按训练编号归档](models/history/)|
|学习数据|[原始示范、处理结果和隔离记录](data/) · [本地教师练习](models/basics-v1/)|
|研究与评测|[训练规划](docs/方舟助手-本地持续训练系统总体方案.md) · [实验报告](docs/evaluation/)|
|复现训练|[Python 脚本](scripts/) · [基础模型方法](models/basics-v1/README.md)|

## 在方舟中选用开心

1. 安装 Python 3.11 或更新版，双击 [启动开心.cmd](scripts/启动开心.cmd)，或在本仓库目录执行 `python scripts/serve.py`。推理只需标准库。
2. 在方舟 K → 模型设置中将 URL 设为 `http://127.0.0.1:18975/v1/chat/completions`，模型名填 `Kaixin`，无需密钥。模型列表接口为 `/v1/models`。建议在独立测试存档中手动切换，原来的模型配置请先保留。
3. 仅适用于自主生存的部分下一步动作，尚不适合无人值守。不能通用聊天、设计建筑、解析任意命令或替代验收模型。在可选动作中仅对已学习的基础技能打分，可能忽略其他有用动作。遇到已识别的风险、信息不足或低分会请求暂停或拒绝请求。分数未经概率校准。按 J 急停，Ctrl+C 关闭本地服务。

## 训练与归档

在仓库根目录执行。训练需安装 PyTorch。每次成功训练在启用同步的原电脑上创建一个独立训练标签，复制权重、指标并更新数据索引。归档时间可能晚于实际训练时间。

- 真人示范整理用 `python scripts/human_demos.py`，学习用 `python scripts/train_player.py`，支持 --file 指定一份完整示范。
- 基础训练用 `python scripts/mc_basics.py`，离线对照用 `python scripts/mc_replay.py`。现有教师数据已收录。新增练习才需要本机 Ollama 的 qwen3:8b。
- 早期实验可用 `python scripts/train_mc.py`。训练成功后上传模型和学习数据，游戏录制结束本身不会触发上传。
- 原电脑可运行 `python scripts/kaixin_sync.py` 导入最新已保存的数据并补传。新克隆默认不启用上传。环境变量 CRAFTPILOT_ROOT 指向模组项目，CRAFTPILOT_INSTANCE 指向游戏实例。临时停用同步可设 CRAFTPILOT_NO_SYNC=1。

## 使用边界

目前没有独立通关证据。训练题、回放一致率、实机判定分开统计。个人示范里的工具偏好和急跑网络保留为独立实验，未合入基础排序服务。历史数据中的 CraftPilot 或 Qwen 名称表示原始数据来源。
