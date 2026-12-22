# 固定 S+C 的三段式跟踪复现

本轮从 de9a6b1 出发。[预注册规则](PREREG_ZH.md) 在指标计算前提交。5 号 A100 的 UUID 为 GPU-f07a0798-7ddc-ec7c-a27c-d47124bbfe81。其他 GPU 不参与。已有外部资产来自先前研究，物理卡号以本轮日志为准。

## 本机运行方式

在仓库根目录执行。外部工作目录为 /var/tmp/liuyeqiang_ir_mft_perceptual_20261122/mft_gpu5_final，需保留上轮冻结权重与 Train、Dev 检测缓存。已有 freeze.json 时跳过写冻结节点，使用已有锁定结果。重放到同一路径会覆盖同名 MOT，审计重放使用独立的 repeat 路径。

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=5
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MFT26IR_ROOT=/data3/liuyeqiang/datasets/mft26-ir
export PYTHONPATH=$PWD:$PWD/exps:$HOME/.codex/pydeps:$HOME/.venvs/cfp-fishmot/lib/python3.10/site-packages:$HOME/CFP-FishMOT_references/HybridSORT
P=$HOME/.venvs/trackocd-a100/bin/python
CUDA_VISIBLE_DEVICES=5 "$P" -m pytest -q -p no:cacheprovider tests/test_mft5.py tests/test_mft_{protected_peripheral,final_matrix}.py
CUDA_VISIBLE_DEVICES=5 "$P" -u -m tools.mft5_bank dev train
for split in dev train; do
    "$P" -m tools.mft5_replay selection "$split"
    "$P" -m tools.mft5_eval selection "$split"
done
"$P" -m tools.mft5_freeze choose
"$P" -m tools.mft5_replay validation dev
"$P" -m tools.mft5_eval validation dev
# Only for a new registration, before committing and before Test
# "$P" -m tools.mft5_freeze freeze
LOCK=$(git log -1 --format=%H -- docs/fusion_research/mft_gpu5_final/freeze.json)
CUDA_VISIBLE_DEVICES=5 "$P" -u -m tools.mft5_time
CUDA_VISIBLE_DEVICES=5 "$P" -u -m tools.mft5_bank test
"$P" -m tools.mft5_replay test test
"$P" -m tools.mft5_eval test test
"$P" -m tools.mft5_replay repeat test
"$P" -m tools.mft5_audit "$LOCK"
```

## 输入与统计口径

- 检测器基于历史 110、epoch72、seed0 三套检查点。对齐、错位、缺失共享 IR 权重。每个输入的检测坐标同帧去重后提取 RGB 特征，按原始检测顺序恢复。不同模态不交换检测框或轨迹。离线批量检测按 4 帧执行，网络为 eval 模式，跟踪严格逐帧。在线计时只运行单一输入。
- Train 缓存已有末 20% 共 5451 帧，新推理覆盖缺口 1363 帧。末四分之一重新从空状态启动，GT 在推理结束后截取并重编号。与此前 5451 帧或从首帧预热的 Train 结果不可直接比较。Dev 和 Test 均从第一帧开始。
- q999、q99 使用历史 RGB ReID epoch12，候选 fish 仅使用 fish_rgb.pt 的 appearance 路径。长期重连只读 RGB 轨迹模板。短期重连只借用最近 12 帧消失的输出 ID，拒绝在场、尺度不符、位移不符、相似度低于 0.80 或竞争间隔小于 0.05 的候选。主轨可在首次发布时承接辅助 ID，既有主轨的绑定优先。形态锚定保留滤波中心和当前观测宽高。
- 原始 ByteTrack 与 SC 分别复核历史 fresh RGB 和 SC_IR 的逐序列轨迹。Ours_base 表示原检测器加完整 RGB 后端。Ours_missing 表示关闭伪红外后保留同一后端。missing_ByteTrack 是同时关闭新增后端的回退检查。两种检查各自要求轨迹相同。
- 独立审计从同一哈希校验的检测和 RGB 特征库启动第二次因果追踪，对照每条轨迹和每份官方表，采用同一官方 TrackEval。审计不重复运行 GPU 检测器。真实计时不使用这些缓存。
