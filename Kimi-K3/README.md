# Kimi K3 FSDPTurbo NPU 使用指南

本文用于指导在 Ascend A3 上使用 verl + FSDPTurbo + vLLM-Ascend 运行 Kimi K3 多模态 MoE GRPO 训练。适配支持动态批量、训练权重同步和 rollout decode 图模式。

## 1. 配套软件版本

| A3 配套软件 | 版本 | 备注 |
| --- | --- | --- |
| Python | 3.12.16 | |
| CANN | 9.2.1 | |
| torch | 2.10.0+cpu | |
| torch-npu | 2.10.0.post7 | |
| vLLM | 0.30.0+empty | |
| transformers | 5.14.1 | |
| triton | 3.6.0 | |
| triton-ascend | 3.6.0.post2 | |
| flash-linear-attention | 0.6.0 | |
| triton-ascend-kernels | 0.1.dev167+g3365d7053 | |
| verl | main | 基于3c6d9b43b67c74ec343d77874cd8fa6e841523da基线应用 Patch |
| FSDPTurbo | main | 基于1fa40ad350eb681ed413ca64bffedc166c986e0f基线应用 Patch |
| vllm-ascend | v0.30.0 | 基于cb629ea1925a280d57b41b48416a85097f6cdb6b基线应用 Patch |

| A5 配套软件 | 版本 | 备注 |
| --- | --- | --- |
| Python | 3.12.15 | |
| CANN | 9.2.1 | |
| torch | 2.10.0 | |
| torch-npu | 2.10.0.post6 | |
| vLLM | 0.30.0+empty | |
| transformers | 5.16.1 | |
| triton | 3.5.0 | |
| triton-ascend | 3.2.2 | |
| flash-linear-attention | 0.5.2 | |
| triton-ascend-kernels | 0.1.dev1+gd4bb38e3e.d20261027 | |
| verl | main | 基于3c6d9b43b67c74ec343d77874cd8fa6e841523da基线应用 Patch |
| FSDPTurbo | main | 基于1fa40ad350eb681ed413ca64bffedc166c986e0f基线应用 Patch |
| vllm-ascend | v0.30.0 | 基于cb629ea1925a280d57b41b48416a85097f6cdb6b基线应用 Patch |

请使用满足上述版本要求的 Ascend NPU 环境，并同时准备配套源码、Python 依赖及编译产物。源码版本与算子编译产物需要匹配。

## 2. A3 四节点环境部署与启动
```bash
# A3 创建容器（每台宿主机执行）
IMAGE=quay.io/albert54/verl:kimi-k3-fsdpturbo-vllm-cann921-a3-1109
CONTAINER=rl_test
WORK=/mnt/share/kimi-k3-a3
LOCAL=/var/tmp/kimi-k3-a3
mkdir -p "$WORK" "$LOCAL/tmp" "$LOCAL/cache" "$LOCAL/ascend"

docker pull "$IMAGE"
docker run -dit --init --name "$CONTAINER" --hostname "$(hostname -s)" \
  --network host --shm-size=32g --privileged \
  --entrypoint /bin/bash \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  -v /mnt/share:/mnt/share \
  -v "$LOCAL/tmp:/tmp" \
  -v "$LOCAL/cache:/root/.cache" \
  -v "$LOCAL/ascend:/root/ascend" \
  "$IMAGE" -c 'sleep infinity'
docker exec -it "$CONTAINER" bash
```

```bash
# 准备工作目录
WORK=/mnt/share/kimi-k3-a3
mkdir -p "$WORK"
cd "$WORK"

# 下载源码
git clone https://github.com/verl-project/verl-ascend-recipe.git "$WORK/verl-ascend-recipe"
git clone https://github.com/verl-project/verl.git "$WORK/verl"
git clone https://gitcode.com/Ascend/FSDPTurbo.git "$WORK/FSDPTurbo"
git clone https://github.com/vllm-project/vllm.git "$WORK/vllm"
git clone https://github.com/vllm-project/vllm-ascend.git "$WORK/vllm-ascend"

# check到指定commit
git -C "$WORK/verl" checkout --detach 3c6d9b43b67c74ec343d77874cd8fa6e841523da
git -C "$WORK/FSDPTurbo" checkout --detach 1fa40ad350eb681ed413ca64bffedc166c986e0f
git -C "$WORK/vllm" checkout --detach ced6857afa0ea7b2e3f0846a62e1394e90f15607
git -C "$WORK/vllm-ascend" checkout --detach cb629ea1925a280d57b41b48416a85097f6cdb6b

# 应用Patch
cd verl
git am --keep ../verl-ascend-recipe/Kimi-K3/patch/verl.patch
cd ../FSDPTurbo
git am --keep ../verl-ascend-recipe/Kimi-K3/patch/fsdpturbo.patch
cd ../vllm-ascend
git am --keep ../verl-ascend-recipe/Kimi-K3/patch/vllm-ascend.patch
git submodule update --init --recursive

cp "$WORK/verl-ascend-recipe/Kimi-K3/examples/ray_start_4nodes_a3.sh" "$WORK/"
# 脚本若经 Windows 下载或复制，统一为 Unix LF 换行。
sed -i 's/\r$//' "$WORK/ray_start_4nodes_a3.sh"
```

源码准备完成后，在四个容器中分别执行以下安装命令。先加载 CANN，再加载 ATB，然后安装四个框架仓库。

```bash
# 在固定 commit 并应用 patch 后，逐个安装工作目录中的框架源码。
WORK=/mnt/share/kimi-k3-a3
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
cd "$WORK/vllm"
VLLM_TARGET_DEVICE=empty SETUPTOOLS_SCM_PRETEND_VERSION=0.30.0 \
  python3 -m pip install --no-build-isolation --no-deps -v -e .
cd "$WORK/FSDPTurbo"
python3 -m pip install --no-build-isolation --no-deps -v -e .
cd "$WORK/verl"
python3 -m pip install --no-build-isolation --no-deps -v -e .
cd "$WORK/vllm-ascend"
COMPILE_CUSTOM_KERNELS=1 SOC_VERSION=ascend910_9392 MAX_JOBS=32 \
  python3 -m pip install --no-build-isolation --no-deps -v -e .

cd "$WORK"
```

在 `ray_start_4nodes_a3.sh` 顶部配置 `MASTER_ADDR`（Head 通信网卡的 IPv4 地址）、`RAY_PORT` 和 `NNODES`（含 Head，默认 4）。路径区的 `ROOT` 指向框架工作目录（如/mnt/share/kimi-k3-a3），`MODEL_PATH_DIR` 指向模型目录，`DATASET_DIR` 指向包含 `train_448.parquet` 的目录。

每个容器执行同一脚本。脚本从 `HCCL_SOCKET_IFNAME`（默认 `enp48s3u1u1`）读取本机 IPv4，与 `MASTER_ADDR` 相同的节点启动 Head，其余节点加入 Ray。网卡名不同时可在对应容器覆盖此变量。Head 等到指定数量的节点就绪、每节点 16 张 NPU 可用后启动训练。训练步数由 `VERL_TOTAL_TRAINING_STEPS` 控制，默认训练 200 步并保存 rollout。

```bash
# 四个容器分别执行（按实际共享目录调整脚本路径）
bash /mnt/share/kimi-k3-a3/ray_start_4nodes_a3.sh
```

## 3. A5 四节点环境部署与启动
```
# A5镜像
docker pull quay.io/albert54/verl:kimi-k3-fsdpturbo-vllm-cann921-a5-1106

# A5创建容器
docker run -dit --ipc=host --network host --name 'rl_test' --privileged -v /usr/local/Ascend/driver:/usr/local/Ascend/driver -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware -v /usr/local/sbin/:/usr/local/sbin/ -v /home/:/home/ -v /data/:/data 镜像名:标签 /bin/bash

# 进入容器
docker exec -it rl_test bash
mkdir /workspace-verl 
cd /workspace-verl

# 下载源码
git clone https://github.com/verl-project/verl-ascend-recipe.git
git clone https://github.com/vllm-project/vllm-ascend.git && cd vllm-ascend && git switch releases/v0.30.0 && cd ..
git clone https://gitcode.com/Ascend/FSDPTurbo.git
git clone https://github.com/verl-project/verl.git

# check到指定commit
cd verl && git checkout 3c6d9b43b67c74ec343d77874cd8fa6e841523da && cd ..
cd FSDPTurbo && git checkout 1fa40ad350eb681ed413ca64bffedc166c986e0f && cd ..
cd vllm-ascend && git checkout cb629ea1925a280d57b41b48416a85097f6cdb6b && cd ..

# 应用Patch
cd verl && git am --keep ../verl-ascend-recipe/Kimi-K3/patch/verl.patch && cd ..
cd FSDPTurbo && git am --keep ../verl-ascend-recipe/Kimi-K3/patch/fsdpturbo.patch && cd ..
cd vllm-ascend && git am --keep ../verl-ascend-recipe/Kimi-K3/patch/vllm-ascend.patch && cd ..

# 准备多机脚本并修改ROOT、MODEL_PATH_DIR、DATASET_DIR后启动训练
cp verl-ascend-recipe/Kimi-K3/examples/ray_start_4nodes_a5.sh .
bash ray_start_4nodes_a5.sh
```

## 4. 可选: 异步训练功能修复

默认流程只应用 `Kimi-K3/patch/verl.patch`。若需使用异步（separate async）训练，需在应用 `verl.patch` 之后追加应用 `Kimi-K3/patch/verl-separate-async.patch`，该 patch 修复了以下问题：

- **权重同步**：为 FSDPTurbo（`fsdp_turbo`）补齐 CPU sharded 权重的保存与恢复路径，使异步模式下 Actor 与 Rollout 的权重同步可用。
- **Kimi 专家权重流式传输**：新增 `kimi_expert_stream.py`，按有界 tile 分块传输专家权重，避免一次性聚合整份 packed 参数带来的显存与内存峰值。
- **分片布局校验**：`fsdp2_sharded_save_to_cpu` / `fsdp2_sharded_load_from_cpu` 改为按参数各自的 DTensorSpec 校验，支持 FSDP 与 EP/eFSDP 混合布局。
- **HCCL 建链端口竞争**：预留监听 socket 并交给 TCPStore 复用，修复异步初始化阶段端口被抢占导致的建链失败。

```bash
# A3：在已应用 verl.patch 的 verl 目录中执行
git -C "$WORK/verl" -c user.name='A3 setup' -c user.email='a3-setup@localhost' am --keep "$WORK/verl-ascend-recipe/Kimi-K3/patch/verl-separate-async.patch"

# A5：在已应用 verl.patch 的 verl 目录中执行
cd verl && git am --keep ../verl-ascend-recipe/Kimi-K3/patch/verl-separate-async.patch && cd ..
```

## 5. 训练效果

以下展示 Kimi K3 16 专家裁剪模型在 Ascend A3 和 A5 上的 GRPO 训练结果。

### 5.1 Ascend A3：4 机、16 专家训练结果

| 配置项 | 配置说明 |
| --- | --- |
| 计算资源 | 4 机，每机 16 个 NPU，共 64 个 NPU |
| 模型 | Kimi K3 16 专家裁剪模型（`K3-top16-pruned_bf16_countbench_128_n4`） |
| 训练步数 | 200 steps|
| 批量与采样 | `TRAIN_BATCH_SIZE=16`，`ROLLOUT_N=4`，`PPO_MINI_BATCH_SIZE=16` |
| 训练并行 | 专家并行 `TURBO_EP_SIZE=16`，上下文并行 `TURBO_CP_SIZE=1` |
| Rollout 并行 | 张量并行 `ROLLOUT_TP=16`，数据并行 `ROLLOUT_DP=1` |
| 最大回答长度 | 2048 tokens |

![Kimi K3 A3训练结果](src/kimi_k3_200steps_a3.png)

### 5.2 Ascend A5：4 机、16 专家训练结果

| 配置项 | 配置说明 |
| --- | --- |
| 计算资源 | 4 机，每机 8 个 NPU，共 32 个 NPU |
| 模型 | Kimi K3 16 专家裁剪模型 |
| 训练步数 | 200 steps |
| 批量与采样 | `TRAIN_BATCH_SIZE=16`，`ROLLOUT_N=4`，`PPO_MINI_BATCH_SIZE=16` |
| 训练并行 | 专家并行 `TURBO_EP_SIZE=8`，上下文并行 `TURBO_CP_SIZE=1` |
| Rollout 并行 | 张量并行 `ROLLOUT_TP=8`，数据并行 `ROLLOUT_DP=1` |
| 最大回答长度 | 2048 tokens |

![Kimi K3 A5训练结果](src/kimi_k3_200steps_a5.png)

## 6. A5 四机 BF16 与 W4A8 对照

本节使用同步 GRPO。各仓库的 `kimi-k3/upstream` 指向第 1 节指定的原始提交，`kimi-k3/official-patched` 保留默认 Kimi 补丁，`kimi-k3/w4a8` 从该基线按功能逐个提交。verl 另有 `kimi-k3/official-patched-async` 保存第 4 节的可选补丁。vLLM 本体沿用固定提交 `ced6857a`。

| 仓库 | W4A8 分支包含的内容 |
| --- | --- |
| [FSDPTurbo](https://gitcode.com/kyle_zhangchi/FSDPTurbo) | 路由专家的 K 轴 FP4 量化、分片聚合、重计算与批次缓存 |
| [verl](https://github.com/kyle-zhangchi/verl/tree/kimi-k3/w4a8) | BF16 主权重加载、ModelSlim 专家导出、权重同步、训练配置与按步采样 |
| [vLLM-Ascend](https://github.com/kyle-zhangchi/vllm-ascend/tree/kimi-k3/w4a8) | 专家权重图回放修复、浮点子模块精度选择与推理 profiling |
| [recipe](https://github.com/kyle-zhangchi/verl-ascend-recipe/tree/kimi-k3/w4a8/Kimi-K3) | A5 四机入口、成对的 BF16/W4A8 配置和 checkpoint 校验 |

在空的工作目录中检出以下分支。框架分支已包含本指南的默认补丁。编译和安装沿用前文与硬件匹配的镜像及依赖。

```bash
export KIMI_RELEASE_ROOT=/workspace/kimi-k3
mkdir -p "$KIMI_RELEASE_ROOT"
cd "$KIMI_RELEASE_ROOT"
git clone -b kimi-k3/w4a8 https://github.com/kyle-zhangchi/verl-ascend-recipe.git
git clone -b kimi-k3/w4a8 https://github.com/kyle-zhangchi/verl.git
git clone -b kimi-k3/w4a8 https://gitcode.com/kyle_zhangchi/FSDPTurbo.git
git clone -b kimi-k3/w4a8 --recurse-submodules https://github.com/kyle-zhangchi/vllm-ascend.git
```

四个容器使用相同的 `KIMI_RELEASE_ROOT`、`MODEL_PATH`、`TRAIN_FILE` 和 `MASTER_ADDR`。源模型目录应包含 BF16 主权重，W4A8 还需要匹配的 `quant_model_description.json`。每个容器从同一源权重生成自己的模型视图，可用 `KIMI_MODEL_VIEW` 指定本地目标路径。A5 默认网卡为 `data0.172`，`MASTER_ADDR` 取主节点在该网卡上的地址。

- 常规训练入口为 `Kimi-K3/examples/ray_start_4nodes_a5.sh`。用 `KIMI_PRECISION=bf16` 或 `KIMI_PRECISION=w4a8` 选择模式，`VERL_TOTAL_TRAINING_STEPS` 控制步数。两组默认采用 1024 MiB 的 IPC 分桶。
- 成对测量入口为 `Kimi-K3/examples/run_profile_4nodes_a5.sh`。参数 `check bf16` 和 `check w4a8` 仅合成 Hydra 配置并输出可比配置的 SHA-256。默认检查点模式使用 `run <bf16|w4a8> <run-id>`，同一组四个节点使用同一 ID。
- 测量配置固定输入上限 1024、回答长度 2048、16 个 prompt、每个 prompt 采样 4 条。第 2、5 步采集训练与 rollout，第 10 步保存 32 份 actor 模型分片并结束。输出目录为 `${KIMI_PROFILE_ROOT:-$KIMI_RELEASE_ROOT/verl/logs/kimi_k3_profile_runs}/<run-id>/<precision>/`。自然 EOS 评测使用常规入口。

## 7. A5 三步正式测速和单步采样

同一个四机入口支持 `benchmark` 和 `benchmark-profile`。两种精度都用 1K 推 2K、rollout TP8 / DP1 / EP8、训练 eFSDP2、`BLNHC`、FlashComm1 和并发上限 64。Actor 与旧 logp 的每卡 token 上限为 4608，ref 为 3072。分桶为 4096 MiB，MLP 分块为 256 token。

使用第 6 节配置的模型、数据、训练地址和工作目录。先对两种精度做 CPU 配置检查，核对输出的 `common_sha256`。正式测速用 `benchmark` 运行 3 步，关闭 checkpoint 与采样，取第 2、3 步的均值。`benchmark-profile` 在相同训练参数下仅采第 2 步，关闭自动解析，rollout 取 rank 0 上的 30 个解码 token。

```bash
entry="$KIMI_RELEASE_ROOT/verl-ascend-recipe/Kimi-K3/examples/run_profile_4nodes_a5.sh"
bash "$entry" check bf16 a5-perf benchmark
bash "$entry" check w4a8 a5-perf benchmark
```

四台机器分别调用 `run <bf16|w4a8> <run-id> <benchmark|benchmark-profile>`。每组四台使用同一个 ID、精度和模式，BF16 和 W4A8 依次使用空闲的 Ray 环境。输出按 `<run-id>/<preset>/<precision>` 成对保存。默认根目录为 `$KIMI_RELEASE_ROOT/verl/logs/kimi_k3_perf_runs`，也可使用 `KIMI_PROFILE_ROOT`。`verified-results.json` 保存分阶段耗时、奖励、单卡吞吐、训推一致性和配置摘要。

常规 A5 入口中，`VERL_KIMI_ACTOR_MAX_TOKENS` 和 `VERL_KIMI_REF_MAX_TOKENS` 分别调整 actor 和 ref 分批。并行、并发及布局由 `ROLLOUT_TP`、`ROLLOUT_DP`、`TURBO_EFSDP_SIZE`、`VERL_VLLM_MAX_NUM_SEQS` 和 `VLLM_KV_CACHE_LAYOUT` 设置。评估 TP4 / DP2 时，vLLM-Ascend 分支包含按实际 TP 分片行数重建路由的修复。

独立消融保留了两个补丁。QKV 卷积合并以前置 KDA 缓存优化为基线，BF16 在 NPU 图捕获时遇到 AICPU 参数错误。E8M0 展开以 FSDPTurbo `c0b00324` 为基线，W4A8 对照为 221.03 和 221.43 秒/步。[QKV 消融](patch/performance-experiments/kda-qkv-fusion.patch) · [Scale 消融](patch/performance-experiments/w4a8-scale-layout.patch)
