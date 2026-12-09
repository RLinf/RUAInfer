推理栈、引擎与 CUDA MPS
=========================

可插拔 ``RUAStack`` 架构
--------------------------

RUAInfer 通过 ``RUAStack`` （ ``ruainfer/stacks/`` ）编排多模型推理服务：

- ``lento`` （ ``ruainfer/stacks/lento.py``，配置文件位于 ``configs/stacks/lento/``）：首个生产级 ``RUAStack``，串联 ``planner`` （Qwen3.8-27B）、``observer`` （Qwen3.8-27B，可共享或独立端点）、``grounder`` （Molmo2-8B）与 ``segmenter`` （默认 FastSAM-x + SigLIP2，或 SAM3）。
- ``_template`` （ ``ruainfer/stacks/_template.py``，``configs/stacks/_template/stack.yaml``）：供未来新型 RUA 框架接入的起始模板，展示 ``am_actor`` 与 ``custom`` 角色配置。

模型适配器与推理后端
----------------------

- **模型适配器（ ``ruainfer/models/``）** ：包含 ``qwen_vlm.py``、``molmo/``、``perception_common.py``、``fast_perception.py``、``sam3.py`` 与 ``_template.py``，负责将纯角色请求（ ``[x, y]``、``[x1, y1, x2, y2]`` ）映射到底层模型接口。
- **推理后端（ ``ruainfer/engines/`` ）** ：

  - ``vllm`` （ ``ruainfer/engines/vllm/``）：A800、H100 与 B300 的默认生产引擎，支持 DFlash2、MTP1/3/5、``point_ngram``、``AsyncLLM``、``runner="pooling"`` 与 CUDA Graph 钩子。
  - ``sglang`` （ ``ruainfer/engines/sglang/``）：实现 ``EngineBackend`` 接口的可插拔槽位（对比评测为 ``TBD`` ）。
  - ``strata9`` ：面向机器人本地端侧部署的端侧推理引擎接入位。
  - ``pytorch`` （ ``ruainfer/engines/pytorch/`` ）：面向独立/自定义模型的 PyTorch 直接推理后端。

编排器与通用 CUDA MPS
-----------------------

``ruainfer/orchestrator/`` 负责多进程生命周期与同卡混部调度：

- ``launcher.py``：加载硬件与栈配置、拉起各角色服务，并暴露 ``GET /v1/ruainfer/manifest`` 。
- ``supervisor.py``：统一设置短路径 ``TMPDIR``/``VLLM_RPC_BASE_PATH`` （规避 108 字节 Unix Socket 上限）、父进程看门狗及优雅退出。
- ``mps.py``： **全 NVIDIA GPU 通用 CUDA MPS 管理器** （支持 A800、H100、B300、RTX 4090 等），由 ``hardware.mps.enabled`` 与各模型 ``mps_thread_percentage`` 控制；B300 单卡默认开启，8 卡 A800/H100 默认关闭。
- **``eviction.py`` 与 ``metrics.py``** ：轮末 KV 缓存驱逐中继与分角色延迟/显存遥测。
