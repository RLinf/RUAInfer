配置、插件、引擎与 CUDA MPS
=============================

严格 v3 配置与纯 YAML 预设
----------------------------

RUAInfer v3 基于 **Role / Endpoint / Process / Binding** 四概念严格配置模型（ ``ruainfer/config/`` ）编排多端点推理服务：

- ``configs/lento/`` （ ``b300_1gpu.yaml``、``h100_8gpu.yaml``、``a800_8gpu.yaml`` ）：纯 YAML 拓扑配方，声明 ``planner`` / ``observer`` （共享或独立端点）、``grounder`` （Molmo2-8B）与 ``segmenter`` （FastSAM-x + SigLIP2 或 SAM3）绑定。
- ``configs/rua_r1/`` （ ``h100_8gpu_sglang_dflash2.yaml`` ）：独立的 RUA-R1 SGLang ``0.5.22`` + ``DFlash2`` （ ``TP=8`` ）H100 预设，将 ``planner`` / ``observer`` 绑定至启用 ``fa3``、``extra_buffer_lazy`` Radix 缓存与 NCCL NVLS 的 ``Qwen3.8-27B`` 端点。
- ``ruainfer/config/`` ：开启 ``extra="forbid"`` 的 Pydantic v2 校验模型（ ``RUAInferConfig``、``EndpointConfig``、``RoleBinding`` ）与纯函数确定性规划器 ``build_deployment_plan()`` 。
- ``ruainfer/plugins/`` ：显式按需启用的优化插件（ ``blackwell_megakernel``、``hopper_fused``、``molmo_point_ngram`` ），提供启动前自检与 CLI/环境变量注入。

端点运行时与模型适配器
------------------------

- **端点运行时（ ``ruainfer/endpoint/`` 与 ``ruainfer/engines/`` ）** ：

  - 原生 OpenAI 服务端点（ ``backend: vllm | sglang`` ），以独立进程组（ ``start_new_session=True`` ）托管。
  - 角色工作进程（ ``backend: role_worker``，``ruainfer/endpoint/role_worker.py`` ），基于 ``vllm`` 或 ``pytorch`` 运行带类型 RPC 网关与 ``ModelAdapter`` 。
- **模型适配器（ ``ruainfer/models/`` ）** ：``qwen_vlm.py``、``molmo/``、``perception_common.py``、``fast_perception.py``、``sam3.py`` 与 ``_template.py`` 。

编排器与通用 CUDA MPS
-----------------------

``ruainfer/orchestrator/`` 负责多进程生命周期与同卡混部调度：

- ``launcher.py`` ：根据 ``DeploymentPlan`` 拉起端点进程组、持久化运行态文件，并暴露 ``GET /v1/ruainfer/manifest`` 与 ``POST /v1/admin/shutdown`` 。
- ``supervisor.py`` ：统一设置短路径 ``TMPDIR``/``VLLM_RPC_BASE_PATH`` （规避 108 字节 Unix Socket 上限）、父进程看门狗及 ``os.killpg`` 整组退出。
- ``mps.py`` ： **全 NVIDIA GPU 通用 CUDA MPS 管理器** ，按端点配置 ``mps.enabled`` 与 ``mps.active_thread_percentage`` 。
- ``metrics.py`` ：分角色延迟、Token 与显存遥测（经 ``GET /v1/ruainfer/metrics`` 暴露）。
