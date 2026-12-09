RUAInfer 简介
===============

**RUAInfer** 是面向多智能体 **Robot-Use-Agent (RUA)** 系统（如 `RPent <https://github.com/RLinf/RPent>`_ ）的推理基础设施。

核心设计目标
--------------

1. **与上层框架严格解耦** ： ``ruainfer/`` 目录内绝不导入 ``rpent`` 或 ``robots`` 。上层规划器、异步观测循环与机器人控制器通过标准化的多模态与角色推理协议（如 OpenAI 兼容 HTTP、二进制角色 RPC 与 ``/dev/shm`` 共享内存传输等）接入，使 RUAInfer 能够独立部署、升级与评测。
2. **纯角色抽象（ ``ModelRole`` ）** ：

   - **内置角色** ： ``planner``、``observer``、``grounder``、``segmenter``
   - **预留扩展角色** ： ``am_actor`` （动作模型 / VLA）与 ``custom``
   - 协议层严格使用角色命名空间（ ``grounder.*``、``segmenter.*``、``am_actor.*``、``custom.*`` ），绝不暴露具体模型名称。

3. **双编解码高速传输与统一像素坐标** ：

   - 传输与共享内存编解码收口于 ``ruainfer/utils/rpc/``，支持通用 ``application/json`` 与二进制 ``application/vnd.ruainfer.msgpack.v1`` 自动协商，并在同机部署下支持 ``/dev/shm`` 零拷贝传输 NumPy 张量。
   - 全栈统一像素坐标系： ``point_xy = [x, y]`` （即 ``[col, row]``）与 ``box_xyxy = [x1, y1, x2, y2]`` 。

4. **多引擎与分硬件算子加速** ：

   - 支持多推理引擎插拔： ``vllm`` （默认数据中心引擎）、``sglang`` （插件槽位）、``strata9`` （端侧推理引擎）与 ``pytorch`` （直接推理）。
   - 为 **A800（SM80 BF16） **、**H100（SM90 BF16/FP8 + Hopper CUDA 算子） ** 与**B300（集成上游 PEAR SM103a Persistent Megakernel + Four-Six NVFP4 + DFlash2）** 提供开箱即用配置，并为**RTX 4090** 与 ** 国产加速卡 ** 预留配置模板（ ``TBD`` ）。
   - 通用 CUDA MPS 管理器（ ``ruainfer/orchestrator/mps.py`` ）支持按端点 YAML 配置开关，并在 B300 单卡上默认开启。

RUA 专属推理基建能力与演进路线
------------------------------

.. list-table::
   :header-rows: 1

   * - 能力模块
     - 当前状态
     - 说明
   * - 纯角色抽象（ ``ModelRole`` ）
     - **已实现**
     - ``planner`` 、 ``observer`` 、 ``grounder`` 、 ``segmenter`` 、 ``am_actor`` 、 ``custom``
   * - 入口媒体流管道（ ``ruainfer/media/`` ）
     - **已实现**
     - 同机 ``/dev/shm`` 零拷贝与服务端统一解码/缩放/压缩及 SHA-256 去重缓存
   * - 会话观测环形缓冲（ ``ruainfer/session/`` ）
     - **已实现**
     - 跨角色共享 ``ruainfer://frame/<id>`` 与 Observer/VLA 时序滑窗供给
   * - 请求中断与陈旧丢弃（ ``supersede_group`` ）
     - **已实现**
     - 会话级 abort 控制面与入口 HTTP ``409`` 陈旧帧拦截及在途请求主动取消
   * - Episode 级 KV Cache 驱逐
     - **已实现**
     - 支持轮末与会话末 KV 清理（ ``/v1/ruainfer/evict`` 、 ``/sessions/{id}/evict`` ）
   * - 多引擎支持与硬件算子 / CUDA MPS
     - **已实现**
     - ``vllm`` 、 ``sglang`` 、 ``strata9`` 、 ``pytorch`` ；SM80/SM90/SM103a 优化（未测项标 ``TBD`` ）
   * - SLO 感知多智能体优先级与抢占调度
     - **规划中**
     - 按 ``am_actor > observer > grounder > planner`` 优先级动态抢占算力槽位
   * - 端云协同分层路由（ ``vLLM/SGLang`` × ``Strata9`` ）
     - **规划中**
     - 端侧与机房节点间自适应分流及断网降级
   * - 物理闭环确定性全链路遥测回放
     - **规划中**
     - 基于 ``episode_id`` / ``observation_id`` 的可复现推理回放与回归评测

致谢与参考项目
--------------

RUAInfer 明确区分上游开源组件与自身工程贡献：其中 ``ruainfer/engines/kernels/sm103_blackwell/`` 与 ``ruainfer/engines/kernels/sm120_rtx/`` 直接集成并适配自 **PEAR**（`mit-han-lab/pear <https://github.com/mit-han-lab/pear>`_，Apache-2.0，提供 Blackwell SM103a/SM120 Persistent Megakernel）、 **RPent** 、 **vLLM** 、 **SGLang** 、 **Strata9** （端侧推理引擎目标）、 **DFlash / DFlash2** 、 **Four-Six** 、 **FlashInfer** 以及上游基座与感知模型（ **Qwen3.8** 、 **Molmo 2** 、 **FastSAM** 、 **SigLIP 2** 与 **SAM 3** ）。完整归属说明请见仓库根目录 ``NOTICE`` 与 ``CITATION.cff`` 。
