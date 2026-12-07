服务接口与角色契约
====================

.. image:: ../../../../assets/architecture.png
   :alt: RUAInfer 系统架构
   :align: center

RUAInfer 在底层 GPU 推理网关（ ``ruainfer``）与任意上层智能体或机器人运行时（如 ``RPent`` 或独立 Python 客户端）之间定义了清晰的服务边界。

1. 六大纯角色分类（ ``ModelRole`` ）
--------------------------------------

.. list-table::
   :header-rows: 1

   * - 角色
     - 协议类型
     - 用途
     - 类别
   * - ``planner``
     - ``openai_http``
     - 多模态代码/动作规划 LLM/VLM
     - 内置
   * - ``observer``
     - ``openai_http``
     - 高频异步环境监测与验证 VLM
     - 内置
   * - ``grounder``
     - ``role_rpc``
     - 视觉像素/表面定位（ ``ground``、``verify`` ）
     - 内置
   * - ``segmenter``
     - ``role_rpc``
     - 多帧语义感知与目标分割（ ``perceive``、``segment`` ）
     - 内置
   * - ``am_actor``
     - ``role_rpc``
     - 动作模型 / VLA 策略推理（ ``act``、``reset`` ）
     - 预留
   * - ``custom``
     - ``role_rpc``
     - 自定义推理服务能力扩展（ ``invoke`` ）
     - 预留

.. note::

   旧的模型特定命名空间（ ``molmo.*``、``fast_perception.*``、``sam3.*`` ）不属于当前角色服务接口，协议层禁止使用。

2. 服务发现（ ``GET /v1/ruainfer/manifest`` ）
------------------------------------------------

RUAInfer 网关提供 ``GET /v1/ruainfer/manifest``，返回 ``StackManifest`` JSON：

.. code-block:: json

   {
     "protocol_version": "1.0",
     "stack": "lento",
     "hardware": "b300",
     "roles": {
       "planner": {
         "url": "http://127.0.0.1:33710/v1",
         "protocol": "openai_http",
         "model_id": "Qwen3.8-27B-r32-NVFP4",
         "capabilities": ["chat_completions", "tool_calling", "vision", "kv_eviction"]
       },
       "grounder": {
         "url": "http://127.0.0.1:28320",
         "protocol": "role_rpc",
         "model_id": "Molmo2-8B-NVFP4",
         "capabilities": ["ground", "ground_surface", "verify", "point_xy"]
       }
     }
   }

3. 多模态对话 / 生成协议角色（ ``planner`` 、 ``observer`` ）
------------------------------------------------------------------------

- 标准化多模态 HTTP 端点（以 OpenAI 兼容 REST 接口为例，亦可扩展其他协议）： ``POST /v1/chat/completions``、``POST /v1/completions``、``GET /v1/models``、``GET /health`` 。
- 可选会话级观测缓冲与控制面端点：

  - ``POST /v1/ruainfer/evict`` 与 ``POST /v1/ruainfer/sessions/{session_id}/evict`` （轮末/会话末 KV 与观测缓存释放）
  - ``POST /v1/ruainfer/observations`` 与 ``GET /v1/ruainfer/observations/{session_id}/window`` （统一媒体解码与跨角色 ``ruainfer://frame/<id>`` 环形滑窗）
  - ``POST /v1/ruainfer/sessions/{session_id}/abort`` （主动请求中断与 ``supersede_group`` HTTP ``409`` 陈旧观测丢弃）

4. 角色 RPC 端点（ ``grounder.*``、``segmenter.*``、``am_actor.*``、``custom.*`` ）
-------------------------------------------------------------------------------------------

底层传输与双编解码实现在 ``ruainfer/utils/rpc/`` （ ``codec.py`` 与 ``rpc.py``），数据结构位于 ``ruainfer/protocol/schemas.py`` ：

- 端点： ``GET /health`` 与 ``POST /rpc`` （兼容 ``POST /`` ）。
- 通信信封：请求 ``{"method": "<role>.<op>", "kwargs": {...}}``-> 响应 ``{"result": ...}`` 或 ``{"error": {"code": "...", "message": "..."}}`` 。
- **双编解码协商** ：

  - ``application/json`` ：兼容任意普通 HTTP 服务的通用格式。
  - ``application/vnd.ruainfer.msgpack.v1``：二进制 MessagePack 编码，通过哨兵字典无损传递 NumPy 数组（ ``{"__ndarray__": true, ...}``），并在同机场景下支持 ``/dev/shm`` 共享内存零拷贝句柄（ ``{"__shm__": true, ...}`` ）。

- **统一像素坐标系** ：

  - ``point_xy = [x, y]`` （即 ``[col, row]`` ）
  - ``box_xyxy = [x1, y1, x2, y2]``

标准 RPC 方法一览
~~~~~~~~~~~~~~~~~~~

- ``grounder``：``grounder.describe``、``grounder.ground(image, query, mode="point")``、``grounder.verify(image, query, point_xy)``
- ``segmenter``：``segmenter.describe``、``segmenter.perceive(observation_id, frames)``、``segmenter.segment(image, text_prompt=None, point_xy=None, box_xyxy=None, min_score=0.2)``
- ``am_actor``：``am_actor.describe``、``am_actor.act(observation, instruction="", session_id=None)``、``am_actor.reset(session_id=None)``
- ``custom``：``custom.describe``、``custom.invoke(action, payload=None)``
