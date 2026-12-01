# HyperGraphRAG Temporal583 305篇/381固定窗口 V3构建

配置：Temporal583-GoldDocUnion305-v3。依据/data/user/hd53286/jx/最新要求五件套。

正式构建命令：

    sbatch /data/user/hd53286/jx/HyperGraphRAG/scripts/run_hypergraphrag_temporal583_v3_build.sbatch

此入口执行构图、三类原生向量索引、范围核验、新进程GPU重新加载及独立共享图发布；不执行583题问答。
不调用框架的ainsert/splitter，直接将381个固定窗口以清单原chunk_id传入官方extract_entities。
保留原生实体、超边、多元事实解析、全局合并、实体摘要和来源回取映射。

输入在datasets/temporal583/v3：corpus_305.jsonl、windows_381.jsonl、questions_583.jsonl。
prepare阶段独立调用scope_guard.py，并与已存在的输入逐字节比对；构图进程禁止读取问题、Gold及原始题库。
构图仅加载305篇公共正文元数据和381窗口，保留原文、标题、媒体、URL、发布时间及Unicode半开坐标。

缓存审计：preparation/hypergraphrag/temporal583_v3/cache/cache_audit.json。
31个旧窗口具备相同文章、坐标及正文SHA256；其Flash抽取完整HTTP body、模型、端点、模板、
原生解析依赖与成功回执均通过核验。旧来源ID明确投影到V3固定窗口ID，再重新解析。
31份原文向量校验模型/池化/环境依赖，并在实际GPU上逐份重编码比对；通过后复用旧FP32向量。
其余350窗口重新抽取和编码。609篇全局图、实体描述、全局摘要及实体/超边向量不直接复用。
原始缓存用量和费用单独归档；缓存回放不计新增物理发送。

运行参数：Flash BUILD、thinking enabled、reasoning low、max_tokens65536；自动重试0，无GPT补建回退。
HTTP并发1；每次启动间隔至少3秒，429后下一请求至少等60秒；失败位置不自动重试。
401/403停止后续实际派发。实体摘要目标500、gleaning0、cosine阈值0.2。
BGE固定版本dense/CLS/FP32/L2/cosine；因固定窗口最长3500 BGE tokens，GPU batch4，禁止静默截断。

每次运行目录及日志均包含方法、数据集、V3、北京时间和作业号：

    output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Build_YYYYMMDD_HHMMSS_jobID/
      logs/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Build_时间_jobID.out / .err
      resolved_config.json
      cache_audit/cache_audit.json
      build_source_windows.jsonl
      scope_build_receipt.json
      raw_vector_reuse_receipt.json
      chunk_states/
      runtime/llm/requests/
      build_request_accounting.json
      build_timings.json
      index_source_windows.jsonl
      scope_index_receipt.json
      storage_reload.json
      build_manifest.json
      job_result.json
      index/

构图前从实际传入原生方法的chunks导出build_source_windows.jsonl；保存后从原生KV索引再次导出
index_source_windows.jsonl。两次均通过官方scope_guard.py verify-index，记录305篇/381窗口及哈希。
新进程GPU加载GraphML、JSON、NanoVectorDB并执行余弦检索，校验计数、有限向量与L2归一化。
只有381块全部成功、两次范围PASS且GPU重新加载PASS才发布到：

    output/HyperGraphRAG_Temporal583_GoldDocUnion305_V3_Graph/
      current -> versions/具体版本
      index -> current/index
      build_manifest.json -> current/build_manifest.json

旧609共享图及旧问答结果保留。V3 QA入口及新版评分适配属于后续工作；原full脚本仍指向旧图。
不把原始381窗口范围PASS冒充图语义质量或全部抽取成功；最终状态以job_result和build_manifest为准。

中断后可继续尚未发送的位置：

    sbatch /data/user/hd53286/jx/HyperGraphRAG/scripts/run_hypergraphrag_temporal583_v3_build.sbatch \
      --resume /原V3构建运行目录绝对路径

恢复保留成功/失败/未知请求记录，已失败或未知位置不再次调用。已经发布INCOMPLETE的构建不自动补建，
须另行声明恢复方案。输入、代码和配置改变时使用新运行目录。
