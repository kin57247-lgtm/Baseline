# 复核与重现

本次使用 Tiabet/TH-RAG 提交 6543fc2a8f5aadecd3032352d7d31dcd5791ec73。code/qa.diff 为已跟踪文件补丁。code/ 中同时提供实际使用的适配文件及提示快照，code/construction/ 保留构图阶段副本。以原提交为底，在独立副本应用 qa.diff，复制 code/ 顶层相关 Python、CMD、requirements-complextr329.lock 及 generate、index、prompt 的适配文件，保持原始字节和相对路径。将 construction/recover_ectqa_edges.py 放在项目根目录。environment.lock 为实际依赖清单。未随包分发模型权重、凭据或其他数据集的完整输入。

输入依赖包括仓库同级的 baseline_handoff_3057212701c8 及旧目录 Temporal583_ComplexTR329_基线补实验交接_20261207 中的 baseline_config.json。旧配置快照见 construction/reference_baseline_config.json，仅复用与新包一致的接口和向量配置。BGE-M3 的本地 revision 由 index/bge_m3.py 指定。启动器原 Python 路径为 D:\Software\Anaconda\envs\jxc-rag\python.exe。若环境不同，直接调用同名 Python 入口；修改脚本会改变冻结摘要。

以下为历史记录，重新在线调用会产生费用，核验 ZIP 和离线复算均无需执行。补建入口只适用于其原始检查点。首次构图遇到的 13 个异常和问答首次运行的 178 个失败不可通过新调用保证复现。恢复脚本绑定原运行名及输入摘要，不能套用到新一批次。

```powershell
.\run_ectqa_build.cmd --run --workers 2
python -B recover_ectqa_edges.py --apply
.\run_ectqa_build.cmd --run --workers 2 --terra-on-refusal
.\run_ectqa_qa.cmd --run --workers 2
.\run_ectqa_retry502.cmd --run --workers 2
```

模型调用通过单独提供的本地配置读取。服务端模型版本和随机性可能影响输出。原始运行 settings、提示、请求哈希、正文、回执、模型返回标识和时间戳用于追溯。以最终 results.jsonl 为唯一评分输入，拒答保留原话。
