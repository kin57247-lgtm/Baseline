# 复现说明

直接核验历史产物请用上一级目录的 check_delivery.py。代码快照对应上游 https://github.com/LHRLAB/HyperGraphRAG 的 d587cdf8c3fe2be7719557f845324cb3a321f5e2。native.patch 仅用于干净的上游提交，当前快照已包含改动。适配脚本为新增文件，版本逐项见 adapter_hashes.json。history/ 仅保留中断版本以供审计。

重新实验需独立目录、Python 3.11.14、匹配 CUDA 的 PyTorch 和 requirements.lock 所列环境。将本目录内容放入 HyperGraphRAG 工程根目录。其同级应放置原交接包 baseline_handoff_3057212701c8、本地 models/BAAI/bge-m3/5617a9f61b028005a4858fdac845db406aefb181 及自行配置的 .env。提供 GRAPH_BUILD_API_URL、GRAPH_BUILD_API_KEY、ANSWER_API_URL、ANSWER_API_KEY，端点取 effective_parameters.json。BGE 权重和凭据均未打包。

以下为历史主流程命令，构图和问答会发送文本并产生费用。离线工序只包括数据准备及校验。

\`\`\`powershell
python -B -X utf8 ect_data.py
python -B -X utf8 ect_build.py
python -B -X utf8 ect_query.py
\`\`\`

历史运行在构图后执行过 \`python -B -X utf8 ect_repair66.py --run\`，问答后执行过 \`python -B -X utf8 ect_retry13_merge.py --run\`。两个补跑脚本绑定原始目录、失败名单和检查点，仅供追溯，不能直接套用到新运行。重现实际合并顺序见 provenance/build_windows.jsonl。远端推理没有设置随机种子，不保证重新请求得到相同文本。新的实验应按新失败清单和授权单独处理。原生提示及少样本示例见 prompts.json，实际消息见对应回执文件的 body.messages。
