"""TimeQA-Hard DyG, 2026-12-29. Default: local checks only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

import build_index as b
import qa_temporal583 as qa

TASK = "timeqa__NuggetIndex"
DS = b.TIMEQA


def verify(results=None):
    pack = b.package(DS)
    manifest = json.loads((pack/"manifest.json").read_bytes())
    script = pack/"verify.py"
    b.require(b.sha(script.read_bytes()) == manifest["verify.py"], "验包脚本不匹配")
    args = [TASK, str(results)] if results else []
    subprocess.run([sys.executable, "-B", "-X", "utf8", str(script), *args], check=True)


def check(retries=0):
    verify()
    windows, cfg = b.inputs(DS)
    pack = b.package(DS)
    common = json.loads((pack/"config.json").read_bytes())["common"]
    cfg["common_limits"] = common
    b.require(cfg["task_id"] == TASK and common["automatic_retries"] == 0
              and cfg["method"]["top_k"] == 20 and cfg["method"]["view"] == "active_contested"
              and qa.tiktoken.__version__ == common["tiktoken_version"], "协议或环境不符")
    enc = qa.tiktoken.get_encoding(common["tokenizer"])
    qs = [json.loads(line) for line in (pack/"data"/DS/"queries.jsonl").read_bytes().splitlines()]
    counts = Counter(qa.timeqa_route(q["question"])["granularity"] for q in qs)
    print("时间路由", dict(counts), "题号",len(qs),"题面",len({q["question"] for q in qs}))
    role = cfg["roles"]["build"]
    extractor = b.Extractor(b.LLMConfig(provider="openai_compat", model=role["model"]), client=b.Replay())
    sample = max(windows, key=lambda w: len(w["text"]))
    body = b.request("build", role, extractor._build_messages(sample["text"], ""))["body"]
    b.require(body["temperature"] == 0 and body["max_tokens"] == 65536 and
              body["thinking"]["type"] == "enabled", "构图参数不符")
    row = dict(question=max(qs, key=lambda q:len(q["question"]))["question"],ranked=[],delivered=[])
    trace = {}
    request = qa.prepare(row, trace, None, {}, {}, {}, cfg, enc)["body"]
    b.require(request["max_completion_tokens"] == 65536 and not
              set(request).intersection(("temperature","thinking","top_p","max_tokens"))
              and row["answer_context"] == "[]", "问答参数不符")
    print("离线样例代理 tokens", "构图",len(enc.encode(b.encode(body), disallowed_special=()))+32,
          "零命中问答",trace["request_tokens"], f"自动重试 {retries}，{body['model']} / {request['model']}。未发模型请求。")


def sealed(build_id):
    root = b.OUT/TASK
    if build_id:
        return build_id
    runs = sorted(root.glob("NuggetIndex_TimeQA-Hard_build_full_*"))
    b.require(bool(runs), "没有 TimeQA 构图，请先执行 build")
    return runs[-1].name


def has_sealed_index():
    runs = sorted((b.OUT/TASK).glob("NuggetIndex_TimeQA-Hard_build_full_*"))
    if not runs or not (runs[-1]/"checksums.sha256").is_file():
        return False
    report = json.loads((runs[-1]/"run.json").read_bytes())
    return report["manifest_sha256"] == b.sha((b.package(DS)/"manifest.json").read_bytes()) and report["status"] in ("COMPLETE","COMPLETE_WITH_FAILURES") and not (
        report["failed"] or report["unprocessed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="check", choices=["check","build","qa","all","verify"])
    parser.add_argument("--run", action="store_true", help="授权后才使用，发起付费请求")
    parser.add_argument("--build-id", help="qa 阶段指定已封存的构图目录名")
    parser.add_argument("--results", type=Path, help="verify 阶段指定 results.jsonl")
    parser.add_argument("--retries", type=int, choices=[0,10], default=0)
    manual = parser.add_mutually_exclusive_group()
    manual.add_argument("--retry-failed", action="store_true", help="已核账并获准补发失败请求")
    manual.add_argument("--terra-chunk", action="append", help="已核账并获准补建的拒绝窗口 ID，可重复指定")
    args = parser.parse_args()
    if args.retry_failed and args.stage not in ("build","qa"):
        parser.error("补跑请指定 build 或 qa")
    if args.terra_chunk and (args.stage != "build" or args.retries):
        parser.error("Terra 仅限 build 且只补发一次")
    if args.retries:
        print("注意：启用 10 次自动重试，偏离交接包零重试规范，可能增加费用。")
    if args.retry_failed or args.terra_chunk:
        root = b.OUT/TASK
        runs = sorted(root.glob(f"NuggetIndex_TimeQA-Hard_{args.stage}_full_*"))
        b.require(bool(runs), "没有可核对的历史运行")
        prior = runs[-1]
        report = json.loads((prior/"run.json").read_bytes())
        failures = json.loads((prior/f"{prior.name}_failures.json").read_bytes())
        b.require(report["manifest_sha256"] == b.sha((b.package(DS)/"manifest.json").read_bytes())
                  and report["unprocessed"] == 0 and failures, "请先完成普通续跑并核对失败清单")
        if args.stage == "qa":
            b.require(report["build_run"] == sealed(args.build_id), "补跑索引不匹配")
        if args.terra_chunk:
            eligible = {f["source_id"] for f in failures if f["status"] == "REFUSED"
                        and len(f["ledger"]) == 1}
            b.require(len(set(args.terra_chunk)) == len(args.terra_chunk)
                      and set(args.terra_chunk) <= eligible, "窗口重复或无对应的未补建拒绝记录")
        print("核对运行",prior.name,"失败数",len(failures),args.terra_chunk or "仅补发可恢复失败")
        if not args.run:
            return
    if args.build_id and args.stage != "qa":
        parser.error("--build-id 只适用于 qa")
    if args.stage == "verify":
        if not args.results:
            parser.error("verify 需要 --results")
        return verify(args.results)
    if args.stage == "check" or (args.stage=="all" and not args.run):
        return check(args.retries)
    build_id = args.build_id
    if args.stage == "all":
        check(args.retries)
        b.timeqa_key("online")
    if args.stage in ("build","all") and args.run and has_sealed_index():
        print("保留已封存的索引", sealed(None))
        if args.stage == "build":
            return
    elif args.stage in ("build","all"):
        # Build runs in a separate process from the verifier and never reads queries.
        if args.stage == "all":
            subprocess.run([sys.executable,"-B","-X","utf8",__file__,"build","--run","--retries",str(args.retries)],check=True)
        else:
            options = ["--retries", str(args.retries)]
            if args.terra_chunk:
                for chunk in args.terra_chunk:
                    options += ["--terra-chunk", chunk]
            elif args.retry_failed:
                options.append("--retry-failed")
            if args.run:
                b.timeqa_key("online" if args.terra_chunk else "build")
                options.append("--run")
            result = b.main(DS, argv=options)
            if result and result["failed"]:
                raise SystemExit("仍有失败窗口，请先核账。未启动 QA。")
            return
    if args.stage == "qa":
        verify()
    report = qa.run_dataset(DS,args.run,args.retries,sealed(build_id),args.retry_failed)
    if report:
        verify(b.OUT/TASK/report["run_id"]/"results.jsonl")


if __name__ == "__main__":
    main()
