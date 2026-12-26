import hashlib
import importlib
from importlib.metadata import version

from .common import ROOT, REPO, BASE, INPUT, EMBED, read, save, sha, require, validate_source, verify_upstream
from .fixed_windows import register_standard
from .transport import C, Chat, digest

SPEC = BASE["methods"]["GraphRAG-L"]
LEVEL = 2
PROMPTS = {
    "extract_graph": ("index.extract_graph","GRAPH_EXTRACTION_PROMPT"),
    "summarize": ("index.summarize_descriptions","SUMMARIZE_PROMPT"),
    "create_community_report": ("index.community_report","COMMUNITY_REPORT_PROMPT"),
    "answer": ("query.local_search_system_prompt","LOCAL_SEARCH_SYSTEM_PROMPT")
}


def register(gateway):
    from graphrag.language_model.factory import ModelFactory
    from .bge_m3 import LocalBGE
    model = []
    def local(**kw):
        if not model:
            model.append(getattr(gateway,"encoder",None) or LocalBGE(**kw))
        return model[0]
    ModelFactory.register_chat("ect_chat", lambda **kw: Chat(gateway, **kw))
    ModelFactory.register_embedding("ect_bge_m3", local)


def config(path, role):
    from graphrag.config.create_graphrag_config import create_graphrag_config
    from graphrag.config.embeddings import default_embeddings
    model = dict(api_key="unused-by-adapter", encoding_model="o200k_base",
                 max_retries=1, retry_strategy="none", concurrent_requests=1)
    s = SPEC
    fields = ("text_unit_prop","community_prop","top_k_entities","top_k_relationships","max_context_tokens")
    ls = {k:s[k] for k in fields}
    return create_graphrag_config(dict(
        models=dict(default_chat_model=dict(type="ect_chat", **model, model=C["model_roles"][role]["model"]),
                    default_embedding_model=dict(type="ect_bge_m3", **model, model=EMBED["repo_id"])),
        input=dict(storage=dict(type="file",base_dir=str(INPUT))),
        snapshots=dict(raw_graph=True), workflows=register_standard(), extract_graph=dict(max_gleanings=s["max_gleanings"]),
        extract_claims=dict(enabled=False),
        cluster_graph=dict(seed=s["leiden_seed"],use_lcc=True,max_cluster_size=10),
        local_search=dict(**ls,conversation_history_max_turns=0),
        chunks=dict(size=3000,overlap=300,encoding_model="o200k_base"),
        embed_text=dict(batch_size=1, batch_max_tokens=8192),
        vector_store=dict(default_vector_store=dict(type="lancedb",db_uri=str(path/"db"),
                          embeddings_schema={n:dict(vector_size=1024) for n in default_embeddings})),
        output=dict(type="file",base_dir="graph")
    ), root_dir=str(path))


def prepare(path, mock, build_max_attempts=10, file_prefix=None):
    path.mkdir(exist_ok=True, parents=True)
    verify_upstream()
    require(version("graphrag")==SPEC["version"],"GraphRAG version mismatch")
    for package,ver in EMBED["reference_encoding_environment"].items():
        if package != "batch_size":
            require(version(package)==ver, package)
    require(version("tiktoken")==C["tiktoken_version"],"tiktoken")
    sources = {n:validate_source(INPUT/n) for n in ("documents.jsonl","windows.jsonl")}
    manifest = []
    for role, (name, const) in PROMPTS.items():
        module = importlib.import_module("graphrag.prompts."+name)
        prompt = getattr(module, const)
        file = "graphrag/prompts/"+name.replace(".","/")+".py"
        if mock:
            (ROOT/"prompts"/(role+".txt")).write_text(prompt, encoding="utf8", newline="")
        manifest.append(dict(role=role,official_template_path=file,official_commit=SPEC["commit"],
            template_sha256=hashlib.sha256(prompt.encode()).hexdigest(), source_sha256=sha(REPO/file),
            native_response_type=SPEC["response_type"] if role=="answer" else None,
            expanded_system_and_user_messages_reference="requests/*{id}.json#body.messages",
            allowed_adapter_diff="none"))
    register(None)
    cfg = {r:config(path,r).model_dump(mode="json") for r in ["build","online"]}
    code = {p.name:sha(p) for p in (ROOT/"adapters").glob("*.py")
            if p.stem != "fixture"}
    code["build_graph.py"] = sha(ROOT/"scripts"/"build_graph.py")
    require(1 <= build_max_attempts <= 20, "Build attempt limit must be in [1,20]")
    spec = dict(task_id="ect__GraphRAG-L", mock=mock, method=SPEC, community_level=LEVEL, common=C, sources=sources,
                prompt_hash=digest(manifest), code=code, graph_config=cfg,
                build_max_attempts=build_max_attempts, online_max_attempts=1,
                http_transport_retries=0, retry_protocol_change=True,
                vector_search="LanceDB exact cosine", bge_batch_size=1,
                note=f"Build uses up to {build_max_attempts} total explicit HTTP attempts per logical item in this run. Exhausted items receive empty native output, are recorded and processing continues. Original handoff required zero automatic retries; this is a user-directed protocol change. GraphRAG validates max_retries >= 1, while its HTTP SDK retry middleware is bypassed. Original general knowledge clause retained.")
    def normalize(x):
        if isinstance(x,str):
            return x.replace(str(path),"{RUN_DIR}")
        if isinstance(x,list):
            return [normalize(v) for v in x]
        if isinstance(x,dict):
            return {k:normalize(v) for k,v in x.items()}
        return x
    semantic_cfg = normalize(cfg)
    for model_cfg in semantic_cfg.values():
        model_cfg.pop("root_dir", None)
        model_cfg.get("input", {}).get("storage", {}).pop("base_dir", None)
        model_cfg.get("output", {}).pop("base_dir", None)
        for store in model_cfg.get("vector_store", {}).values():
            store.pop("db_uri", None)
        for model_cfg_item in model_cfg.get("models", {}).values():
            model_cfg_item.pop("api_key", None)
    binding = digest({**spec, "graph_config": semantic_cfg})
    def named(base):
        return path / (f"{file_prefix}_{base}" if file_prefix else base)
    resolved_path, prompt_path = named("resolved_config.json"), named("prompt_manifest.json")
    if resolved_path.exists():
        require(digest({**read(resolved_path), "graph_config": semantic_cfg})==binding and
                read(prompt_path)==manifest, "Frozen configuration changed. Use a new run.")
    else:
        save(prompt_path,manifest)
        named("official_commit_and_patch.diff").write_text(
            "# "+SPEC["commit"]+"\n# clean upstream, adapters external\n",encoding="utf8")
        save(resolved_path,spec)
    return binding
