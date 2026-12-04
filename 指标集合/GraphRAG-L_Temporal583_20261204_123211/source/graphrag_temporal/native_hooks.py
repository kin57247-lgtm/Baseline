"""Keep native algorithms while recording their actual inputs, limits and drops."""
import importlib
import json

from .llm import CALL_CONTEXT, call_context, fingerprint, proxy_tokens, runtime


def register_hooks():
    from graphrag.index.operations.extract_graph.graph_extractor import GraphExtractor
    from graphrag.index.operations.summarize_descriptions.description_summary_extractor import SummarizeExtractor
    from graphrag.query.structured_search.local_search.mixed_context import LocalSearchMixedContext
    from graphrag.query.structured_search.global_search.search import GlobalSearch

    if getattr(GraphExtractor, "_temporal_audited", False):
        return
    original_extract = GraphExtractor._process_document

    async def extract(self, text, prompt_variables):
        with call_context(role="graph_extraction", source_text_sha256=fingerprint(text)):
            result = await original_extract(self, text, prompt_variables)
            runtime().note("graph_extraction_output", {"input_hash": fingerprint(text), "output_hash": fingerprint(result),
                                                       "entity_records": result.count('"entity"'), "relationship_records": result.count('"relationship"')})
            return result
    GraphExtractor._process_document = extract
    original_summary = SummarizeExtractor._summarize_descriptions_with_llm

    async def summary(self, id, descriptions):
        with call_context(role="description_summary", object_id=id,
                          description_ids=[fingerprint(text) for text in descriptions]):
            runtime().note("native_summary_batch", {"object_id": id, "description_count": len(descriptions),
                           "input_limit": self._max_input_tokens, "length_target": self._max_summary_length,
                           "input_proxy_tokens": proxy_tokens(descriptions)})
            return await original_summary(self, id, descriptions)
    SummarizeExtractor._summarize_descriptions_with_llm = summary
    report_module = importlib.import_module("graphrag.index.operations.summarize_communities.strategies")
    original_report = report_module._run_extractor

    async def report(model, community, input, level, args):
        with call_context(role="community_report", community_id=int(community), level=int(level), evidence=input):
            return await original_report(model, community, input, level, args)
    report_module._run_extractor = report

    # Wrap all imported aliases of sort_context to record native selection losses.
    sort_module = importlib.import_module("graphrag.index.operations.summarize_communities.graph_context.sort_context")
    original_sort = sort_module.sort_context

    def sort_context(*args, **kwargs):
        value = original_sort(*args, **kwargs)
        tokenizer = kwargs.get("tokenizer") or args[1]
        unlimited_kwargs = dict(kwargs, max_context_tokens=None)
        unlimited = original_sort(*args, **unlimited_kwargs)
        if unlimited != value:
            candidate = args[0] if args else kwargs["local_context"]
            runtime().note("native_community_context_drop", {
                "stage": "community_report_input", "reason": "native_max_input_length_8000",
                "candidate_object_ids": [str(row.get("title")) for row in candidate],
                "original_tokens": tokenizer.num_tokens(unlimited), "retained_tokens": tokenizer.num_tokens(value),
                "original_context": unlimited, "retained_context": value})
        return value
    for name in ["graphrag.index.operations.summarize_communities.graph_context.sort_context",
                 "graphrag.index.operations.summarize_communities.graph_context.context_builder",
                 "graphrag.index.operations.summarize_communities.build_mixed_context"]:
        try:
            module = importlib.import_module(name)
        except ImportError:
            continue
        if getattr(module, "sort_context", None) is original_sort:
            module.sort_context = sort_context

    original_context = LocalSearchMixedContext.build_context

    def local_context(self, *args, **kwargs):
        kwargs["return_candidate_context"] = True
        result = original_context(self, *args, **kwargs)
        evidence = result.context_chunks
        CALL_CONTEXT.set({**CALL_CONTEXT.get(), "evidence": evidence, "method": "GraphRAG-L"})
        runtime().note("local_context", {"evidence": evidence,
            "native_candidates": {name: frame.to_dict("records") for name, frame in result.context_records.items()}})
        return result
    LocalSearchMixedContext.build_context = local_context
    original_map = GlobalSearch._map_response_single_batch

    async def map_batch(self, context_data, query, max_length, **kwargs):
        with call_context(role="global_map", method="GraphRAG-G", evidence=context_data, batch_id=fingerprint(context_data)):
            result = await original_map(self, context_data, query, max_length, **kwargs)
            runtime().note("global_map_result", {"batch_id": fingerprint(context_data), "points": result.response})
            return result
    GlobalSearch._map_response_single_batch = map_batch
    original_reduce = GlobalSearch._reduce_response

    async def reduce(self, map_responses, query, **kwargs):
        points = [{"analyst": index, **element} for index, response in enumerate(map_responses)
                  if isinstance(response.response, list) for element in response.response
                  if isinstance(element, dict) and "answer" in element and "score" in element]
        selected = sorted([p for p in points if p["score"] > 0], key=lambda p: p["score"], reverse=True)
        texts, total, drops = [], 0, []
        for index, point in enumerate(selected):
            text = f"----Analyst {point['analyst'] + 1}----\nImportance Score: {point['score']}\n{point['answer']}"
            size = len(self.tokenizer.encode(text))
            if total + size > self.max_data_tokens:
                drops.extend({"object_id": fingerprint(item), "reason": "native_reduce_data_max_tokens",
                              "stage": "reduce", "original_tokens": len(self.tokenizer.encode(item["answer"])), "retained_tokens": 0}
                             for item in selected[index:])
                break
            texts.append(text)
            total += size
        evidence = "\n\n".join(texts)
        with call_context(role="global_reduce", method="GraphRAG-G", evidence=evidence):
            runtime().note("global_reduce_selection", {"points": points, "selected_evidence": evidence, "drops": drops})
            return await original_reduce(self, map_responses, query, **kwargs)
    GlobalSearch._reduce_response = reduce
    GraphExtractor._temporal_audited = True
