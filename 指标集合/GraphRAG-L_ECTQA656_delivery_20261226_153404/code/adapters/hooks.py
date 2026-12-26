"""Propagate native IDs without changing any GraphRAG prompts or retrieval logic."""
from contextlib import contextmanager, ExitStack
from functools import wraps
from unittest.mock import patch
from .transport import CURRENT_ITEM, serial


def traced(fn, identify):
    @wraps(fn)
    async def call(*args, **kw):
        token = CURRENT_ITEM.set(identify(args[0]))
        try:
            return await fn(*args, **kw)
        finally:
            CURRENT_ITEM.reset(token)
    return call


@contextmanager
def native_ids():
    from graphrag.index.operations.extract_graph import graph_intelligence_strategy as windows
    from graphrag.index.operations.summarize_descriptions import graph_intelligence_strategy as summaries
    from graphrag.index.operations.summarize_communities import strategies as reports
    from importlib import import_module
    import pandas as pd
    from graphrag.data_model.schemas import COMMUNITY_REPORTS_FINAL_COLUMNS
    workflow = import_module("graphrag.index.workflows.create_community_reports")
    finalize = workflow.finalize_community_reports

    def finish_reports(reports, communities):
        # Native merge assumes at least one report. Preserve an empty table if all were skipped.
        if reports.empty:
            return pd.DataFrame(columns=COMMUNITY_REPORTS_FINAL_COLUMNS)
        return finalize(reports, communities)

    with ExitStack() as stack:
        stack.enter_context(patch.object(workflow, "finalize_community_reports", finish_reports))
        for module, identify in (
            (windows, lambda docs: docs[0].id),
            (summaries, lambda item: "description-" + serial(item)),
            (reports, lambda item: "community-" + str(item)),
        ):
            fn = module.run_graph_intelligence
            stack.enter_context(patch.object(module, "run_graph_intelligence", traced(fn, identify)))
        yield
