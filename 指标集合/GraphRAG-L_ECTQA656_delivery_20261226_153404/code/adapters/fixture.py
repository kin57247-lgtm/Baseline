"""In-memory provider responses only. Never used in a live run."""
import json
import httpx
from .transport import ROLES, digest
from .common import require


def reply(req):
    body = json.loads(req.content)
    role = "online" if len(body["messages"])==2 else "build"
    cfg = ROLES[role]
    require(req.method=="POST" and str(req.url)==cfg["chat_completions_url"],"endpoint")
    require(body["model"]==cfg["model"] and body["reasoning_effort"]=="low" and
            body["stream"] is False and body["n"]==1,"wire parameters")
    require(not ({"temperature","top_p"} & body.keys()),"sampling")
    if role=="online":
        require(body["max_completion_tokens"]==65536 and not {"max_tokens","thinking"} & body.keys(),"Terra fields")
        answer = "Offline fixture.\n\n**Final Answer:** Example [Data: Sources (1)]."
    else:
        require(body["max_tokens"]==65536 and body["thinking"]=={"type":"enabled"} and
                "max_completion_tokens" not in body,"GLM fields")
        text = body["messages"][-1]["content"]
        if "human analyst" in text[:220]:
            answer = json.dumps(dict(title="Fixture",summary="Offline",rating=5,
                rating_explanation="Test",findings=[dict(summary="Demo",explanation="Fixture")]))
        elif "comprehensive summary" in text[:220]:
            answer = "Synthetic description"
        else:
            i = int(digest(text)[:8],16) % 26
            a,b = "DEMO"+str(i), "DEMO"+str((i+1)%26)
            answer = (f'("entity"<|>{a}<|>PERSON<|>Example {i})##'
                      f'("entity"<|>{b}<|>PERSON<|>Test {i})##'
                      f'("relationship"<|>{a}<|>{b}<|>same example<|>8)##<|COMPLETE|>')
    return httpx.Response(200,json=dict(id="offline-"+digest(body)[:12], model=body["model"],
        choices=[dict(message=dict(content=answer,reasoning_content="test-only"),finish_reason="stop")],
        usage=dict(prompt_tokens=5,completion_tokens=3,completion_tokens_details=dict(reasoning_tokens=1))))
