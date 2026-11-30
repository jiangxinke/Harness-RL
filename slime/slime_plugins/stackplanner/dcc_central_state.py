"""Read first-visible delegation summaries from actual StackPlanner requests."""
import re

_CONTEXT = "sp_task_memory_context"
_OBSERVE = re.compile(r"^- id=\S+ \(observe, actor=([\w-]+)([^\n]*?)\): (.*)$")


def visible_observations(request):
    """Actual compact memory text included in this request, keyed by entry ID."""
    origins = request.get("memory_origins") or {}
    for message in request.get("messages") or ():
        if message.get("name") != _CONTEXT or not message.get("framework_message"):
            continue
        for line in str(message.get("content", "")).splitlines():
            if match := _OBSERVE.fullmatch(line):
                identity = line.split(" ", 2)[1].removeprefix("id=")
                yield identity, origins.get(identity), match[3]
