"""Equivalent token dispatch without a device synchronization for every expert.

Only dispatch changes: router softmax, top-k weights and expert networks retain
native Qwen3 mathematics and gradients. One counts transfer replaces repeated
CUDA scalar indexing and dynamic ``where`` calls in the upstream Python loop.
"""

from types import MethodType


def forward(self, hidden_states):
    import torch
    import torch.nn.functional as F

    batch, length, width = hidden_states.shape
    hidden = hidden_states.reshape(-1, width)
    logits = self.gate(hidden)
    weights = F.softmax(logits, dim=1, dtype=torch.float)
    weights, experts = torch.topk(weights, self.top_k, dim=-1)
    if self.norm_topk_prob:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    weights = weights.to(hidden.dtype)
    # Slot-major order matches the native expert_mask/torch.where ordering.
    route_experts = experts.transpose(0, 1).reshape(-1)
    order = torch.argsort(route_experts, stable=True)
    counts = torch.bincount(route_experts, minlength=self.num_experts).tolist()
    route_weights = weights.transpose(0, 1).reshape(-1)
    output = torch.zeros_like(hidden)
    offset = 0
    for expert, count in zip(self.experts, counts, strict=True):
        if count:
            routes = order[offset : offset + count]
            token_indices = routes.remainder(hidden.shape[0])
            value = expert(hidden.index_select(0, token_indices))
            value = value * route_weights.index_select(0, routes)[:, None]
            output.index_add_(0, token_indices, value.to(hidden.dtype))
        offset += count
    return output.reshape(batch, length, width), logits


def batched_forward(self, hidden_states):
    """Batch similarly populated experts while retaining native projections.

    Padding is confined to a small group of experts and masked before the
    output scatter. Autograd still follows the input and router-weight paths;
    no expert weights or routing choices are changed.
    """
    # Keep the accepted long-context memory bound. Expert batching benefits
    # short training segments, while padded activations become expensive for
    # very long inputs. This fallback calls the unchanged sequential dispatch.
    if hidden_states.shape[1] > self._dcc_batched_max_tokens:
        return forward(self, hidden_states)

    import torch
    import torch.nn.functional as F

    batch, length, width = hidden_states.shape
    hidden = hidden_states.reshape(-1, width)
    logits = self.gate(hidden)
    weights = F.softmax(logits, dim=1, dtype=torch.float)
    weights, experts = torch.topk(weights, self.top_k, dim=-1)
    if self.norm_topk_prob:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    weights = weights.to(hidden.dtype)
    route_experts = experts.transpose(0, 1).reshape(-1)
    order = torch.argsort(route_experts, stable=True)
    counts = torch.bincount(route_experts, minlength=self.num_experts).tolist()
    route_weights = weights.transpose(0, 1).reshape(-1)
    starts, start = [], 0
    for count in counts:
        starts.append(start)
        start += count
    active = sorted((count, index) for index, count in enumerate(counts) if count)
    output = torch.zeros_like(hidden)
    group_size = self._dcc_expert_group_size
    for offset in range(0, len(active), group_size):
        group = active[offset : offset + group_size]
        sizes = torch.tensor([count for count, _ in group], device=hidden.device)
        beginnings = torch.tensor(
            [starts[index] for _, index in group], device=hidden.device
        )
        columns = torch.arange(group[-1][0], device=hidden.device)[None]
        valid = columns < sizes[:, None]
        # Repeat the last real route for padding, then mask its contribution.
        # Every gathered index stays within its own expert's original routes.
        routes = order[
            beginnings[:, None] + torch.minimum(columns, sizes[:, None] - 1)
        ]
        token_indices = routes.remainder(hidden.shape[0])
        inputs = hidden[token_indices]
        selected = [self.experts[index] for _, index in group]
        gate = torch.stack([expert.gate_proj.weight for expert in selected])
        up = torch.stack([expert.up_proj.weight for expert in selected])
        down = torch.stack([expert.down_proj.weight for expert in selected])
        value = selected[0].act_fn(torch.bmm(inputs, gate.transpose(1, 2)))
        value = value * torch.bmm(inputs, up.transpose(1, 2))
        value = torch.bmm(value, down.transpose(1, 2))
        value = value * (route_weights[routes] * valid).unsqueeze(-1)
        output.index_add_(
            0, token_indices.reshape(-1), value.reshape(-1, width).to(hidden.dtype)
        )
    return output.reshape(batch, length, width), logits


def install(model, expert_group_size=1, batched_max_tokens=16384):
    from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock

    if not isinstance(expert_group_size, int) or expert_group_size < 1:
        raise ValueError("expert_group_size must be a positive integer")
    if not isinstance(batched_max_tokens, int) or batched_max_tokens < 1:
        raise ValueError("batched_max_tokens must be a positive integer")
    count = 0
    for module in model.modules():
        if isinstance(module, Qwen3MoeSparseMoeBlock):
            module._dcc_expert_group_size = expert_group_size
            module._dcc_batched_max_tokens = batched_max_tokens
            module.forward = MethodType(
                batched_forward if expert_group_size > 1 else forward, module
            )
            count += 1
    return count
