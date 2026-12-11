"""Torch-free feature encoding for learned policies.

The v0.2 encoder saw only raw register values, list lengths, step count and
opcode/operand *indices*.  Two tasks with identically shaped inputs (e.g.
``sum_positive`` vs ``count_positive`` vs ``max_positive``) were therefore
indistinguishable to the controller.  This encoder conditions on:

* **intent** -- signed feature hashing of word unigrams and bigrams of the
  intent string (stable hash, not Python's randomized ``hash``);
* **operator identity** -- the exact ``op_id`` of the action and of any
  lifted operator it references (hashed), plus the opcode one-hot;
* **operand types and values** -- a summary of every referenced register
  (type one-hot, size, sign/parity fractions, squashed scalar value);
* **intermediate state** -- per-register summaries, register count, step,
  whether a register was already rejected as a RETURN, output-type match;
* **budget** -- remaining fractions of steps and work.

Everything here is information the runtime legitimately exposes to every
policy: no contract check, no verifier, no reference output.
"""

from __future__ import annotations

from typing import Any, get_origin
import hashlib
import math
import re

from ..actions import Action, Lit, Opcode, Ref
from ..contracts import validate_type

INTENT_DIM = 64
ID_DIM = 16
MAX_REGS = 8
REG_DIM = 12
OPCODES = list(Opcode)

_TOKEN = re.compile(r"[a-z0-9]+")


def _stable_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "little")


def _hashed(tokens: list[str], dim: int) -> list[float]:
    vec = [0.0] * dim
    for t in tokens:
        h = _stable_hash(t)
        vec[h % dim] += 1.0 if (h >> 32) & 1 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def encode_intent(intent: str) -> list[float]:
    words = _TOKEN.findall((intent or "").lower())
    tokens = words + [f"{a}_{b}" for a, b in zip(words, words[1:])]
    return _hashed(tokens, INTENT_DIM)


def encode_id(op_id: str | None) -> list[float]:
    if not op_id:
        return [0.0] * ID_DIM
    parts = op_id.split(".")
    return _hashed([op_id] + parts, ID_DIM)


def _squash(v: float) -> float:
    return math.tanh(v / 10.0)


def encode_value(value: Any) -> list[float]:
    """Fixed-size summary of one register value (REG_DIM floats)."""
    f = [0.0] * REG_DIM
    if isinstance(value, bool):
        f[2] = 1.0
        f[6] = 1.0 if value else -1.0
    elif isinstance(value, int):
        f[0] = 1.0
        f[6] = _squash(value)
        f[7] = 1.0 if value > 0 else (-1.0 if value < 0 else 0.0)
        f[8] = 1.0 if value % 2 == 0 else 0.0
    elif isinstance(value, float):
        f[1] = 1.0
        f[6] = _squash(value)
        f[7] = 1.0 if value > 0 else (-1.0 if value < 0 else 0.0)
    elif isinstance(value, list):
        f[3] = 1.0
        n = len(value)
        f[5] = math.log1p(n) / 5.0
        nums = [v for v in value if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if n:
            f[7] = sum(1 for v in nums if v > 0) / n
            f[8] = sum(1 for v in nums if isinstance(v, int) and v % 2 == 0) / n
            f[9] = sum(1 for v in nums if v < 0) / n
            f[10] = 1.0 if all(a <= b for a, b in zip(value, value[1:])) else 0.0
            f[11] = len(set(map(repr, value))) / n
        if nums:
            f[6] = _squash(sum(nums) / len(nums))
    else:
        f[4] = 1.0
    return f


def _type_onehot(t: Any) -> list[float]:
    origin = get_origin(t) or t
    return [
        1.0 if t is int else 0.0,
        1.0 if t is float else 0.0,
        1.0 if t is bool else 0.0,
        1.0 if origin is list else 0.0,
        1.0 if t not in (int, float, bool) and origin is not list else 0.0,
    ]


def encode_state(state, ledger=None) -> list[float]:
    """Global (action-independent) features: intent + state summary."""
    regs = list(state.registers)
    out_t = getattr(state, "contract_output_type", None)
    g = [
        len(regs) / MAX_REGS,
        min(state.step, 32) / 32.0,
        len(getattr(state, "failed_returns", ())) / MAX_REGS,
    ]
    g += _type_onehot(out_t)
    if ledger is not None:
        lim = ledger.limits
        g.append(max(0.0, 1.0 - ledger.steps_used / max(1, lim.steps)))
        g.append(max(0.0, 1.0 - ledger.work_used / max(1, lim.work_units)))
    else:
        g += [1.0, 1.0]
    pooled = [0.0] * REG_DIM
    for v in regs[:MAX_REGS]:
        for i, x in enumerate(encode_value(v)):
            pooled[i] += x / MAX_REGS
    return encode_intent(state.intent) + g + pooled


def encode_action(action: Action, state) -> list[float]:
    """Action features, including summaries of the registers it touches."""
    onehot = [1.0 if action.op is op else 0.0 for op in OPCODES]
    ops = action.normalized_operands()
    lifted = next((o.value for o in ops if isinstance(o, Lit) and isinstance(o.value, str)), None)
    refs = [o.index for o in ops if isinstance(o, Ref)]
    ref_onehots = []
    for k in range(2):
        v = [0.0] * MAX_REGS
        if k < len(refs) and refs[k] < MAX_REGS:
            v[refs[k]] = 1.0
        ref_onehots += v
    reg_feats = []
    for k in range(2):
        if k < len(refs) and refs[k] < len(state.registers):
            reg_feats += encode_value(state.registers[refs[k]])
        else:
            reg_feats += [0.0] * REG_DIM
    flags = [0.0, 0.0, 0.0]
    if action.op is Opcode.RETURN and refs:
        ri = refs[0]
        out_t = getattr(state, "contract_output_type", None)
        if ri < len(state.registers) and out_t is not None:
            flags[0] = 1.0 if validate_type(state.registers[ri], out_t) else 0.0
        flags[1] = 1.0 if ri == len(state.registers) - 1 else 0.0
        flags[2] = 1.0 if ri == 0 else 0.0
    return onehot + encode_id(action.op_id) + encode_id(lifted) + ref_onehots + reg_feats + flags


def feature_dims() -> tuple[int, int]:
    """(state_dim, action_dim)."""
    state_dim = INTENT_DIM + 3 + 5 + 2 + REG_DIM
    action_dim = len(OPCODES) + ID_DIM + ID_DIM + 2 * MAX_REGS + 2 * REG_DIM + 3
    return state_dim, action_dim
