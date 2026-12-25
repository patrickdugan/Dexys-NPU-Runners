"""OpenAI-compatible HTTP server for Dory 1.0-4B, Nanbeige 4.2/4.3-3B & Basil-1B on AMD Ryzen AI XDNA2 NPU.

Designed for Goose CLI / Desktop (`GOOSE_PROVIDER=openai`, `OPENAI_HOST=http://127.0.0.1:<port>`).
Supports:
  - /v1/models and /v1/chat/completions (both streaming SSE and non-streaming JSON)
  - Dory 1.0-4B & Nanbeige 4.2/4.3 native XML tool calling (<tool_call><function=...>...</tool_call>) -> OpenAI tool_calls
  - Basil-1B / Basil-1B-TSD looped block-diffusion decoding (gated_of, prefix_eb, lossless, stepwise, ancestral)
  - Live AMD XDNA2 NPU execution (0 MiB discrete GPU VRAM) with elastic --loops and --kv-mode
"""
from __future__ import annotations

import argparse
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer

from npu_deli.aleph_runner import AlephNPURunner
from npu_deli.basil_runner import BASIL_DECODE_PRESETS, BasilNPURunner
from npu_deli.converter import DEFAULT_MODELS_ROOT, MODEL_SPECS
from npu_deli.dory_runner import DoryNPURunner
from npu_deli.hrm_text_runner import HrmTextNPURunner
from npu_deli.huginn_runner import HuginnNPURunner
from npu_deli.nanbeige_runner import NanbeigeNPURunner
from npu_deli.nemotron35_embed_runner import Nemotron35EmbedNPURunner
from npu_deli.qwen3_embed_runner import Qwen3EmbeddingNPURunner
from npu_deli.qwen35_gimme_runner import Qwen35GimmeNPURunner
from npu_deli.xdna2_backend import Xdna2DeliBackend


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


def _coerce_param_value(raw: str, schema_type: Optional[str] = None) -> Any:
    s = raw
    if schema_type == "string":
        return s
    if schema_type in ("integer", "number", "boolean", "array", "object"):
        try:
            return json.loads(s.strip())
        except Exception:
            pass
    # Only auto-parse JSON for untyped parameters
    if not schema_type:
        st = s.strip()
        if st in ("true", "false"):
            return st == "true"
        if (st.startswith("{") and st.endswith("}")) or (st.startswith("[") and st.endswith("]")):
            try:
                return json.loads(st)
            except Exception:
                pass
    return s


def parse_dory_output(text: str, tools: Optional[List[dict]] = None) -> Tuple[str, List[dict]]:
    """Extract optional prose content and OpenAI tool_calls from Dory's XML (or JSON) output."""
    # Strip <think>...</think> if present
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()

    # Build param type lookup from tool schemas
    param_types: Dict[str, Dict[str, str]] = {}
    for t in tools or []:
        fn = t.get("function", t)
        name = fn.get("name", "")
        props = fn.get("parameters", {}).get("properties", {})
        param_types[name] = {k: str(v.get("type", "")) for k, v in props.items() if isinstance(v, dict)}

    tool_calls: List[dict] = []
    first_tc_pos: Optional[int] = None
    for m in _TOOL_CALL_RE.finditer(cleaned):
        if first_tc_pos is None:
            first_tc_pos = m.start()
        body = m.group(1)
        matched_xml = False
        for fm in _FUNC_RE.finditer(body):
            matched_xml = True
            fname = fm.group(1).strip()
            fbody = fm.group(2)
            args: Dict[str, Any] = {}
            ptypes = param_types.get(fname, {})
            for pm in _PARAM_RE.finditer(fbody):
                pname = pm.group(1).strip()
                pval = pm.group(2)
                args[pname] = _coerce_param_value(pval, ptypes.get(pname))
            tool_calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:12]}",
                    "type": "function",
                    "function": {
                        "name": fname,
                        "arguments": json.dumps(args, ensure_ascii=False),
                    },
                }
            )
        if not matched_xml:
            try:
                obj = json.loads(body.strip())
                if isinstance(obj, dict) and "name" in obj:
                    a = obj.get("arguments", {})
                    if not isinstance(a, str):
                        a = json.dumps(a, ensure_ascii=False)
                    tool_calls.append(
                        {
                            "id": f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {"name": str(obj["name"]), "arguments": a},
                        }
                    )
            except Exception:
                pass

    if first_tc_pos is not None:
        prose = cleaned[:first_tc_pos].strip()
    else:
        prose = cleaned
    return prose, tool_calls


def _normalize_messages_for_template(messages: List[dict]) -> List[dict]:
    """Convert OpenAI message payloads (including array content & JSON-string tool_calls) for Dory Jinja."""
    out: List[dict] = []
    for m in messages:
        role = m.get("role", "user")
        content = m.get("content", "")
        if isinstance(content, list):
            parts = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                elif isinstance(item, str):
                    parts.append(item)
            content = "\n".join(parts)
        elif content is None:
            content = ""

        msg: Dict[str, Any] = {"role": role, "content": str(content)}
        if role == "assistant" and m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                fn = tc.get("function", tc)
                args = fn.get("arguments", {})
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except Exception:
                        args = {"raw": args}
                tcs.append({"name": fn.get("name", ""), "arguments": args if isinstance(args, dict) else {}})
            msg["tool_calls"] = tcs
        out.append(msg)
    return out


class NpuChatEngine:
    def __init__(
        self,
        model_key: str,
        model_dir: Path,
        n_loops: Optional[int] = None,
        kv_mode: str = "last_loop",
        enable_thinking: bool = False,
        default_max_tokens: int = 512,
        fast_mode: bool = True,
        basil_mode: str = "gated_of",
        tokenizer_dir: Optional[Path] = None,
    ) -> None:
        self.model_key = model_key
        self.arch = MODEL_SPECS[model_key]["arch"]
        self.model_id = f"{model_key}-npu"
        self.n_loops = n_loops if n_loops is not None else (32 if self.arch == "huginn" else (4 if self.arch == "basil" else 2))
        self.kv_mode = kv_mode
        self.enable_thinking = enable_thinking
        self.default_max_tokens = default_max_tokens
        self.fast_mode = fast_mode
        self.basil_mode = basil_mode
        self._lock = threading.Lock()

        print(f"[npu-server] Opening AMD Ryzen AI XDNA2 NPU & loading resident BOs (model={model_key}, mode={'fast' if fast_mode else 'mechinterp'})...", flush=True)
        t0 = time.perf_counter()
        self.backend = Xdna2DeliBackend(lm_head_xclbin=None)
        if self.arch == "dory":
            self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir or model_dir))
            self.runner = DoryNPURunner(model_dir, backend=self.backend, use_npu=True, fast_mode=fast_mode)
        elif self.arch == "huginn":
            self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir or model_dir))
            self.runner = HuginnNPURunner(model_dir, backend=self.backend, use_npu=True, fast_mode=fast_mode)
        elif self.arch == "aleph":
            self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir or model_dir))
            self.runner = AlephNPURunner(model_dir, backend=self.backend, use_npu=True, fast_mode=fast_mode)
        elif self.arch == "hrm_text":
            self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir or model_dir))
            self.runner = HrmTextNPURunner(model_dir, backend=self.backend, use_npu=True, fast_mode=fast_mode)
        elif self.arch == "nanbeige":
            tok_src = tokenizer_dir or (model_dir if model_dir.is_dir() else MODEL_SPECS[model_key]["repo_id"])
            self.tokenizer = AutoTokenizer.from_pretrained(str(tok_src))
            self.runner = NanbeigeNPURunner(model_dir, backend=self.backend, use_npu=True, fast_mode=fast_mode)
        elif self.arch == "basil":
            self.runner = BasilNPURunner(model_dir, backend=self.backend, use_npu=True, fast_mode=fast_mode)
            self.tokenizer = self.runner.tokenizer
        elif self.arch == "qwen3_embed":
            self.runner = Qwen3EmbeddingNPURunner(
                model_dir, backend=self.backend, use_npu=True, fast_mode=fast_mode, tokenizer_path=tokenizer_dir
            )
            self.tokenizer = self.runner.tokenizer
        elif self.arch == "nemotron35_embed":
            self.runner = Nemotron35EmbedNPURunner(
                model_dir, backend=self.backend, use_npu=True, fast_mode=fast_mode
            )
            self.tokenizer = self.runner.preprocessor
        elif self.arch == "qwen35_gimme":
            self.tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir or model_dir))
            self.runner = Qwen35GimmeNPURunner(model_dir, backend=self.backend, use_npu=True, fast_mode=fast_mode)
            self.model_id = Path(model_dir).name
        else:
            raise ValueError(f"Unsupported model for HTTP server: {model_key}")
        print(f"[npu-server] Ready ({self.model_id}, mode={'fast' if fast_mode else 'mechinterp'}, loops={self.n_loops}, kv={kv_mode}) in {time.perf_counter()-t0:.2f}s!", flush=True)

        self.stop_ids = set()
        if self.arch not in ("basil", "qwen3_embed", "nemotron35_embed"):
            if self.tokenizer.eos_token_id is not None:
                self.stop_ids.add(int(self.tokenizer.eos_token_id))
            for tok_str in ("<|im_end|>", "<|endoftext|>", "</s>"):
                tid = self.tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0:
                    self.stop_ids.add(tid)

    def _sample_token(self, logits: torch.Tensor, temperature: float, top_p: float) -> int:
        if temperature <= 1e-4:
            return int(logits.argmax().item())
        scaled = logits.float() / temperature
        probs = torch.softmax(scaled, dim=-1)
        if 0.0 < top_p < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cdf = torch.cumsum(sorted_probs, dim=-1)
            mask = cdf - sorted_probs > top_p
            sorted_probs[mask] = 0.0
            sorted_probs /= sorted_probs.sum().clamp(min=1e-12)
            choice = int(torch.multinomial(sorted_probs, 1).item())
            return int(sorted_idx[choice].item())
        return int(torch.multinomial(probs, 1).item())

    def generate(
        self,
        messages: List[dict],
        tools: Optional[List[dict]] = None,
        max_tokens: Optional[int] = None,
        temperature: float = 0.2,
        top_p: float = 0.95,
        on_progress=None,
    ) -> Dict[str, Any]:
        with self._lock:
            norm_msgs = _normalize_messages_for_template(messages)
            max_new = min(int(max_tokens or self.default_max_tokens), 2048)

            if isinstance(self.runner, BasilNPURunner):
                align_blk = self.runner.block_size if self.runner.align_prompt_to_block else None
                prompt_ids = self.runner.tokenizer.format_messages(
                    norm_msgs, think=self.enable_thinking, align_block=align_blk
                )
                stats_before = self.backend.stats()
                gen_kw: Dict[str, Any] = {}
                if self.basil_mode in ("ancestral", "res"):
                    gen_kw["temperature"] = float(temperature)
                    gen_kw["top_p"] = float(top_p)
                gen_ids, bstats = self.runner.generate_tokens(
                    prompt_ids,
                    mode=self.basil_mode,
                    max_new_tokens=max_new,
                    n_loops=self.n_loops,
                    on_block_done=(lambda _toks: on_progress()) if on_progress else None,
                    **gen_kw,
                )
                stats_after = self.backend.stats()
                npu_ops = (stats_after["mm_calls"] - stats_before["mm_calls"]) + (
                    stats_after["dequant_calls"] - stats_before["dequant_calls"]
                )
                decoded = self.runner.tokenizer.decode(gen_ids, skip_special_tokens=False)
                prose = re.sub(r"<think>.*?</think>", "", decoded, flags=re.DOTALL).strip() if not self.enable_thinking else decoded
                finish_reason = "length" if len(gen_ids) >= max_new else "stop"
                print(
                    f"[npu-server] basil req done: prompt={len(prompt_ids)} tok, gen={len(gen_ids)} tok "
                    f"({bstats.elapsed_s:.2f}s, {bstats.tps:.2f} tok/s, TPF={bstats.tpf:.2f}), npu_dispatches=+{npu_ops}",
                    flush=True,
                )
                return {
                    "content": prose,
                    "tool_calls": [],
                    "finish_reason": finish_reason,
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(gen_ids),
                }

            if isinstance(self.runner, Qwen35GimmeNPURunner):
                try:
                    prompt = self.tokenizer.apply_chat_template(
                        norm_msgs,
                        tools=tools if tools else None,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=self.enable_thinking,
                    )
                except TypeError:
                    prompt = self.tokenizer.apply_chat_template(
                        norm_msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
                if temperature <= 1e-4:
                    gen_ids, gstats = self.runner.generate_greedy(
                        prompt_ids,
                        max_new_tokens=max_new,
                        eos_token_ids=self.stop_ids or {248044, 248046},
                        return_stats=True,
                        on_token=(lambda step, _t: on_progress() if (on_progress and step % 4 == 0) else None),
                    )
                    finish_reason = "length" if len(gen_ids) >= max_new else "stop"
                    decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
                    prose, tool_calls = parse_dory_output(decoded, tools=tools)
                    if tool_calls:
                        finish_reason = "tool_calls"
                    print(
                        f"[npu-server] qwen35-gimme ({gstats.arm} {gstats.num_visits}v) done: "
                        f"prompt={gstats.prompt_tokens} tok ({gstats.prefill_s:.2f}s, {gstats.prefill_tps:.1f} tok/s), "
                        f"gen={gstats.generated_tokens} tok ({gstats.decode_s:.2f}s, {gstats.decode_tps:.2f} tok/s), "
                        f"npu_dispatches=+{gstats.npu_dispatches}",
                        flush=True,
                    )
                    return {
                        "content": prose,
                        "tool_calls": tool_calls,
                        "finish_reason": finish_reason,
                        "prompt_tokens": gstats.prompt_tokens,
                        "completion_tokens": gstats.generated_tokens,
                    }
                # Sampling path
                cache = self.runner.allocate_cache()
                t0 = time.perf_counter()
                logits = None
                for start in range(0, len(prompt_ids), 512):
                    if on_progress:
                        on_progress()
                    ids_t = torch.tensor([prompt_ids[start : start + 512]], dtype=torch.long)
                    is_last = (start + 512) >= len(prompt_ids)
                    if is_last:
                        logits = self.runner.forward(ids_t, cache=cache, pos_offset=start, logits_to_keep=1)
                    else:
                        self.runner.forward_hidden(ids_t, cache=cache, pos_offset=start)
                assert logits is not None
                gen_ids = []
                next_tok = self._sample_token(logits[0, -1], temperature, top_p)
                finish_reason = "length"
                for step in range(max_new):
                    if next_tok in self.stop_ids:
                        finish_reason = "stop"
                        break
                    gen_ids.append(next_tok)
                    if step + 1 >= max_new:
                        break
                    tok_t = torch.tensor([[next_tok]], dtype=torch.long)
                    logits = self.runner.forward(tok_t, cache=cache, logits_to_keep=1)
                    next_tok = self._sample_token(logits[0, -1], temperature, top_p)
                decoded = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
                prose, tool_calls = parse_dory_output(decoded, tools=tools)
                if tool_calls:
                    finish_reason = "tool_calls"
                return {
                    "content": prose,
                    "tool_calls": tool_calls,
                    "finish_reason": finish_reason,
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(gen_ids),
                }

            try:
                prompt = self.tokenizer.apply_chat_template(
                    norm_msgs,
                    tools=tools if tools else None,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=self.enable_thinking,
                )
            except TypeError:
                prompt = self.tokenizer.apply_chat_template(
                    norm_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            prompt_ids = self.tokenizer.encode(prompt, add_special_tokens=False)
            max_new = min(int(max_tokens or self.default_max_tokens), 2048)
            if not tools and norm_msgs and "Generate a short title" in norm_msgs[0].get("content", ""):
                max_new = min(max_new, 16)

            stats_before = self.backend.stats()
            t0 = time.perf_counter()
            kv: Dict[Tuple[int, int], Tuple[torch.Tensor, torch.Tensor]] = {}
            chunk_sz = 512
            logits = None
            for start in range(0, len(prompt_ids), chunk_sz):
                if on_progress:
                    on_progress()
                chunk_ids = prompt_ids[start : start + chunk_sz]
                ids_t = torch.tensor([chunk_ids], dtype=torch.long)
                if isinstance(self.runner, (DoryNPURunner, HuginnNPURunner, AlephNPURunner, HrmTextNPURunner)):
                    logits = self.runner.forward(
                        ids_t, n_loops=self.n_loops, kv_cache=kv, pos_offset=start, kv_mode=self.kv_mode
                    )
                else:
                    logits = self.runner.forward(ids_t, n_loops=self.n_loops, kv_cache=kv, pos_offset=start)
            assert logits is not None
            t_prefill = time.perf_counter() - t0
            tool_names = [t.get("function", t).get("name", "") for t in (tools or [])]
            print(
                f"[npu-server] prefill done: {len(prompt_ids)} tok in {t_prefill:.2f}s ({len(prompt_ids)/max(t_prefill,1e-6):.1f} tok/s), max_new={max_new}, tools={tool_names}",
                flush=True,
            )

            gen_ids: List[int] = []
            next_tok = self._sample_token(logits[0, -1], temperature, top_p)
            pos = len(prompt_ids)
            t_dec0 = time.perf_counter()
            finish_reason = "length"
            decoded_so_far = ""

            for step in range(max_new):
                if next_tok in self.stop_ids:
                    finish_reason = "stop"
                    break
                gen_ids.append(next_tok)
                if on_progress and (step % 4 == 0):
                    on_progress()
                decoded_so_far = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
                if step > 0 and step % 16 == 0:
                    el = time.perf_counter() - t_dec0
                    tail = decoded_so_far[-90:].replace("\n", "\\n")
                    print(
                        f"[npu-server] decode {len(gen_ids)}/{max_new} tok ({len(gen_ids)/max(el,1e-6):.2f} tok/s): ...{tail}",
                        flush=True,
                    )
                # Stop immediately once a complete </tool_call> block closes (when tools are active)
                if tools and "</tool_call>" in decoded_so_far:
                    finish_reason = "tool_calls"
                    break
                if "<|im_end|>" in decoded_so_far:
                    decoded_so_far = decoded_so_far.split("<|im_end|>")[0]
                    finish_reason = "stop"
                    break

                if step + 1 >= max_new:
                    break
                tok_t = torch.tensor([[next_tok]], dtype=torch.long)
                if isinstance(self.runner, (DoryNPURunner, HuginnNPURunner, AlephNPURunner, HrmTextNPURunner)):
                    logits = self.runner.forward(
                        tok_t, n_loops=self.n_loops, kv_cache=kv, pos_offset=pos, kv_mode=self.kv_mode
                    )
                else:
                    logits = self.runner.forward(tok_t, n_loops=self.n_loops, kv_cache=kv, pos_offset=pos)
                next_tok = self._sample_token(logits[0, -1], temperature, top_p)
                pos += 1

            t_dec = time.perf_counter() - t_dec0
            stats_after = self.backend.stats()
            npu_ops = (stats_after["mm_calls"] - stats_before["mm_calls"]) + (
                stats_after["dequant_calls"] - stats_before["dequant_calls"]
            )

            prose, tool_calls = parse_dory_output(decoded_so_far, tools=tools)
            if tool_calls:
                finish_reason = "tool_calls"

            print(
                f"[npu-server] req done: prompt={len(prompt_ids)} tok ({t_prefill:.2f}s, {len(prompt_ids)/max(t_prefill,1e-6):.1f} tok/s), "
                f"gen={len(gen_ids)} tok ({t_dec:.2f}s, {len(gen_ids)/max(t_dec,1e-6):.2f} tok/s), "
                f"npu_dispatches=+{npu_ops}, tool_calls={[tc['function']['name'] for tc in tool_calls]}",
                flush=True,
            )
            return {
                "content": prose,
                "tool_calls": tool_calls,
                "finish_reason": finish_reason,
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(gen_ids),
            }

    def embed(
        self,
        inputs: List[Any],
        dimensions: Optional[int] = None,
        instruct: Optional[str] = None,
        normalize: bool = True,
    ) -> Dict[str, Any]:
        if isinstance(self.runner, Nemotron35EmbedNPURunner):
            with self._lock:
                vecs, est = self.runner.embed(
                    inputs, prefix=instruct, dimensions=dimensions, normalize=normalize, use_npu=True
                )
                print(
                    f"[npu-server] nemotron35 embed req done: {est.num_inputs} items ({est.num_images} img), "
                    f"{est.total_tokens} tok in {est.elapsed_s:.2f}s ({est.tok_per_sec:.1f} tok/s), npu_dispatches=+{est.npu_dispatches}",
                    flush=True,
                )
                return {
                    "data": [
                        {"object": "embedding", "embedding": vecs[i].tolist(), "index": i}
                        for i in range(vecs.shape[0])
                    ],
                    "prompt_tokens": est.total_tokens,
                    "total_tokens": est.total_tokens,
                }
        if not isinstance(self.runner, Qwen3EmbeddingNPURunner):
            raise RuntimeError(f"Model {self.model_id} is not an embedding model (start server with --model qwen3-embed-8b or nemotron-3.5-embed-1b)")
        with self._lock:
            vecs, est = self.runner.embed(
                inputs, instruct=instruct, dimensions=dimensions, normalize=normalize, use_npu=True
            )
            print(
                f"[npu-server] embed req done: {est.num_texts} texts, {est.total_tokens} tok "
                f"in {est.elapsed_s:.2f}s ({est.tok_per_sec:.1f} tok/s), npu_dispatches=+{est.npu_dispatches}",
                flush=True,
            )
            return {
                "data": [
                    {"object": "embedding", "embedding": vecs[i].tolist(), "index": i}
                    for i in range(vecs.shape[0])
                ],
                "prompt_tokens": est.total_tokens,
                "total_tokens": est.total_tokens,
            }

    def close(self) -> None:
        self.runner.close()
        self.backend.close()


def make_handler(engine: NpuChatEngine):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _send_json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Encoding", "identity")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("/v1/models", "/models"):
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_id,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "amd-xdna2-npu-deli",
                            }
                        ],
                    },
                )
            elif self.path.rstrip("/") in ("/health", "/v1/health"):
                self._send_json(200, {"status": "ok", "model": engine.model_id, "npu_stats": engine.backend.stats()})
            else:
                self._send_json(404, {"error": f"Unknown path {self.path}"})

        def do_POST(self) -> None:
            path = self.path.rstrip("/")
            if path in ("/tokenize", "/v1/tokenize"):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                msgs = req.get("messages")
                if isinstance(engine.runner, BasilNPURunner):
                    norm_msgs = _normalize_messages_for_template(
                        msgs if msgs else [{"role": "user", "content": str(req.get("content") or req.get("prompt") or "")}]
                    )
                    align_blk = engine.runner.block_size if engine.runner.align_prompt_to_block else None
                    ids = engine.runner.tokenizer.format_messages(
                        norm_msgs, think=engine.enable_thinking, align_block=align_blk
                    )
                else:
                    if msgs:
                        norm_msgs = _normalize_messages_for_template(msgs)
                        try:
                            txt = engine.tokenizer.apply_chat_template(
                                norm_msgs,
                                tokenize=False,
                                add_generation_prompt=True,
                                enable_thinking=engine.enable_thinking,
                            )
                        except Exception:
                            txt = engine.tokenizer.apply_chat_template(
                                norm_msgs, tokenize=False, add_generation_prompt=True
                            )
                    else:
                        txt = str(req.get("content") or req.get("prompt") or "")
                    ids = engine.tokenizer.encode(txt, add_special_tokens=False)
                self._send_json(200, {"count": len(ids), "tokens": ids, "model": engine.model_id})
                return
            if path in ("/v1/embeddings", "/embeddings"):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                req = json.loads(raw.decode("utf-8"))
                inp = req.get("input", [])
                if isinstance(inp, (str, dict)):
                    inputs = [inp]
                elif isinstance(inp, list):
                    inputs = [x if isinstance(x, dict) else str(x) for x in inp]
                else:
                    self._send_json(400, {"error": "input must be string, object, or list"})
                    return
                dims = req.get("dimensions")
                instruct = req.get("prefix") if req.get("prefix") is not None else req.get("instruct")
                normalize = bool(req.get("normalize", True))
                try:
                    res = engine.embed(inputs, dimensions=dims, instruct=instruct, normalize=normalize)
                except RuntimeError as e:
                    self._send_json(400, {"error": str(e)})
                    return
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": res["data"],
                        "model": engine.model_id,
                        "usage": {
                            "prompt_tokens": res["prompt_tokens"],
                            "total_tokens": res["total_tokens"],
                        },
                    },
                )
                return
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": f"Unknown path {self.path}"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            req = json.loads(raw.decode("utf-8"))

            messages = req.get("messages", [])
            tools = req.get("tools")
            stream = bool(req.get("stream", False))
            max_tokens = req.get("max_completion_tokens") or req.get("max_tokens")
            temperature = float(req.get("temperature", 0.2) or 0.0)
            top_p = float(req.get("top_p", 0.95) or 0.95)

            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if not stream:
                res = engine.generate(
                    messages=messages,
                    tools=tools,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                )
                usage = {
                    "prompt_tokens": res["prompt_tokens"],
                    "completion_tokens": res["completion_tokens"],
                    "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
                }
                msg: Dict[str, Any] = {"role": "assistant", "content": res["content"] or None}
                if res["tool_calls"]:
                    msg["tool_calls"] = res["tool_calls"]
                elif msg["content"] is None:
                    msg["content"] = ""
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": engine.model_id,
                        "choices": [{"index": 0, "message": msg, "finish_reason": res["finish_reason"]}],
                        "usage": usage,
                    },
                )
                return

            # OpenAI SSE streaming response: send headers + initial role chunk immediately so Goose never times out!
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def _emit(payload: dict) -> None:
                self.wfile.write(f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode("utf-8"))
                self.wfile.flush()

            def _keepalive() -> None:
                try:
                    self.wfile.write(b": npu-working\n\n")
                    self.wfile.flush()
                except Exception:
                    pass

            _emit(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": engine.model_id,
                    "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                }
            )

            res = engine.generate(
                messages=messages,
                tools=tools,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                on_progress=_keepalive,
            )
            usage = {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
            }

            if res["content"]:
                _emit(
                    {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": engine.model_id,
                        "choices": [{"index": 0, "delta": {"content": res["content"]}, "finish_reason": None}],
                    }
                )
            if res["tool_calls"]:
                for idx, tc in enumerate(res["tool_calls"]):
                    _emit(
                        {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": engine.model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "tool_calls": [
                                            {
                                                "index": idx,
                                                "id": tc["id"],
                                                "type": "function",
                                                "function": tc["function"],
                                            }
                                        ]
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                    )
            _emit(
                {
                    "id": cid,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": engine.model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": res["finish_reason"]}],
                    "usage": usage,
                }
            )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser(description="OpenAI-compatible AMD XDNA2 NPU Server for Goose")
    ap.add_argument("--model", choices=list(MODEL_SPECS.keys()), default="dory")
    ap.add_argument("--model-dir", type=Path, default=None, help="NPU checkpoint folder (or .gguf file for Nanbeige)")
    ap.add_argument("--tokenizer-dir", type=Path, default=None, help="Optional tokenizer folder when serving a .gguf file")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18340)
    ap.add_argument("--loops", type=int, default=None, help="Recurrent loops (default: 4 for Basil, 2 for Dory/Nanbeige)")
    ap.add_argument("--kv-mode", choices=["per_loop", "last_loop", "compress_anchor", "compress_anchor4"], default="last_loop")
    ap.add_argument("--basil-mode", choices=sorted(BASIL_DECODE_PRESETS.keys()), default="gated_of")
    ap.add_argument("--mode", choices=["fast", "mechinterp"], default="fast", help="fast: low-CPU non-mechinterp pure NPU+RAM mode; mechinterp: full deli-slice hooks")
    ap.add_argument("--think", action="store_true")
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()

    mdir = args.model_dir or (DEFAULT_MODELS_ROOT / MODEL_SPECS[args.model]["dir_name"])
    engine = NpuChatEngine(
        model_key=args.model,
        model_dir=mdir,
        n_loops=args.loops,
        kv_mode=args.kv_mode,
        enable_thinking=args.think,
        default_max_tokens=args.max_tokens,
        fast_mode=(args.mode == "fast"),
        basil_mode=args.basil_mode,
        tokenizer_dir=args.tokenizer_dir,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    print(f"[npu-server] Listening on http://{args.host}:{args.port}/v1 (model={engine.model_id})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()


if __name__ == "__main__":
    main()
