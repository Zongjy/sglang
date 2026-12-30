"""HTTP/SSE adapter used by the unchanged spec_dec benchmark client."""

import asyncio
import json
import math
import queue
import uuid
from contextlib import aclosing, asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .cuda_graph import execution_config


def sampling_options(params):
    temperature = params.get("temperature", 0)
    top_k = params.get("top_k", -1)
    top_p = params.get("top_p", 1)
    min_p = params.get("min_p", 0)
    if type(temperature) not in (float, int) or not 0 <= temperature <= 3.4028234663852886e38:
        raise HTTPException(400, "temperature must be finite and nonnegative in FP32")
    if type(top_k) is not int or not -1 <= top_k <= 2**31 - 1:
        raise HTTPException(400, "top_k must be -1, zero, or a positive int32")
    if type(top_p) not in (float, int) or not 0 < top_p <= 1:
        raise HTTPException(400, "top_p must be in (0, 1]")
    if type(min_p) not in (float, int) or not 0 <= min_p <= 1:
        raise HTTPException(400, "min_p must be in [0, 1]")
    if temperature < 1e-6 or top_k == 1:
        return None
    return (float(temperature), max(0, top_k), float(top_p), float(min_p))


class Frontend:
    def __init__(self, args, tokenizer, commands, events, processes):
        self.args, self.tokenizer, self.commands, self.events, self.processes = (
            args,
            tokenizer,
            commands,
            events,
            processes,
        )
        self.ready = False
        self.error = None
        self.active = {}
        self.pending_metrics = {}

    async def pump(self):
        while True:
            try:
                event = await asyncio.to_thread(self.events.get, True, 0.2)
            except queue.Empty:
                if self.error is None and any(
                    p.exitcode is not None for p in self.processes
                ):
                    event = dict(type="fatal", error="a target model worker exited")
                else:
                    continue
            kind = event["type"]
            if kind == "ready":
                self.ready = True
            elif kind == "fatal":
                self.ready = False
                self.error = event["error"]
                for channel in self.active.values():
                    channel.put_nowait(event)
                for future in self.pending_metrics.values():
                    if not future.done():
                        future.set_exception(RuntimeError(self.error))
            elif kind == "metrics":
                future = self.pending_metrics.get(event["nonce"])
                if future is not None and not future.done():
                    future.set_result(event["values"])
            elif kind == "tokens":
                channel = self.active.get(event["rid"])
                if channel is not None:
                    channel.put_nowait(event)
            elif kind == "tokens_batch":
                for rid, delta_ids, meta in event["items"]:
                    channel = self.active.get(rid)
                    if channel is not None:
                        channel.put_nowait(
                            dict(type="tokens_delta", delta_ids=delta_ids, meta_info=meta)
                        )

    def app(self):
        @asynccontextmanager
        async def lifespan(app):
            task = asyncio.create_task(self.pump())
            try:
                yield
            finally:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass

        app = FastAPI(lifespan=lifespan)

        @app.get("/model_info")
        @app.get("/get_server_info")
        async def info():
            if not self.ready:
                raise HTTPException(503, self.error or "model workers are starting")
            return dict(
                model_path=self.args.model,
                max_running_requests=self.args.max_running_requests,
                execution_mode=self.args.execution_mode,
                verify_cut=self.args.verify_cut,
                execution=execution_config(self.args),
                ignore_eos="optional",
            )

        async def request_metrics(kind):
            if not self.ready:
                raise HTTPException(503, "model workers are starting")
            nonce = uuid.uuid4().hex
            future = asyncio.get_running_loop().create_future()
            self.pending_metrics[nonce] = future
            self.commands.put(dict(type=kind, nonce=nonce))
            try:
                return await asyncio.wait_for(future, timeout=30)
            finally:
                self.pending_metrics.pop(nonce, None)

        @app.get("/diagnostics")
        async def diagnostics():
            return await request_metrics("stats")

        @app.post("/reset_metrics")
        async def reset_metrics():
            if self.args.execution_mode != "psd_tbo":
                raise HTTPException(400, "metrics reset requires psd_tbo")
            return await request_metrics("reset_metrics")

        @app.post("/generate")
        async def generate(request: Request):
            if not self.ready:
                raise HTTPException(503, self.error or "models not ready")
            body = await request.json()
            params = body.get("sampling_params", {})
            slo = body.get("tpot_slo_ms")
            if slo is not None and (isinstance(slo, bool) or not isinstance(slo, (int, float))
                                    or not math.isfinite(slo) or slo <= 0):
                raise HTTPException(400, "tpot_slo_ms must be finite and positive")
            limit = params.get("max_new_tokens")
            if (
                not isinstance(body.get("text"), str)
                or type(limit) is not int
                or not 1 <= limit <= max(32, self.args.max_tokens)
            ):
                raise HTTPException(
                    400, "text and a supported positive max_new_tokens are required"
                )
            ignore_eos = params.get("ignore_eos", True)
            if not isinstance(ignore_eos, bool):
                raise HTTPException(400, "ignore_eos must be a boolean")
            sampling = sampling_options(params)
            from ..block_proposer.protocol import draft_capabilities

            if sampling is not None and (
                self.args.execution_mode != "psd_tbo"
                or not draft_capabilities(self.args).is_dflash_family
            ):
                raise HTTPException(400, "random sampling requires chain DFlash TBO")
            tokens = await asyncio.to_thread(
                self.tokenizer.encode, body["text"], add_special_tokens=False
            )
            if (
                not tokens
                or len(tokens)
                + limit
                + self.args.block_size
                > self.args.context_capacity
            ):
                raise HTTPException(400, "request exceeds context capacity")
            rid = uuid.uuid4().hex
            channel = asyncio.Queue()
            self.active[rid] = channel
            self.commands.put(
                dict(
                    type="request",
                    rid=rid,
                    tokens=tokens,
                    limit=limit,
                    ignore_eos=ignore_eos,
                    sampling=sampling,
                    tpot_slo_ms=slo,
                )
            )

            is_stream = bool(body.get("stream", False))

            async def outputs():
                finished = False
                accumulated_ids = []
                try:
                    while True:
                        event = await channel.get()
                        if event["type"] == "fatal":
                            raise RuntimeError(event["error"])
                        meta = event["meta_info"]
                        finished = meta["finish_reason"] is not None
                        if event["type"] == "tokens_delta":
                            accumulated_ids.extend(event["delta_ids"])
                            if not is_stream and not finished:
                                continue
                            out_ids = list(accumulated_ids)
                        else:
                            out_ids = event["output_ids"]
                            if not is_stream and not finished:
                                continue
                        text = self.tokenizer.decode(
                            out_ids, skip_special_tokens=True
                        )
                        yield dict(
                            text=text, output_ids=out_ids, meta_info=meta
                        )
                        if finished:
                            break
                finally:
                    self.active.pop(rid, None)
                    if not finished:
                        self.commands.put(dict(type="cancel", rid=rid))

            if body.get("stream", False):

                async def stream():
                    async with aclosing(outputs()) as iterator:
                        async for item in iterator:
                            yield "data: " + json.dumps(item) + "\n\n"
                    yield "data: [DONE]\n\n"

                return StreamingResponse(stream(), media_type="text/event-stream")
            result = None
            async for item in outputs():
                result = item
            return JSONResponse(result)

        return app
