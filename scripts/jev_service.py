#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Jev-Style 0.8B 意图判定 sidecar。

启动：
    python scripts/jev_service.py --host 127.0.0.1 --port 8010

模型目录默认：
    eval-data/jev/model/Jev-Style-0.8B-Decision-v3
可用环境变量 JEV_MODEL_DIR 覆盖；GPU 用 JEV_DEVICE=cuda，CPU 用 cpu。

接口：
    POST /decide  {"question": "..."} -> {"related": true, "intent": "...", "confidence": 0.98, ...}
    GET  /health
"""
import argparse
import json
import os
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.getenv(
    "JEV_MODEL_DIR",
    str(ROOT / "eval-data" / "jev" / "model" / "Jev-Style-0.8B-Decision-v3"),
))
sys.path.insert(0, str(MODEL_DIR))
from jev_style_decision import JevStyleDecision  # noqa: E402

Q_MAIN = {
    "t": "choice",
    "ins": "判断这条用户输入是否需要检索知识库才能回答",
    "crit": {
        "retrieve": "需要查阅知识库（园区/农业业务文档）中的事实、流程、概念、对比、文档内容",
        "no_retrieve": "不需要：打招呼、闲聊、情绪表达、设备指令、实时信息（天气/新闻/时间）、询问系统能力",
    },
}

Q_BIZ = {
    "t": "choice",
    "ins": "这条输入属于哪一类？",
    "crit": {
        "business": "在问园区/农业/运维的具体业务对象或知识：设备、故障码/编号、资产、生产区、服务器、网络、流程规范、灌溉/施肥/病虫害等农业技术",
        "other": "不是上面那类：纯闲聊、个人生活、情绪表达、家居或语音设备控制指令、问天气/时间/新闻",
    },
}

MODEL = None


def load_model():
    global MODEL
    if MODEL is None:
        device = os.getenv("JEV_DEVICE") or None
        MODEL = JevStyleDecision(str(MODEL_DIR), device=device)
    return MODEL


def decide(question: str):
    model = load_model()
    started = time.perf_counter()

    main = model.decide(question, Q_MAIN)
    if main["answer"] == "retrieve":
        related = True
        confidence = float(main.get("top_probability", 0.0))
        intent = "知识问答"
    else:
        aux = model.decide(question, Q_BIZ)
        related = aux["answer"] == "business"
        confidence = float(aux.get("top_probability", 0.0))
        intent = "知识问答" if related else "闲聊与通用问答"

    latency_ms = int((time.perf_counter() - started) * 1000)
    return {
        "related": related,
        "intent": intent,
        "confidence": round(confidence, 6),
        "latency_ms": latency_ms,
        "model": "Jev-Style-0.8B-Decision-v3",
        "reasoning": "Jev 双问级联：main=%s, confidence=%.3f" % (main["answer"], confidence),
    }


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send(200, {"status": "ok", "model": str(MODEL_DIR)})
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/decide":
            self._send(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            question = (payload.get("question") or "").strip()
            if not question:
                self._send(400, {"error": "question is empty"})
                return
            self._send(200, decide(question))
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"error": str(exc)})

    def log_message(self, fmt, *args):
        sys.stderr.write("[jev] " + fmt % args + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8010)
    args = parser.parse_args()
    load_model()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print("Jev intent service listening on http://%s:%d" % (args.host, args.port))
    server.serve_forever()


if __name__ == "__main__":
    main()
