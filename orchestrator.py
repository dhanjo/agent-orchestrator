#!/usr/bin/env python3
"""
Agent Orchestrator for VPS — Pure A2A Protocol
Coordinates Security Agent (port 8000) and Report Agent (port 8100)
using Google's Agent-to-Agent (A2A) JSON-RPC protocol.
"""

import argparse
import asyncio
import json
import sys
import textwrap
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx

SECURITY_URL = "http://localhost:8000"
REPORT_URL = "http://localhost:8100"
REPORTS_DIR = "/workspace/agents/reports"


def _make_jsonrpc(method: str, params: dict, req_id: Any = None) -> dict:
    return {"jsonrpc": "2.0", "method": method, "params": params, "id": req_id or str(uuid.uuid4())}


def _extract_text_from_task(task: dict) -> str:
    """Extract readable text from an A2A Task result."""
    parts = []
    # Status message
    status = task.get("status") or {}
    msg = status.get("message") or {}
    for part in msg.get("parts", []):
        if part.get("type") == "text":
            parts.append(part.get("text", ""))
    # Artifacts
    for artifact in task.get("artifacts", []):
        for part in artifact.get("parts", []):
            if part.get("type") == "text":
                parts.append(part.get("text", ""))
    return "\n".join(parts).strip()


def _a2a_text_message(text: str) -> dict:
    return {"message": {"role": "user", "parts": [{"type": "text", "text": text}]}}


def _a2a_data_message(target: str, findings_json: dict) -> dict:
    return {
        "message": {
            "role": "user",
            "parts": [
                {"type": "text", "text": target},
                {"type": "data", "data": {"findings_json": findings_json}},
            ],
        }
    }


class A2AClient:
    """Generic A2A JSON-RPC client."""

    def __init__(self, base_url: str, name: str):
        self.base_url = base_url.rstrip("/")
        self.name = name
        self.a2a_endpoint = f"{self.base_url}/a2a"  # Security Agent uses /a2a
        # Report Agent uses POST / directly (not /a2a)
        if ":8100" in base_url:
            self.a2a_endpoint = self.base_url

    async def send(self, method: str, params: dict, timeout: float = 120.0) -> dict:
        """Send JSON-RPC request and return the Task or raw result."""
        payload = _make_jsonrpc(method, params)
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as client:
            resp = await client.post(self.a2a_endpoint, json=payload)
            resp.raise_for_status()
            data = resp.json()

        if "error" in data:
            raise RuntimeError(f"{self.name} A2A error: {data['error']}")

        return data.get("result", data)

    async def send_subscribe(
        self, method: str, params: dict, timeout: float = 300.0
    ) -> AsyncIterator[dict]:
        """Send JSON-RPC request and stream SSE events."""
        payload = _make_jsonrpc(method, params)
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as client:
            async with client.stream("POST", self.a2a_endpoint, json=payload) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if line.startswith("data: "):
                        data = line[6:]
                        if data == "[DONE]":
                            break
                        try:
                            yield json.loads(data)
                        except json.JSONDecodeError:
                            yield {"raw": data}

    async def fetch_agent_card(self) -> dict:
        """GET /.well-known/agent.json"""
        async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as client:
            resp = await client.get(f"{self.base_url}/.well-known/agent.json")
            resp.raise_for_status()
            return resp.json()

    async def health(self) -> dict:
        async with httpx.AsyncClient(timeout=httpx.Timeout(5.0)) as client:
            resp = await client.get(f"{self.base_url}/health")
            resp.raise_for_status()
            return resp.json()


class Orchestrator:
    def __init__(self):
        self.security = A2AClient(SECURITY_URL, "Security Agent")
        self.report = A2AClient(REPORT_URL, "Report Agent")
        self.history: list[dict] = field(default_factory=list)

    # ── Security Agent ────────────────────────────────────────────────────────

    async def security_scan(self, query: str, timeout: float = 120.0) -> dict:
        """Send A2A tasks/send to Security Agent. Returns completed Task dict."""
        params = _a2a_text_message(query)
        print(f"\n🔍  [A2A → Security] Sending task: {query[:60]}...")
        task = await self.security.send("tasks/send", params, timeout=timeout)
        return task

    async def security_stream(self, query: str, timeout: float = 300.0) -> AsyncIterator[dict]:
        """Stream A2A tasks/sendSubscribe from Security Agent."""
        params = _a2a_text_message(query)
        print(f"\n🔴  [A2A → Security] Streaming task: {query[:60]}...")
        async for event in self.security.send_subscribe("tasks/sendSubscribe", params, timeout=timeout):
            yield event

    # ── Report Agent ──────────────────────────────────────────────────────────

    async def report_generate(self, target: str, findings_json: dict) -> dict:
        """Send A2A tasks/send to Report Agent with findings data."""
        params = _a2a_data_message(target, findings_json)
        print(f"\n📝  [A2A → Report] Dispatching report generation: {target}")
        task = await self.report.send("tasks/send", params, timeout=60.0)
        return task

    async def report_get(self, task_id: str) -> dict:
        """Poll Report Agent tasks/get for status."""
        params = {"id": task_id}
        return await self.report.send("tasks/get", params, timeout=10.0)

    async def report_wait(self, task_id: str, poll_interval: float = 2.0) -> dict:
        """Block until Report Agent task is completed or failed."""
        while True:
            task = await self.report_get(task_id)
            state = task.get("status", {}).get("state", "unknown")
            if state in ("completed", "failed"):
                return task
            print(f"    ⏳  Report status: {state} ...")
            await asyncio.sleep(poll_interval)

    async def report_download_to_file(self, task_id: str, fmt: str = "pdf") -> str:
        """Download report from Report Agent and save to disk. Tries PDF first, falls back to markdown."""
        import os, datetime
        os.makedirs(REPORTS_DIR, exist_ok=True)

        formats_to_try = [fmt, "markdown"] if fmt != "markdown" else ["markdown"]

        for try_fmt in formats_to_try:
            endpoint = f"{self.report.base_url}/report/download/{task_id}/{try_fmt}"
            try:
                async with httpx.AsyncClient(timeout=30.0) as client:
                    resp = await client.get(endpoint)

                if resp.status_code == 503 and try_fmt == "pdf":
                    print(f"    ⚠️  PDF not available (WeasyPrint missing), trying markdown...")
                    continue
                resp.raise_for_status()
                break  # success
            except httpx.HTTPError:
                if try_fmt != formats_to_try[-1]:
                    continue
                raise

        ext = {"markdown": "md", "html": "html", "pdf": "pdf"}.get(try_fmt, try_fmt)
        ts = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
        filename = f"security-report-{ts}.{ext}"
        filepath = os.path.join(REPORTS_DIR, filename)

        mode = "wb" if try_fmt == "pdf" else "w"
        content = resp.content if try_fmt == "pdf" else resp.text
        with open(filepath, mode) as f:
            f.write(content)

        return filepath

    async def report_stream(self, target: str, findings_json: dict) -> AsyncIterator[dict]:
        """Stream A2A tasks/sendSubscribe from Report Agent."""
        params = _a2a_data_message(target, findings_json)
        print(f"\n📝  [A2A → Report] Streaming report generation: {target}")
        async for event in self.report.send_subscribe("tasks/sendSubscribe", params):
            yield event

    # ── Orchestration Pipelines ───────────────────────────────────────────────

    async def pipeline_scan_and_report(self, target: str, query: str):
        """
        Full A2A pipeline:
        1. tasks/send to Security Agent → get findings
        2. Parse artifacts from completed Security Task
        3. tasks/send to Report Agent with findings_json
        4. Poll tasks/get until report is ready
        5. Print report artifact
        """
        print(f"\n{'=' * 60}")
        print(f"  A2A PIPELINE: {target}")
        print(f"{'=' * 60}")

        # ── Step 1: Security Agent ──
        start = time.perf_counter()
        sec_task = await self.security_scan(query, timeout=120.0)
        sec_state = sec_task.get("status", {}).get("state", "unknown")

        if sec_state == "failed":
            print(f"\n❌  Security scan FAILED: {_extract_text_from_task(sec_task)}")
            return {"status": "failed", "stage": "security", "error": sec_task}

        sec_answer = _extract_text_from_task(sec_task)
        sec_elapsed = time.perf_counter() - start
        print(f"\n✅  [Security] Task {sec_task.get('id', '?')[:8]}... completed in {sec_elapsed:.2f}s")
        print(f"    Answer preview: {sec_answer[:200]}...")

        # ── Step 2: Build findings JSON for Report Agent ──
        findings_json = {
            "target": target,
            "security_agent_answer": sec_answer,
            "raw_task": sec_task,
        }

        # ── Step 3: Report Agent ──
        report_task = await self.report_generate(target, findings_json)
        report_state = report_task.get("status", {}).get("state", "unknown")
        report_id = report_task.get("id", "")

        if report_state == "completed":
            # Report Agent can complete immediately if findings_json is provided
            total_elapsed = time.perf_counter() - start
            report_answer = _extract_text_from_task(report_task)
            filepath = await self.report_download_to_file(report_id)
            print(f"\n🎉  [Report] Task {report_id[:8]}... completed immediately!")
            print(f"    Total pipeline time: {total_elapsed:.2f}s")
            print(f"    Saved to: {filepath}")
            print(f"\n{'─' * 60}")
            print(report_answer[:1000])
            print(f"{'─' * 60}")
            return {"status": "success", "filepath": filepath, "security_task": sec_task, "report_task": report_task}

        # ── Step 4: Poll if queued ──
        print(f"\n⏳  [Report] Task {report_id[:8]}... queued — polling...")
        final_task = await self.report_wait(report_id, poll_interval=2.0)
        total_elapsed = time.perf_counter() - start
        final_state = final_task.get("status", {}).get("state", "unknown")

        if final_state == "completed":
            report_answer = _extract_text_from_task(final_task)
            report_id = final_task.get("id", report_id)
            filepath = await self.report_download_to_file(report_id)
            print(f"\n🎉  [Report] Completed in {total_elapsed:.2f}s total")
            print(f"    Saved to: {filepath}")
            print(f"\n{'─' * 60}")
            print(report_answer[:1000])
            print(f"{'─' * 60}")
            return {"status": "success", "filepath": filepath, "security_task": sec_task, "report_task": final_task}
        else:
            print(f"\n❌  [Report] FAILED: {_extract_text_from_task(final_task)}")
            return {"status": "failed", "stage": "report", "error": final_task}

    async def pipeline_quick_scan(self, target: str, scan_type: str = "portscan"):
        """Single-step A2A scan via Security Agent, no report."""
        queries = {
            "portscan": f"Scan open ports on {target}",
            "subdomain": f"Enumerate subdomains for {target}",
            "dns": f"Analyze DNS records for {target}",
            "email": f"Check email security (SPF, DKIM, DMARC) for {target}",
            "vuln": f"Search CVE database for known vulnerabilities on {target}",
            "tech": f"Fingerprint web technologies on {target}",
        }

        query = queries.get(scan_type, scan_type)
        print(f"\n🔍  [A2A → Security] Quick scan: {scan_type} | {target}")

        task = await self.security_scan(query, timeout=120.0)
        answer = _extract_text_from_task(task)

        print(f"\n{'─' * 60}")
        print(answer)
        print(f"{'─' * 60}")
        return task

    async def pipeline_stream_scan(self, target: str, scan_type: str = "portscan"):
        """Stream A2A reasoning from Security Agent in real-time."""
        queries = {
            "portscan": f"Scan open ports on {target}",
            "subdomain": f"Enumerate subdomains for {target}",
        }
        query = queries.get(scan_type, scan_type)

        print(f"\n🔴  [A2A → Security] Streaming: {query}")
        print(f"{'─' * 60}")

        async for event in self.security_stream(query):
            # A2A SSE events can be TaskStatusUpdateEvent or TaskArtifactUpdateEvent
            if "result" in event:
                result = event["result"]
                status = result.get("status", {})
                state = status.get("state", "?")
                msg_parts = status.get("message", {}).get("parts", [])
                text = ""
                for part in msg_parts:
                    if part.get("type") == "text":
                        text = part.get("text", "")

                if text:
                    print(f"[{state.upper()}] {text[:120]}")
            elif "artifact" in event:
                artifact = event["artifact"]
                for part in artifact.get("parts", []):
                    if part.get("type") == "text":
                        print(f"[ARTIFACT] {part.get('text', '')[:200]}")
            else:
                print(f"[EVENT] {json.dumps(event)[:150]}")

        print(f"{'─' * 60}")
        print("✅ Stream complete.")

    async def health_check(self):
        """Check all agents via A2A Agent Cards + /health."""
        print("\n🩺  A2A Health Check")
        for client in (self.security, self.report):
            try:
                card = await client.fetch_agent_card()
                health = await client.health()
                name = card.get("name", "Unknown")
                skills = len(card.get("skills", []))
                print(f"    ✅ {name} ({client.name})")
                print(f"       Skills: {skills} | Health: {health}")
            except Exception as exc:
                print(f"    ❌ {client.name}: {exc}")


# ── CLI ───────────────────────────────────────────────────────────────────────

async def main():
    parser = argparse.ArgumentParser(description="Agent Orchestrator — A2A Protocol")
    parser.add_argument("command", choices=["health", "scan", "pipeline", "stream", "report"])
    parser.add_argument("target", nargs="?", help="Target domain/IP")
    parser.add_argument("--type", default="portscan", help="scan type for quick scan")
    parser.add_argument("--query", default="", help="Custom query for Security Agent")
    args = parser.parse_args()

    orch = Orchestrator()

    if args.command == "health":
        await orch.health_check()

    elif args.command == "scan":
        if not args.target:
            parser.error("scan requires a target")
        await orch.pipeline_quick_scan(args.target, args.type)

    elif args.command == "pipeline":
        if not args.target:
            parser.error("pipeline requires a target")
        query = args.query or f"Perform a full security assessment on {args.target}"
        await orch.pipeline_scan_and_report(args.target, query)

    elif args.command == "stream":
        if not args.target:
            parser.error("stream requires a target")
        await orch.pipeline_stream_scan(args.target, args.type)

    elif args.command == "report":
        if not args.target:
            parser.error("report requires a target")
        # Direct report generation with dummy findings (for testing)
        findings = {"target": args.target, "security_agent_answer": args.query or "No prior scan data."}
        task = await orch.report_generate(args.target, findings)
        print(json.dumps(task, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
