"""LLM judge: every scan's decoded barcodes go to the LLM, which says whether the scan was good (else
retry), which SKUs match the task, and whether the task is complete. No ground truth."""
import json
from dataclasses import dataclass

JUDGE_SYSTEM = """You supervise an inventory drone that scans barcode labels on warehouse shelves.
For each scan you get the operator task, the target products with their 2-digit SKU prefixes, the scan
(decoded 8-digit SKUs with estimated 3D positions, and the number of barcodes that were seen but could not
be decoded = read errors), everything found so far, and how many planned scan positions remain.
Return ONLY a JSON object:
{"scan_ok": true/false, "retry_reason": "", "matches": [decoded SKUs from THIS scan that match the task],
 "task_complete": true/false, "summary": "one short sentence for the operator log"}
Rules:
- scan_ok = false if read_errors > 0 (blurred, cut-off or unreadable labels): the drone will retry
  from a slightly different position. Otherwise true.
- A SKU matches when its first 2 digits are one of the target prefixes. Never invent SKUs.
- task_complete = true only when the task is fully satisfied: for "find all" tasks that means no planned
  scan positions remain; for "find one/any" tasks one match is enough."""


@dataclass
class Verdict:
    scan_ok: bool
    retry_reason: str
    matches: list
    task_complete: bool
    summary: str
    raw: dict


def judge_scan(llm, task: str, prefixes: list, products: list, scan: dict, found: list, remaining: int) -> Verdict:
    payload = {"task": task, "target_products": products, "target_prefixes": prefixes, "scan": scan,
               "found_so_far": found[-40:], "n_found_so_far": len(found), "planned_positions_remaining": remaining}
    r = llm.chat_json(JUDGE_SYSTEM, json.dumps(payload))
    decoded = {c["sku"] for c in scan.get("decoded", [])}
    matches = [str(s) for s in r.get("matches", []) if str(s) in decoded]       # never trust invented SKUs
    return Verdict(bool(r.get("scan_ok", scan.get("read_errors", 0) == 0)), str(r.get("retry_reason", "")),
                   matches, bool(r.get("task_complete", False)), str(r.get("summary", ""))[:160], r)
