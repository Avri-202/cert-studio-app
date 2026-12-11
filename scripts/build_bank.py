import hashlib
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib import error, request

BANKS_DIR = Path("banks")
MANIFEST_PATH = BANKS_DIR / "manifest.json"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

CANDIDATE_MODELS = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_MODELS",
        "gemini-3.5-flash-lite,gemini-3.5-flash,gemini-3-flash-preview,gemini-2.5-pro",
    ).split(",")
    if m.strip()
]
QUESTIONS_PER_TRACK = int(os.environ.get("QUESTIONS_PER_TRACK", "20"))
FOCUS_TOPIC = os.environ.get("FOCUS_TOPIC", "").strip()
TARGET_TRACK = os.environ.get("TARGET_TRACK", "both").strip().lower()

TRACK_SPECS = {
    "aws": {
        "name": "AWS Certified Solutions Architect - Associate (SAA-C03)",
        "domains": {
            "d1": "Design Secure Architectures (IAM, Organizations, SCPs, KMS, Secrets Manager, VPC Endpoints, WAF, Shield, GuardDuty, CloudFront OAC)",
            "d2": "Design Resilient Architectures (Multi-AZ, Read Replicas, Aurora Global DB, SQS/SNS decoupling, Auto Scaling, Route 53 failover, Backup, DR Pilot Light/Warm Standby, S3 Object Lock)",
            "d3": "Design High-Performing Architectures (ALB/NLB/GWLB, DAX, ElastiCache, EFS, FSx for Windows/Lustre, Cluster/Spread/Partition Placement Groups, EFA, Global Accelerator, Data Firehose, RDS Proxy)",
            "d4": "Design Cost-Optimized Architectures (Compute vs EC2 Instance Savings Plans, Spot/Fargate Spot, S3 Lifecycle & Intelligent-Tiering, Gateway VPC Endpoints vs NAT Gateway, Graviton, Redshift Serverless)",
        },
    },
    "terraform": {
        "name": "HashiCorp Certified: Terraform Associate (003 / 004)",
        "domains": {
            "t1": "IaC Concepts & Terraform Workflow (declarative vs imperative, multi-cloud providers, init/plan/apply/destroy, .terraform.lock.hcl vs .terraform/, multi-file root module merging)",
            "t2": "Terraform State & Remote Backends (S3 backend, DynamoDB LockID vs use_lockfile, sensitive values stored plaintext in state, CLI workspaces env:/ prefix, terraform_remote_state data source)",
            "t3": "Configuration, Modules & Expressions (for_each vs count, moved blocks, lifecycle create_before_destroy/prevent_destroy/ignore_changes, variable validation blocks, pessimistic constraints ~>, merge/concat/zipmap functions)",
            "t4": "CLI Operations, Drift & HCP Terraform (plan -refresh-only, declarative import blocks with -generate-config-out, apply -replace vs deprecated taint, saved tfplan files, HCP Terraform VCS speculative plans, Sentinel/OPA policy sets)",
        },
    },
}


def normalize_text(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def slugify_topic(topic: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")
    return slug[:28] if slug else "general"


def load_manifest() -> dict[str, list[str]]:
    if MANIFEST_PATH.exists():
        try:
            data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
            return {
                "aws": list(data.get("aws", [])),
                "terraform": list(data.get("terraform", [])),
            }
        except Exception as exc:
            print(f"[WARN] Failed reading manifest.json, recreating: {exc}")
    return {"aws": [], "terraform": []}


def load_existing_questions(manifest: dict[str, list[str]]) -> tuple[set[str], set[str], dict[str, dict[str, int]]]:
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    domain_counts: dict[str, dict[str, int]] = {
        "aws": {d: 0 for d in TRACK_SPECS["aws"]["domains"]},
        "terraform": {d: 0 for d in TRACK_SPECS["terraform"]["domains"]},
    }

    for track, paths in manifest.items():
        for rel_path in paths:
            p = Path(rel_path)
            if not p.exists():
                continue
            try:
                items = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(items, dict):
                    items = items.get("questions", [])
                for q in items:
                    qid = str(q.get("id", "")).strip()
                    prompt = str(q.get("prompt", "")).strip()
                    dom = str(q.get("domain", "")).strip()
                    if qid:
                        seen_ids.add(qid)
                    if prompt:
                        seen_prompts.add(normalize_text(prompt))
                    if track in domain_counts and dom in domain_counts[track]:
                        domain_counts[track][dom] += 1
            except Exception as exc:
                print(f"[WARN] Could not parse {rel_path}: {exc}")

    return seen_ids, seen_prompts, domain_counts


def call_gemini_chunk(track: str, domain_counts: dict[str, int], count: int, focus_topic: str = "") -> list[dict[str, Any]]:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY environment variable is missing.")

    spec = TRACK_SPECS[track]
    sorted_domains = sorted(spec["domains"].items(), key=lambda kv: domain_counts.get(kv[0], 0))
    domain_guide = "\n".join([f"- {d_id}: {desc}" for d_id, desc in sorted_domains])

    if focus_topic:
        scope_instruction = (
            f"FOCUS TOPIC REQUIREMENT:\n"
            f"ALL {count} questions MUST specifically test deep architectural knowledge, edge cases, CLI/API nuances, and real-world troubleshooting around the topic:\n"
            f"\"{focus_topic}\"\n"
            f"Assign each question to the single most fitting domain ID from the list below:"
        )
    else:
        scope_instruction = (
            f"Generate exactly {count} brand-new, non-trivial scenario questions distributed across these domains "
            f"(prioritize domains listed first):"
        )

    prompt_text = f"""
You are a senior Cloud & DevOps certification exam author creating realistic, high-difficulty scenario-based practice questions for:
{spec["name"]}

{scope_instruction}
{domain_guide}

Strict requirements:
1. Every question must present a realistic production engineering scenario with clear constraints (e.g., RPO/RTO, least operational overhead, lowest cost, zero downtime, Terraform >= 1.5/1.10 modern CLI syntax).
2. Each question must have 4 plausible options, with EXACTLY ONE option having "correct": true and the other three having "correct": false.
3. Every option must include a concise, technically accurate "reason" explaining why it is right or why it is a distractor.
4. Include a sharp 1-sentence "ruleOfThumb" summarizing the exam takeaway.
5. Do NOT use Markdown formatting inside JSON string values.
6. Return ONLY a valid JSON array matching this exact schema:
[
  {{
    "domain": "{sorted_domains[0][0]}",
    "prompt": "Scenario question ending with a question mark?",
    "options": [
      {{ "text": "Option A", "correct": true, "reason": "Why A is correct." }},
      {{ "text": "Option B", "correct": false, "reason": "Why B is wrong." }},
      {{ "text": "Option C", "correct": false, "reason": "Why C is wrong." }},
      {{ "text": "Option D", "correct": false, "reason": "Why D is wrong." }}
    ],
    "ruleOfThumb": "Short exam rule of thumb."
  }}
]
""".strip()

    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "temperature": 0.75,
            "responseMimeType": "application/json",
        },
    }
    body = json.dumps(payload).encode("utf-8")

    last_err: Exception | None = None
    for model_name in CANDIDATE_MODELS:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={GEMINI_API_KEY}"
        for attempt in range(1, 3):
            req = request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
            try:
                with request.urlopen(req, timeout=90) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                    text_out = raw["candidates"][0]["content"]["parts"][0]["text"]
                    parsed = json.loads(text_out)
                    if not isinstance(parsed, list):
                        raise ValueError("Expected JSON array from Gemini.")
                    print(f"[OK] Model {model_name} returned {len(parsed)} items.")
                    return parsed
            except error.HTTPError as http_err:
                last_err = http_err
                err_detail = http_err.read().decode("utf-8", errors="replace")
                print(f"[WARN] {model_name} HTTP {http_err.code} (try {attempt}/2): {err_detail[:220]}")
                if http_err.code == 404:
                    break
                if http_err.code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(5)
                    continue
                break
            except Exception as exc:
                last_err = exc
                print(f"[WARN] {model_name} error (try {attempt}/2): {exc}")
                if attempt < 2:
                    time.sleep(4)
                    continue
                break

    if last_err:
        raise last_err
    return []


def validate_and_clean(
    raw_items: list[dict[str, Any]],
    track: str,
    date_tag: str,
    start_idx: int,
    seen_ids: set[str],
    seen_prompts: set[str],
) -> list[dict[str, Any]]:
    valid_domains = set(TRACK_SPECS[track]["domains"].keys())
    default_domain = sorted(valid_domains)[0]
    cleaned: list[dict[str, Any]] = []

    for offset, item in enumerate(raw_items):
        if not isinstance(item, dict):
            continue
        prompt = str(item.get("prompt", "")).strip()
        domain = str(item.get("domain", default_domain)).strip()
        if domain not in valid_domains:
            domain = default_domain

        options = item.get("options", [])
        if len(prompt) < 30 or not isinstance(options, list) or len(options) != 4:
            continue

        correct_count = sum(1 for o in options if isinstance(o, dict) and o.get("correct") is True)
        if correct_count != 1:
            continue

        norm_options = []
        valid_opts = True
        for o in options:
            otext = str(o.get("text", "")).strip()
            oreason = str(o.get("reason", "")).strip()
            if not otext or not oreason:
                valid_opts = False
                break
            norm_options.append({
                "text": otext,
                "correct": bool(o.get("correct") is True),
                "reason": oreason,
            })
        if not valid_opts:
            continue

        norm_prompt = normalize_text(prompt)
        if norm_prompt in seen_prompts:
            continue

        short_hash = hashlib.sha1(norm_prompt.encode("utf-8")).hexdigest()[:6]
        qid = f"{track}-{date_tag}-{start_idx + offset:02d}-{short_hash}"
        if qid in seen_ids:
            continue

        rule = str(item.get("ruleOfThumb", "")).strip() or "Match the solution to the strictest architectural constraint in the prompt."
        seen_ids.add(qid)
        seen_prompts.add(norm_prompt)
        cleaned.append({
            "id": qid,
            "domain": domain,
            "prompt": prompt,
            "options": norm_options,
            "ruleOfThumb": rule,
        })

    return cleaned


def main() -> int:
    BANKS_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()
    seen_ids, seen_prompts, domain_counts = load_existing_questions(manifest)
    date_tag = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M")
    any_added = False

    if TARGET_TRACK in ("aws", "terraform"):
        tracks_to_run = [TARGET_TRACK]
    else:
        tracks_to_run = ["aws", "terraform"]

    topic_slug = slugify_topic(FOCUS_TOPIC) if FOCUS_TOPIC else ""

    for track in tracks_to_run:
        label = f"{track.upper()} (topic: {FOCUS_TOPIC})" if FOCUS_TOPIC else track.upper()
        print(f"=== Building new batch for track: {label} ===")
        batch_questions: list[dict[str, Any]] = []

        remaining = QUESTIONS_PER_TRACK
        while remaining > 0:
            chunk_size = min(10, remaining)
            raw_ai = call_gemini_chunk(track, domain_counts[track], chunk_size, focus_topic=FOCUS_TOPIC)
            clean_ai = validate_and_clean(
                raw_ai,
                track,
                date_tag,
                start_idx=len(batch_questions) + 1,
                seen_ids=seen_ids,
                seen_prompts=seen_prompts,
            )
            for q in clean_ai:
                domain_counts[track][q["domain"]] = domain_counts[track].get(q["domain"], 0) + 1
            batch_questions.extend(clean_ai)
            remaining -= chunk_size
            if remaining > 0:
                time.sleep(2)

        if not batch_questions:
            print(f"[WARN] No new valid questions produced for {track}.")
            continue

        file_prefix = f"{track}-topic-{topic_slug}" if topic_slug else f"{track}-auto"
        out_file = BANKS_DIR / f"{file_prefix}-{date_tag}.json"
        out_file.write_text(json.dumps(batch_questions, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        rel_str = out_file.as_posix()
        if rel_str not in manifest[track]:
            manifest[track].append(rel_str)
        any_added = True
        print(f"[OK] Saved {len(batch_questions)} questions -> {rel_str}")

    if any_added:
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"[OK] Updated {MANIFEST_PATH}")
    else:
        print("[ERROR] Pipeline finished without adding any questions.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
