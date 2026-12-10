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
GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "").strip()

# שימוש במודל יציב ומהיר עם תמיכה מלאה ב-Structured JSON Output
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
QUESTIONS_PER_TRACK = int(os.environ.get("QUESTIONS_PER_TRACK", "20"))

TRACK_SPECS = {
    "aws": {
        "name": "AWS Certified Solutions Architect - Associate (SAA-C03)",
        "domains": {
            "d1": "Design Secure Architectures (IAM, Organizations, SCPs, KMS, Secrets Manager, VPC Endpoints, WAF, Shield, GuardDuty, CloudFront OAC)",
            "d2": "Design Resilient Architectures (Multi-AZ, Read Replicas, Aurora Global DB, SQS/SNS decoupling, Auto Scaling, Route 53 failover, Backup, DR Pilot Light/Warm Standby, S3 Object Lock)",
            "d3": "Design High-Performing Architectures (ALB/NLB/GWLB, DAX, ElastiCache, EFS, FSx for Windows/Lustre, Cluster/Spread/Partition Placement Groups, EFA, Global Accelerator, Data Firehose, RDS Proxy)",
            "d4": "Design Cost-Optimized Architectures (Compute vs EC2 Instance Savings Plans, Spot/Fargate Spot, S3 Lifecycle & Intelligent-Tiering, Gateway VPC Endpoints vs NAT Gateway, Graviton, Redshift Serverless)",
        },
        "opensource_sources": [],
    },
        "opensource_sources": [
            # מאגר קהילתי פתוח בפורמט Markdown לתרגול AWS SAA-C03
            "https://raw.githubusercontent.com/kananinirav/AWS-Certified-Solutions-Architect-Associate-Practice-Tests/master/practice-test/practice-test-1.md",
            "https://raw.githubusercontent.com/kananinirav/AWS-Certified-Solutions-Architect-Associate-Practice-Tests/master/practice-test/practice-test-2.md",
        ],
    },
    "terraform": {
        "name": "HashiCorp Certified: Terraform Associate (003 / 004)",
        "domains": {
            "t1": "IaC Concepts & Terraform Workflow (declarative vs imperative, multi-cloud providers, init/plan/apply/destroy, .terraform.lock.hcl vs .terraform/, multi-file root module merging)",
            "t2": "Terraform State & Remote Backends (S3 backend, DynamoDB LockID vs use_lockfile, sensitive values stored plaintext in state, CLI workspaces env:/ prefix, terraform_remote_state data source)",
            "t3": "Configuration, Modules & Expressions (for_each vs count, moved blocks, lifecycle create_before_destroy/prevent_destroy/ignore_changes, variable validation blocks, pessimistic constraints ~>, merge/concat/zipmap functions)",
            "t4": "CLI Operations, Drift & HCP Terraform (plan -refresh-only, declarative import blocks with -generate-config-out, apply -replace vs deprecated taint, saved tfplan files, HCP Terraform VCS speculative plans, Sentinel/OPA policy sets)",
        },
        "opensource_sources": [],
    },
}


def normalize_text(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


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


def http_get_text(url: str, timeout: int = 20) -> str | None:
    headers = {"User-Agent": "cert-studio-bank-builder/1.0"}
    if GITHUB_TOKEN and "githubusercontent.com" in url:
        headers["Authorization"] = f"Bearer {GITHUB_TOKEN}"
    req = request.Request(url, headers=headers)
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            if resp.status == 200:
                return resp.read().decode("utf-8", errors="replace")
    except Exception as exc:
        print(f"[INFO] Skipping source {url}: {exc}")
    return None


def parse_markdown_mcqs(md_text: str, track: str, seen_ids: set[str], seen_prompts: set[str], limit: int = 10) -> list[dict[str, Any]]:
    """
    מנסה לחלץ שאלות אמריקאיות ממאגרי Markdown פתוחים (פורמט שאלה + A/B/C/D + Correct Answer)
    """
    extracted: list[dict[str, Any]] = []
    # פיצול לפי מספרי שאלות נפוצים ב-Markdown (למשל "1. " או "### 1.")
    blocks = re.split(r"\n(?=(?:###\s*)?\d+\.\s+)", md_text)
    for block in blocks:
        if len(extracted) >= limit:
            break
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        if len(lines) < 6:
            continue

        prompt_line = re.sub(r"^(?:###\s*)?\d+\.\s+", "", lines[0]).strip()
        if len(prompt_line) < 45 or "?" not in prompt_line:
            continue

        opts: dict[str, str] = {}
        correct_letter = None
        for ln in lines[1:]:
            opt_match = re.match(r"^(?:-\s*\[\s*[xX ]\s*\]\s*)?([A-D])[\.\)]\s+(.+)$", ln)
            if opt_match:
                opts[opt_match.group(1)] = opt_match.group(2).strip()
            ans_match = re.search(r"(?:Correct\s*Answer|Answer)\s*[:\-]\s*([A-D])\b", ln, re.IGNORECASE)
            if ans_match:
                correct_letter = ans_match.group(1).upper()

        if len(opts) == 4 and correct_letter in opts:
            norm = normalize_text(prompt_line)
            if norm in seen_prompts:
                continue
            digest = hashlib.sha1(norm.encode("utf-8")).hexdigest()[:8]
            qid = f"{track}-oss-{digest}"
            if qid in seen_ids:
                continue

            # סיווג דומיין בסיסי לפי מילות מפתח
            low = prompt_line.lower()
            if any(k in low for k in ["iam", "kms", "encrypt", "waf", "security", "policy", "scp", "secret"]):
                dom = "d1"
            elif any(k in low for k in ["cost", "billing", "savings", "spot", "glacier", "lifecycle", "pricing"]):
                dom = "d4"
            elif any(k in low for k in ["latency", "throughput", "cache", "dax", "efs", "fsx", "hpc", "placement"]):
                dom = "d3"
            else:
                dom = "d2"

            formatted_options = []
            for letter in ["A", "B", "C", "D"]:
                is_corr = letter == correct_letter
                formatted_options.append({
                    "text": opts[letter],
                    "correct": is_corr,
                    "reason": (
                        "Matches AWS architectural best practices for the stated scenario requirements."
                        if is_corr
                        else "Does not satisfy all security, resilience, performance, or cost constraints in the prompt."
                    ),
                })

            seen_ids.add(qid)
            seen_prompts.add(norm)
            extracted.append({
                "id": qid,
                "domain": dom,
                "prompt": prompt_line,
                "options": formatted_options,
                "ruleOfThumb": "Eliminate options that violate explicit prompt constraints (least privilege, RPO/RTO, or lowest operational overhead).",
            })
    return extracted


def call_gemini_generate(track: str, domain_counts: dict[str, int], count: int) -> list[dict[str, Any]]:
    if not GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY environment variable is missing.")

    spec = TRACK_SPECS[track]
    # מיון הדומיינים מהחלש/קטן ביותר כדי לאזן את המאגר אוטומטית
    sorted_domains = sorted(spec["domains"].items(), key=lambda kv: domain_counts.get(kv[0], 0))
    domain_guide = "\n".join([f"- {d_id}: {desc} (currently {domain_counts.get(d_id, 0)} questions)" for d_id, desc in sorted_domains])

    prompt_text = f"""
You are a senior Cloud & DevOps certification exam author creating realistic, high-difficulty scenario-based practice questions for:
{spec["name"]}

Generate exactly {count} brand-new, non-trivial scenario questions distributed across these domains (prioritize domains with fewer existing questions):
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
    "domain": "d1",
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

    url = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent?key={GEMINI_API_KEY}"
    payload = {
        "contents": [{"parts": [{"text": prompt_text}]}],
        "generationConfig": {
            "temperature": 0.7,
            "responseMimeType": "application/json",
        },
    }
    body = json.dumps(payload).encode("utf-8")

    # ניסיונות חוזרים עם Exponential Backoff למניעת כשלון על 429 / 503
    for attempt in range(1, 5):
        req = request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with request.urlopen(req, timeout=90) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
                text_out = raw["candidates"][0]["content"]["parts"][0]["text"]
                parsed = json.loads(text_out)
                if not isinstance(parsed, list):
                    raise ValueError("Expected JSON array from Gemini.")
                return parsed
        except error.HTTPError as http_err:
            err_detail = http_err.read().decode("utf-8", errors="replace")
            print(f"[WARN] Gemini HTTP {http_err.code} (attempt {attempt}/4): {err_detail[:300]}")
            if http_err.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(2 ** attempt * 3)
                continue
            raise
        except Exception as exc:
            print(f"[WARN] Gemini call failed (attempt {attempt}/4): {exc}")
            if attempt < 4:
                time.sleep(2 ** attempt * 2)
                continue
            raise
    return []


def validate_and_clean(
    raw_items: list[dict[str, Any]],
    track: str,
    date_tag: str,
    seen_ids: set[str],
    seen_prompts: set[str],
) -> list[dict[str, Any]]:
    valid_domains = set(TRACK_SPECS[track]["domains"].keys())
    default_domain = sorted(valid_domains)[0]
    cleaned: list[dict[str, Any]] = []

    for idx, item in enumerate(raw_items, start=1):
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
        qid = f"{track}-{date_tag}-{idx:02d}-{short_hash}"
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

    for track in ("aws", "terraform"):
        print(f"=== Building new batch for track: {track.upper()} ===")
        batch_questions: list[dict[str, Any]] = []

        # שלב 1: משיכת שאלות ממקורות Open-Source אם מוגדרים
        for src_url in TRACK_SPECS[track]["opensource_sources"]:
            md_content = http_get_text(src_url)
            if md_content:
                oss_items = parse_markdown_mcqs(md_content, track, seen_ids, seen_prompts, limit=8)
                print(f"[INFO] Extracted {len(oss_items)} unique questions from {src_url}")
                batch_questions.extend(oss_items)

        # שלב 2: ייצור שאלות תרחיש חדשות ומאוזנות לפי דומיינים עם Gemini API
        raw_ai = call_gemini_generate(track, domain_counts[track], QUESTIONS_PER_TRACK)
        clean_ai = validate_and_clean(raw_ai, track, date_tag, seen_ids, seen_prompts)
        print(f"[INFO] Generated & validated {len(clean_ai)} unique AI questions for {track}")
        batch_questions.extend(clean_ai)

        if not batch_questions:
            print(f"[WARN] No new valid questions produced for {track}.")
            continue

        out_file = BANKS_DIR / f"{track}-auto-{date_tag}.json"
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
