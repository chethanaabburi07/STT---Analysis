import os
import re
import json
import csv
import time
import glob
import logging
import urllib.request
from datetime import datetime

import config   


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("")




class ReferenceData:

    def __init__(self):
        self.agents       = self._load_csv(config.CSV_AGENTS)
        self.competitors  = self._load_plain(config.CSV_COMPETITORS)
        self.destinations = self._load_csv(config.CSV_DESTINATIONS)
        self.hotels       = self._load_csv(config.CSV_HOTELS)
        self.sales_types  = self._load_csv(config.CSV_SALES_TYPES)
        self.cs_types     = self._load_csv(config.CSV_CS_TYPES)

        self._agent_map = {
            row.get("Pseudo Names", "").strip().lower(): row
            for row in self.agents
            if row.get("Pseudo Names", "").strip()
        }
        self._dest_set = {
            row.get("Destination", "").strip().lower()
            for row in self.destinations
            if row.get("Destination", "").strip()
        }
        self._hotel_list = [
            (row.get("Hotel Name", "").strip(), row.get("Destination", "").strip())
            for row in self.hotels
            if row.get("Hotel Name", "").strip()
        ]

        log.info(
            f"Reference data loaded — "
            f"{len(self.agents)} agents, "
            f"{len(self.hotels)} hotels, "
            f"{len(self.destinations)} destinations, "
            f"{len(self.competitors)} competitors"
        )

    def _load_csv(self, filename):
        path = os.path.join(config.REFERENCE_DIR, filename)
        if not os.path.exists(path):
            log.warning(f"CSV not found: {path}")
            return []
        with open(path, encoding="utf-8-sig") as f:
            return list(csv.DictReader(f))

    def _load_plain(self, filename):
        path = os.path.join(config.REFERENCE_DIR, filename)
        if not os.path.exists(path):
            log.warning(f"CSV not found: {path}")
            return []
        with open(path, encoding="utf-8-sig") as f:
            return [line.strip() for line in f if line.strip()]

    def lookup_agent(self, pseudo_name: str) -> dict:
        key = pseudo_name.strip().lower()
        if key in self._agent_map:
            return self._agent_row_to_dict(self._agent_map[key])
        for stored_key, row in self._agent_map.items():
            if key in stored_key or stored_key in key:
                return self._agent_row_to_dict(row)
        log.warning(f"Agent not found in CSV: '{pseudo_name}'")
        return {
            "pseudo_name":       pseudo_name,
            "real_name":         "Not found — manual check required",
            "agent_id":          "Not in CSV",
            "reporting_lead":    "Not in CSV",
            "reporting_manager": "Not in CSV",
        }

    def _agent_row_to_dict(self, row: dict) -> dict:
        return {
            "pseudo_name":       row.get("Pseudo Names", "").strip(),
            "real_name":         row.get("Name", "").strip(),
            "agent_id":          row.get("AgentID", "").strip(),
            "reporting_lead":    row.get("Reporting Lead", "").strip(),
            "reporting_manager": row.get("Reporting Manager", "").strip(),
        }

    def lookup_hotel(self, hotel_name: str) -> tuple:
        if not hotel_name or hotel_name.lower() in ("not mentioned", "n/a", ""):
            return hotel_name, "N"
        name_lower = hotel_name.lower()
        for hn, dest in self._hotel_list:
            if hn.lower() in name_lower or name_lower in hn.lower():
                return hn, "Y"
        return hotel_name, "N"

    def check_destination(self, destination: str) -> str:
        if not destination:
            return "N"
        return "Y" if destination.strip().lower() in self._dest_set else "N"

    def find_competitor(self, text: str) -> tuple:
        if not text:
            return "N", "Not mentioned"
        text_lower = text.lower()
        for comp in self.competitors:
            if comp.strip().lower() in text_lower:
                return "Y", comp.strip()
        return "N", "Not mentioned"

    def build_reference_context(self) -> str:
        dest_list = ", ".join(
            row.get("Destination", "").strip()
            for row in self.destinations
            if row.get("Destination", "").strip()
        )
        hotel_lines = "\n".join(
            f"  {row.get('Hotel Name','').strip()} — {row.get('Destination','').strip()}"
            for row in self.hotels[:100]
            if row.get("Hotel Name", "").strip()
        )
        competitor_lines = "\n".join(f"  {c}" for c in self.competitors)
        sales_type_lines = "\n".join(
            f"  {row.get('Call type','').strip()} | {row.get('Sub type','').strip()}"
            for row in self.sales_types
            if row.get("Call type", "").strip()
        )
        cs_type_lines = "\n".join(
            f"  {row.get('Call type','').strip()} | {row.get('Sub type','').strip()}"
            for row in self.cs_types
            if row.get("Call type", "").strip()
        )
        return f"""SUPPORTED DESTINATIONS:
{dest_list}

HOTEL DATABASE (first 100 hotels — check hotel_in_database against this list):
{hotel_lines}

COMPETITOR BRANDS (flag if customer mentions any of these):
{competitor_lines}

SALES CALL TYPES (use call type | sub type for call_subtype field):
{sales_type_lines}

CS CALL TYPES (use these if it is a customer service call):
{cs_type_lines}"""




def _extract_customer_call_id(filename: str) -> str:
    """
    Extract the customer phone number from the transcript filename.

    Expected filename format:
      04 Apr 2026 09-05-40-07771610741-02038836663-1775289940.121763_...txt
    The customer call ID is the first long numeric segment AFTER the
    HH-MM-SS timestamp — e.g. '07771610741' in the example above.

    Returns the extracted number, or empty string if pattern not found.
    """

    base = os.path.splitext(os.path.basename(filename))[0]

    m = re.search(r'\d{2}-\d{2}-\d{2}-([0-9]{7,})', base)
    if m:
        return m.group(1)
    return ""


def parse_transcript(filepath: str) -> dict:
    with open(filepath, encoding="utf-8", errors="replace") as f:
        text = f.read().replace("\r\n", "\n").replace("\r", "\n").strip()

    filename = os.path.basename(filepath)

    def get_header_field(pattern):
        m = re.search(pattern, text[:1500], re.IGNORECASE)
        return m.group(1).strip() if m else ""

    call_id   = get_header_field(r"Call ID:\s*(.+)")
    call_date = get_header_field(r"Call Date:\s*(.+)")
    call_time = get_header_field(r"Call Time:\s*(.+)")
    duration  = get_header_field(r"Original Duration:\s*(.+)")

    return {
        "filepath":           filepath,
        "filename":           filename,
        "call_id":            call_id or os.path.splitext(filename)[0],
        "call_date":          call_date or "Not found in header",
        "call_time":          call_time or "Not found in header",
        "duration":           duration or "Not found in header",
        "customer_call_id":   _extract_customer_call_id(filename),
        "text":               text,
    }


def call_model(
    system_prompt: str,
    user_prompt: str,
    generation_config: dict,
    model_id: str,
    base_url: str,
) -> dict:
    """
    Send a prompt to a vLLM server and return parsed JSON.

    Uses the OpenAI-compatible /chat/completions endpoint.
    Each pass has its own dedicated server:
      Pass 1 → config.PASS1_BASE_URL  (Qwen-2.5-32B, port 8000)
      Pass 2 → config.PASS2_BASE_URL  (Gemma-3-27B,  port 8001)
    max_model_len=32768 handles even the longest transcripts.
    """
    url = f"{base_url}/chat/completions"

    payload = json.dumps({
        "model":       model_id,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        "temperature": generation_config["temperature"],
        "top_p":       generation_config["top_p"],
        "max_tokens":  generation_config["max_tokens"],
        "stream":      False,
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    for attempt in range(config.MAX_RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=1200) as resp:
                data = json.loads(resp.read())

            raw = data["choices"][0]["message"]["content"].strip()

            # Strip markdown code fences if the model wrapped its JSON
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$",           "", raw)

            # Extract the JSON object even if there's surrounding prose
            start = raw.find("{")
            end   = raw.rfind("}") + 1
            if start == -1 or end == 0:
                raise ValueError(
                    f"No JSON object found in model response: {raw[:300]}"
                )

            return json.loads(raw[start:end])

        except json.JSONDecodeError as e:
            log.warning(f"  JSON parse failed (attempt {attempt + 1}): {e}")
            if attempt < config.MAX_RETRIES:
                time.sleep(config.RETRY_DELAY)
            else:
                raise RuntimeError(
                    f"Model returned invalid JSON after "
                    f"{config.MAX_RETRIES + 1} attempts"
                )

        except Exception as e:
            log.warning(f"  Model call failed (attempt {attempt + 1}): {e}")
            if attempt < config.MAX_RETRIES:
                time.sleep(config.RETRY_DELAY)
            else:
                raise




def enrich_and_merge(pass1: dict, pass2: dict, ref: ReferenceData,
                     call_id: str, call_date: str, call_time: str,
                     duration: str, elapsed: float) -> dict:

    s1   = pass1.get("section1_call_and_customer_snapshot", {})
    s2   = pass1.get("section2_travel_and_booking_details", {})
    s3   = pass1.get("section3_quotes_and_competitor_intel", {})
    s6r  = pass1.get("section6_outcome_raw", {})
    s4   = pass2.get("section4_quality_parameters", {})
    s5   = pass2.get("section5_skills_scorecard", {})
    s6sc = pass2.get("section6_strengths_and_coaching", {})

  
    pseudo     = s1.get("agent_pseudo_name", "")
    agent_data = ref.lookup_agent(pseudo)


    hotel_raw              = s2.get("hotel_name", "")
    hotel_canonical, in_db = ref.lookup_hotel(hotel_raw)
    s2["hotel_name"]         = hotel_canonical
    s2["hotel_in_database"]  = in_db


    s2["destination_in_database"] = ref.check_destination(s2.get("destination", ""))


    comp_name = s3.get("competitor_name", "")
    if comp_name and comp_name not in ("Not mentioned", ""):
        found, canonical = ref.find_competitor(comp_name)
        if found == "Y":
            s3["competitor_name"] = canonical


    def safe_int(val):
        try:
            return int(str(val).split("/")[0].strip())
        except (ValueError, TypeError, AttributeError):
            return 0

    cat1 = s4.get("category1_telephone_etiquette", {})
    cat2 = s4.get("category2_process_related", {})
    cat3 = s4.get("category3_service_related", {})
    cat4 = s4.get("category4_customer_obsession", {})

    calculated_score = sum([
        safe_int(cat1.get("1_1_scripted_call_opening",         {}).get("score", 0)),
        safe_int(cat1.get("1_2_hold_and_transfer_procedures",  {}).get("score", 0)),
        safe_int(cat1.get("1_3_scripted_call_closure",         {}).get("score", 0)),
        safe_int(cat2.get("2_1_interaction_history_management",    {}).get("score", 0)),
        safe_int(cat2.get("2_2_sending_quotes_and_lead_management",{}).get("score", 0)),
        safe_int(cat2.get("2_3_provided_additional_information",   {}).get("score", 0)),
        safe_int(cat2.get("2_4_ancillary_sales_and_upselling",     {}).get("score", 0)),
        safe_int(cat2.get("2_5_followed_booking_protocol",         {}).get("score", 0)),
        safe_int(cat2.get("2_6_confirmation_follow_up_procedures", {}).get("score", 0)),
        safe_int(cat3.get("3_1_proper_acknowledgement",            {}).get("score", 0)),
        safe_int(cat3.get("3_2_interruption_management",           {}).get("score", 0)),
        safe_int(cat3.get("3_3_empathy_and_energy_display",        {}).get("score", 0)),
        safe_int(cat4.get("4_1_customer_centric_approach",         {}).get("score", 0)),
        safe_int(cat4.get("4_2_customer_feedback_and_reviews",     {}).get("score", 0)),
    ])
    s4["total_quality_score"] = calculated_score
    s4["total_quality_max"]   = 100

    why_not_booked = s1.get("why_not_booked", {})

    fu = s6r.get("follow_up", {})

    return {
        "call_id": call_id,

        "processing_metadata": {
            "status":             "SUCCESS",
            "timestamp":          datetime.now().isoformat(),
            "total_time_seconds": round(elapsed, 1),
            "pass1_model":        config.PASS1_MODEL_ID,
            "pass1_port":         config.PASS1_VLLM_PORT,
            "pass2_model":        config.PASS2_MODEL_ID,
            "pass2_port":         config.PASS2_VLLM_PORT,
            "version":            "v2-multimodel-dual-vllm",
        },

        "section1_call_and_customer_snapshot": {
            "call_id":           call_id,
            "call_date":         call_date,
            "call_time":         call_time,
            "call_duration":     duration,
            "call_type":         s1.get("call_type", ""),
            "call_subtype":      s1.get("call_subtype", ""),
            "queue_type":        s1.get("queue_type", ""),
            "agent":             agent_data,
            "outcome_summary":   s1.get("outcome_summary", ""),
            "booking_confirmed": s1.get("booking_confirmed", ""),
            "greeting_delivered":s1.get("greeting_delivered", ""),
            "greeting_quote":    s1.get("greeting_quote", ""),
            "why_not_booked": {
                "applicable":             why_not_booked.get("applicable", "Not mentioned"),
                "primary_reason":         why_not_booked.get("primary_reason", "Not mentioned"),
                "secondary_reasons":      why_not_booked.get("secondary_reasons", "None"),
                "customer_stated_reason": why_not_booked.get("customer_stated_reason", "Not mentioned"),
                "agent_could_have_saved": why_not_booked.get("agent_could_have_saved", "Not mentioned"),
                "save_opportunity_detail":why_not_booked.get("save_opportunity_detail", "N/A"),
            },
            "customer":          s1.get("customer", {}),
        },

        "section2_travel_and_booking_details": s2,

        "section3_quotes_and_competitor_intel": s3,

        "section4_quality_parameters": s4,

        "section5_skills_scorecard": s5,

        "section6_outcome_and_coaching": {
            "conversion": {
                "booking_confirmed": s1.get("booking_confirmed", ""),
                "final_price_gbp":   s3.get("final_booked_quote", {}).get("price_gbp", ""),
                "deposit_paid_gbp":  s3.get("final_booked_quote", {}).get("deposit_amount", ""),
                "balance_due_date":  s3.get("final_booked_quote", {}).get("balance_due_date", ""),
                "sentiment_score":   s6r.get("sentiment_score", ""),
                "engagement_score":  s6r.get("engagement_score", ""),
                "lost_to_competitor":s6r.get("lost_to_competitor", ""),
            },
            "conduct": {
                "conduct_flag":        s6r.get("conduct_flag", ""),
                "conduct_details":     s6r.get("conduct_details", ""),
                "escalation_required": s6r.get("escalation_required", ""),
            },
            "strengths":            s6sc.get("strengths", {}),
            "coaching_actions":     s6sc.get("coaching_actions", {}),
            "coaching_required":    s6sc.get("coaching_required", ""),
            "overall_call_summary": s6sc.get("overall_call_summary", ""),
        },

        "section7_follow_up": {
            "callback_required":     fu.get("callback_required", ""),
            "callback_date":         fu.get("callback_date", ""),
            "callback_time":         fu.get("callback_time", ""),
            "callback_number":       fu.get("callback_number", ""),
            "next_action_step":      fu.get("next_action_step", ""),
            "review_requested":      fu.get("review_requested", ""),
            "email_consent_obtained":fu.get("email_consent_obtained", ""),
            "agent_promises":        s6r.get("agent_promises", ""),
        },
    }



CALL_ID_SIDECAR = os.path.join(config.OUTPUT_DIR, "_call_id_map.json")

def _update_call_id_sidecar(call_id: str, customer_call_id: str):

    try:
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        existing = {}
        if os.path.exists(CALL_ID_SIDECAR):
            try:
                with open(CALL_ID_SIDECAR, encoding="utf-8") as f:
                    existing = json.load(f)
            except Exception:
                existing = {}
        existing[call_id] = {"customer_call_id": customer_call_id}
        with open(CALL_ID_SIDECAR, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2, ensure_ascii=False)
    except Exception as e:
        log.warning(f"  Sidecar write failed for {call_id}: {e}")




def process_one(filepath: str, ref: ReferenceData, pass_mode: int = 0) -> dict:

    t0      = time.time()
    parsed  = parse_transcript(filepath)
    call_id = parsed["call_id"]
    out_path   = os.path.join(config.OUTPUT_DIR, f"{call_id}.json")
    pass1_path = os.path.join(config.OUTPUT_DIR, f"{call_id}_pass1.json")

    log.info(f"[{call_id}] Starting (pass_mode={pass_mode})")


    if pass_mode == 2:
        if not os.path.exists(pass1_path):
            log.warning(f"[{call_id}] No Pass 1 intermediate found — skipping")
            return {"call_id": call_id, "processing_metadata": {"status": "SKIPPED"}}
        if config.SKIP_EXISTING and os.path.exists(out_path):
            log.info(f"[{call_id}] Final JSON exists — skipping Pass 2")
            return {"call_id": call_id, "processing_metadata": {"status": "SKIPPED"}}

        with open(pass1_path, encoding="utf-8") as f:
            pass1 = json.load(f)

        transcript = parsed["text"]
        s1  = pass1.get("section1_call_and_customer_snapshot", {})
        s6r = pass1.get("section6_outcome_raw", {})
        call_context_for_pass2 = json.dumps({
            "agent":             s1.get("agent_pseudo_name", ""),
            "booking_confirmed": s1.get("booking_confirmed", ""),
            "greeting_delivered":s1.get("greeting_delivered", ""),
            "conduct_flag":      s6r.get("conduct_flag", ""),
            "conduct_details":   s6r.get("conduct_details", ""),
            "why_not_booked":    s1.get("why_not_booked", {}),
        }, indent=2)

        log.info(
            f"[{call_id}] Pass 2 — scoring "
            f"[{config.PASS2_MODEL_ID} @ port {config.PASS2_VLLM_PORT}]..."
        )
        pass2_user = config.PASS2_USER_PROMPT.format(
            call_context = call_context_for_pass2,
            transcript   = transcript,
        )
        pass2 = call_model(
            system_prompt     = config.PASS2_SYSTEM_PROMPT,
            user_prompt       = pass2_user,
            generation_config = config.PASS2_GENERATION,
            model_id          = config.PASS2_MODEL_ID,
            base_url          = config.PASS2_BASE_URL,
        )
        log.info(f"[{call_id}] Pass 2 done")

        elapsed = time.time() - t0
        result  = enrich_and_merge(
            pass1, pass2, ref,
            call_id, parsed["call_date"], parsed["call_time"], parsed["duration"],
            elapsed,
        )
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        _update_call_id_sidecar(call_id, parsed.get("customer_call_id", ""))
        try:
            os.remove(pass1_path)  
        except Exception:
            pass
        score   = result["section4_quality_parameters"].get("total_quality_score", "?")
        booked  = result["section1_call_and_customer_snapshot"].get("booking_confirmed", "?")
        log.info(f"[{call_id}] DONE  {round(elapsed,1)}s | QP:{score}/100 | Booked:{booked}")
        log.info(f"[{call_id}] Saved → {out_path}")
        return result

    if config.SKIP_EXISTING and os.path.exists(out_path):
        log.info(f"[{call_id}] Skipping — final output already exists")
        return {"call_id": call_id, "processing_metadata": {"status": "SKIPPED"}}

    if pass_mode == 1 and os.path.exists(pass1_path):
        log.info(f"[{call_id}] Pass 1 intermediate already exists — skipping")
        return {"call_id": call_id, "processing_metadata": {"status": "SKIPPED"}}

    transcript  = parsed["text"]
    ref_context = ref.build_reference_context()

    log.info(
        f"[{call_id}] Pass 1 — extracting facts "
        f"[{config.PASS1_MODEL_ID} @ port {config.PASS1_VLLM_PORT}]..."
    )
    pass1_user = config.PASS1_USER_PROMPT.format(
        reference_context = ref_context,
        call_date         = parsed["call_date"],
        call_time         = parsed["call_time"],
        call_duration     = parsed["duration"],
        transcript        = transcript,
    )
    pass1 = call_model(
        system_prompt     = config.PASS1_SYSTEM_PROMPT,
        user_prompt       = pass1_user,
        generation_config = config.PASS1_GENERATION,
        model_id          = config.PASS1_MODEL_ID,
        base_url          = config.PASS1_BASE_URL,
    )
    log.info(f"[{call_id}] Pass 1 done")

   
    if pass_mode == 1:
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        with open(pass1_path, "w", encoding="utf-8") as f:
            json.dump(pass1, f, indent=2, ensure_ascii=False)
        log.info(f"[{call_id}] Pass 1 saved → {pass1_path}")
        _update_call_id_sidecar(call_id, parsed.get("customer_call_id", ""))
        return {"call_id": call_id, "processing_metadata": {"status": "PASS1_DONE"}}

  
    log.info(
        f"[{call_id}] Pass 2 — scoring "
        f"[{config.PASS2_MODEL_ID} @ port {config.PASS2_VLLM_PORT}]..."
    )
    s1  = pass1.get("section1_call_and_customer_snapshot", {})
    s6r = pass1.get("section6_outcome_raw", {})
    call_context_for_pass2 = json.dumps({
        "agent":             s1.get("agent_pseudo_name", ""),
        "booking_confirmed": s1.get("booking_confirmed", ""),
        "greeting_delivered":s1.get("greeting_delivered", ""),
        "conduct_flag":      s6r.get("conduct_flag", ""),
        "conduct_details":   s6r.get("conduct_details", ""),
        "why_not_booked":    s1.get("why_not_booked", {}),
    }, indent=2)
    pass2_user = config.PASS2_USER_PROMPT.format(
        call_context = call_context_for_pass2,
        transcript   = transcript,
    )
    pass2 = call_model(
        system_prompt     = config.PASS2_SYSTEM_PROMPT,
        user_prompt       = pass2_user,
        generation_config = config.PASS2_GENERATION,
        model_id          = config.PASS2_MODEL_ID,
        base_url          = config.PASS2_BASE_URL,
    )
    log.info(f"[{call_id}] Pass 2 done")

    elapsed = time.time() - t0
    result  = enrich_and_merge(
        pass1, pass2, ref,
        call_id, parsed["call_date"], parsed["call_time"], parsed["duration"],
        elapsed,
    )
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    _update_call_id_sidecar(call_id, parsed.get("customer_call_id", ""))

    score   = result["section4_quality_parameters"].get("total_quality_score", "?")
    booked  = result["section1_call_and_customer_snapshot"].get("booking_confirmed", "?")
    conduct = result["section6_outcome_and_coaching"]["conduct"].get("conduct_flag", "?")
    log.info(
        f"[{call_id}] DONE  {round(elapsed,1)}s  |  "
        f"QP:{score}/100  |  Booked:{booked}  |  Conduct:{conduct}"
    )
    log.info(f"[{call_id}] Saved → {out_path}")
    return result




def run():
    import sys


    pass_mode = int(os.environ.get("_PASS", "0"))
    if pass_mode:
        log.info(f"Running in PASS {pass_mode} only mode")

    os.makedirs(config.TRANSCRIPTS_DIR, exist_ok=True)
    os.makedirs(config.OUTPUT_DIR,      exist_ok=True)
    os.makedirs(config.REFERENCE_DIR,   exist_ok=True)

    ref = ReferenceData()

    if len(sys.argv) == 2 and sys.argv[1].endswith(".txt"):
        files = [sys.argv[1]]
        log.info(f"Single file mode: {sys.argv[1]}")
    else:
        files = sorted(glob.glob(os.path.join(config.TRANSCRIPTS_DIR, "*.txt")))
        if not files:
            log.error(f"No .txt files found in: {config.TRANSCRIPTS_DIR}")
            return
        log.info(
            f"Batch mode: {len(files)} transcript(s) found in "
            f"{config.TRANSCRIPTS_DIR}"
        )

    t_batch   = time.time()
    succeeded = 0
    skipped   = 0
    failed    = 0

    for filepath in files:
        try:
            result = process_one(filepath, ref, pass_mode=pass_mode)
            status = result.get("processing_metadata", {}).get("status", "")
            if status in ("SUCCESS", "PASS1_DONE"):
                succeeded += 1
            elif status == "SKIPPED":
                skipped += 1
        except Exception as e:
            failed += 1
            log.error(f"FAILED: {os.path.basename(filepath)}  —  {e}")
            import traceback
            traceback.print_exc()

    total_time = round(time.time() - t_batch, 1)
    log.info(
        f"Batch complete (pass_mode={pass_mode}) — "
        f"{succeeded} succeeded, {skipped} skipped, {failed} failed  |  "
        f"{total_time}s total"
    )


if __name__ == "__main__":
    run()
