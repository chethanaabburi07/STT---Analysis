import os, sys, re, glob, json, time, logging, subprocess, signal, shutil, smtplib
import datetime as _dt_module
from collections import defaultdict
from datetime import timezone, timedelta
from email import encoders
from email.mime.base import MIMEBase
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from google.cloud import storage
from google.oauth2 import service_account

import config   

try:
    from zoneinfo import ZoneInfo
    _TZ_UK = ZoneInfo("Europe/London")
except ImportError:
    _TZ_UK = timezone(timedelta(hours=1))

def _uk_now():
    return _dt_module.datetime.now(tz=_TZ_UK)



GCP_SERVICE_ACCOUNT = {
    "type": "",
    "project_id": "",
    "private_key_id": "",
    "private_key": (
        "-----BEGIN PRIVATE KEY-----
        "-----END PRIVATE KEY-----\n"
    ),
    "client_email": "",
    "client_id": "",
    "auth_uri": "",
    "token_uri": "",
    "auth_provider_x509_cert_url": "",
    "client_x509_cert_url": "",
    "universe_domain": "",
}

SMTP = {
    "host":     "",
    "username": "",
    "password": "",
    "from":     "",
    "port":    ,
}

TO_EMAILS = [
   
]
CC_EMAILS = [

]

BUCKET2_NAME   = "travel-audio-results-2409"
BUCKET2_FOLDER = "results"
BUCKET3_NAME   = "travel-audio-analysis"
BUCKET3_FOLDER = "analysis_outputs"

SCRIPT_DIR      = os.path.dirname(os.path.abspath(__file__))
ANALYZER_DIR    = os.environ.get("ANALYZER_DIR", "/workspace/analyzer")
TRANSCRIPTS_DIR = os.path.join(ANALYZER_DIR, "transcripts")
OUTPUT_DIR      = os.path.join(ANALYZER_DIR, "output")
REPORTS_DIR     = os.path.join(SCRIPT_DIR, "reports")
PROCESSED_LOG   = os.path.join(SCRIPT_DIR, ".processed.json")
CALL_ID_SIDECAR = os.path.join(OUTPUT_DIR, "_call_id_map.json") 


VLLM_STARTUP_WAIT   = 600
POLL_INTERVAL_SEC   = 60
IDLE_STOP_MINUTES   = 60

REPORT_HOURS_UK = list(range(9, 24))

NAVY        = "1F3864"
GOLD        = "FFD700"
WHITE       = "FFFFFF"
GREEN_BG    = "D9EAD3";  GREEN_FG  = "27AE60"
RED_BG      = "FCE4D6";  RED_FG    = "C0392B"
ORANGE_BG   = "FFF2CC";  ORANGE_FG = "E67E22"
BLUE_BG     = "D6E4F0";  BLUE_FG   = "1A7E8F"
PURPLE_BG   = "EAD1FF";  PURPLE_FG = "6C3483"
DARK_BLUE_FG= "2E4057"
REF_FG      = "1F3864"
GREY_FG     = "555555"
ROW_ALT     = "D9EAD3"
ROW_PLAIN   = "FFFFFF"


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(SCRIPT_DIR, "pipeline.log")),
    ],
)
log = logging.getLogger("pipeline")




_vllm_procs = {}  


def _vllm_healthy(port: int) -> bool:
    """Return True if the vLLM server on this port responds to /health."""
    import urllib.request as _ur
    try:
        _ur.urlopen(f"http://localhost:{port}/health", timeout=5)
        return True
    except Exception:
        return False


def _kill_vllm(port: int):
    """Kill the vLLM process on the given port and wait for VRAM to free."""
    global _vllm_procs
    proc = _vllm_procs.pop(port, None)
    if proc and proc.poll() is None:
        log.info(f"  Stopping vLLM on port {port} (PID={proc.pid})...")
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        log.info(f"  vLLM port {port} stopped ✓")

    try:
        subprocess.run(f"fuser -k {port}/tcp", shell=True, capture_output=True)
    except Exception:
        pass
    time.sleep(5) 


def _start_one_vllm(
    model_id: str,
    port: int,
    gpu_util: float = 0.45,
    quantization: str = "awq",
) -> bool:
    """
    Launch a single vLLM server process for model_id on the given port.

    Quantisation flags per model:
      Qwen-2.5-32B-Instruct-AWQ           → quantization="awq"
      gemma-3-27b-it-quantized.w4a16       → quantization="compressed-tensors"

    gpu_util = 0.45 → 45% of 48 GB = 21.6 GB headroom per server.
    Combined VRAM: ~19 GB (Qwen) + ~19 GB (Gemma) = ~38 GB on A40 48 GB.
    """
    global _vllm_procs

    if _vllm_healthy(port):
        log.info(f"  vLLM already running on port {port} ✓")
        return True


    gpu_id = "0" if port == config.PASS1_VLLM_PORT else "1"
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": gpu_id}

    log.info(f"  Starting vLLM: {model_id} on port {port} (quant={quantization}, GPU={gpu_id}) ...")
    proc = subprocess.Popen(
        [
            sys.executable, "-m", "vllm.entrypoints.openai.api_server",
            "--model",                   model_id,
            "--port",                    str(port),
            "--dtype",                   "float16",
            "--quantization",            quantization,
            "--gpu-memory-utilization",  "0.90",
            "--max-model-len",           "32768",
            "--max-num-seqs",            "4",
            "--trust-remote-code",
        ],
        env=env,
        stdout=open(os.path.join(SCRIPT_DIR, f"vllm_{port}.log"), "a"),
        stderr=subprocess.STDOUT,
    )
    _vllm_procs[port] = proc
    log.info(f"  vLLM PID={proc.pid} (port {port}) — waiting up to {VLLM_STARTUP_WAIT}s...")

    deadline = time.time() + VLLM_STARTUP_WAIT
    while time.time() < deadline:
        if _vllm_healthy(port):
            log.info(f"  vLLM port {port} ready ✓")
            return True
        if proc.poll() is not None:
            log.error(f"  vLLM process (port {port}) exited unexpectedly — check vllm_{port}.log")
            return False
        time.sleep(5)

    log.error(f"  vLLM port {port} did not become ready in {VLLM_STARTUP_WAIT}s")
    return False


def start_vllm_servers() -> bool:
    """
    2x A40: each server gets its own GPU via CUDA_VISIBLE_DEVICES.
      Port 8000 (Qwen)  → GPU 0  (~19 GB, gpu_util=0.90 × 48 GB = 43 GB)
      Port 8001 (Gemma) → GPU 1  (~19 GB, gpu_util=0.90 × 48 GB = 43 GB)
    Both start simultaneously — no tensor parallelism, no NCCL, no hang.
    """
    log.info("  Clearing any stale vLLM processes...")
    try:
        subprocess.run(
            "pkill -f vllm.entrypoints.openai.api_server",
            shell=True, capture_output=True
        )
    except Exception:
        pass
    time.sleep(10)
    _vllm_procs.clear()

    import threading
    results = {}

    def _launch(model_id, port, quantization):
        results[port] = _start_one_vllm(model_id, port, quantization)

    t1 = threading.Thread(
        target=_launch,
        args=(config.PASS1_MODEL_ID, config.PASS1_VLLM_PORT, "awq_marlin"),
        daemon=True,
    )
    t2 = threading.Thread(
        target=_launch,
        args=(config.PASS2_MODEL_ID, config.PASS2_VLLM_PORT, "compressed-tensors"),
        daemon=True,
    )

    log.info("  Launching both vLLM servers (GPU 0 + GPU 1 simultaneously)...")
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    ok1 = results.get(config.PASS1_VLLM_PORT, False)
    ok2 = results.get(config.PASS2_VLLM_PORT, False)

    if ok1 and ok2:
        log.info("  Both vLLM servers ready ✓  (Qwen=GPU0, Gemma=GPU1)")
        return True
    if not ok1:
        log.error(f"  Pass 1 server (port {config.PASS1_VLLM_PORT}) FAILED")
    if not ok2:
        log.error(f"  Pass 2 server (port {config.PASS2_VLLM_PORT}) FAILED")
    return False



def gcs_client():
    creds = service_account.Credentials.from_service_account_info(GCP_SERVICE_ACCOUNT)
    return storage.Client(credentials=creds, project=GCP_SERVICE_ACCOUNT["project_id"])

def today_folder():
    return _dt_module.datetime.now(timezone.utc).strftime("%Y-%m-%d")

def load_processed() -> set:
    if os.path.exists(PROCESSED_LOG):
        try:
            with open(PROCESSED_LOG) as f:
                data = set(json.load(f))
            if data:
                log.info(f"  Loaded {len(data)} processed entries")
                return data
        except Exception:
            pass
    log.warning("  Processed log missing — recovering from GCS...")
    recovered = set()
    try:
        client = gcs_client(); date = today_folder()
        blobs  = list(client.bucket(BUCKET3_NAME).list_blobs(prefix=f"{BUCKET3_FOLDER}/{date}/"))
        done   = {os.path.splitext(os.path.basename(b.name))[0]
                  for b in blobs if b.name.endswith(".json")}
        b2     = list(client.bucket(BUCKET2_NAME).list_blobs(prefix=f"{BUCKET2_FOLDER}/{date}/"))
        for blob in b2:
            if os.path.splitext(os.path.basename(blob.name))[0] in done:
                recovered.add(blob.name)
        log.info(f"  Recovered {len(recovered)} from GCS")
        if recovered:
            save_processed(recovered)
    except Exception as e:
        log.warning(f"  GCS recovery failed: {e}")
    return recovered

def save_processed(p: set):
    with open(PROCESSED_LOG, "w") as f:
        json.dump(list(p), f, indent=2)

def list_new_transcripts(client, processed: set) -> list:
    bucket = client.bucket(BUCKET2_NAME)
    prefix = f"{BUCKET2_FOLDER}/{today_folder()}/"
    blobs  = list(bucket.list_blobs(prefix=prefix))
    new    = [b for b in blobs if b.name.endswith(".txt") and b.name not in processed]
    log.info(f"  Bucket2 [{prefix}]: {len(blobs)} total, {len(new)} new")
    return new

def download_transcripts(client, blobs: list) -> list:
    os.makedirs(TRANSCRIPTS_DIR, exist_ok=True)
    paths = []
    for blob in blobs:
        fname = os.path.basename(blob.name)
        local = os.path.join(TRANSCRIPTS_DIR, fname)
        if not os.path.exists(local):
            log.info(f"  Downloading: {blob.name}")
            blob.download_to_filename(local)
        paths.append(local)
    return paths

def upload_json_to_gcs(client, json_path: str):
    bucket = client.bucket(BUCKET3_NAME)
    date   = today_folder()
    fname  = os.path.basename(json_path)
    dest   = f"{BUCKET3_FOLDER}/{date}/{fname}"
    bucket.blob(dest).upload_from_filename(json_path)
    log.info(f"  JSON uploaded: {fname} → gs://{BUCKET3_NAME}/{dest}")

def upload_all_new_jsons(client, json_paths: list):
    for path in json_paths:
        try:
            upload_json_to_gcs(client, path)
        except Exception as e:
            log.warning(f"  JSON upload failed for {path}: {e}")

def upload_excel_to_gcs(client, local_path: str, date_str: str):
    if not os.path.exists(local_path):
        return
    try:
        fname = os.path.basename(local_path)
        dest  = f"{BUCKET3_FOLDER}/{date_str}/{fname}"
        client.bucket(BUCKET3_NAME).blob(dest).upload_from_filename(local_path)
        log.info(f"  Excel uploaded → gs://{BUCKET3_NAME}/{dest}")
    except Exception as e:
        log.warning(f"  Excel upload failed: {e}")

def cleanup_transcripts(paths: list):
    for p in paths:
        try: os.remove(p)
        except: pass




def run_analyzer() -> list:
    """
    Both servers are always warm (Qwen=GPU0, Gemma=GPU1).
    main.py runs both passes per transcript — no swapping needed.
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    before = set(glob.glob(os.path.join(OUTPUT_DIR, "*.json")))

    log.info("  Running main.py (both passes, Qwen=GPU0, Gemma=GPU1)...")
    env = {**os.environ, "_PASS": "0"}
    result = subprocess.run(
        [sys.executable, "main.py"],
        cwd=ANALYZER_DIR, env=env,
        capture_output=True, text=True, timeout=7200,
    )
    if result.stdout.strip():
        for line in result.stdout.strip().splitlines()[-60:]:
            log.info(f"  [main] {line}")
    if result.returncode != 0:
        log.error("  main.py failed (rc={}) {}".format(
            result.returncode, result.stderr[-2000:]))
    else:
        log.info("  main.py done ✓")

    after = set(glob.glob(os.path.join(OUTPUT_DIR, "*.json")))
    new   = [p for p in after - before
             if not os.path.basename(p).startswith("_")]
    log.info(f"  New JSONs produced: {len(new)}")
    return new



def build_mega_json(output_dir: str) -> list:
    combined = []
    skipped  = 0
    for path in sorted(glob.glob(os.path.join(output_dir, "*.json"))):
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                status = data.get("processing_metadata", {}).get("status", "")
                if status and status != "SUCCESS":
                    skipped += 1
                    continue
                combined.append(data)
            elif isinstance(data, list):
                combined.extend(data)
        except Exception as e:
            log.warning(f"  Skipping {os.path.basename(path)}: {e}")
    log.info(f"  Mega-JSON: {len(combined)} calls ({skipped} skipped)")
    return combined

def build_new_mega_json(json_paths: list) -> list:
    combined = []
    for path in json_paths:
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, dict):
                status = data.get("processing_metadata", {}).get("status", "")
                if status and status != "SUCCESS":
                    continue
                combined.append(data)
            elif isinstance(data, list):
                combined.extend(data)
        except Exception as e:
            log.warning(f"  Skipping {os.path.basename(path)}: {e}")
    return combined




DYNAMIC_FIELDS = {"quotes_presented", "passenger_list"}

PALETTE = {
    "call_id":  {"dark": "546E7A", "subs": {"call_id": "B0BEC5"}, "tint": "ECEFF1"},
    "metadata": {"dark": "37474F", "subs": {"metadata": "90A4AE"}, "tint": "ECEFF1"},
    "section1": {"dark": "1B5E20", "subs": {"general": "C8E6C9", "agent": "A5D6A7", "customer": "81C784"}, "tint": "F1F8E9"},
    "section2": {"dark": "0D47A1", "subs": {"general": "BBDEFB", "passengers": "90CAF9", "extras": "64B5F6", "special_requests": "42A5F5"}, "tint": "E3F2FD"},
    "section3": {"dark": "E65100", "subs": {"quotes": "FFF9C4", "final_quote": "FFE082", "competitor": "FFB300"}, "tint": "FFFDE7"},
    "section4": {"dark": "B71C1C", "subs": {"cat1": "FFCDD2", "cat2": "EF9A9A", "cat3": "E57373", "cat4": "EF5350", "totals": "F44336"}, "tint": "FFF8F8"},
    "section5": {"dark": "4A148C", "subs": {"section5": "CE93D8"}, "tint": "F3E5F5"},
    "section6": {"dark": "004D40", "subs": {"conversion": "B2EBF2", "conduct": "80DEEA", "strengths": "4DD0E1", "coaching": "26C6DA", "general": "00BCD4"}, "tint": "E0F7FA"},
    "section7": {"dark": "BF360C", "subs": {"section7": "FFCC80"}, "tint": "FFF3E0"},
    "kpi":      {"dark": "263238", "subs": {"kpi": "78909C"}, "tint": "ECEFF1"},
    "default":  {"dark": "616161", "subs": {"default": "BDBDBD"}, "tint": "FAFAFA"},
}
SECTION_LABELS = {
    "call_id":  "Call ID",
    "metadata": "Processing Metadata",
    "section1": "§1  Call & Customer Snapshot",
    "section2": "§2  Travel & Booking Details",
    "section3": "§3  Quotes & Competitor Intel",
    "section4": "§4  Quality Parameters",
    "section5": "§5  Skills Scorecard",
    "section6": "§6  Outcome & Coaching",
    "section7": "§7  Follow-Up",
    "kpi":      "KPI",
    "default":  "Other",
}
THIN_SIDE  = Side(style="thin")
THICK_SIDE = Side(style="medium")


def _fmt_dynamic(value):
    if not value:
        return ""
    out = []
    for item in value:
        if isinstance(item, dict):
            out.append(", ".join(f"{k}: {v}" for k, v in item.items() if v))
        else:
            out.append(str(item))
    return " | ".join(out)


def _flatten(data, parent_key="", sep="."):
    items = {}
    for key, value in data.items():
        new_key = f"{parent_key}{sep}{key}" if parent_key else key
        if key in DYNAMIC_FIELDS and isinstance(value, list):
            items[new_key] = _fmt_dynamic(value)
        elif isinstance(value, dict):
            items.update(_flatten(value, new_key, sep=sep))
        elif isinstance(value, list):
            items[new_key] = _fmt_dynamic(value)
        else:
            items[new_key] = value
    return items


def _detect(name):
    if not name:
        return "default", "default"
    n = str(name)
    if n == "call_id":                       return "call_id",  "call_id"
    if n == "quality_percentage":            return "kpi",      "kpi"
    if n.startswith("processing_metadata"):  return "metadata", "metadata"
    if n.startswith("section1"):
        sub = "agent" if ".agent." in n else "customer" if ".customer." in n else "general"
        return "section1", sub
    if n.startswith("section2"):
        if "passengers" in n:         sub = "passengers"
        elif "extras_booked" in n:    sub = "extras"
        elif "special_requests" in n: sub = "special_requests"
        else:                         sub = "general"
        return "section2", sub
    if n.startswith("section3"):
        if "quotes_presented" in n:     sub = "quotes"
        elif "final_booked_quote" in n: sub = "final_quote"
        else:                           sub = "competitor"
        return "section3", sub
    if n.startswith("section4"):
        nl = n.lower()
        if "category1" in nl: sub = "cat1"
        elif "category2" in nl: sub = "cat2"
        elif "category3" in nl: sub = "cat3"
        elif "category4" in nl: sub = "cat4"
        else:                   sub = "totals"
        return "section4", sub
    if n.startswith("section5"): return "section5", "section5"
    if n.startswith("section6"):
        if "conversion" in n:         sub = "conversion"
        elif "conduct" in n:          sub = "conduct"
        elif "strengths" in n:        sub = "strengths"
        elif "coaching_actions" in n: sub = "coaching"
        else:                         sub = "general"
        return "section6", sub
    if n.startswith("section7"): return "section7", "section7"
    return "default", "default"


def _clean_header(name):
    if not name:
        return ""
    parts = str(name).split(".")
    if parts and (parts[0].startswith("section") or parts[0] == "processing_metadata"):
        parts = parts[1:]
    if parts and parts[0].startswith("category"):
        parts = parts[1:]
    display = parts[-2:] if len(parts) >= 2 else parts
    return "\n".join(p.replace("_", " ").title() for p in display)



COMPETITOR_CLUB_COLS = [
    'Competitor Mentioned',
    'Competitor Name',
    'Competitor Price Quoted By Customer',
    'Our Price Vs Competitor',
    'Price Saving Vs Competitor',
    'Price Match Requested',
    'Price Match Done',
]
COMPETITOR_CLUB_LABELS = [
    'Mentioned', 'Name', 'Cust Price', 'Our Price',
    'Saving', 'Match Req', 'Match Done',
]

OVERVIEW_COLS = [
    'Call Date', 'Call Time', 'Call Duration',
    'Agent\nPseudo Name', 'Agent\nReporting Lead', 'Agent\nReporting Manager',
    'Outcome Summary', 'Quotes Presented', 'Final Booked Quote\nPrice Gbp',
    'Booking Confirmed',
    '__COMPETITORS__',       
    'Discounts Offered',    
    'Greeting Quote',
    'Why Not Booked\nCustomer Stated Reason',
    'Destination', 'Hotel Name', 'Travel Dates', 'Duration Nights',
    'Flexible Dates', 'Departure Airport',
    'Passengers\nAdults', 'Passengers\nChildren', 'Board Basis',
    '2 4 Ancillary Sales And Upselling\nNote',
    '4 2 Customer Feedback And Reviews\nNote',
    'Strengths\nRapport And Patience', 'Strengths\nProduct Knowledge',
    'Strengths\nNeeds Gathering', 'Strengths\nObjection Handling',
    'Strengths\nClosing Persistence', 'Strengths\nValue And Urgency',
    'High Priority\nArea', 'High Priority\nAgreed Action',
    'Medium Priority\nArea', 'Medium Priority\nAgreed Action',
    'Low Priority\nArea', 'Low Priority\nAgreed Action',
    'Coaching Required', 'Overall Call Summary', 'Call Id',
]

STRENGTH_COLS = [
    'Strengths\nRapport And Patience', 'Strengths\nProduct Knowledge',
    'Strengths\nNeeds Gathering', 'Strengths\nObjection Handling',
    'Strengths\nClosing Persistence', 'Strengths\nValue And Urgency',
]
STRENGTH_LABELS = ['A', 'B', 'C', 'D', 'E', 'F']

COACHING_PAIRS = [
    ('High Priority\nArea',   'High Priority\nAgreed Action'),
    ('Medium Priority\nArea', 'Medium Priority\nAgreed Action'),
    ('Low Priority\nArea',    'Low Priority\nAgreed Action'),
]

OVERVIEW_DISPLAY_HEADERS = [
    'Call Date', 'Call Time', 'Call Duration',
    'Agent', 'TL', 'Manager',
    'Outcome Summary', 'Quotes Presented', 'Final Booked Quote\nPrice Gbp',
    'Booking Confirmed',
    'Competitors',
    'Discounts Offered',
    'Greeting Quote',
    'Why Not Booked\nCustomer Stated Reason',
    'Destination', 'Hotel Name', 'Travel Dates', 'Duration Nights',
    'Flexible Dates', 'Departure Airport',
    'Passengers\nAdults', 'Passengers\nChildren', 'Board Basis',
    '2 4 Ancillary Sales And Upselling\nNote',
    '4 2 Customer Feedback And Reviews\nNote',
    'Top Strengths',
    'Key Coaching Points',
    'Coaching Required', 'Overall Call Summary', 'Call Id',
]

PURPLE_HDR  = "7B2D8B"
PURPLE_TINT = "F3E5F5"


def _build_overview_sheet(wb, raw_ws, raw_headers_row2: list):
    header_to_col = {}
    for ci, h in enumerate(raw_headers_row2, 1):
        if h and h not in header_to_col:
            header_to_col[h] = ci

    ov = wb.create_sheet("📊 Overview", 0)
    ov.sheet_view.showGridLines = False

    OV_NAVY   = "1F3864"
    OV_GOLD   = "FFD700"
    OV_HDR_BG = "2E5FA3"
    OV_TINT1  = "EBF2FB"
    OV_TINT2  = "FFFFFF"

    thin_s = Side(style="thin", color="BFBFBF")
    bdr    = Border(left=thin_s, right=thin_s, top=thin_s, bottom=thin_s)

    def _ov_hdr(ws, row, col, val, bg=OV_HDR_BG, fg="FFFFFF", purple=False):
        c = ws.cell(row, col, val)
        c.fill      = PatternFill("solid", fgColor=(PURPLE_HDR if purple else bg))
        c.font      = Font(name="Calibri", bold=True, size=9, color=fg)
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        c.border    = bdr
        return c

    def _ov_dat(ws, row, col, val, bg=OV_TINT1, purple=False):
        c = ws.cell(row, col, val)
        c.fill      = PatternFill("solid", fgColor=(PURPLE_TINT if purple else bg))
        c.font      = Font(name="Calibri", size=9, color="000000")
        c.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
        c.border    = bdr
        return c

    last_col = len(OVERVIEW_DISPLAY_HEADERS)
    ov.merge_cells(start_row=1, start_column=1, end_row=1, end_column=last_col)
    tc = ov.cell(1, 1, " HOLIDAYS  |  CALL OVERVIEW")
    tc.fill      = PatternFill("solid", fgColor=OV_NAVY)
    tc.font      = Font(name="Calibri", bold=True, size=14, color=OV_GOLD)
    tc.alignment = Alignment(horizontal="center", vertical="center")
    ov.row_dimensions[1].height = 28

    ov.row_dimensions[2].height = 40
    for ci, hdr_text in enumerate(OVERVIEW_DISPLAY_HEADERS, 1):
        is_purple = hdr_text in ('Top Strengths', 'Key Coaching Points',
                                  'Competitors', 'Discounts Offered')
        _ov_hdr(ov, 2, ci, hdr_text, purple=is_purple)

    data_row = 3
    for raw_row in raw_ws.iter_rows(min_row=3, values_only=True):
        if all(v is None for v in raw_row):
            continue
        bg     = OV_TINT1 if (data_row % 2 == 1) else OV_TINT2
        ov_col = 1

        for ov_hdr, ov_col_key in zip(OVERVIEW_DISPLAY_HEADERS, OVERVIEW_COLS):
            is_purple = ov_hdr in ('Top Strengths', 'Key Coaching Points')

            if ov_hdr == 'Top Strengths':
                parts = []
                for label, src_col_name in zip(STRENGTH_LABELS, STRENGTH_COLS):
                    src_ci = header_to_col.get(src_col_name)
                    if src_ci and src_ci <= len(raw_row):
                        val = raw_row[src_ci - 1]
                        if val and str(val).strip().lower() not in ('', 'not demonstrated', 'none', 'n/a'):
                            parts.append(f"{label}: {str(val).strip()}")
                cell_val = ", ".join(parts) if parts else ""
                _ov_dat(ov, data_row, ov_col, cell_val, bg=bg, purple=True)

            elif ov_hdr == 'Key Coaching Points':
                parts = []
                for area_col, action_col in COACHING_PAIRS:
                    area_ci   = header_to_col.get(area_col)
                    action_ci = header_to_col.get(action_col)
                    area_val   = (raw_row[area_ci - 1]   if area_ci   and area_ci   <= len(raw_row) else None)
                    action_val = (raw_row[action_ci - 1] if action_ci and action_ci <= len(raw_row) else None)
                    area_s   = str(area_val).strip()   if area_val   else ""
                    action_s = str(action_val).strip() if action_val else ""
                    if area_s or action_s:
                        parts.append(f"{area_s} - {action_s}" if (area_s and action_s)
                                     else (area_s or action_s))
                cell_val = ", ".join(parts) if parts else ""
                _ov_dat(ov, data_row, ov_col, cell_val, bg=bg, purple=True)

            elif ov_hdr == 'Competitors':
        
                parts = []
                for label, src_col_name in zip(COMPETITOR_CLUB_LABELS, COMPETITOR_CLUB_COLS):
                    src_ci = header_to_col.get(src_col_name)
                    if src_ci and src_ci <= len(raw_row):
                        val = raw_row[src_ci - 1]
                        v = str(val).strip() if val else ""
                        skip = v.lower() in ('', 'not mentioned', 'no', 'n/a', 'none')
                        if not skip:
                            parts.append(f"{label}: {v}")
                cell_val = " | ".join(parts) if parts else "Not mentioned"
                _ov_dat(ov, data_row, ov_col, cell_val, bg=bg, purple=True)

            elif ov_hdr == 'Discounts Offered':
                src_ci = header_to_col.get('Discounts Offered')
                val = (raw_row[src_ci - 1] if src_ci and src_ci <= len(raw_row) else None)
                _ov_dat(ov, data_row, ov_col, val, bg=bg, purple=True)

            else:
                src_ci = header_to_col.get(ov_col_key)
                val = (raw_row[src_ci - 1] if src_ci and src_ci <= len(raw_row) else None)
                if ov_hdr == 'Booking Confirmed':
                    val = 'Yes' if isinstance(val, str) and val.strip().lower() == 'yes' else 'No'
                _ov_dat(ov, data_row, ov_col, val, bg=bg, purple=False)

            ov_col += 1

        ov.row_dimensions[data_row].height = 60
        data_row += 1

    col_widths = {
        1: 12,  # Call Date
        2: 10,  # Call Time
        3: 10,  # Call Duration
        4: 14,  # Agent
        5: 14,  # TL
        6: 16,  # Manager
        7: 30,  # Outcome Summary
        8: 40,  # Quotes Presented
        9: 14,  # Final Booked Quote Price
        10: 10, # Booking Confirmed
        11: 45, # Competitors  (new — clubbed)
        12: 30, # Discounts Offered  (new)
        13: 30, # Greeting Quote
        14: 28, # Why Not Booked
        15: 16, # Destination
        16: 22, # Hotel Name
        17: 22, # Travel Dates
        18: 10, # Duration Nights
        19: 10, # Flexible Dates
        20: 16, # Departure Airport
        21: 8,  # Adults
        22: 8,  # Children
        23: 12, # Board Basis
        24: 35, # Ancillary Note
        25: 35, # Feedback Note
        26: 40, # Top Strengths
        27: 50, # Key Coaching Points
        28: 12, # Coaching Required
        29: 50, # Overall Call Summary
        30: 20, # Call Id
    }
    for ci, w in col_widths.items():
        ov.column_dimensions[get_column_letter(ci)].width = w

    ov.freeze_panes = "A3"
    log.info(f"  Overview sheet built: {data_row - 3} data rows")





def _build_agent_skills_sheet(wb, raw_ws, raw_headers_row2: list):
    """
    Build the '📈 Skills & Coaching' sheet in wb.
    Reads data from raw_ws (the Raw Data worksheet).
    raw_headers_row2: list of header values from row 2 of raw_ws.
    """
    header_to_col = {}
    for ci, h in enumerate(raw_headers_row2, 1):
        if h and h not in header_to_col:
            header_to_col[h] = ci


    def _cols_for_prefix(prefix):
        return [(ci, h) for ci, h in enumerate(raw_headers_row2, 1)
                if h and str(h).lower().startswith(prefix.lower())]

    agent_cols = [
        (header_to_col.get('Agent'),          'Agent'),
        (header_to_col.get('TL'),             'TL'),
        (header_to_col.get('Manager'),        'Manager'),
    ]

    section5_cols = _cols_for_prefix('section5')   
    section6_cols = _cols_for_prefix('section6')  

    ws = wb.create_sheet("📈 Skills & Coaching")
    ws.sheet_view.showGridLines = False

    S_NAVY   = "1F3864"
    S_GOLD   = "FFD700"
    S1_BG    = "1B5E20"   
    S2_BG    = "4A148C"   
    S3_BG    = "004D40"
    S1_HDR   = "A5D6A7"   
    S2_HDR   = "CE93D8"  
    S3_HDR   = "4DD0E1"  
    S1_TINT  = "F1F8E9"
    S2_TINT  = "F3E5F5"
    S3_TINT  = "E0F7FA"

    thin_s = Side(style="thin", color="BFBFBF")
    bdr    = Border(left=thin_s, right=thin_s, top=thin_s, bottom=thin_s)

    def _hdr_cell(r, c, val, bg, fg="FFFFFF"):
        cell = ws.cell(r, c, val)
        cell.fill      = PatternFill("solid", fgColor=bg)
        cell.font      = Font(name="Calibri", bold=True, size=9, color=fg)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        cell.border    = bdr
        return cell

    def _dat_cell(r, c, val, bg):
        cell = ws.cell(r, c, val)
        cell.fill      = PatternFill("solid", fgColor=bg)
        cell.font      = Font(name="Calibri", size=9)
        cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
        cell.border    = bdr
        return cell

    def _banner(r, c_start, c_end, text, bg):
        if c_start < c_end:
            ws.merge_cells(start_row=r, start_column=c_start,
                           end_row=r, end_column=c_end)
        cell = ws.cell(r, c_start, text)
        cell.fill      = PatternFill("solid", fgColor=bg)
        cell.font      = Font(name="Calibri", bold=True, size=11, color="FFFFFF")
        cell.alignment = Alignment(horizontal="left", vertical="center")
        cell.border    = bdr
        ws.row_dimensions[r].height = 22

    total_cols = 3 + len(section5_cols) + len(section6_cols)
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=max(total_cols, 1))
    tc = ws.cell(1, 1, " HOLIDAYS  |  SKILLS & COACHING")
    tc.fill      = PatternFill("solid", fgColor=S_NAVY)
    tc.font      = Font(name="Calibri", bold=True, size=14, color=S_GOLD)
    tc.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 28


    _banner(2, 1, 3, "§1  Agent", S1_BG)
    for ci, (raw_ci, label) in enumerate(agent_cols, 1):
        _hdr_cell(3, ci, label, S1_HDR, "000000")


    s2_start = 4
    s2_end   = 3 + len(section5_cols)
    if section5_cols:
        _banner(2, s2_start, s2_end, "§2  Skill Score Data", S2_BG)
        for offset, (raw_ci, raw_hdr) in enumerate(section5_cols):

            parts = str(raw_hdr).split("\n") if raw_hdr else [""]
            label = "\n".join(p.replace("Section5", "").replace("section5", "").strip()
                              for p in parts if p.strip()).strip()
            _hdr_cell(3, s2_start + offset, label or raw_hdr, S2_HDR, "000000")

    s3_start = s2_end + 1
    s3_end   = s3_start + len(section6_cols) - 1
    if section6_cols:
        _banner(2, s3_start, s3_end, "§3  Outcome & Coaching", S3_BG)
        for offset, (raw_ci, raw_hdr) in enumerate(section6_cols):
            parts = str(raw_hdr).split("\n") if raw_hdr else [""]
            label = "\n".join(p.replace("Section6", "").replace("section6", "").strip()
                              for p in parts if p.strip()).strip()
            _hdr_cell(3, s3_start + offset, label or raw_hdr, S3_HDR, "000000")

    ws.row_dimensions[3].height = 45


    data_row = 4
    for raw_row in raw_ws.iter_rows(min_row=3, values_only=True):
        if all(v is None for v in raw_row):
            continue

 
        for ci, (raw_ci, _) in enumerate(agent_cols, 1):
            val = raw_row[raw_ci - 1] if raw_ci and raw_ci <= len(raw_row) else None
            _dat_cell(data_row, ci, val, S1_TINT)

        for offset, (raw_ci, _) in enumerate(section5_cols):
            val = raw_row[raw_ci - 1] if raw_ci <= len(raw_row) else None
            _dat_cell(data_row, s2_start + offset, val, S2_TINT)

      
        for offset, (raw_ci, _) in enumerate(section6_cols):
            val = raw_row[raw_ci - 1] if raw_ci <= len(raw_row) else None
            _dat_cell(data_row, s3_start + offset, val, S3_TINT)

        ws.row_dimensions[data_row].height = 55
        data_row += 1


    for ci in range(1, total_cols + 1):
        ws.column_dimensions[get_column_letter(ci)].width = (
            14 if ci <= 3 else 35
        )

    ws.freeze_panes = "A4"
    log.info(f"  Skills & Coaching sheet built: {data_row - 4} data rows, "
             f"{len(section5_cols)} skill cols, {len(section6_cols)} coaching cols")



def _load_call_id_sidecar() -> dict:
    """Load the call_id → customer_call_id map written by main.py."""
    try:
        if os.path.exists(CALL_ID_SIDECAR):
            with open(CALL_ID_SIDECAR, encoding="utf-8") as f:
                return json.load(f)
    except Exception as e:
        log.warning(f"  Could not read call_id sidecar: {e}")
    return {}


def build_second_excel(combined_calls: list, out_path: str) -> bool:
    """


    """
    if not combined_calls:
        log.warning("  build_second_excel: no calls, skipping")
        return False

    sidecar = _load_call_id_sidecar()

    NAVY   = "1F3864"
    GOLD   = "FFD700"
    HDR_BG = "2E5FA3"
    TINT1  = "EBF2FB"
    TINT2  = "FFFFFF"

    thin_s = Side(style="thin", color="BFBFBF")
    bdr    = Border(left=thin_s, right=thin_s, top=thin_s, bottom=thin_s)

    wb = Workbook()
    ws = wb.active
    ws.title = " Call ID Reference"
    ws.sheet_view.showGridLines = False

    # Title row
    ws.merge_cells("A1:C1")
    tc = ws["A1"]
    tc.value     = " HOLIDAYS  |  CALL ID REFERENCE"
    tc.fill      = PatternFill("solid", fgColor=NAVY)
    tc.font      = Font(name="Calibri", bold=True, size=13, color=GOLD)
    tc.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 26

    # Header row
    headers = ["Call ID", "Customer Call ID", "Customer Phone Number"]
    for ci, hdr in enumerate(headers, 1):
        c = ws.cell(2, ci, hdr)
        c.fill      = PatternFill("solid", fgColor=HDR_BG)
        c.font      = Font(name="Calibri", bold=True, size=10, color="FFFFFF")
        c.alignment = Alignment(horizontal="center", vertical="center")
        c.border    = bdr
    ws.row_dimensions[2].height = 22

    # Data rows
    for row_idx, call in enumerate(combined_calls, 3):
        call_id = call.get("call_id", "")
        phone   = (call
                   .get("section1_call_and_customer_snapshot", {})
                   .get("customer", {})
                   .get("phone_number", "Not mentioned"))
        cust_call_id = sidecar.get(str(call_id), {}).get("customer_call_id", "")

        bg = TINT1 if row_idx % 2 == 1 else TINT2
        for ci, val in enumerate([call_id, cust_call_id, phone], 1):
            c = ws.cell(row_idx, ci, val)
            c.fill      = PatternFill("solid", fgColor=bg)
            c.font      = Font(name="Calibri", size=10)
            c.alignment = Alignment(horizontal="left", vertical="center")
            c.border    = bdr
        ws.row_dimensions[row_idx].height = 18

    # Column widths
    ws.column_dimensions["A"].width = 40
    ws.column_dimensions["B"].width = 22
    ws.column_dimensions["C"].width = 22

    ws.freeze_panes = "A3"
    ws.auto_filter.ref = f"A2:C{ws.max_row}"

    wb.save(out_path)
    log.info(f"  second Excel saved: {out_path} ({len(combined_calls)} rows)")
    return True


def build_master_excel(combined_calls: list, out_path: str) -> bool:
    if not combined_calls:
        log.warning("  build_master_excel: no calls, skipping")
        return False

    df = pd.DataFrame([_flatten(r) for r in combined_calls])
    if ("section4_quality_parameters.total_quality_score" in df.columns and
            "section4_quality_parameters.total_quality_max" in df.columns):
        df["quality_percentage"] = (
            df["section4_quality_parameters.total_quality_score"].astype(float) /
            df["section4_quality_parameters.total_quality_max"].astype(float)
        ) * 100

    raw_file = out_path.replace(".xlsx", "_raw.xlsx")
    df.to_excel(raw_file, index=False, sheet_name="Raw Data")

    shutil.copy(raw_file, out_path)
    wb = load_workbook(out_path)
    ws = wb.active
    ws.title = "Raw Data"

    raw_headers = [cell.value for cell in ws[1]]
    NUM_COLS    = len(raw_headers)
    col_sections    = [_detect(h)[0] for h in raw_headers]
    col_subsections = [_detect(h)[1] for h in raw_headers]

    section_starts = {1}
    for i in range(1, NUM_COLS):
        if col_sections[i] != col_sections[i - 1]:
            section_starts.add(i + 1)

    ws.insert_rows(1)
    ws.row_dimensions[1].height = 30
    ws.row_dimensions[2].height = 52

    groups, cur_sec, cur_start = [], col_sections[0], 1
    for i in range(1, NUM_COLS):
        if col_sections[i] != cur_sec:
            groups.append((cur_sec, cur_start, i))
            cur_sec, cur_start = col_sections[i], i + 1
    groups.append((cur_sec, cur_start, NUM_COLS))

    for sec, sc, ec in groups:
        pal = PALETTE.get(sec, PALETTE["default"])
        if sc != ec:
            ws.merge_cells(start_row=1, start_column=sc, end_row=1, end_column=ec)
        cell = ws.cell(row=1, column=sc)
        cell.value     = SECTION_LABELS.get(sec, sec)
        cell.fill      = PatternFill("solid", fgColor=pal["dark"])
        cell.font      = Font(bold=True, color="FFFFFF", size=11, name="Arial")
        cell.alignment = Alignment(horizontal="center", vertical="center")
        cell.border    = Border(left=THICK_SIDE, right=THIN_SIDE, top=THICK_SIDE, bottom=THICK_SIDE)

    for ci in range(1, NUM_COLS + 1):
        sec   = col_sections[ci - 1]
        sub   = col_subsections[ci - 1]
        pal   = PALETTE.get(sec, PALETTE["default"])
        shade = pal["subs"].get(sub, list(pal["subs"].values())[0])
        cell  = ws.cell(row=2, column=ci)
        _raw_hdr = _clean_header(raw_headers[ci - 1])
        _RENAME_MAP = {
            'Agent\nPseudo Name':       'Agent',
            'Agent\nReporting Lead':    'TL',
            'Agent\nReporting Manager': 'Manager',
        }
        cell.value     = _RENAME_MAP.get(_raw_hdr, _raw_hdr)
        cell.fill      = PatternFill("solid", fgColor=shade)
        cell.font      = Font(bold=True, size=8, name="Arial")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        left  = THICK_SIDE if ci in section_starts else THIN_SIDE
        right = THICK_SIDE if (ci + 1) in section_starts else THIN_SIDE
        cell.border = Border(left=left, right=right, top=THICK_SIDE, bottom=THICK_SIDE)

    for row in ws.iter_rows(min_row=3, max_row=ws.max_row):
        for cell in row:
            ci = cell.column
            if ci > NUM_COLS:
                continue
            pal        = PALETTE.get(col_sections[ci - 1], PALETTE["default"])
            cell.fill  = PatternFill("solid", fgColor=pal["tint"])
            cell.font  = Font(size=9, name="Arial")
            cell.alignment = Alignment(horizontal="left", vertical="top", wrap_text=True)
            left  = THICK_SIDE if ci in section_starts else THIN_SIDE
            right = THICK_SIDE if (ci + 1) in section_starts else THIN_SIDE
            cell.border = Border(left=left, right=right, top=THIN_SIDE, bottom=THIN_SIDE)

    for ci in range(1, NUM_COLS + 1):
        max_len = 0
        for row in ws.iter_rows(min_row=2, max_col=ci, max_row=ws.max_row):
            for cell in row:
                if cell.column == ci and cell.value:
                    max_len = max(max_len, max(len(ln) for ln in str(cell.value).splitlines()))
        ws.column_dimensions[get_column_letter(ci)].width = min(max_len + 2, 40)

    ws.freeze_panes    = "A3"
    ws.auto_filter.ref = f"A2:{get_column_letter(NUM_COLS)}{ws.max_row}"

    raw_headers_row2 = [ws.cell(row=2, column=ci).value for ci in range(1, NUM_COLS + 1)]
    _build_overview_sheet(wb, ws, raw_headers_row2)
    _build_agent_skills_sheet(wb, ws, raw_headers_row2)


    wb.move_sheet(" Overview",      offset=-len(wb.worksheets))
    wb.move_sheet(" Skills & Coaching", offset=-len(wb.worksheets) + 1)

    wb.save(out_path)
    try:
        os.remove(raw_file)
    except Exception:
        pass
    log.info(f"  Master Excel (3 sheets) saved: {out_path}")
    return True




def build_hourly_report(
    date_str: str,
    hour_label: str,
    new_jsons_this_window: list,
    cumulative_claude_rows: list,
    output_dir: str,
) -> tuple:
    os.makedirs(REPORTS_DIR, exist_ok=True)
    safe_hour = hour_label.replace(":", "")

    all_calls = build_mega_json(output_dir)
    if not all_calls:
        log.warning("  No calls available — skipping report")
        return "", "", cumulative_claude_rows

    final_path = os.path.join(
        REPORTS_DIR,
        f"_Holidays_{date_str}_{safe_hour}.xlsx"
    )
    ok = build_master_excel(all_calls, final_path)
    if not ok:
        return "", "", cumulative_claude_rows

    # second's separate Excel (Call ID reference)
    second_path = os.path.join(
        REPORTS_DIR,
        f"CallID_Reference_{date_str}_{safe_hour}.xlsx"
    )
    build_second_excel(all_calls, second_path)

    return final_path, second_path, cumulative_claude_rows



def count_calls(output_dir: str) -> int:
    count = 0
    for path in glob.glob(os.path.join(output_dir, "*.json")):
        try:
            with open(path) as f: rec = json.load(f)
            if rec.get("processing_metadata", {}).get("status") == "SUCCESS":
                count += 1
        except: pass
    return count

def send_email(date_str: str, report_path: str, hour_label: str, call_count: int) -> bool:
    if not os.path.exists(report_path):
        log.error(f"  Email skipped — file not found: {report_path}"); return False
    try:
        friendly = _dt_module.datetime.strptime(date_str, "%Y-%m-%d").strftime("%d %b %Y")
    except:
        friendly = date_str
    now_utc = _dt_module.datetime.now(timezone.utc).strftime("%H:%M UTC")
    fname   = os.path.basename(report_path)

    is_final = (hour_label == "23:00")
    if is_final:
        subject = f" FINAL Daily Call Report —  Holidays — {friendly}"
        badge   = "FINAL REPORT"
        subline = "This is the <strong>final report</strong> covering all calls for today."
    else:
        subject = f"Hourly Report —  Holidays — {friendly} — {hour_label}"
        badge   = f"HOURLY REPORT — {hour_label}"
        subline = (f"Covers all calls analysed up to <strong>{hour_label} UK time</strong>. "
                   f"Next update at the top of the following hour.")

    html = f"""<html><body style="font-family:Arial,sans-serif;font-size:14px;color:#333;padding:20px;">
<table width="100%" style="max-width:620px;margin:auto;">
<tr><td style="background:#1F3864;padding:20px;border-radius:6px 6px 0 0;">
  <span style="color:#fff;font-size:17px;font-weight:bold;"> HOLIDAYS | Daily Call Report</span><br/>
  <span style="color:#D9E1F2;font-size:12px;">{friendly} · {now_utc}</span></td></tr>
<tr><td style="background:#2E5FA3;padding:7px 20px;">
  <span style="color:#fff;font-size:12px;font-weight:bold;letter-spacing:1px;">{badge}</span></td></tr>
<tr><td style="background:#f9f9f9;padding:22px;border:1px solid #e0e0e0;">
  <p>Hi Team,</p><p>{subline}</p>
  <table cellpadding="8" style="font-size:13px;border-collapse:collapse;width:100%;">
    <tr style="background:#D9E1F2;"><td style="border:1px solid #ccc;font-weight:bold;">Report date</td>
    <td style="border:1px solid #ccc;">{friendly}</td></tr>
    <tr><td style="border:1px solid #ccc;font-weight:bold;">Report window</td>
    <td style="border:1px solid #ccc;">08:00 – {hour_label} UK</td></tr>
    <tr style="background:#f0f0f0;"><td style="border:1px solid #ccc;font-weight:bold;">Total calls</td>
    <td style="border:1px solid #ccc;">{call_count}</td></tr>
    <tr><td style="border:1px solid #ccc;font-weight:bold;">Generated</td>
    <td style="border:1px solid #ccc;">{now_utc}</td></tr>
    <tr style="background:#f0f0f0;"><td style="border:1px solid #ccc;font-weight:bold;">Attached</td>
    <td style="border:1px solid #ccc;">{fname}</td></tr>
  </table>
  <p style="margin-top:16px;font-size:13px;color:#555;">
    Sheets: 📊 Overview · 📋 Raw Data
  </p>
  <p style="font-size:12px;color:#aaa;margin-top:20px;"> Holidays QA Pipeline — automated report.</p>
</td></tr>
<tr><td style="background:#1F3864;padding:10px;text-align:center;border-radius:0 0 6px 6px;">
  <span style="color:#8899bb;font-size:11px;">Do not reply to this email</span></td></tr>
</table></body></html>"""

    plain = (f" Holidays — {badge}\n"
             f"Date: {friendly}\nCalls: {call_count}\n"
             f"Generated: {now_utc}\nAttached: {fname}")

    msg = MIMEMultipart("mixed")
    msg["Subject"] = subject
    msg["From"]    = SMTP["from"]
    msg["To"]      = ", ".join(TO_EMAILS)
    msg["Cc"]      = ", ".join(CC_EMAILS)
    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText(plain, "plain", "utf-8"))
    alt.attach(MIMEText(html,  "html",  "utf-8"))
    msg.attach(alt)
    with open(report_path, "rb") as f:
        part = MIMEBase("application",
                        "vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        part.set_payload(f.read())
    encoders.encode_base64(part)
    part.add_header("Content-Disposition", f'attachment; filename="{fname}"')
    msg.attach(part)

    try:
        log.info(f"  Sending: {subject}")
        with smtplib.SMTP(SMTP["host"], SMTP["port"]) as server:
            server.ehlo(); server.starttls(); server.ehlo()
            server.login(SMTP["username"], SMTP["password"])
            server.sendmail(SMTP["from"], TO_EMAILS + CC_EMAILS, msg.as_string())
        log.info(f"  Email sent ✓ ({len(TO_EMAILS + CC_EMAILS)} recipients)")
        return True
    except Exception as e:
        log.error(f"  Email failed: {e}"); return False


def send_second_email(date_str: str, second_path: str, hour_label: str, call_count: int) -> bool:
    """Send the Call ID Reference Excel ONLY to secondB@.com."""
    if not os.path.exists(second_path):
        log.error(f"  second email skipped — file not found: {second_path}"); return False
    try:
        friendly = _dt_module.datetime.strptime(date_str, "%Y-%m-%d").strftime("%d %b %Y")
    except:
        friendly = date_str
    now_utc = _dt_module.datetime.now(timezone.utc).strftime("%H:%M UTC")
    fname   = os.path.basename(second_path)
    is_final = (hour_label == "23:00")

    subject = (f" FINAL Call ID Reference —  Holidays — {friendly}"
               if is_final else
               f" Call ID Reference —  Holidays — {friendly} — {hour_label}")

    html = f"""<html><body style="font-family:Arial,sans-serif;font-size:14px;color:#333;padding:20px;">
<table width="100%" style="max-width:580px;margin:auto;">
<tr><td style="background:#1F3864;padding:18px;border-radius:6px 6px 0 0;">
  <span style="color:#fff;font-size:16px;font-weight:bold;"> HOLIDAYS | Call ID Reference</span><br/>
  <span style="color:#D9E1F2;font-size:12px;">{friendly} · {now_utc}</span></td></tr>
<tr><td style="background:#f9f9f9;padding:20px;border:1px solid #e0e0e0;">
  <p>Hi second,</p>
  <p>Please find the Call ID reference attached — {call_count} calls as of {hour_label} UK time.</p>
  <p style="font-size:12px;color:#aaa;">Columns: Call ID · Customer Call ID · Customer Phone Number</p>
</td></tr>
<tr><td style="background:#1F3864;padding:8px;text-align:center;border-radius:0 0 6px 6px;">
  <span style="color:#8899bb;font-size:11px;">Do not reply to this email</span></td></tr>
</table></body></html>"""

    plain = f" Holidays — Call ID Reference\nDate: {friendly}\nCalls: {call_count}\nAttached: {fname}"

    msg = MIMEMultipart("mixed")
    msg["Subject"] = subject
    msg["From"]    = SMTP["from"]
    msg["To"]      = second_EMAIL
    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText(plain, "plain", "utf-8"))
    alt.attach(MIMEText(html,  "html",  "utf-8"))
    msg.attach(alt)
    with open(second_path, "rb") as f:
        part = MIMEBase("application",
                        "vnd.openxmlformats-officedocument.spreadsheetml.sheet")
        part.set_payload(f.read())
    encoders.encode_base64(part)
    part.add_header("Content-Disposition", f'attachment; filename="{fname}"')
    msg.attach(part)

    try:
        log.info(f"  Sending second email: {subject}")
        with smtplib.SMTP(SMTP["host"], SMTP["port"]) as server:
            server.ehlo(); server.starttls(); server.ehlo()
            server.login(SMTP["username"], SMTP["password"])
            server.sendmail(SMTP["from"], [second_EMAIL], msg.as_string())
        log.info(f"  second email sent ✓ ({second_EMAIL})")
        return True
    except Exception as e:
        log.error(f"  second email failed: {e}"); return False



def midnight_reset(last_date: str, current_date: str) -> str:
    if last_date == current_date: return current_date
    log.info(f"  NEW DAY {last_date} → {current_date} — resetting local state")
    cleared = 0
    for path in glob.glob(os.path.join(OUTPUT_DIR, "*.json")):
        try: os.remove(path); cleared += 1
        except: pass
    try: os.remove(PROCESSED_LOG)
    except: pass
    for path in glob.glob(os.path.join(REPORTS_DIR, f"*{last_date}*")):
        try: os.remove(path)
        except: pass
    log.info(f"  Reset done — cleared {cleared} JSONs")
    return current_date



_shutdown = False

def handle_signal(sig, frame):
    global _shutdown
    log.info("Shutdown signal — stopping after current iteration")
    _shutdown = True

def main():
    global _shutdown
    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT,  handle_signal)

    log.info("=" * 65)
    log.info(" Holidays Pipeline starting")
    log.info(f"  Analyzer:    {ANALYZER_DIR}")
    log.info(f"  JSON store:  {OUTPUT_DIR}")
    log.info(f"  Reports:     {REPORTS_DIR}")
    log.info(f"  IN:   gs://{BUCKET2_NAME}/{BUCKET2_FOLDER}/<date>/")
    log.info(f"  OUT:  gs://{BUCKET3_NAME}/{BUCKET3_FOLDER}/<date>/")
    log.info(f"  Pass 1: {config.PASS1_MODEL_ID} (port {config.PASS1_VLLM_PORT})")
    log.info(f"  Pass 2: {config.PASS2_MODEL_ID} (port {config.PASS2_VLLM_PORT})")
    log.info(f"  Schedule: hourly reports at {REPORT_HOURS_UK[0]:02d}:00 – {REPORT_HOURS_UK[-1]:02d}:00 UK")
    log.info(f"  Auto-stop: {IDLE_STOP_MINUTES} min idle after 23:00 UK")
    log.info("=" * 65)

  
    if not start_vllm_servers():
        log.error("Cannot start vLLM servers — exiting"); sys.exit(1)

    processed             = load_processed()
    gcs                   = gcs_client()
    current_day           = today_folder()
    cumulative_claude_rows: list = []
    new_jsons_this_window: list  = []
    last_report_hour      = _uk_now().hour
    last_new_transcript   = time.time()
    past_business_hours   = False

    while not _shutdown:
        try:
            utc_now = _dt_module.datetime.now(timezone.utc)
            uk_now  = _uk_now()
            date    = utc_now.strftime("%Y-%m-%d")
            uk_hour = uk_now.hour

          
            if date != current_day:
                current_day            = midnight_reset(current_day, date)
                processed              = load_processed()
                cumulative_claude_rows = []
                new_jsons_this_window  = []
                last_report_hour       = _uk_now().hour
                past_business_hours    = False
                last_new_transcript    = time.time()

            if uk_hour >= 23:
                past_business_hours = True

            if past_business_hours and uk_hour >= 23:
                idle_secs = time.time() - last_new_transcript
                if idle_secs >= IDLE_STOP_MINUTES * 60:
                    log.info(
                        f"  No new transcripts for {IDLE_STOP_MINUTES} min "
                        f"after 23:00 UK — stopping pipeline"
                    )
                    break

           
            log.info(
                f"--- Poll {utc_now.strftime('%H:%M:%S UTC')} "
                f"(UK {uk_now.strftime('%H:%M')}) ---"
            )
            new_blobs = list_new_transcripts(gcs, processed)

            if new_blobs:
                last_new_transcript = time.time()
                log.info(f"  Found {len(new_blobs)} new transcript(s) — analysing...")

                local_paths = download_transcripts(gcs, new_blobs)
                new_jsons   = run_analyzer()

                if new_jsons:
                    upload_all_new_jsons(gcs, new_jsons)
                    new_jsons_this_window.extend(new_jsons)
                    log.info(f"  {len(new_jsons)} JSONs saved locally + uploaded to GCS")

                for blob in new_blobs:
                    processed.add(blob.name)
                save_processed(processed)
                cleanup_transcripts(local_paths)
            else:
                log.info("  No new transcripts this poll")

           
            if uk_hour in REPORT_HOURS_UK and uk_hour != last_report_hour:
                hour_label       = f"{uk_hour:02d}:00"
                last_report_hour = uk_hour
                log.info(f"  ── Hourly report trigger: {hour_label} UK ──")

                if not build_mega_json(OUTPUT_DIR):
                    log.warning("  No calls to report yet — skipping this hour")
                else:
                    final_path, second_path, cumulative_claude_rows = build_hourly_report(
                        date_str              = date,
                        hour_label            = hour_label,
                        new_jsons_this_window = list(new_jsons_this_window),
                        cumulative_claude_rows= cumulative_claude_rows,
                        output_dir            = OUTPUT_DIR,
                    )
                    new_jsons_this_window = []

                    n_calls = count_calls(OUTPUT_DIR)
                    if final_path:
                        upload_excel_to_gcs(gcs, final_path, date)
                        send_email(date, final_path, hour_label, n_calls)
                    else:
                        log.warning("  Report build returned empty path — team email skipped")

                    if second_path:
                        upload_excel_to_gcs(gcs, second_path, date)
                        send_second_email(date, second_path, hour_label, n_calls)
                    else:
                        log.warning("  second Excel build failed — second email skipped")

        except Exception as e:
            log.exception(f"Poll cycle error: {e}")

        for _ in range(POLL_INTERVAL_SEC):
            if _shutdown: break
            time.sleep(1)

    log.info("Pipeline stopped cleanly")


if __name__ == "__main__":
    main()
