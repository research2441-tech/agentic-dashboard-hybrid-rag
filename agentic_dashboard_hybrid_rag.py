# %% [markdown]
# # Autonomous Multi-Agent Collaboration Framework for Hybrid RAG in an AI-Assisted Dashboard
# ### Code accompanying the article by Thiruneelakandan A. and A. Umamageswari
#
# *Terminology:* where the explanations below say **the paper** or **original specification**, they mean the method description
# of the framework. The experiments reported in the article use the configuration in this notebook; Section 13 lists every
# point where it departs from the method description (smaller backbone, SQLite, local encoder) and why.
#
# **How to run (Colab free tier, 2026):** `Runtime → Change runtime type → T4 GPU`, then `Runtime → Run all`.
# No API keys, no Kaggle login and no manual uploads are needed. Every dataset and model is pulled from public
# mirrors inside the notebook.
#
# ---
# ## The story this notebook tells
#
# A business user types a question such as *"Why did revenue in the South region drop last month?"*.
# A single-pass NL2SQL model answers this badly: it guesses join paths across a large schema, invents column
# names, crashes on a syntax slip, draws an unreadable chart and cannot say *why* anything happened, because the
# "why" lives in documents, not in tables.
#
# The paper replaces that single pass with **five cooperating agents**:
#
# | Stage | Agent | Core mechanism in the paper |
# |---|---|---|
# | 1 | Intent & preprocessing | ReAct state machine `ℳ=⟨S,A,O,T,s₀,S_term⟩`, softmax routing head over SQL / RAG / Hybrid |
# | 2 | Schema metadata traversal | Enterprise Knowledge Graph + **H-RGCN** with basis decomposition, cross-attention relevance, **Minimum Steiner Tree** |
# | 3 | Hybrid retrieval | **CFG-constrained decoding** (logit masking `z' = z + M`) for SQL, cosine top-K dense retrieval for documents |
# | 4 | Sandboxed execution | Read-only sandbox, 4-tier reward, **PPO** (clipped surrogate + value loss + entropy) for query repair |
# | 5 | Adaptive visualisation & storytelling | Column profiling `⟨τ, |C|, Skew, 𝕀_temp⟩`, deterministic Vega-Lite mark/scale rules, z-score + Δ_rel grounded narrative |
#
# We build each stage exactly as the equations describe, wire them into one pipeline, rebuild the four baselines,
# and then measure **Execution Accuracy (EX)**, **Zero-Error Chart production (ZEC)**, **Qualitative Insight
# Delivery (QID)** and **latency**, producing every table (1–8) and figure (1–4) of the paper.
#
# ---
# ## Read this before you trust any number
#
# The paper's experiment cannot be copied 1:1 on a free Colab GPU, and some of its inputs were never released.
# Where that happens the notebook uses the closest faithful substitute and **says so in the cell where it happens**
# (all substitutions are collected in the *Reproduction ledger* at the end):
#
# * **Backbone LLM**: original specification = Qwen-2.5-Coder-32B on an A100 80 GB. Colab T4 (16 GB) cannot hold it, so the
#   default is the same model family, **Qwen2.5-Coder-1.5B-Instruct** (change `CFG["LLM"]` to the 3B or 7B
#   variant if you have more GPU time).
# * **Embeddings**: paper = OpenAI `text-embedding-3-large` (paid API). Default = a local RoBERTa sentence
#   encoder. If you set an `OPENAI_API_KEY` secret, the notebook switches to the paper's model automatically.
# * **Database engine**: original specification = PostgreSQL 16 + pgvector. BIRD-SQL is distributed and officially scored as
#   **SQLite**, so the sandbox is read-only SQLite and the vector index is FAISS (cosine on unit vectors).
# * **Enterprise-Hybrid BI benchmark**: the paper's 500-prompt / 10-schema / 2,500-document custom set was not
#   published. The notebook **generates a synthetic stand-in with exactly that shape** from the paper's
#   description (5 domains × 2 schemas, planted anomalies with documented root causes).
# * **Human expert grading** (5 analysts): impossible here. QID uses the paper's *automated* LLM-as-a-Judge
#   branch, and a CSV is exported so human graders can score the same outputs.
# * **Results are measured, never copied.** Each results table shows the paper's reported value in a separate,
#   clearly-labelled column next to what this run actually measured. Expect them to differ.

# %% [markdown]
# ## 0. Environment setup
# The first cell installs the few libraries Colab does not ship with. `llguidance` is the grammar engine that
# powers constrained decoding (the same engine the `outlines` library uses under the hood).

# %%
import sys, subprocess, importlib, importlib.util
def _pip(*pkgs):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=False)
_needed = {"llguidance": "llguidance", "faiss": "faiss-cpu", "sqlglot": "sqlglot", "vl_convert": "vl-convert-python",
           "sentence_transformers": "sentence-transformers", "peft": "peft", "networkx": "networkx",
           "altair": "altair", "jsonschema": "jsonschema", "accelerate": "accelerate"}
_missing = [p for m, p in _needed.items() if importlib.util.find_spec(m) is None]
if _missing:
    print("Installing:", _missing); _pip(*_missing)
try:
    import bitsandbytes  # only used by the RAT-SQL + CodeLlama baseline (4-bit loading)
except Exception:
    _pip("bitsandbytes")
print("Environment ready.")

# %%
import os, re, json, time, math, random, gc, shutil, zipfile, sqlite3, copy, string, warnings, inspect, itertools
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import torch, torch.nn as nn, torch.nn.functional as F
import networkx as nx
import sqlglot
from sqlglot import exp
warnings.filterwarnings("ignore")
pd.set_option("display.max_colwidth", 120); pd.set_option("display.width", 200)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SMOKE = os.environ.get("REPRO_SMOKE", "0") == "1"   # tiny configuration used only to self-test the notebook
SEED = 42
def set_seed(s=SEED):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)
set_seed()
WORK = Path("/content/agentic_bi") if Path("/content").exists() else Path("./agentic_bi_work")
WORK.mkdir(parents=True, exist_ok=True)
print("Device:", DEVICE, "| GPU:", torch.cuda.get_device_name(0) if DEVICE == "cuda" else "none", "| work dir:", WORK)
if DEVICE != "cuda":
    print("⚠ No GPU detected. Use Runtime → Change runtime type → T4 GPU; on CPU the LLM stages are very slow.")

# %% [markdown]
# ## 1. Configuration: every hyper-parameter the paper states
# Values marked **(paper)** come straight from the Experimental Configuration section. Values marked
# **(unspecified)** are needed to run but are not given in the paper; standard defaults are used and listed again
# in the ledger. `RUN_SCALE` only controls how many evaluation questions are used, so the notebook finishes inside
# a free Colab session: `"quick"` ≈ 1.5 h on a T4, `"full"` uses every test question you can afford.

# %%
RUN_SCALE = "quick"          # "quick" | "standard" | "full"
_scale = {"quick": dict(N_BIRD_EVAL=60, N_ENT_EVAL=40, PPO_ITERS=12),
          "standard": dict(N_BIRD_EVAL=200, N_ENT_EVAL=120, PPO_ITERS=30),
          "full": dict(N_BIRD_EVAL=10_000, N_ENT_EVAL=10_000, PPO_ITERS=60)}[RUN_SCALE]
CFG = dict(
    # backbone & encoders
    LLM="Qwen/Qwen2.5-Coder-1.5B-Instruct",            # original specification: Qwen-2.5-Coder-32B-Instruct (same family, scaled to T4)
    JUDGE_LLM="Qwen/Qwen2.5-3B-Instruct",              # LLM-as-a-Judge for QID (separate model from the generator)
    RATSQL_LLM="defog/sqlcoder-7b-2",                  # fine-tuned CodeLlama-7B used in the RAT-SQL + CodeLlama baseline
    ENCODER="sentence-transformers/all-distilroberta-v1",  # RoBERTa-family encoder (paper: "Transformer encoder like RoBERTa")
    OPENAI_EMBED="text-embedding-3-large",             # paper's embedding model (used only if OPENAI_API_KEY is set)
    EMBED_DIM_PAPER=1536,                              # paper: d = 1536
    # Stage 1 (paper)
    T_MAX=5, GAMMA_ROUTE=0.5,
    # Stage 2 (paper: L = 2, B = 4); hidden sizes (unspecified)
    RGCN_LAYERS=2, RGCN_BASES=4, RGCN_HIDDEN=256, SCORE_DIM=128, RGCN_EPOCHS=60, RGCN_LR=2e-3,
    # Stage 3
    TOP_K_DOCS=3,                                      # (unspecified) top-K passages
    MAX_SQL_TOKENS=160,
    # Stage 4 rewards (paper) and PPO (paper: eps in [0.1, 0.2]; rest unspecified)
    R_OK=1.0, R_EMPTY=-0.2, R_RUNTIME=-0.5, R_SYNTAX=-1.0,
    PPO_EPS=0.2, PPO_GAMMA=0.99, PPO_LAMBDA=0.95, PPO_C1=0.5, PPO_C2=0.01, PPO_LR=5e-5,
    PPO_EPOCHS=2, PPO_BATCH_EPISODES=6, PPO_TRAIN_HORIZON=2, LORA_R=16, LORA_ALPHA=32,
    SANDBOX_TIMEOUT_S=15,
    # Stage 5 (paper)
    SKEW_LOG=2.0, Z_ANOM=2.0, HIGH_CARD=20,
    # evaluation sizes
    **_scale,
)
if SMOKE:   # tiny self-test configuration (CPU-friendly); never used on Colab unless you set REPRO_SMOKE=1
    CFG.update(LLM="Qwen/Qwen2.5-Coder-0.5B-Instruct", JUDGE_LLM="Qwen/Qwen2.5-0.5B-Instruct", RATSQL_LLM=None,
               N_BIRD_EVAL=4, N_ENT_EVAL=6, PPO_ITERS=1, PPO_BATCH_EPISODES=2, RGCN_EPOCHS=3, MAX_SQL_TOKENS=80)
OPENAI_KEY = os.environ.get("OPENAI_API_KEY")
try:
    from google.colab import userdata
    OPENAI_KEY = OPENAI_KEY or userdata.get("OPENAI_API_KEY")
except Exception:
    pass
print(json.dumps({k: v for k, v in CFG.items()}, indent=1)[:1500])

# %% [markdown]
# ## 2. Data
# ### 2.1 BIRD-SQL (the paper's primary execution-accuracy benchmark)
# BIRD's full release has 12,751 question–SQL pairs over 95 databases, but the 33 GB *train* databases do not fit a
# free Colab session. We use the official **dev split** (1,534 questions, 11 SQLite databases, the split the BIRD
# leaderboard scores on). Its questions are divided by question into a training pool (H-RGCN, routing head and PPO
# need supervision), a validation pool (to learn the node threshold τ_node) and a held-out test pool.
#
# Download order: Hugging Face mirror → official BIRD OSS bucket. The ZIP contains SQLite files plus
# `database_description/*.csv`, the column documentation that becomes `Doc_v` in the knowledge-graph features.

# %%
def http_download(url, dest, chunk=1 << 20):
    import urllib.request
    dest = Path(dest); dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        while True:
            b = r.read(chunk)
            if not b: break
            f.write(b)
    tmp.rename(dest); return dest

def hf_file(repo, filename, dest):
    """Download one file from a public Hugging Face *dataset* repo (no token needed)."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0: return dest
    try:
        from huggingface_hub import hf_hub_download
        p = hf_hub_download(repo_id=repo, filename=filename, repo_type="dataset", local_dir=str(dest.parent))
        p = Path(p)
        if p != dest: shutil.move(str(p), str(dest))
        return dest
    except Exception as e:
        print("  hub client failed (", type(e).__name__, ") → plain HTTPS")
        return http_download(f"https://huggingface.co/datasets/{repo}/resolve/main/{filename}", dest)

BIRD_DIR = WORK / "bird"
def get_bird():
    BIRD_DIR.mkdir(parents=True, exist_ok=True)
    dbroot = BIRD_DIR / "dev_databases"
    if not (BIRD_DIR / "dev.json").exists():
        hf_file("nlile/BIRD-bench", "dev.json", BIRD_DIR / "dev.json")
    if not dbroot.exists():
        z = BIRD_DIR / "dev_databases.zip"
        try:
            hf_file("nlile/BIRD-bench", "dev_databases.zip", z)
        except Exception as e:
            print("HF mirror failed:", e, "→ trying the official BIRD bucket")
            off = BIRD_DIR / "dev.zip"
            http_download("https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip", off)
            with zipfile.ZipFile(off) as zz: zz.extractall(BIRD_DIR / "_off")
            inner = next((BIRD_DIR / "_off").rglob("dev_databases.zip")); shutil.move(str(inner), str(z))
            if not (BIRD_DIR / "dev.json").exists():
                shutil.copy(next((BIRD_DIR / "_off").rglob("dev.json")), BIRD_DIR / "dev.json")
        with zipfile.ZipFile(z) as zz: zz.extractall(BIRD_DIR)
        cand = [p for p in BIRD_DIR.rglob("dev_databases") if p.is_dir() and any(p.glob("*/*.sqlite"))]
        if cand and cand[0] != dbroot: shutil.move(str(cand[0]), str(dbroot))
        z.unlink(missing_ok=True)
    data = json.load(open(BIRD_DIR / "dev.json"))
    return data, dbroot

t0 = time.time()
bird_all, BIRD_DB_ROOT = get_bird()
bird_dbs = sorted(p.name for p in BIRD_DB_ROOT.iterdir() if (p / f"{p.name}.sqlite").exists())
print(f"BIRD dev: {len(bird_all)} questions over {len(bird_dbs)} databases ({time.time()-t0:.0f}s)")
print(pd.Series(Counter(x["db_id"] for x in bird_all)).sort_values(ascending=False).to_string())

# %%
def bird_db_path(db_id): return BIRD_DB_ROOT / db_id / f"{db_id}.sqlite"
rng = np.random.RandomState(SEED)
for i, x in enumerate(bird_all): x["uid"] = f"bird_{i}"; x["source"] = "BIRD"; x["intent"] = "SQL"
_by_db = defaultdict(list)
for x in bird_all: _by_db[x["db_id"]].append(x)
BIRD_TRAIN, BIRD_VAL, BIRD_TEST = [], [], []
for db, xs in _by_db.items():
    idx = rng.permutation(len(xs)); n = len(xs)
    BIRD_TRAIN += [xs[i] for i in idx[: int(0.40 * n)]]
    BIRD_VAL += [xs[i] for i in idx[int(0.40 * n): int(0.50 * n)]]
    BIRD_TEST += [xs[i] for i in idx[int(0.50 * n):]]
print(f"BIRD split → train {len(BIRD_TRAIN)} | val {len(BIRD_VAL)} | test pool {len(BIRD_TEST)}")
# %% [markdown]
# ### 2.2 Enterprise-Hybrid BI benchmark (synthetic stand-in built from the paper's description)
# The paper describes, but does not release, a benchmark of **500 analytical prompts over 10 multi-table schemas**
# in five domains (Financial Services, E-Commerce, Healthcare, Supply Chain, SaaS Telemetry), each schema paired with
# **250 unstructured documents** (quarterly reports, customer feedback logs, disruption alerts, Slack threads):
# 2,500 documents in total.
#
# We generate exactly that shape. Each schema is a small star schema with a **multi-hop path**
# (fact → item → category), two years of transactions, and one **planted business anomaly** whose root cause is
# written only in the documents. So "what happened" needs SQL, "why it happened" needs retrieval, and the hybrid
# questions need both. The e-commerce schema plants the paper's own walkthrough example (Fig. 3): revenue in the
# **South region drops last month** because of **defective zippers in Batch #892**.
#
# Every prompt carries its gold SQL (for EX), its gold documents, and, for hybrid prompts, the gold anomaly facts
# (entity, month, relative change, cause) that the QID judge checks the narrative against.

# %%
MONTHS = [f"{y}-{m:02d}" for y in (2023, 2024) for m in range(1, 13)]
MONTH_NAME = {f"{y}-{m:02d}": f"{['January','February','March','April','May','June','July','August','September','October','November','December'][m-1]} {y}"
              for y in (2023, 2024) for m in range(1, 13)}

SCHEMA_SPECS = [
 dict(name="ecom_apparel", domain="E-Commerce", d1=("regions", "region_id", "region_name", "region", ["North", "South", "East", "West", "Central"]),
      cat=("categories", "category_id", "category_name", "category", ["Outerwear", "Footwear", "Accessories", "Basics"]),
      d2=("products", "product_id", "product_name", "product", (["Alpine", "Trail", "Urban", "Coastal", "Summit", "Harbor"], ["Jacket", "Runner", "Tote", "Tee", "Hoodie"]), 24),
      fact=("orders", "order_id", "order_date", ("revenue", 1700.0), ("refunds", 45.0), "units"),
      anom=dict(e="South", m="2024-12", item="Alpine Jacket", loss=86000.0, cause="defective zippers in Batch #892",
                kw=["zipper", "Batch #892"], spike="refunds"),
      noise=["late courier pickups", "checkout page latency", "promo code confusion", "warehouse relabelling", "size chart errors"]),
 dict(name="ecom_marketplace", domain="E-Commerce", d1=("markets", "market_id", "market_name", "market", ["Delhi", "Mumbai", "Chennai", "Kolkata", "Pune", "Jaipur"]),
      cat=("verticals", "vertical_id", "vertical_name", "vertical", ["Electronics", "Home", "Beauty", "Toys", "Grocery"]),
      d2=("sellers", "seller_id", "seller_name", "seller", (["Nova", "Apex", "Blue", "Prime", "Zen", "Metro"], ["Traders", "Mart", "Hub", "Retail", "Bazaar"]), 30),
      fact=("transactions", "txn_id", "txn_date", ("gmv", 2100.0), ("cancellations", 70.0), "items"),
      anom=dict(e="Chennai", m="2024-07", item="Nova Traders", loss=64000.0, cause="a payment gateway outage that lasted three days",
                kw=["gateway", "outage"], spike="cancellations"),
      noise=["seller onboarding delays", "catalog sync lag", "return pickup backlog", "ad spend overrun", "fake review takedowns"]),
 dict(name="fin_lending", domain="Financial Services", d1=("branches", "branch_id", "branch_name", "branch", ["Downtown", "Riverside", "Hillview", "Lakeside", "Airport"]),
      cat=("segments", "segment_id", "segment_name", "segment", ["Retail", "SME", "Agri", "Housing"]),
      d2=("loan_products", "loan_product_id", "loan_product_name", "loan product", (["Flex", "Secure", "Green", "Rapid", "Gold"], ["Home Loan", "Auto Loan", "Business Line", "Crop Loan", "Personal Loan"]), 22),
      fact=("loans", "loan_id", "disbursal_date", ("disbursed_amount", 5200.0), ("default_amount", 160.0), "applications"),
      anom=dict(e="Riverside", m="2024-05", item="Rapid Personal Loan", loss=120000.0, cause="a core-banking migration that froze approvals for a week",
                kw=["core-banking", "migration"], spike="default_amount"),
      noise=["KYC document backlog", "branch staffing gaps", "rate-card update confusion", "ATM downtime", "audit sampling requests"]),
 dict(name="fin_cards", domain="Financial Services", d1=("card_regions", "card_region_id", "card_region_name", "card region", ["Metro", "Tier-2", "Tier-3", "Rural", "Overseas"]),
      cat=("card_families", "card_family_id", "card_family_name", "card family", ["Rewards", "Travel", "Cashback", "Business"]),
      d2=("card_products", "card_product_id", "card_product_name", "card product", (["Platinum", "Titanium", "Signature", "Classic", "Infinite"], ["Miles", "Saver", "Plus", "Edge", "Select"]), 25),
      fact=("card_spend", "spend_id", "spend_date", ("spend_amount", 900.0), ("chargebacks", 25.0), "swipes"),
      anom=dict(e="Overseas", m="2024-09", item="Platinum Miles", loss=52000.0, cause="a fraud-rule update that blocked foreign merchant codes",
                kw=["fraud-rule", "merchant codes"], spike="chargebacks"),
      noise=["statement print delays", "reward catalog refresh", "call-centre wait times", "contactless limit change", "EMI conversion queries"]),
 dict(name="health_hospital", domain="Healthcare", d1=("hospitals", "hospital_id", "hospital_name", "hospital", ["St. Mary", "City General", "Northside", "Lakeview", "Mercy"]),
      cat=("specialties", "specialty_id", "specialty_name", "specialty", ["Cardiology", "Orthopedics", "Oncology", "Pediatrics"]),
      d2=("departments", "department_id", "department_name", "department", (["East", "West", "North", "South", "Central"], ["Ward A", "Ward B", "ICU", "Day Care", "Clinic"]), 21),
      fact=("admissions", "admission_id", "admission_date", ("billed_amount", 3000.0), ("readmissions", 4.0), "patients"),
      anom=dict(e="Northside", m="2024-03", item="East ICU", loss=98000.0, cause="an EHR migration that delayed discharge coding",
                kw=["EHR", "discharge coding"], spike="readmissions"),
      noise=["parking shortage", "cafeteria menu changes", "nurse rota swaps", "lab reagent reorder", "visitor policy update"]),
 dict(name="health_clinic", domain="Healthcare", d1=("clinics", "clinic_id", "clinic_name", "clinic", ["Anna Nagar", "Adyar", "T Nagar", "Velachery", "Tambaram", "Porur"]),
      cat=("service_lines", "service_line_id", "service_line_name", "service line", ["Diagnostics", "Dental", "Physio", "Primary Care"]),
      d2=("services", "service_id", "service_name", "service", (["Basic", "Advanced", "Express", "Family", "Senior"], ["Scan", "Checkup", "Cleaning", "Therapy", "Panel"]), 23),
      fact=("visits", "visit_id", "visit_date", ("visit_revenue", 650.0), ("no_shows", 2.0), "appointments"),
      anom=dict(e="Velachery", m="2024-10", item="Advanced Scan", loss=41000.0, cause="an MRI machine breakdown awaiting a replacement coil",
                kw=["MRI", "coil"], spike="no_shows"),
      noise=["appointment SMS failures", "billing desk queues", "insurance pre-auth delays", "air-conditioning repairs", "pharmacy stock counts"]),
 dict(name="supply_logistics", domain="Supply Chain", d1=("warehouses", "warehouse_id", "warehouse_name", "warehouse", ["Hosur", "Sriperumbudur", "Bhiwandi", "Manesar", "Kolar"]),
      cat=("supplier_tiers", "tier_id", "tier_name", "supplier tier", ["Tier 1", "Tier 2", "Tier 3"]),
      d2=("suppliers", "supplier_id", "supplier_name", "supplier", (["Orion", "Vega", "Atlas", "Delta", "Kappa"], ["Components", "Polymers", "Metals", "Logistics", "Textiles"]), 25),
      fact=("shipments", "shipment_id", "ship_date", ("units_shipped", 420.0), ("delayed_units", 12.0), "trucks"),
      anom=dict(e="Bhiwandi", m="2024-08", item="Atlas Metals", loss=30000.0, cause="a port strike that held containers at Nhava Sheva",
                kw=["port strike", "Nhava Sheva"], spike="delayed_units"),
      noise=["forklift maintenance", "pallet label reprints", "dock scheduling conflicts", "fuel surcharge revisions", "cycle count variances"]),
 dict(name="supply_manufacturing", domain="Supply Chain", d1=("plants", "plant_id", "plant_name", "plant", ["Plant Alpha", "Plant Beta", "Plant Gamma", "Plant Delta"]),
      cat=("component_groups", "group_id", "group_name", "component group", ["Electronics", "Castings", "Fasteners", "Plastics"]),
      d2=("components", "component_id", "component_name", "component", (["M4", "M6", "Hex", "PCB", "Servo"], ["Bolt", "Housing", "Board", "Bracket", "Motor"]), 24),
      fact=("production_runs", "run_id", "run_date", ("output_units", 800.0), ("scrap_units", 20.0), "shifts"),
      anom=dict(e="Plant Gamma", m="2024-04", item="PCB Board", loss=60000.0, cause="a solder-paste contamination traced to a single reel lot",
                kw=["solder-paste", "reel lot"], spike="scrap_units"),
      noise=["shift handover notes", "canteen vendor change", "safety drill schedule", "conveyor belt alignment", "ERP report formatting"]),
 dict(name="saas_telemetry", domain="SaaS Telemetry", d1=("tenants", "tenant_id", "tenant_name", "tenant", ["Acme Corp", "Globex", "Initech", "Umbrella", "Stark Retail", "Wayne Logistics"]),
      cat=("modules", "module_id", "module_name", "module", ["Analytics", "Billing", "Messaging", "Admin"]),
      d2=("features", "feature_id", "feature_name", "feature", (["Smart", "Bulk", "Live", "Auto", "Secure"], ["Export", "Dashboard", "Alerts", "Sync", "Login"]), 25),
      fact=("usage_events", "event_id", "event_date", ("active_users", 300.0), ("error_count", 6.0), "sessions"),
      anom=dict(e="Globex", m="2024-11", item="Secure Login", loss=9000.0, cause="an SSO misconfiguration shipped in release 4.2",
                kw=["SSO", "release 4.2"], spike="error_count"),
      noise=["dark-mode feedback", "API rate-limit questions", "onboarding checklist edits", "invoice PDF styling", "timezone display bugs"]),
 dict(name="saas_billing", domain="SaaS Telemetry", d1=("accounts", "account_id", "account_name", "account", ["Northwind", "Contoso", "Fabrikam", "Tailspin", "Litware"]),
      cat=("plan_families", "plan_family_id", "plan_family_name", "plan family", ["Starter", "Growth", "Enterprise"]),
      d2=("plans", "plan_id", "plan_name", "plan", (["Annual", "Monthly", "Quarterly", "Usage"], ["Basic", "Pro", "Team", "Scale", "Ultimate"]), 20),
      fact=("invoices", "invoice_id", "invoice_date", ("mrr", 1200.0), ("refund_amount", 30.0), "seats"),
      anom=dict(e="Contoso", m="2024-06", item="Annual Scale", loss=45000.0, cause="a pricing-page bug that applied a 60% discount code",
                kw=["pricing-page", "discount code"], spike="refund_amount"),
      noise=["seat true-up reminders", "tax ID validation", "dunning email wording", "currency rounding notes", "trial extension requests"]),
]

def _items(spec):
    adjs, nouns = spec["d2"][4]; n = spec["d2"][5]
    names = [spec["anom"]["item"]] + [f"{a} {b}" for a in adjs for b in nouns if f"{a} {b}" != spec["anom"]["item"]]
    return names[:n]

def build_enterprise_db(spec, path, rs):
    d1t, d1id, d1n, _, d1vals = spec["d1"]; ct, cid, cn, _, cvals = spec["cat"]
    d2t, d2id, d2n, _, _, _ = spec["d2"]; ft, fid, fdate, (m1, b1), (m2, b2), qty = spec["fact"]
    items = _items(spec); a = spec["anom"]
    con = sqlite3.connect(path); cur = con.cursor()
    cur.execute(f"CREATE TABLE {ct} ({cid} INTEGER PRIMARY KEY, {cn} TEXT)")
    cur.execute(f"CREATE TABLE {d1t} ({d1id} INTEGER PRIMARY KEY, {d1n} TEXT)")
    cur.execute(f"CREATE TABLE {d2t} ({d2id} INTEGER PRIMARY KEY, {d2n} TEXT, {cid} INTEGER, FOREIGN KEY({cid}) REFERENCES {ct}({cid}))")
    cur.execute(f"CREATE TABLE {ft} ({fid} INTEGER PRIMARY KEY, {fdate} TEXT, {d1id} INTEGER, {d2id} INTEGER, {qty} INTEGER, {m1} REAL, {m2} REAL, "
                f"FOREIGN KEY({d1id}) REFERENCES {d1t}({d1id}), FOREIGN KEY({d2id}) REFERENCES {d2t}({d2id}))")
    cur.executemany(f"INSERT INTO {ct} VALUES (?,?)", [(i + 1, v) for i, v in enumerate(cvals)])
    cur.executemany(f"INSERT INTO {d1t} VALUES (?,?)", [(i + 1, v) for i, v in enumerate(d1vals)])
    cur.executemany(f"INSERT INTO {d2t} VALUES (?,?,?)", [(i + 1, v, int(rs.randint(len(cvals))) + 1) for i, v in enumerate(items)])
    rows, rid = [], 1
    e_idx = d1vals.index(a["e"]) + 1
    # per-(entity,item) base popularity so that totals differ realistically
    pop = rs.gamma(2.0, 1.0, size=(len(d1vals), len(items)))
    for mi, ym in enumerate(MONTHS):
        season = 1.0 + 0.12 * math.sin(2 * math.pi * (mi % 12) / 12) + 0.004 * mi
        y, m = map(int, ym.split("-")); ndays = 28
        for e in range(len(d1vals)):
            n_rows = 22 if not SMOKE else 6
            its = rs.choice(len(items), size=n_rows, p=pop[e] / pop[e].sum())
            for it in its:
                q = int(rs.randint(1, 6)); v1 = float(rs.lognormal(math.log(b1), 0.35)) * season * q / 3
                v2 = float(rs.lognormal(math.log(b2), 0.5)) * q / 3
                rows.append([rid, f"{ym}-{rs.randint(1, ndays) + 0:02d}", e + 1, int(it) + 1, q, v1, v2]); rid += 1
    df = pd.DataFrame(rows, columns=[fid, fdate, d1id, d2id, qty, m1, m2])
    # --- plant the anomaly: entity e*, month m*: remove `loss` of m1 (concentrated on item*) and spike m2 for item* ---
    sel = (df[d1id] == e_idx) & (df[fdate].str[:7] == a["m"])
    base_total = df.loc[sel, m1].sum()
    target_loss = min(a["loss"], 0.6 * base_total) if base_total > 0 else 0.0
    if target_loss > 0:
        df.loc[sel, m1] *= (1 - target_loss / base_total)
    it_idx = items.index(a["item"]) + 1
    sel_it = sel & (df[d2id] == it_idx)
    if sel_it.sum() == 0:
        extra = df[sel].head(3).copy(); extra[d2id] = it_idx; extra[fid] = np.arange(rid, rid + len(extra)); df = pd.concat([df, extra]); sel_it = (df[fid] >= rid)
    df.loc[sel_it, m2] *= 8.0
    df[m1] = df[m1].round(2); df[m2] = df[m2].round(2)
    df.to_sql(ft, con, if_exists="append", index=False)
    con.commit(); con.close()
    return dict(items=items, realized_loss=float(target_loss))

DOC_TYPES = ["Quarterly performance review", "Customer feedback log", "Supply / operations disruption alert", "Internal Slack thread"]
def build_documents(spec, rs, n_docs=250):
    a = spec["anom"]; d1vals = spec["d1"][4]; items = _items(spec); lab1 = spec["d1"][3]; m1 = spec["fact"][3][0]
    docs = []
    m1n = m1.replace("_", " ")
    root = [
        f"{DOC_TYPES[2]} — {MONTH_NAME[a['m']]} ({a['m']}). {a['e']} {lab1}: {a['item']} returns and complaints spiked. Root cause confirmed as {a['cause']}. "
        f"{m1n.capitalize()} for {a['e']} dropped sharply this month and will stay down until the issue is resolved.",
        f"{DOC_TYPES[1]} ({a['e']}, {MONTH_NAME[a['m']]}): many customers report problems with {a['item']}. Ticket notes point to {a['cause']}; "
        f"refund and escalation volume is several times normal and {a['e']} {m1n} declined.",
        f"{DOC_TYPES[3]} #ops-{a['e'].lower().replace(' ', '-')}: 'Heads up, {a['item']} issue traced to {a['cause']}. "
        f"This is why {a['e']} {m1n} fell in {MONTH_NAME[a['m']]}. Fix ETA two weeks.'",
    ]
    for t in root: docs.append(dict(text=t, root=True))
    while len(docs) < n_docs:
        e = d1vals[rs.randint(len(d1vals))]; mth = MONTHS[rs.randint(len(MONTHS))]; it = items[rs.randint(len(items))]
        issue = spec["noise"][rs.randint(len(spec["noise"]))]; ty = DOC_TYPES[rs.randint(len(DOC_TYPES))]
        if e == a["e"] and mth == a["m"]: continue
        tmpl = [f"{ty} — {MONTH_NAME[mth]}. {e} {lab1} reported {issue} affecting {it}. Handled by the local team; no escalation needed.",
                f"{ty}: feedback from {e} about {issue}. Team logged {rs.randint(2, 40)} tickets in {MONTH_NAME[mth]}; resolved within the week.",
                f"{ty} ({MONTH_NAME[mth]}): {it} at {e}, discussion of {issue}. Action items assigned; {m1.replace('_', ' ')} stable."][rs.randint(3)]
        docs.append(dict(text=tmpl, root=False))
    rs.shuffle(docs)
    for i, d in enumerate(docs): d["doc_id"] = f"{spec['name']}_doc{i:03d}"
    return docs

def _gold(spec, kind, **kw):
    d1t, d1id, d1n = spec["d1"][:3]; ct, cid, cn = spec["cat"][:3]; d2t, d2id, d2n = spec["d2"][:3]
    ft, fid, fdate, (m1, _), (m2, _), qty = spec["fact"]
    J1 = f"FROM {ft} AS T1 INNER JOIN {d1t} AS T2 ON T1.{d1id} = T2.{d1id}"
    J2 = f"FROM {ft} AS T1 INNER JOIN {d2t} AS T2 ON T1.{d2id} = T2.{d2id}"
    if kind == "total_month": return f"SELECT SUM(T1.{m1}) {J1} WHERE T2.{d1n} = '{kw['e']}' AND strftime('%Y-%m', T1.{fdate}) = '{kw['m']}'"
    if kind == "trend": return f"SELECT strftime('%Y-%m', T1.{fdate}) AS month, SUM(T1.{m1}) {J1} WHERE T2.{d1n} = '{kw['e']}' AND strftime('%Y', T1.{fdate}) = '{kw['y']}' GROUP BY month ORDER BY month"
    if kind == "top_items": return f"SELECT T2.{d2n}, SUM(T1.{m1}) {J2} WHERE strftime('%Y', T1.{fdate}) = '{kw['y']}' GROUP BY T2.{d2n} ORDER BY SUM(T1.{m1}) DESC LIMIT 5"
    if kind == "by_cat": return (f"SELECT T3.{cn}, SUM(T1.{m1}) FROM {ft} AS T1 INNER JOIN {d2t} AS T2 ON T1.{d2id} = T2.{d2id} INNER JOIN {ct} AS T3 ON T2.{cid} = T3.{cid} "
                                 f"WHERE strftime('%Y', T1.{fdate}) = '{kw['y']}' GROUP BY T3.{cn}")
    if kind == "m2_by_d1": return f"SELECT T2.{d1n}, SUM(T1.{m2}) {J1} WHERE strftime('%Y-%m', T1.{fdate}) = '{kw['m']}' GROUP BY T2.{d1n}"
    if kind == "scatter": return f"SELECT T2.{d2n}, SUM(T1.{m1}), SUM(T1.{m2}) {J2} GROUP BY T2.{d2n}"
    if kind == "by_item": return f"SELECT T2.{d2n}, SUM(T1.{m1}) {J2} WHERE strftime('%Y', T1.{fdate}) = '{kw['y']}' GROUP BY T2.{d2n}"
    if kind == "ratio": return f"SELECT T2.{d1n}, SUM(T1.{m2}) / SUM(T1.{m1}) {J1} WHERE strftime('%Y', T1.{fdate}) = '{kw['y']}' GROUP BY T2.{d1n}"
    raise ValueError(kind)

def build_prompts(spec, docs, rs):
    lab1 = spec["d1"][3]; lab2 = spec["d2"][3]; labc = spec["cat"][3]; d1vals = spec["d1"][4]; items = _items(spec)
    m1 = spec["fact"][3][0].replace("_", " "); m2 = spec["fact"][4][0].replace("_", " "); a = spec["anom"]
    P = []
    def add(q, intent, gold_sql=None, gold_docs=(), facts=None, kind=None):
        P.append(dict(question=q, intent=intent, SQL=gold_sql, gold_docs=list(gold_docs), facts=facts, kind=kind,
                      db_id=spec["name"], evidence="", source="ENT"))
    sql_templates = [
        ("total_month", lambda e, m, y: f"What was the total {m1} in the {e} {lab1} in {MONTH_NAME[m]}?"),
        ("trend", lambda e, m, y: f"Show the monthly {m1} trend for the {e} {lab1} in {y}."),
        ("top_items", lambda e, m, y: f"Which 5 {lab2}s generated the highest {m1} in {y}?"),
        ("by_cat", lambda e, m, y: f"Break down total {m1} by {labc} for {y}."),
        ("m2_by_d1", lambda e, m, y: f"Compare total {m2} across each {lab1} in {MONTH_NAME[m]}."),
        ("scatter", lambda e, m, y: f"For every {lab2}, show total {m1} together with total {m2}."),
        ("by_item", lambda e, m, y: f"List the total {m1} of every {lab2} in {y}."),
        ("ratio", lambda e, m, y: f"What is the ratio of {m2} to {m1} for each {lab1} in {y}?"),
    ]
    for i in range(25):
        kind, f = sql_templates[i % len(sql_templates)]
        e = d1vals[rs.randint(len(d1vals))]; m = MONTHS[rs.randint(len(MONTHS))]; y = str(2023 + rs.randint(2))
        add(f(e, m, y), "SQL", _gold(spec, kind, e=e, m=m, y=y), kind=kind)
    root_ids = [d["doc_id"] for d in docs if d["root"]]
    for i in range(10):
        if i < 4:
            q = [f"What did the internal reports say about problems with {a['item']}?", f"Summarise customer complaints about {a['item']}.",
                 f"Is there any document describing issues at {a['e']} in {MONTH_NAME[a['m']]}?", f"What root cause was reported for the {a['item']} complaints?"][i]
            add(q, "RAG", gold_docs=root_ids, kind="rag_root")
        else:
            issue = spec["noise"][rs.randint(len(spec["noise"]))]
            gd = [d["doc_id"] for d in docs if issue in d["text"]]
            add(f"What do the documents say about {issue}?", "RAG", gold_docs=gd[:20], kind="rag_noise")
    last = MONTHS[-1]
    for i in range(15):
        if i < 8:
            when = "last month" if (a["m"] == last and i % 2 == 0) else f"in {MONTH_NAME[a['m']]}"
            q = [f"Why did {m1} in the {a['e']} {lab1} drop {when}?", f"What explains the fall in {m1} for {a['e']} {when}?",
                 f"Why did the {a['e']} {lab1} underperform on {m1} {when}, and what should we do?",
                 f"Explain the decline in {a['e']} {m1} {when}."][i % 4]
            add(q, "Hybrid", _gold(spec, "trend", e=a["e"], y=a["m"][:4]), root_ids,
                facts=dict(entity=a["e"], month=a["m"], cause=a["cause"], kw=a["kw"], anomaly=True), kind="hybrid_root")
        else:
            e = [v for v in d1vals if v != a["e"]][rs.randint(len(d1vals) - 1)]; m = MONTHS[12 + rs.randint(12)]
            add(f"Why did {m1} in the {e} {lab1} change in {MONTH_NAME[m]}?", "Hybrid", _gold(spec, "trend", e=e, y=m[:4]), [],
                facts=dict(entity=e, month=m, cause=None, kw=[], anomaly=False), kind="hybrid_control")
    return P

ENT_DIR = WORK / "enterprise"; ENT_DIR.mkdir(exist_ok=True)
rs_ent = np.random.RandomState(SEED + 7)
ENT_DOCS, ENT_PROMPTS, ENT_META = {}, [], {}
for spec in SCHEMA_SPECS:
    p = ENT_DIR / f"{spec['name']}.sqlite"
    if p.exists(): p.unlink()
    ENT_META[spec["name"]] = build_enterprise_db(spec, p, rs_ent)
    ENT_DOCS[spec["name"]] = build_documents(spec, rs_ent)
    ENT_PROMPTS += build_prompts(spec, ENT_DOCS[spec["name"]], rs_ent)
for i, x in enumerate(ENT_PROMPTS): x["uid"] = f"ent_{i}"
def db_path(db_id): return ENT_DIR / f"{db_id}.sqlite" if db_id in ENT_META else bird_db_path(db_id)

# train / test split for the enterprise prompts (stratified by schema and intent)
ENT_TRAIN, ENT_TEST = [], []
for (s, it), grp in pd.DataFrame(ENT_PROMPTS).groupby(["db_id", "intent"]).groups.items():
    ids = list(grp); rng.shuffle(ids); h = len(ids) // 2
    ENT_TRAIN += [ENT_PROMPTS[i] for i in ids[:h]]; ENT_TEST += [ENT_PROMPTS[i] for i in ids[h:]]
DEMO_Q = "Why did revenue in the South region drop last month?"   # the paper's Fig. 3 walkthrough question
if not any(x["question"] == DEMO_Q for x in ENT_TEST):
    demo = dict(question=DEMO_Q, intent="Hybrid", SQL=_gold(SCHEMA_SPECS[0], "trend", e="South", y="2024"),
                gold_docs=[d["doc_id"] for d in ENT_DOCS["ecom_apparel"] if d["root"]], kind="hybrid_root",
                facts=dict(entity="South", month="2024-12", cause=SCHEMA_SPECS[0]["anom"]["cause"], kw=SCHEMA_SPECS[0]["anom"]["kw"], anomaly=True),
                db_id="ecom_apparel", evidence="", source="ENT", uid="ent_demo")
    ENT_TEST.insert(0, demo)

summ = pd.DataFrame([dict(schema=s["name"], domain=s["domain"], tables=4, documents=len(ENT_DOCS[s["name"]]),
                          prompts=sum(x["db_id"] == s["name"] for x in ENT_PROMPTS),
                          planted_anomaly=f"{s['anom']['e']} / {s['anom']['m']}: {s['anom']['cause']}",
                          realised_loss=round(ENT_META[s['name']]['realized_loss'])) for s in SCHEMA_SPECS])
print(f"Enterprise-Hybrid benchmark: {len(ENT_PROMPTS)} prompts, {sum(len(v) for v in ENT_DOCS.values())} documents, {len(SCHEMA_SPECS)} schemas")
print("Intent mix:", Counter(x["intent"] for x in ENT_PROMPTS), "| train", len(ENT_TRAIN), "| test", len(ENT_TEST))
summ
# %% [markdown]
# ## 3. Shared machinery: the language model, the encoder, schema introspection and the sandbox
# Every agent (and every baseline) talks to the **same backbone LLM**, so differences in the results come from the
# architecture, not from a stronger model. Two helpers wrap it: `chat()` for free-text generation and, later,
# `constrained_sql()` for grammar-masked decoding.
#
# The encoder plays two roles in the paper: `Encoder(s_T)` for the Stage-1 routing head and `Encoder(Name‖Doc)` for
# the Stage-2 node features; the same model is the bi-encoder `Enc_doc` for Stage-3 retrieval (so the query vector
# `q` and document vectors `d_k` live in one space, as cosine similarity requires).

# %%
from transformers import AutoTokenizer, AutoModelForCausalLM
import transformers
from packaging import version as _v
_DT_KW = "dtype" if _v.parse(transformers.__version__) >= _v.parse("4.56.0") else "torch_dtype"   # keyword name changed in 4.56
def load_causal_lm(name, four_bit=False):
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    kw = {}
    if four_bit and DEVICE == "cuda":
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16, bnb_4bit_quant_type="nf4")
        kw["device_map"] = {"": 0}
    dt = torch.float16 if DEVICE == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(name, **{_DT_KW: dt}, **kw)
    if "device_map" not in kw: model.to(DEVICE)
    model.eval()
    return tok, model

def lm_forward(model, input_ids, past=None, **kw):
    """Version-proof forward with KV cache (transformers 4.x uses `past_key_values`, 5.x prefers `cache`)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    sig = inspect.signature(base.forward).parameters
    key = "cache" if ("cache" in sig and "past_key_values" not in sig) else "past_key_values"
    keep = {"logits_to_keep": 1} if "logits_to_keep" in sig else ({"num_logits_to_keep": 1} if "num_logits_to_keep" in sig else {})
    out = model(input_ids=input_ids, use_cache=True, **({key: past} if past is not None else {}), **keep, **kw)   # only the last position's logits
    new_past = getattr(out, "past_key_values", None) or getattr(out, "cache", None)
    return out, new_past

print("Loading backbone:", CFG["LLM"])
TOK, LLM = load_causal_lm(CFG["LLM"])
STOP_IDS = {i for i in [TOK.eos_token_id, TOK.convert_tokens_to_ids("<|im_end|>"), TOK.convert_tokens_to_ids("<|endoftext|>")] if isinstance(i, int) and i >= 0}
print("Backbone parameters: %.2fB" % (sum(p.numel() for p in LLM.parameters()) / 1e9))

def chat_prompt(system, user, tok=None):
    tok = tok or TOK
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

import contextlib
def base_mode():
    """Once the Stage-4 LoRA adapter is attached to the shared backbone, every other agent (and every baseline)
    must see the plain backbone: switch the adapter off for those calls."""
    P = globals().get("POLICY")
    return P.disable_adapter() if P is not None else contextlib.nullcontext()

def chat(system, user, max_new_tokens=200, temperature=0.0, top_p=1.0, stop=None, model=None, tok=None, return_logprob=False):
    if model is None or model is LLM:
        with base_mode():
            return _chat(system, user, max_new_tokens, temperature, top_p, stop, None, tok, return_logprob)
    return _chat(system, user, max_new_tokens, temperature, top_p, stop, model, tok, return_logprob)

@torch.no_grad()
def _chat(system, user, max_new_tokens=200, temperature=0.0, top_p=1.0, stop=None, model=None, tok=None, return_logprob=False):
    model = model or LLM; tok = tok or TOK
    enc = tok(chat_prompt(system, user, tok), return_tensors="pt").to(model.device)
    gk = dict(max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id, eos_token_id=list(STOP_IDS) if tok is TOK else tok.eos_token_id)
    gk.update(dict(do_sample=True, temperature=temperature, top_p=top_p) if temperature > 0 else dict(do_sample=False))
    if return_logprob: gk.update(dict(output_scores=True, return_dict_in_generate=True))
    out = model.generate(**enc, **gk)
    seq = out.sequences if return_logprob else out
    new = seq[0, enc.input_ids.shape[1]:]
    text = tok.decode(new, skip_special_tokens=True)
    lp = None
    if return_logprob:
        lps = [torch.log_softmax(s[0].float(), -1)[t].item() for s, t in zip(out.scores, new)]
    if stop:
        cut = min([text.find(s) for s in stop if s in text] + [len(text)])
        if return_logprob:
            # keep log-probs of the tokens that survive the stop-string cut
            kept = len(tok(text[:cut], add_special_tokens=False).input_ids); lps = lps[:kept]
        text = text[:cut]
    if return_logprob: return text.strip(), float(sum(lps))
    return text.strip()

from sentence_transformers import SentenceTransformer
ENC = SentenceTransformer(CFG["ENCODER"], device=DEVICE)
ENC_DIM = int(ENC.encode(["probe"], convert_to_numpy=True).shape[1])
def _openai_embed(texts):
    import urllib.request
    out = []
    for i in range(0, len(texts), 256):
        req = urllib.request.Request("https://api.openai.com/v1/embeddings", method="POST",
                                     data=json.dumps({"model": CFG["OPENAI_EMBED"], "input": texts[i:i + 256], "dimensions": CFG["EMBED_DIM_PAPER"]}).encode(),
                                     headers={"Authorization": f"Bearer {OPENAI_KEY}", "Content-Type": "application/json"})
        out += [d["embedding"] for d in json.load(urllib.request.urlopen(req, timeout=120))["data"]]
    return np.asarray(out, dtype=np.float32)
USE_OPENAI_EMB = bool(OPENAI_KEY)
def embed(texts, for_docs=False):
    """Bi-encoder used for q and d_k. Uses OpenAI text-embedding-3-large when a key is available."""
    texts = list(texts)
    if USE_OPENAI_EMB and for_docs is not None:
        try: return _openai_embed(texts)
        except Exception as e: print("OpenAI embedding failed, falling back to local encoder:", e)
    return ENC.encode(texts, batch_size=64, convert_to_numpy=True, normalize_embeddings=False, show_progress_bar=False).astype(np.float32)
def encode_state(texts):   # Encoder(.) for Stage-1 h_{s_T} and Stage-2 Name‖Doc features (always the RoBERTa encoder)
    return ENC.encode(list(texts), batch_size=64, convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
print("Encoder:", CFG["ENCODER"], "dim", ENC_DIM, "| retrieval embeddings:", "OpenAI " + CFG["OPENAI_EMBED"] if USE_OPENAI_EMB else "local RoBERTa encoder")

# %% [markdown]
# ### 3.1 Schema introspection
# For each database we read tables, columns, declared types, primary keys, foreign keys, a cheap cardinality
# estimate and, for BIRD, the human-written column documentation. Low-cardinality text columns also feed a
# **value index**, which the Stage-1 entity extractor uses to recognise business entities ("South", "Alameda").

# %%
def read_desc_csv(path):
    for enc in ("utf-8", "latin-1", "cp1252"):
        try: return pd.read_csv(path, encoding=enc)
        except Exception: continue
    return None

SCHEMAS = {}
def introspect(db_id):
    if db_id in SCHEMAS: return SCHEMAS[db_id]
    con = sqlite3.connect(f"file:{db_path(db_id)}?mode=ro", uri=True); cur = con.cursor()
    tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]
    S = dict(db_id=db_id, tables={}, fks=[], values={}, docs={})
    desc_dir = BIRD_DB_ROOT / db_id / "database_description" if db_id not in ENT_META else None
    for t in tables:
        cols = cur.execute(f'PRAGMA table_info("{t}")').fetchall()
        cinfo = []
        desc = None
        if desc_dir is not None:
            cand = [p for p in desc_dir.glob("*.csv") if p.stem.lower() == t.lower()] if desc_dir.exists() else []
            desc = read_desc_csv(cand[0]) if cand else None
        for (_, cname, ctype, notnull, dflt, pk) in cols:
            doc = ""
            if desc is not None and len(desc.columns) >= 3:
                dd = desc[desc.iloc[:, 0].astype(str).str.strip().str.lower() == cname.lower()]
                if len(dd):
                    r = dd.iloc[0]
                    doc = " ".join(str(r[c]) for c in desc.columns[1:5] if c in r and str(r[c]) != "nan")[:300]
            if not doc: doc = cname.replace("_", " ")
            try:
                card = cur.execute(f'SELECT COUNT(DISTINCT "{cname}") FROM (SELECT "{cname}" FROM "{t}" LIMIT 5000)').fetchone()[0]
            except Exception: card = 0
            ty = (ctype or "").upper()
            dtype = "int" if "INT" in ty else "real" if any(k in ty for k in ("REAL", "FLOA", "DOUB", "NUM", "DEC")) else \
                    "date" if any(k in ty for k in ("DATE", "TIME")) or re.search(r"date|time", cname, re.I) else "text" if any(k in ty for k in ("CHAR", "TEXT", "CLOB")) or ty == "" else "other"
            cinfo.append(dict(name=cname, type=ctype, dtype=dtype, pk=bool(pk), card=int(card or 0), doc=doc))
            if dtype == "text" and 0 < (card or 0) <= 200:
                try:
                    vals = [r[0] for r in cur.execute(f'SELECT DISTINCT "{cname}" FROM "{t}" WHERE "{cname}" IS NOT NULL LIMIT 200')]
                    S["values"][(t, cname)] = [str(v) for v in vals if isinstance(v, str) and 1 < len(v) < 60]
                except Exception: pass
        S["tables"][t] = cinfo
        for fk in cur.execute(f'PRAGMA foreign_key_list("{t}")').fetchall():
            ref_t, frm, to = fk[2], fk[3], fk[4]
            if ref_t in tables or ref_t.lower() in [x.lower() for x in tables]:
                ref_t = next(x for x in tables if x.lower() == ref_t.lower())
                if to is None:
                    pkc = [c["name"] for c in S["tables"].get(ref_t, [])] or [frm]
                    to = next((c[1] for c in cur.execute(f'PRAGMA table_info("{ref_t}")') if c[5]), pkc[0])
                S["fks"].append((t, frm, ref_t, to))
    con.close()
    SCHEMAS[db_id] = S
    return S

def ddl(S, tables=None, cols_first=None, with_docs=True, max_cols=80):
    """Render CREATE TABLE text for (a subset of) the schema; this is what the LLM sees."""
    out = []
    for t in (tables or S["tables"].keys()):
        cols = S["tables"][t]
        if cols_first: cols = sorted(cols, key=lambda c: (c["name"] not in cols_first.get(t, set()), 0))
        lines = []
        for c in cols[:max_cols]:
            q = f'`{c["name"]}`' if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", c["name"]) else c["name"]
            cm = f' -- {c["doc"][:90]}' if with_docs and c["doc"] and c["doc"] != c["name"].replace("_", " ") else ""
            lines.append(f'  {q} {c["type"] or "TEXT"}{" PRIMARY KEY" if c["pk"] else ""},{cm}')
        for (a, b, c2, d) in S["fks"]:
            if a == t and (tables is None or c2 in tables): lines.append(f"  FOREIGN KEY ({b}) REFERENCES {c2}({d}),")
        out.append(f"CREATE TABLE {t} (\n" + "\n".join(lines).rstrip(",") + "\n);")
    return "\n".join(out)

for db in bird_dbs + list(ENT_META): introspect(db)
print("Introspected", len(SCHEMAS), "databases. Example (BIRD california_schools):")
print(ddl(SCHEMAS[bird_dbs[0]])[:900])

# %% [markdown]
# ### 3.2 The read-only sandbox and its four-tier reward (Stage 4's environment, used by everyone)
# Candidate SQL runs against a **read-only** SQLite connection (`mode=ro`, `PRAGMA query_only`) with a
# wall-clock guard. The sandbox turns what happened into the paper's scalar reward:
#
# $$\mathcal{R}=\begin{cases}+1.0 & \text{executes and returns rows } (N_{rows}>0)\\ -0.2 & \text{executes, empty result}\\ -0.5 & \text{semantic runtime anomaly (e.g. division by zero, timeout, aggregate misuse)}\\ -1.0 & \text{compiler/syntax error (e.g. column not found)}\end{cases}$$
#
# SQLite returns `NULL` instead of raising on division by zero, so an all-`NULL` result is classified as the
# semantic anomaly the paper describes.

# %%
SYNTAX_PAT = re.compile(r"no such column|no such table|syntax error|near \"|ambiguous column|unrecognized token|incomplete input|no such function|has no column", re.I)
def sandbox_execute(sql, db_id, timeout=None, max_rows=100000):
    timeout = timeout or CFG["SANDBOX_TIMEOUT_S"]
    t0 = time.time()
    con = sqlite3.connect(f"file:{db_path(db_id)}?mode=ro", uri=True, check_same_thread=False)
    con.execute("PRAGMA query_only = ON")
    deadline = time.time() + timeout
    con.set_progress_handler(lambda: 1 if time.time() > deadline else 0, 10000)
    res = dict(sql=sql, ok=False, rows=None, cols=None, error=None, status=None, reward=None)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(max_rows)
        res["cols"] = [d[0] for d in cur.description] if cur.description else []
        res["rows"] = rows; res["ok"] = True
        if len(rows) == 0: res["status"], res["reward"] = "empty", CFG["R_EMPTY"]
        elif all(all(v is None for v in r) for r in rows): res["status"], res["reward"] = "runtime_anomaly", CFG["R_RUNTIME"]; res["error"] = "result is entirely NULL (e.g. division by zero)"
        else: res["status"], res["reward"] = "success", CFG["R_OK"]
    except sqlite3.OperationalError as e:
        msg = str(e)
        res["error"] = msg
        if "interrupted" in msg: res["status"], res["reward"], res["error"] = "runtime_anomaly", CFG["R_RUNTIME"], "query timed out (interrupted)"
        elif SYNTAX_PAT.search(msg): res["status"], res["reward"] = "syntax_error", CFG["R_SYNTAX"]
        else: res["status"], res["reward"] = "runtime_anomaly", CFG["R_RUNTIME"]
    except Exception as e:
        res["error"] = f"{type(e).__name__}: {e}"
        res["status"], res["reward"] = ("syntax_error", CFG["R_SYNTAX"]) if isinstance(e, (sqlite3.Warning, sqlite3.ProgrammingError)) else ("runtime_anomaly", CFG["R_RUNTIME"])
    finally:
        con.close()
    res["latency"] = time.time() - t0
    return res

def result_df(res):
    if not res or not res.get("ok") or not res.get("rows"): return pd.DataFrame()
    cols = res["cols"]; seen = Counter(); cc = []
    for c in cols:
        seen[c] += 1; cc.append(c if seen[c] == 1 else f"{c}_{seen[c]}")
    return pd.DataFrame(res["rows"], columns=cc)

GOLD_CACHE = {}
def gold_result(x):
    if x["uid"] not in GOLD_CACHE: GOLD_CACHE[x["uid"]] = sandbox_execute(x["SQL"], x["db_id"], timeout=60, max_rows=100000)
    return GOLD_CACHE[x["uid"]]
def exec_match(pred_res, x):
    """Official BIRD EX: the predicted and gold result multisets must be identical as sets of rows."""
    g = gold_result(x)
    if not (pred_res and pred_res.get("ok") and g.get("ok")): return False
    return set(map(tuple, pred_res["rows"])) == set(map(tuple, g["rows"]))
print(sandbox_execute("SELECT 1/0", list(ENT_META)[0])["status"], "|", sandbox_execute("SELECT nope FROM regions", "ecom_apparel")["status"], "|",
      sandbox_execute("SELECT * FROM regions WHERE region_name='Mars'", "ecom_apparel")["status"], "|",
      sandbox_execute("SELECT * FROM regions", "ecom_apparel")["status"])
# %% [markdown]
# ## 4. Stage 1: Intent & preprocessing with the ReAct state machine
# The paper formalises the agent as a state-transition system $\mathcal{M}=\langle\mathcal{S},\mathcal{A},\mathcal{O},\mathcal{T},s_0,\mathcal{S}_{term}\rangle$.
# At each step $t$ the state is the whole history $s_t=(Q,\tau_1,a_1,o_1,\dots,\tau_{t-1},a_{t-1},o_{t-1})$; the LLM
# samples a **thought** $\tau_t\sim\pi_\theta(\tau\mid s_t)$, chooses an **action** $a_t=(f_k,\theta_{f_k})$, the environment returns
# an **observation** $o_t=\mathcal{E}(a_t)$, and the state grows by concatenation $s_{t+1}=s_t\oplus\tau_t\oplus a_t\oplus o_t$.
#
# The three tools are exactly the paper's: `entity_extract` (metric terms, time limits, business entities),
# `intent_classify` (the routing head) and `schema_lookup` (candidate schema signatures for an entity). The loop stops
# when $\Phi(s_t)=1$: either the agent emits `finish` (valid plan) or $t\ge T_{max}=5$ (guardrail). We also accumulate
# $\log P(\mathcal{D}\mid Q)=\sum_t\log P(\tau_t\mid s_t)+\log P(a_t\mid s_t,\tau_t)$ from the generated tokens.

# %%
MONTH_WORDS = {m.lower(): i + 1 for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"])}
COL_EMB = {}
def column_texts(S):
    return [(t, c["name"], f'{t}.{c["name"]}: {c["doc"]}') for t, cols in S["tables"].items() for c in cols]
def column_embeddings(db_id):
    if db_id not in COL_EMB:
        S = SCHEMAS[db_id]; ct = column_texts(S)
        E = encode_state([x[2] for x in ct]); E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        COL_EMB[db_id] = (ct, E)
    return COL_EMB[db_id]

def latest_month(db_id):
    S = SCHEMAS[db_id]
    for t, cols in S["tables"].items():
        for c in cols:
            if c["dtype"] == "date" or re.search(r"date", c["name"], re.I):
                try:
                    con = sqlite3.connect(f"file:{db_path(db_id)}?mode=ro", uri=True)
                    v = con.execute(f'SELECT MAX("{c["name"]}") FROM "{t}"').fetchone()[0]; con.close()
                    if isinstance(v, str) and re.match(r"\d{4}-\d{2}", v): return v[:7]
                except Exception: pass
    return None

def f_entity_extract(Q, db_id):
    S = SCHEMAS[db_id]; ql = Q.lower()
    ents = []
    for (t, c), vals in S["values"].items():
        for v in vals:
            if len(v) >= 3 and re.search(r"(?<![\w])" + re.escape(v.lower()) + r"(?![\w])", ql): ents.append(dict(value=v, table=t, column=c))
    ents = sorted({(e["value"], e["table"], e["column"]): e for e in ents}.values(), key=lambda e: -len(e["value"]))[:6]
    times = []
    for mw, mi in MONTH_WORDS.items():
        for y in re.findall(mw + r"\s+(\d{4})", ql): times.append(f"{y}-{mi:02d}")
    if "last month" in ql:
        lm = latest_month(db_id)
        if lm: times.append(lm)
    for qn, yr in re.findall(r"\bq([1-4])\s*(\d{4})", ql): times.append(f"{yr}-Q{qn}")
    years = re.findall(r"\b(19\d{2}|20\d{2})\b", Q)
    metrics = sorted({c["name"] for cols in S["tables"].values() for c in cols
                      if c["dtype"] in ("int", "real") and not c["pk"] and len(c["name"]) > 2
                      and any(w in ql for w in re.split(r"[_\s]+", c["name"].lower()) if len(w) > 3)})[:6]
    return dict(entities=ents, time=sorted(set(times)), years=sorted(set(years)), metrics=metrics)

def f_schema_lookup(term, db_id, k=5):
    ct, E = column_embeddings(db_id)
    q = encode_state([term])[0]; q /= np.linalg.norm(q) + 1e-9
    sims = E @ q; top = np.argsort(-sims)[:k]
    return [dict(table=ct[i][0], column=ct[i][1], score=round(float(sims[i]), 3)) for i in top]

def state_text(Q, obs):
    """Deterministic, tool-grounded view of s_T used by Encoder(s_T) (thoughts excluded: they are free text)."""
    parts = [f"Question: {Q}"]
    if obs.get("entities"): parts.append("Entities: " + "; ".join(f'{e["value"]} ({e["table"]}.{e["column"]})' for e in obs["entities"]))
    if obs.get("time"): parts.append("Time: " + ", ".join(obs["time"]))
    if obs.get("metrics"): parts.append("Metrics: " + ", ".join(obs["metrics"]))
    if obs.get("schema"): parts.append("Schema: " + ", ".join(f'{s["table"]}.{s["column"]}' for s in obs["schema"][:5]))
    return "\n".join(parts)

def deterministic_obs(Q, db_id):
    o = f_entity_extract(Q, db_id)
    o["schema"] = f_schema_lookup(Q, db_id)
    return o

# %% [markdown]
# ### 4.1 The routing head $p_{route}=\mathrm{Softmax}(W_r h_{s_T}+b_r)$
# A learnable $W_r\in\mathbb{R}^{3\times d}$, $b_r\in\mathbb{R}^3$ over the encoder embedding of the final state. Training
# labels come from the training pools (BIRD questions are quantitative → SQL; enterprise prompts carry their
# SQL / RAG / Hybrid label). If $P(I_{Hybrid}\mid Q)>\gamma=0.5$ both retrieval streams run in parallel.

# %%
INTENTS = ["SQL", "RAG", "Hybrid"]
class RoutingHead(nn.Module):
    def __init__(self, d): super().__init__(); self.W_r = nn.Linear(d, 3)
    def forward(self, h): return torch.softmax(self.W_r(h), -1)

def _route_xy(items):
    texts = [state_text(x["question"], deterministic_obs(x["question"], x["db_id"])) for x in items]
    H = torch.tensor(encode_state(texts)); y = torch.tensor([INTENTS.index(x["intent"]) for x in items])
    return H, y
route_train = BIRD_TRAIN[: (40 if SMOKE else 400)] + ENT_TRAIN
route_val = BIRD_VAL[: (10 if SMOKE else 100)] + [x for x in ENT_TEST if x["uid"] != "ent_demo"][: (10 if SMOKE else 60)]
Htr, ytr = _route_xy(route_train); Hva, yva = _route_xy(route_val)
ROUTER = RoutingHead(Htr.shape[1])
w = torch.tensor([1.0 / max(1, (ytr == i).sum().item()) for i in range(3)]); w = w / w.sum() * 3
opt = torch.optim.Adam(ROUTER.parameters(), lr=3e-3, weight_decay=1e-4)
for ep in range(300):
    opt.zero_grad(); loss = F.nll_loss(torch.log(ROUTER(Htr) + 1e-9), ytr, weight=w); loss.backward(); opt.step()
with torch.no_grad():
    acc_tr = (ROUTER(Htr).argmax(-1) == ytr).float().mean().item(); acc_va = (ROUTER(Hva).argmax(-1) == yva).float().mean().item()
print(f"Routing head: train acc {acc_tr:.3f} | held-out acc {acc_va:.3f} (n={len(yva)})")

def route(Q, obs):
    with torch.no_grad():
        p = ROUTER(torch.tensor(encode_state([state_text(Q, obs)])))[0].numpy()
    return dict(zip(INTENTS, map(float, p)))

def f_intent_classify(Q, obs):
    return route(Q, obs)

# %% [markdown]
# ### 4.2 The ReAct loop itself

# %%
REACT_SYSTEM = """You are the Intent & Preprocessing agent of a business-intelligence system.
Decompose the user's question into subtasks by alternating Thought and Action. One action per step.
Actions:
  entity_extract[question]  -> metric terms, time limits and business entities found in the question
  intent_classify[question] -> probability that the question needs SQL, document retrieval (RAG) or both (Hybrid)
  schema_lookup[term]       -> database columns that match a term
  finish[subtask 1; subtask 2; ...] -> end with the ordered list of subtasks
Never repeat an action you already took. A typical plan is entity_extract, then intent_classify, then schema_lookup, then finish.
Answer in exactly this format:
Thought: <one short sentence>
Action: <tool>[<argument>]
Example:
Thought: I should find the entities and time range first.
Action: entity_extract[What was total revenue in the North region in May 2024?]"""

ACTION_RE = re.compile(r"Action\s*:\s*([a-z_]+)\s*\[(.*?)\]", re.S | re.I)
def react_stage1(Q, db_id, verbose=False):
    t0 = time.time(); transcript = f"Question: {Q}\n"; obs = {"entities": [], "time": [], "metrics": [], "schema": []}
    steps, logp, plan_steps, term_reason = [], 0.0, None, "T_max guardrail"
    for t in range(1, CFG["T_MAX"] + 1):
        out, lp = chat(REACT_SYSTEM, transcript + "\nContinue with the next Thought and Action.", max_new_tokens=72, stop=["Observation", "\n\n"], return_logprob=True)
        logp += lp
        m = ACTION_RE.search(out); th = re.search(r"Thought\s*:\s*(.*)", out)
        thought = th.group(1).split("\n")[0].strip() if th else out.split("\n")[0][:120]
        if not m:
            o = "Invalid action format; use tool[argument]."; act = ("invalid", "")
        else:
            act = (m.group(1).lower(), m.group(2).strip())
            done = [s_["action"][0] for s_ in steps]
            if act[0] in done and act[0] != "schema_lookup" or (act[0] == "schema_lookup" and done.count("schema_lookup") >= 2):
                o = f"You already called {act[0]}. Choose a different action or finish."
            elif act[0] == "entity_extract":
                r = f_entity_extract(Q, db_id); obs.update({k: r[k] for k in ("entities", "time", "metrics")}); obs["years"] = r["years"]
                o = json.dumps({"entities": [e["value"] for e in r["entities"]], "time": r["time"] or r["years"], "metrics": r["metrics"]})
            elif act[0] == "intent_classify":
                o = json.dumps({k: round(v, 3) for k, v in f_intent_classify(Q, obs).items()})
            elif act[0] == "schema_lookup":
                r = f_schema_lookup(act[1] or Q, db_id); obs["schema"] = (obs["schema"] + r)[:10]
                o = json.dumps([f'{x["table"]}.{x["column"]}' for x in r])
            elif act[0] == "finish":
                plan_steps = [s.strip() for s in re.split(r"[;\n]", act[1]) if s.strip()]; term_reason = "a_stop (valid plan)"
                steps.append(dict(t=t, thought=thought, action=act, obs=None)); break
            else:
                o = f"Unknown tool '{act[0]}'."
        steps.append(dict(t=t, thought=thought, action=act, obs=o))
        transcript += f"Thought: {thought}\nAction: {act[0]}[{act[1]}]\nObservation: {o}\n"
    # make sure the plan is grounded even if the LLM skipped a tool (the state must contain the tool outputs)
    if not obs["entities"] and not obs["time"]:
        r = f_entity_extract(Q, db_id); obs.update({k: r[k] for k in ("entities", "time", "metrics")}); obs["years"] = r["years"]
    if not obs["schema"]: obs["schema"] = f_schema_lookup(Q, db_id)
    p_route = route(Q, obs)
    streams = ["SQL", "RAG"] if p_route["Hybrid"] > CFG["GAMMA_ROUTE"] else (["SQL"] if p_route["SQL"] >= p_route["RAG"] else ["RAG"])
    if max(p_route, key=p_route.get) == "Hybrid": streams = ["SQL", "RAG"]
    # task DAG G_task = (V_task, E_task)
    V = [("d1", "schema_linking (Stage 2)")] if "SQL" in streams else []
    if "SQL" in streams: V += [("d2", "constrained SQL synthesis (Stage 3)"), ("d3", "sandbox validation (Stage 4)")]
    if "RAG" in streams: V += [("d4", "dense document retrieval (Stage 3)")]
    V += [("d5", "hybrid fusion"), ("d6", "visualisation + narrative (Stage 5)")]
    E = [("d1", "d2"), ("d2", "d3"), ("d3", "d5")] if "SQL" in streams else []
    if "RAG" in streams: E += [("d4", "d5")]
    E += [("d5", "d6")]
    plan = dict(D=dict(nodes=V, edges=E, llm_subtasks=plan_steps or []), p_route=p_route, streams=streams,
                Entities=[e["value"] for e in obs["entities"]], Constraints=dict(time=obs.get("time", []), years=obs.get("years", []), metrics=obs.get("metrics", [])),
                state_text=state_text(Q, obs), obs=obs, steps=steps, logP_D_given_Q=logp, terminated_by=term_reason, n_loops=len(steps), latency=time.time() - t0)
    if verbose:
        for s in steps: print(f"  t={s['t']} Thought: {s['thought']}\n       Action: {s['action'][0]}[{s['action'][1][:60]}]\n       Obs: {str(s['obs'])[:140]}")
        print("  p_route:", {k: round(v, 3) for k, v in p_route.items()}, "| streams:", streams, "| stop:", term_reason, f"| log P(D|Q) = {logp:.1f}")
    return plan

print("ReAct trace for the paper's walkthrough question:")
_demo_plan = react_stage1(DEMO_Q, "ecom_apparel", verbose=True)
print("J_plan (abridged):", json.dumps({k: _demo_plan[k] for k in ("p_route", "streams", "Entities", "Constraints")}, default=str)[:400])
# %% [markdown]
# ## 5. Stage 2: Schema traversal over an Enterprise Knowledge Graph with an H-RGCN
# ### 5.1 Building the EKG $\mathcal{G}=(\mathcal{V},\mathcal{E},\mathcal{T}_v,\mathcal{R}_e)$
# Node types $\mathcal{T}_v=\{\text{Table},\text{Column},\text{Metric},\text{ValueDomain}\}$. Edge relations, as listed in the paper:
# $r_1$ `has_column` (T→C), $r_2$ `foreign_key` (C→C, primary-key column → foreign-key column), $r_3$ `computes`
# (C→M, a derived business metric), $r_4$ `same_as` (C→C, semantically equivalent attributes across tables).
#
# Two details the paper leaves open, decided here and flagged in the ledger: (i) ValueDomain nodes need an edge to
# be reachable, so they hang off their column through a fifth relation `has_domain`; (ii) as in the original
# R-GCN, each relation also gets an inverse relation so that tables receive messages from their columns.
#
# Initial features follow the paper: $h_v^{(0)}=[\mathrm{Encoder}(Name_v\,\|\,Doc_v)\,\|\,x_{meta}]$, with $x_{meta}$ = node type,
# data type, primary-key flag, foreign-key flag, log-cardinality and a numeric flag.

# %%
REL = ["has_column", "foreign_key", "computes", "same_as", "has_domain"]
NTYPES = ["Table", "Column", "Metric", "ValueDomain"]
DTYPES = ["int", "real", "text", "date", "other"]
EKG = {}
def build_ekg(db_id):
    if db_id in EKG: return EKG[db_id]
    S = SCHEMAS[db_id]; nodes, texts, meta = [], [], []
    idx = {}
    fk_cols = {(a, b) for (a, b, _, _) in S["fks"]} | {(c, d) for (_, _, c, d) in S["fks"]}
    def add(key, ntype, text, dtype="other", pk=0, fk=0, card=0):
        idx[key] = len(nodes); nodes.append(dict(key=key, type=ntype, text=text))
        m = np.zeros(4 + 5 + 4, dtype=np.float32); m[NTYPES.index(ntype)] = 1; m[4 + DTYPES.index(dtype)] = 1
        m[9] = pk; m[10] = fk; m[11] = math.log1p(card) / 10; m[12] = float(dtype in ("int", "real")); meta.append(m); texts.append(text)
    for t, cols in S["tables"].items():
        add(("T", t), "Table", f"table {t}: " + ", ".join(c["name"] for c in cols[:25]))
        for c in cols:
            add(("C", t, c["name"]), "Column", f'{t}.{c["name"]}: {c["doc"]}', c["dtype"], int(c["pk"]), int((t, c["name"]) in fk_cols), c["card"])
            if c["dtype"] in ("int", "real") and not c["pk"] and (t, c["name"]) not in fk_cols:
                add(("M", t, c["name"]), "Metric", f'metric: aggregate of {t}.{c["name"]} ({c["doc"][:80]})', c["dtype"])
            if (t, c["name"]) in S["values"] and S["values"][(t, c["name"])]:
                add(("D", t, c["name"]), "ValueDomain", f'values of {t}.{c["name"]}: ' + ", ".join(S["values"][(t, c["name"])][:15]), "text")
    edges = {r: [] for r in REL}
    for t, cols in S["tables"].items():
        for c in cols:
            edges["has_column"].append((idx[("T", t)], idx[("C", t, c["name"])]))
            if ("M", t, c["name"]) in idx: edges["computes"].append((idx[("C", t, c["name"])], idx[("M", t, c["name"])]))
            if ("D", t, c["name"]) in idx: edges["has_domain"].append((idx[("C", t, c["name"])], idx[("D", t, c["name"])]))
    for (a, b, c2, d) in S["fks"]:
        if ("C", a, b) in idx and ("C", c2, d) in idx: edges["foreign_key"].append((idx[("C", c2, d)], idx[("C", a, b)]))
    byname = defaultdict(list)
    for t, cols in S["tables"].items():
        for c in cols: byname[c["name"].lower()].append(idx[("C", t, c["name"])])
    for nm, ids in byname.items():
        if len(ids) > 1 and len(ids) <= 8:
            for u, v in itertools.permutations(ids, 2): edges["same_as"].append((u, v))
    X = np.concatenate([encode_state(texts), np.stack(meta)], 1).astype(np.float32)
    # relation-indexed edge lists (forward r and inverse r + |R|)
    E_src, E_dst, E_rel = [], [], []
    for ri, r in enumerate(REL):
        for (u, v) in edges[r]:
            E_src += [u, v]; E_dst += [v, u]; E_rel += [ri, ri + len(REL)]
    g = dict(db_id=db_id, nodes=nodes, idx=idx, X=torch.tensor(X), src=torch.tensor(E_src, dtype=torch.long),
             dst=torch.tensor(E_dst, dtype=torch.long), rel=torch.tensor(E_rel, dtype=torch.long), edges=edges)
    EKG[db_id] = g
    return g

for db in bird_dbs + list(ENT_META): build_ekg(db)
_ek = pd.DataFrame([dict(db=db, nodes=len(g["nodes"]), **{nt: sum(n["type"] == nt for n in g["nodes"]) for nt in NTYPES},
                         **{r: len(g["edges"][r]) for r in REL}) for db, g in EKG.items()])
print("Enterprise Knowledge Graphs built:"); _ek

# %% [markdown]
# ### 5.2 The H-RGCN: relation-specific message passing with basis decomposition
# $$h_v^{(l+1)}=\sigma\Big(W_0^{(l)}h_v^{(l)}+\sum_{r\in\mathcal{R}_e}\sum_{u\in\mathcal{N}_v^r}\frac{1}{c_{v,r}}W_r^{(l)}h_u^{(l)}\Big),\qquad W_r^{(l)}=\sum_{b=1}^{B}a_{rb}^{(l)}V_b^{(l)}$$
# with $c_{v,r}=|\mathcal{N}_v^r|$, $\sigma$ = GELU, $L=2$ layers and $B=4$ bases (paper). Schema linking then scores every
# node against the Stage-1 intent vector $q$ with dual-projection cross-attention
# $S(v,Q)=\mathrm{Sigmoid}\big((W_q q)^\top(W_g h_v^{(L)})/\sqrt d\big)$.

# %%
class HRGCNLayer(nn.Module):
    def __init__(self, d_in, d_out, n_rel, n_bases):
        super().__init__()
        self.V = nn.Parameter(torch.randn(n_bases, d_in, d_out) * (1.0 / math.sqrt(d_in)))   # basis matrices V_b
        self.a = nn.Parameter(torch.randn(n_rel, n_bases) / math.sqrt(n_bases))              # coefficients a_rb
        self.W0 = nn.Linear(d_in, d_out, bias=False)                                          # self-loop W_0
        self.n_rel = n_rel
    def forward(self, h, src, dst, rel):
        W = torch.einsum("rb,bio->rio", self.a, self.V)                    # W_r = sum_b a_rb V_b
        out = self.W0(h)
        msg = torch.bmm(h[src].unsqueeze(1), W[rel]).squeeze(1)            # W_r h_u for every edge
        key = dst * self.n_rel + rel                                       # normalise by c_{v,r} = |N_v^r|
        cnt = torch.zeros(h.shape[0] * self.n_rel, device=h.device).index_add_(0, key, torch.ones_like(key, dtype=h.dtype))
        msg = msg / cnt[key].unsqueeze(1).clamp(min=1)
        out = out.index_add(0, dst, msg)
        return F.gelu(out)

class HRGCNLinker(nn.Module):
    def __init__(self, d0, dq, hidden, d_score, L, n_rel, B):
        super().__init__()
        dims = [d0] + [hidden] * L
        self.layers = nn.ModuleList([HRGCNLayer(dims[i], dims[i + 1], n_rel, B) for i in range(L)])
        self.W_q = nn.Linear(dq, d_score, bias=False); self.W_g = nn.Linear(hidden, d_score, bias=False); self.d = d_score
    def embed(self, g):
        h = g["X"].to(self.W_q.weight.device); s, d, r = (g[k].to(h.device) for k in ("src", "dst", "rel"))
        for layer in self.layers: h = layer(h, s, d, r)
        return h
    def score(self, hL, q):                     # q: (B, dq) → S: (B, |V|)
        return torch.sigmoid((self.W_q(q) @ self.W_g(hL).T) / math.sqrt(self.d))

# %% [markdown]
# ### 5.3 Supervision: which schema items does the gold SQL touch?
# We parse every training query's gold SQL into an AST (sqlglot), resolve table aliases and mark the touched tables
# and columns as positives; a Metric node is positive when its column sits inside an aggregate, a ValueDomain node
# when its column is compared with a string literal.

# %%
def gold_schema_items(sql, db_id):
    S = SCHEMAS[db_id]; tl = {t.lower(): t for t in S["tables"]}
    tabs, cols, aggc, valc = set(), set(), set(), set()
    try:
        tree = sqlglot.parse_one(sql, read="sqlite")
        alias = {}
        for tb in tree.find_all(exp.Table):
            nm = tl.get(tb.name.lower())
            if nm: tabs.add(nm); alias[(tb.alias_or_name or nm).lower()] = nm
        for c in tree.find_all(exp.Column):
            cn = c.name.lower(); q = (c.table or "").lower()
            cands = [alias[q]] if q in alias else [t for t in tabs]
            for t in cands:
                hit = next((x["name"] for x in S["tables"][t] if x["name"].lower() == cn), None)
                if hit:
                    cols.add((t, hit))
                    if c.find_ancestor(exp.AggFunc): aggc.add((t, hit))
                    par = c.parent
                    if isinstance(par, (exp.EQ, exp.NEQ, exp.Like, exp.In)) and any(isinstance(z, exp.Literal) and z.is_string for z in par.iter_expressions()): valc.add((t, hit))
                    if q not in alias: break
    except Exception:
        low = sql.lower()
        for t in S["tables"]:
            if re.search(r"\b" + re.escape(t.lower()) + r"\b", low):
                tabs.add(t)
                for c in S["tables"][t]:
                    if c["name"].lower() in low: cols.add((t, c["name"]))
    return tabs, cols, aggc, valc

def node_labels(x):
    g = build_ekg(x["db_id"]); y = torch.zeros(len(g["nodes"]))
    tabs, cols, aggc, valc = gold_schema_items(x["SQL"], x["db_id"])
    for t in tabs: y[g["idx"][("T", t)]] = 1
    for (t, c) in cols:
        y[g["idx"][("C", t, c)]] = 1
        if (t, c) in aggc and ("M", t, c) in g["idx"]: y[g["idx"][("M", t, c)]] = 1
        if (t, c) in valc and ("D", t, c) in g["idx"]: y[g["idx"][("D", t, c)]] = 1
    return y

Q_VEC = {}
def intent_vector(x, plan=None):
    """q: the Stage-1 intent embedding (Encoder of the tool-grounded state)."""
    if plan is not None: return encode_state([plan["state_text"]])[0]
    if x["uid"] not in Q_VEC: Q_VEC[x["uid"]] = encode_state([state_text(x["question"], deterministic_obs(x["question"], x["db_id"]))])[0]
    return Q_VEC[x["uid"]]

sql_items = lambda xs: [x for x in xs if x.get("SQL")]
_ent_tr = sql_items(ENT_TRAIN); rng.shuffle(_ent_tr)
S2_TRAIN = sql_items(BIRD_TRAIN)[: (30 if SMOKE else 10_000)] + _ent_tr[: int(0.8 * len(_ent_tr))]
S2_VAL = sql_items(BIRD_VAL)[: (10 if SMOKE else 10_000)] + _ent_tr[int(0.8 * len(_ent_tr)):]
for x in S2_TRAIN + S2_VAL: x["_y"] = node_labels(x); intent_vector(x)
print(f"Stage-2 supervision: {len(S2_TRAIN)} train / {len(S2_VAL)} val queries; mean positives per query "
      f"{np.mean([x['_y'].sum().item() for x in S2_TRAIN]):.1f}")

# %% [markdown]
# ### 5.4 Training the linker and learning the decision threshold $\tau_{node}$

# %%
set_seed()
d0 = next(iter(EKG.values()))["X"].shape[1]
LINKER = HRGCNLinker(d0, ENC_DIM, CFG["RGCN_HIDDEN"], CFG["SCORE_DIM"], CFG["RGCN_LAYERS"], 2 * len(REL), CFG["RGCN_BASES"]).to(DEVICE)
opt = torch.optim.AdamW(LINKER.parameters(), lr=CFG["RGCN_LR"], weight_decay=1e-4)
by_db_tr = defaultdict(list)
for x in S2_TRAIN: by_db_tr[x["db_id"]].append(x)
hist = []
for ep in range(CFG["RGCN_EPOCHS"]):
    LINKER.train(); tot = 0; dbs = list(by_db_tr); random.shuffle(dbs)
    for db in dbs:
        xs = by_db_tr[db]; g = EKG[db]
        hL = LINKER.embed(g)
        q = torch.tensor(np.stack([Q_VEC[x["uid"]] for x in xs]), device=DEVICE)
        Y = torch.stack([x["_y"] for x in xs]).to(DEVICE)
        Sv = LINKER.score(hL, q).clamp(1e-6, 1 - 1e-6)
        pw = ((Y.numel() - Y.sum()) / Y.sum().clamp(min=1)).clamp(max=30)
        loss = -(pw * Y * torch.log(Sv) + (1 - Y) * torch.log(1 - Sv)).mean()
        opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
    hist.append(tot / len(dbs))

@torch.no_grad()
def node_scores(db_id, q):
    LINKER.eval(); hL = LINKER.embed(EKG[db_id])
    return LINKER.score(hL, torch.tensor(np.asarray(q)[None], device=DEVICE, dtype=torch.float32))[0].cpu().numpy()

_VAL_S = {x["uid"]: node_scores(x["db_id"], Q_VEC[x["uid"]]) for x in S2_VAL}
def _prf(xs, tau, beta=2.0):
    tp = fp = fn = 0
    for x in xs:
        s = _VAL_S[x["uid"]]; y = x["_y"].numpy() > 0.5
        mask = np.array([n["type"] in ("Table", "Column") for n in EKG[x["db_id"]]["nodes"]])
        p = (s >= tau) & mask; yy = y & mask
        tp += (p & yy).sum(); fp += (p & ~yy).sum(); fn += (~p & yy).sum()
    P = tp / max(1, tp + fp); R = tp / max(1, tp + fn)
    return P, R, (1 + beta ** 2) * P * R / max(1e-9, beta ** 2 * P + R)
grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
val_curve = [(t, *_prf(S2_VAL, t)) for t in grid]
TAU_NODE = float(max(val_curve, key=lambda r: r[3])[0])
print(f"Learned τ_node = {TAU_NODE} (maximises recall-weighted F2 on validation); "
      f"val precision/recall at τ: {[(round(p,3), round(r,3)) for t,p,r,f in val_curve if t == TAU_NODE][0]}")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.2))
ax[0].plot(hist, color="#2563eb"); ax[0].set_title("H-RGCN training loss (weighted BCE)"); ax[0].set_xlabel("epoch")
ax[1].plot(grid, [r[1] for r in val_curve], label="precision"); ax[1].plot(grid, [r[2] for r in val_curve], label="recall")
ax[1].plot(grid, [r[3] for r in val_curve], label="F2"); ax[1].axvline(TAU_NODE, ls="--", c="k", lw=0.8); ax[1].legend(); ax[1].set_xlabel("τ_node")
ax[1].set_title("Choosing the node threshold on validation"); plt.tight_layout(); plt.show()

# %% [markdown]
# ### 5.5 Removing improper joins: the Minimum Steiner Tree
# Selected nodes $\hat{\mathcal{V}}_{selected}=\{v: S(v,Q)\ge\tau_{node}\}$ can be disconnected, which is how cartesian joins arise.
# Each edge gets weight $w(e)=1-\frac{S(u,Q)+S(v,Q)}{2}$ and we solve
# $\mathcal{G}_{sub}=\arg\min_{\mathcal{G}'\subseteq\mathcal{G}}\sum_{e\in\mathcal{E}'}w(e)$ s.t. $\hat{\mathcal{V}}_{selected}\subseteq\mathcal{V}'$ and $\mathcal{G}'$ connected
# (Mehlhorn's 2-approximation, since the exact problem is NP-hard). Intermediate junction tables that the user
# never mentioned enter the sub-schema here.

# %%
from networkx.algorithms.approximation import steiner_tree
def stage2_link(x, plan=None):
    t0 = time.time(); db = x["db_id"]; g = EKG[db]
    q = intent_vector(x, plan); s = node_scores(db, q)
    sel = [i for i, n in enumerate(g["nodes"]) if s[i] >= TAU_NODE]
    tbl_ids = [i for i, n in enumerate(g["nodes"]) if n["type"] == "Table"]
    if not any(g["nodes"][i]["type"] == "Table" for i in sel): sel.append(max(tbl_ids, key=lambda i: s[i]))
    col_ids = [i for i, n in enumerate(g["nodes"]) if n["type"] == "Column"]
    sel += [i for i in sorted(col_ids, key=lambda i: -s[i])[:3] if i not in sel]
    G = nx.Graph()
    for r in REL:
        for (u, v) in g["edges"][r]:
            G.add_edge(u, v, weight=1.0 - (s[u] + s[v]) / 2 + 1e-3, rel=r)
    G.add_nodes_from(sel)
    tree_nodes, tree_edges = set(sel), []
    for comp in nx.connected_components(G):
        term = [v for v in sel if v in comp]
        if len(term) >= 2:
            T = steiner_tree(G.subgraph(comp), term, weight="weight", method="mehlhorn")
            tree_nodes |= set(T.nodes); tree_edges += list(T.edges(data=True))
    tables, sel_cols = set(), defaultdict(set)
    for v in tree_nodes:
        n = g["nodes"][v]; k = n["key"]
        if n["type"] == "Table": tables.add(k[1])
        elif n["type"] in ("Column", "Metric", "ValueDomain"):
            tables.add(k[1]); sel_cols[k[1]].add(k[2])
    join_fks = [(a, b, c, d) for (a, b, c, d) in SCHEMAS[db]["fks"] if a in tables and c in tables]
    return dict(tables=sorted(tables), sel_cols=sel_cols, scores=s, selected=sel, tree_nodes=tree_nodes, tree_edges=tree_edges,
                join_fks=join_fks, latency=time.time() - t0)

_demo_x = next(x for x in ENT_TEST if x["question"] == DEMO_Q)
_demo_link = stage2_link(_demo_x, _demo_plan)
print("Demo question →", _demo_link["tables"], "| join path:", _demo_link["join_fks"])

def link_recall(xs):
    hit = tot = 0
    for x in xs:
        tabs, _, _, _ = gold_schema_items(x["SQL"], x["db_id"]); L = stage2_link(x)
        hit += len(tabs & set(L["tables"])); tot += len(tabs)
    return hit / max(1, tot)
print(f"Gold-table recall of G_sub on validation: {link_recall(S2_VAL):.3f}")

# %% [markdown]
# **Figure 2 – H-RGCN model.** Panel (a) redraws the architecture from the paper's equations; panel (b) shows the
# real EKG for the walkthrough schema with the nodes scored by the trained linker and the extracted Steiner subgraph
# highlighted.

# %%
def draw_box(ax, xy, w, h, text, fc, fs=8.5, ec="#334155"):
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.02,rounding_size=0.02", fc=fc, ec=ec, lw=1.1))
    ax.text(xy[0] + w / 2, xy[1] + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)
def arrow(ax, p, q, c="#334155"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=11, color=c, lw=1.1))

fig = plt.figure(figsize=(15, 6.2))
ax = fig.add_axes([0.0, 0.0, 0.52, 1]); ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")
ax.set_title("(a) H-RGCN schema-linking model", fontsize=11, loc="left")
draw_box(ax, (0.2, 7.6), 2.6, 1.6, "Enterprise KG\nTable · Column ·\nMetric · ValueDomain", "#e0f2fe")
draw_box(ax, (0.2, 4.9), 2.6, 1.9, "h⁽⁰⁾ = [Encoder(Name‖Doc)\n‖ x_meta]\n(RoBERTa + type, dtype,\nPK/FK, cardinality)", "#f1f5f9", 8)
draw_box(ax, (3.4, 6.3), 3.0, 2.9, "H-RGCN layer l (×L = 2)\nσ(W₀h_v + Σ_r Σ_u c⁻¹ W_r h_u)\n\nrelations: has_column,\nforeign_key, computes,\nsame_as (+ inverses)", "#ede9fe", 8)
draw_box(ax, (3.4, 4.2), 3.0, 1.6, "Basis decomposition\nW_r = Σ_b a_rb V_b   (B = 4)", "#fae8ff", 8)
draw_box(ax, (7.0, 7.4), 2.8, 1.8, "Intent vector q\n(Stage 1, Encoder(s_T))", "#fef3c7")
draw_box(ax, (7.0, 4.9), 2.8, 2.0, "Cross-attention score\nS(v,Q) = σ((W_q q)ᵀ(W_g h_v)/√d)\nselect S ≥ τ_node", "#dcfce7", 8)
draw_box(ax, (3.4, 1.2), 6.4, 2.0, "Minimum Steiner tree on w(e) = 1 − (S(u)+S(v))/2\n→ connected sub-schema G_sub (junction tables added, no cartesian joins)", "#fee2e2", 8.5)
arrow(ax, (1.5, 7.6), (1.5, 6.8)); arrow(ax, (2.8, 5.9), (3.4, 7.2)); arrow(ax, (4.9, 5.8), (4.9, 6.3))
arrow(ax, (6.4, 7.6), (7.0, 6.4)); arrow(ax, (8.4, 7.4), (8.4, 6.9)); arrow(ax, (8.4, 4.9), (7.5, 3.2))
ax2 = fig.add_axes([0.53, 0.02, 0.46, 0.92]); ax2.axis("off"); ax2.set_title("(b) Trained linker on the walkthrough schema: Steiner subgraph in red", fontsize=10, loc="left")
g = EKG["ecom_apparel"]; Gd = nx.Graph()
for r in REL:
    for (u, v) in g["edges"][r]: Gd.add_edge(u, v)
pos = nx.spring_layout(Gd, seed=3, k=0.6)
col = [_demo_link["scores"][i] for i in Gd.nodes]
nx.draw_networkx_edges(Gd, pos, ax=ax2, alpha=0.25)
nx.draw_networkx_edges(Gd, pos, ax=ax2, edgelist=[(u, v) for u, v, _ in _demo_link["tree_edges"]], edge_color="#dc2626", width=2.4)
shapes = {"Table": "s", "Column": "o", "Metric": "^", "ValueDomain": "D"}
for nt, sh in shapes.items():
    ns = [i for i in Gd.nodes if g["nodes"][i]["type"] == nt]
    nx.draw_networkx_nodes(Gd, pos, nodelist=ns, node_shape=sh, ax=ax2, node_size=[340 if nt == "Table" else 150 for _ in ns],
                           node_color=[_demo_link["scores"][i] for i in ns], cmap="viridis", vmin=0, vmax=1, edgecolors="k", linewidths=0.4, label=nt)
nx.draw_networkx_labels(Gd, pos, labels={i: (g["nodes"][i]["key"][-1] if g["nodes"][i]["type"] in ("Table", "Column") else "") for i in Gd.nodes}, font_size=6.5, ax=ax2)
ax2.legend(loc="lower left", fontsize=7, markerscale=0.7)
plt.show()
# %% [markdown]
# ## 6. Stage 3: Hybrid retrieval execution
# ### 6.1 Constrained context-free-grammar decoding of SQL
# An unconstrained LM samples from $P(y_i=v\mid y_{<i},C)=\exp(z_{i,v})/\sum_w\exp(z_{i,w})$ over the whole vocabulary, so it can
# emit invalid keywords or invented identifiers. The paper constrains decoding with a SQL grammar
# $\mathcal{G}_{SQL}=\langle V_N,V_T,P_R,S_{start}\rangle$:
#
# 1. an incremental parser computes the allowed set $\mathcal{V}_{allowed}(y_{<i})=\{v\in\Sigma\mid\exists\delta: y_{<i}\oplus v\oplus\delta\in L(\mathcal{G}_{SQL})\}$
#    (token-level, so BPE tokens that straddle grammar terminals are handled);
# 2. a mask $M_{i,v}=0$ if $v$ is allowed, $-\infty$ otherwise;
# 3. masked softmax over $z'_i=z_i+M_i$, which drives the probability of every disallowed token to exactly 0.
#
# Below, the grammar is written in Lark notation and compiled per question: its identifier terminals contain only
# the tables of the Stage-2 sub-schema $\mathcal{G}_{sub}$ and their columns, so the decoder cannot invent a table or column.
# (Self-check run while building this notebook: the grammar accepts 97.7 % of BIRD-dev's own gold queries; the rest use
# CTEs or reference derived output aliases, constructs the identifier constraint deliberately excludes.)
# `llguidance` supplies the incremental parser; the mask arithmetic $z'=z+M$ and the decoding loop are written out
# explicitly so they mirror the equations.

# %%
import llguidance, llguidance.hf, llguidance.torch as llg_torch
LLT = llguidance.hf.from_tokenizer(TOK)
VOCAB_LOGITS = LLM.get_output_embeddings().weight.shape[0]

def _lit(s, ci=True): return json.dumps(s) + ("i" if ci else "")
def build_sql_lark(tables, columns):
    def alts(names):
        a = set()
        for n in names:
            a.add(_lit("`" + n + "`")); a.add(_lit('"' + n + '"')); a.add(_lit("[" + n + "]"))
            if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n): a.add(_lit(n))
        return " | ".join(sorted(a))
    kw = ["SELECT","DISTINCT","FROM","WHERE","GROUP","BY","HAVING","ORDER","LIMIT","OFFSET","ASC","DESC","AND","OR","NOT","IN","IS","NULL","LIKE","BETWEEN","AS","JOIN","INNER","LEFT","OUTER","CROSS","ON","UNION","ALL","INTERSECT","EXCEPT","CASE","WHEN","THEN","ELSE","END","CAST","EXISTS","OVER","PARTITION","CURRENT_TIMESTAMP","CURRENT_DATE"]
    G = ['start: query ";"?', "query: select_core (compound_op select_core)* order_by? limit?", "compound_op: UNION ALL? | INTERSECT | EXCEPT",
         'select_core: SELECT DISTINCT? result ("," result)* (FROM from_clause)? (WHERE expr)? (GROUP BY expr ("," expr)*)? (HAVING expr)?',
         'result: "*" | qualifier "." "*" | expr (AS? OUT_ALIAS)?', "from_clause: table_or_sub join*",
         'table_or_sub: TABLE (AS? ALIAS)? | "(" query ")" (AS? ALIAS)?',
         'join: (INNER | LEFT OUTER? | CROSS)? JOIN table_or_sub (ON expr)? | "," table_or_sub',
         'order_by: ORDER BY ord ("," ord)*', "ord: expr (ASC | DESC)?", 'limit: LIMIT INT ((OFFSET | ",") INT)?',
         "expr: and_expr (OR and_expr)*", "and_expr: not_expr (AND not_expr)*", "not_expr: NOT? cmp_expr",
         'cmp_expr: add_expr (CMP add_expr | IS NOT? (NULL | add_expr) | NOT? IN "(" (query | expr ("," expr)*) ")" | NOT? BETWEEN add_expr AND add_expr | NOT? LIKE add_expr)?',
         'CMP: "=" | "==" | "!=" | "<>" | "<" | ">" | "<=" | ">="',
         "add_expr: mul_expr (ADDOP mul_expr)*", 'ADDOP: "+" | "-" | "||"', "mul_expr: unary (MULOP unary)*", 'MULOP: "*" | "/" | "%"', 'unary: "-"? primary',
         'primary: literal | column_ref | func_call | "(" expr ")" | "(" query ")" | case_expr | cast_expr | EXISTS "(" query ")"',
         'func_call: FUNC "(" (DISTINCT? expr ("," expr)* | "*")? ")" (OVER "(" (PARTITION BY expr ("," expr)*)? order_by? ")")?',
         "case_expr: CASE expr? (WHEN expr THEN expr)+ (ELSE expr)? END", 'cast_expr: CAST "(" expr AS TYPE ")"',
         'column_ref: (qualifier ".")? COLUMN', "qualifier: TABLE | ALIAS", "literal: NUMBER | STRING | DQSTRING | NULL | CURRENT_TIMESTAMP | CURRENT_DATE",
         "TABLE: " + alts(tables), "COLUMN: " + alts(columns), "ALIAS: /[A-Za-z_][A-Za-z0-9_]*/", "OUT_ALIAS: /[A-Za-z_][A-Za-z0-9_]*/ | /`[^`]+`/ | /\"[^\"]+\"/"]
    G += [f'{k}: "{k.lower()}"i' for k in kw]
    funcs = "count sum avg min max round abs length substr substring upper lower strftime date datetime julianday time ifnull coalesce iif instr replace trim ltrim rtrim total group_concat nullif printf rank dense_rank row_number lag lead ntile cast".split()
    G += ["FUNC: " + " | ".join(f'"{f}"i' for f in funcs),
          'TYPE: "real"i | "integer"i | "int"i | "text"i | "numeric"i | "float"i | "date"i', "INT: /[0-9]+/", "NUMBER: /[0-9]+(\\.[0-9]+)?([eE][-+]?[0-9]+)?/",
          "STRING: /'([^']|'')*'/", 'DQSTRING: /"[^"]*"/', "%ignore /[ \\t\\n\\r]+/"]
    return "\n".join(G)

_GRAMMARS = {}
def grammar_for(db_id, tables):
    key = (db_id, tuple(sorted(tables)))
    if key not in _GRAMMARS:
        S = SCHEMAS[db_id]; cols = sorted({c["name"] for t in tables for c in S["tables"][t]})
        _GRAMMARS[key] = llguidance.LLMatcher.grammar_from_lark(build_sql_lark(list(tables), cols))
    return _GRAMMARS[key]

_BITS = None
def bitmask_to_bool(bm_row, V):
    global _BITS
    if _BITS is None or _BITS.device != bm_row.device: _BITS = torch.arange(32, device=bm_row.device, dtype=torch.int32)
    bits = ((bm_row.unsqueeze(-1) >> _BITS) & 1).bool().flatten()
    out = torch.zeros(V, dtype=torch.bool, device=bm_row.device); n = min(V, bits.numel()); out[:n] = bits[:n]
    return out

def constrained_sql(prompt_text, db_id, tables, sample=False, temperature=1.0, model=None, record=False, max_tokens=None):
    if model is None or model is LLM:
        with base_mode():
            return _constrained_sql(prompt_text, db_id, tables, sample, temperature, None, record, max_tokens)
    return _constrained_sql(prompt_text, db_id, tables, sample, temperature, model, record, max_tokens)

@torch.no_grad()
def _constrained_sql(prompt_text, db_id, tables, sample=False, temperature=1.0, model=None, record=False, max_tokens=None):
    """Grammar-masked decoding: z' = z + M with M ∈ {0, −∞}; greedy argmax (inference) or sampling (PPO rollouts)."""
    model = model or LLM; max_tokens = max_tokens or CFG["MAX_SQL_TOKENS"]
    matcher = llguidance.LLMatcher(LLT, grammar_for(db_id, tables))
    ids = TOK(prompt_text, return_tensors="pt").input_ids.to(model.device)
    out, past = lm_forward(model, ids); logits = out.logits[0, -1]
    bm = llg_torch.allocate_token_bitmask(1, LLT.vocab_size)
    gen, packed, old_lp, allowed_frac = [], [], [], []
    for _ in range(max_tokens):
        llg_torch.fill_next_token_bitmask(matcher, bm, 0)
        allowed = bitmask_to_bool(bm[0], VOCAB_LOGITS).to(logits.device)
        if not allowed.any(): break
        M = torch.zeros_like(allowed, dtype=torch.float32).masked_fill(~allowed, float("-inf"))
        z = logits.float() + M                                    # z'_i = z_i + M_i
        if not torch.isfinite(z).any(): break
        if sample:
            probs = torch.softmax(z / temperature, -1); tok_id = int(torch.multinomial(probs, 1))
        else:
            tok_id = int(torch.argmax(z))
        if record:
            packed.append(bm[0].clone()); old_lp.append(float(torch.log_softmax(z / temperature, -1)[tok_id]))
        allowed_frac.append(float(allowed.float().mean()))
        if tok_id in STOP_IDS:
            gen.append(tok_id); break
        if not matcher.consume_token(tok_id): break
        gen.append(tok_id)
        if matcher.is_stopped(): break
        out, past = lm_forward(model, torch.tensor([[tok_id]], device=model.device), past); logits = out.logits[0, -1]
    text = TOK.decode([t for t in gen if t not in STOP_IDS], skip_special_tokens=True).strip().rstrip(";")
    info = dict(n_tokens=len(gen), mean_allowed_fraction=float(np.mean(allowed_frac)) if allowed_frac else 0.0, accepting=matcher.is_accepting())
    if record: info.update(tokens=gen, packed_masks=packed, old_logp=old_lp, prompt_len=ids.shape[1])
    return text, info

def ast_ok(sql):
    try: sqlglot.parse_one(sql, read="sqlite"); return True
    except Exception: return False

# %% [markdown]
# ### 6.2 The SQL prompt: question + Stage-1 constraints + Stage-2 sub-schema
# The context $C$ contains the user query and the retrieved sub-schema $\mathcal{G}_{sub}$ (with the Steiner join path spelled out
# and example values for the ValueDomain nodes that were selected). BIRD's per-question *evidence* is given to every
# system, the standard BIRD setting.

# %%
SQL_SYSTEM = "You are an expert SQLite analyst. Write exactly one SQLite query that answers the question using only the given schema. Return only the SQL."
def sub_schema_text(x, link):
    S = SCHEMAS[x["db_id"]]
    txt = ddl(S, tables=link["tables"], cols_first=link["sel_cols"])
    vals = []
    for t in link["tables"]:
        for c in link["sel_cols"].get(t, []):
            v = S["values"].get((t, c))
            if v: vals.append(f"-- example values of {t}.{c}: " + ", ".join(repr(z) for z in v[:8]))
    joins = [f"-- join path: {a}.{b} = {c}.{d}" for (a, b, c, d) in link["join_fks"]]
    return txt + ("\n" + "\n".join(joins + vals) if joins or vals else "")

def sql_user_prompt(x, plan, schema_txt):
    cons = plan["Constraints"] if plan else {}
    hint = []
    if plan and plan["Entities"]: hint.append("Entities mentioned: " + ", ".join(plan["Entities"]))
    if cons.get("time"): hint.append("Time constraint (YYYY-MM): " + ", ".join(cons["time"]))
    ev = f"Evidence: {x['evidence']}\n" if x.get("evidence") else ""
    return f"Database schema:\n{schema_txt}\n\n{ev}{chr(10).join(hint)}\nQuestion: {x['question']}\nSQL:"

# %% [markdown]
# ### 6.3 Dense retrieval over the unstructured corpus
# Document chunks $d_k$ are encoded by the bi-encoder, and relevance is cosine similarity
# $Sim(q,d_k)=q^\top d_k/(\lVert q\rVert_2\lVert d_k\rVert_2)$, served by an approximate-nearest-neighbour index (FAISS HNSW over
# unit vectors, where inner product equals cosine), returning $\mathcal{D}_{unstruct}=\text{Top-}K$. For BIRD, whose databases have
# no document store, the corpus is the human-written column documentation.

# %%
import faiss
DOC_INDEX = {}
def doc_corpus(db_id):
    if db_id in ENT_DOCS: return [dict(doc_id=d["doc_id"], text=d["text"]) for d in ENT_DOCS[db_id]]
    return [dict(doc_id=f"{db_id}:{t}.{c['name']}", text=f"{t}.{c['name']}: {c['doc']}") for t, cols in SCHEMAS[db_id]["tables"].items() for c in cols]
def get_index(db_id):
    if db_id not in DOC_INDEX:
        docs = doc_corpus(db_id); E = embed([d["text"] for d in docs], for_docs=True)
        E /= np.linalg.norm(E, axis=1, keepdims=True) + 1e-9
        idx = faiss.IndexHNSWFlat(E.shape[1], 32, faiss.METRIC_INNER_PRODUCT); idx.hnsw.efSearch = 64; idx.add(E)
        DOC_INDEX[db_id] = (idx, docs)
    return DOC_INDEX[db_id]
def retrieval_query(plan):
    """q: Stage-1 query representation for dense retrieval (question + extracted entities + time constraints)."""
    o = plan["obs"]; ex = [e["value"] for e in o.get("entities", [])] + o.get("time", [])
    return plan["state_text"].split("\n")[0].replace("Question: ", "") + (" | " + ", ".join(ex) if ex else "")
def retrieve(query_text, db_id, k=None):
    k = k or CFG["TOP_K_DOCS"]; idx, docs = get_index(db_id)
    qv = embed([query_text], for_docs=True); qv /= np.linalg.norm(qv, axis=1, keepdims=True) + 1e-9
    D, I = idx.search(qv, k)
    return [dict(**docs[i], sim=float(d)) for d, i in zip(D[0], I[0]) if i >= 0]

for db in list(ENT_META): get_index(db)
print("Top-3 passages for the walkthrough question:")
for d in retrieve(retrieval_query(_demo_plan), "ecom_apparel"): print(f"  sim={d['sim']:.3f}  {d['text'][:130]}")

_demo_sql, _demo_info = constrained_sql(chat_prompt(SQL_SYSTEM, sql_user_prompt(_demo_x, _demo_plan, sub_schema_text(_demo_x, _demo_link))), "ecom_apparel", _demo_link["tables"])
print("\nConstrained SQL for the walkthrough question:\n ", _demo_sql)
print(f"  tokens={_demo_info['n_tokens']} | mean fraction of vocabulary allowed per step={_demo_info['mean_allowed_fraction']:.4f} | AST parses: {ast_ok(_demo_sql)}")
# %% [markdown]
# ## 7. Stage 4: Sandboxed execution and PPO-trained self-repair
# The repair task is a finite-horizon MDP $\mathcal{M}_{repair}=\langle\mathcal{S},\mathcal{A},\mathcal{P},\mathcal{R},\gamma\rangle$ with state
# $s_t=(Q,\mathcal{G}_{sub},Y_t,E_t)$: the question, the sub-schema, the current SQL and the raw sandbox diagnostic. An action is
# the token sequence of a repaired query; the transition is "run it in the sandbox"; the reward is the four-tier signal
# from §3.2. At inference the diagnostic is injected into the prompt
# $C_{repair}=\mathrm{Concat}(Q,\mathcal{G}_{sub},Y_t,\text{"Error Diagnostic:"}\|E_t)$ and the policy proposes $a_t^*=\arg\max_a\pi_\theta(a\mid C_{repair})$
# until $\mathcal{R}=+1$ or $T_{max}$.
#
# The repair policy is the same backbone with a LoRA adapter (so it can be trained on a T4; the adapter is switched off
# whenever any other agent or baseline uses the backbone), decoding through the same
# grammar mask as Stage 3. PPO is written out term by term:
# * probability ratio $r_t(\theta)=\pi_\theta(a_t\mid s_t)/\pi_{\theta_{old}}(a_t\mid s_t)$, computed per token on the **masked** distribution;
# * GAE $\hat A_t=\sum_l(\gamma\lambda)^l\delta_{t+l}$ with $\delta_t=\mathcal{R}_t+\gamma V_\phi(s_{t+1})-V_\phi(s_t)$ from a value head $V_\phi$;
# * clipped surrogate $L^{CLIP}=\hat{\mathbb{E}}[\min(r_t\hat A_t,\ \mathrm{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t)]$;
# * total objective $L^{TOTAL}=\hat{\mathbb{E}}[L^{CLIP}-c_1L^{VF}+c_2S[\pi_\theta]]$, maximised (we minimise its negative).

# %%
REPAIR_SYSTEM = ("You repair SQLite queries. You are given the question, the schema, the previous query and the sandbox's error "
                 "diagnostic. Write one corrected SQLite query. Return only the SQL.")
def diagnostic_text(res):
    if res["status"] == "empty": return "Query executed but returned an empty result set (0 rows)."
    if res["status"] == "success": return f"Query succeeded with {len(res['rows'])} rows."
    return f"{res['status']}: {res['error']}"
def repair_user_prompt(x, plan, schema_txt, Y, res):
    return sql_user_prompt(x, plan, schema_txt).rsplit("SQL:", 1)[0] + f"Previous SQL: {Y}\nError Diagnostic: {diagnostic_text(res)}\nCorrected SQL:"

# ---- policy π_θ (backbone + LoRA) and critic V_φ -------------------------------------------------------------
from peft import LoraConfig, get_peft_model
# The policy shares the backbone's frozen weights (a second 1.5B copy exhausts free-Colab RAM); only the LoRA adapter
# and the value head are trained. base_mode() switches the adapter off for every non-repair call.
POLICY_BASE = LLM
POLICY = get_peft_model(POLICY_BASE, LoraConfig(r=CFG["LORA_R"], lora_alpha=CFG["LORA_ALPHA"], lora_dropout=0.0,
                                                target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
for n, p in POLICY.named_parameters():
    if p.requires_grad: p.data = p.data.float()
HIDDEN = POLICY_BASE.config.hidden_size
VALUE_HEAD = nn.Sequential(nn.Linear(HIDDEN, 256), nn.Tanh(), nn.Linear(256, 1)).to(DEVICE)
POLICY.print_trainable_parameters()
PPO_TEMP = 0.8   # policy temperature (part of π_θ's definition; used for both sampling and ratio computation)

def stage4_repair(x, plan, link, schema_txt, Y0, policy=None, max_steps=None):
    policy = policy or POLICY; max_steps = CFG["T_MAX"] if max_steps is None else max_steps
    res = sandbox_execute(Y0, x["db_id"]); traj = [dict(sql=Y0, status=res["status"], reward=res["reward"])]
    Y, t = Y0, 0
    policy.eval()
    while res["reward"] < CFG["R_OK"] and t < max_steps:
        Y, _ = constrained_sql(chat_prompt(REPAIR_SYSTEM, repair_user_prompt(x, plan, schema_txt, Y, res)), x["db_id"], link["tables"], model=policy)
        res = sandbox_execute(Y, x["db_id"]); t += 1
        traj.append(dict(sql=Y, status=res["status"], reward=res["reward"]))
    return Y, res, traj

# %% [markdown]
# ### 7.1 Collecting repair states from the training pools
# States worth learning from are the ones where the Stage-3 query does **not** already earn +1. We run Stages 1–3
# (with the deterministic tool view of Stage 1 to save time) over a slice of the training pools and keep the failures.

# %%
def pipeline_until_stage3(x, plan=None):
    plan = plan or dict(Entities=[], Constraints={}, state_text=state_text(x["question"], deterministic_obs(x["question"], x["db_id"])), streams=["SQL"])
    if not plan.get("Entities") and not plan.get("Constraints"):
        o = deterministic_obs(x["question"], x["db_id"]); plan.update(Entities=[e["value"] for e in o["entities"]], Constraints=dict(time=o["time"], years=o["years"]))
    link = stage2_link(x, plan if plan.get("state_text") else None)
    st = sub_schema_text(x, link)
    Y0, info = constrained_sql(chat_prompt(SQL_SYSTEM, sql_user_prompt(x, plan, st)), x["db_id"], link["tables"])
    return plan, link, st, Y0, info

set_seed()
pool_src = sql_items(BIRD_TRAIN)[: (6 if SMOKE else 70)] + sql_items(ENT_TRAIN)[: (4 if SMOKE else 30)]
REPAIR_POOL = []
t0 = time.time()
for x in pool_src:
    plan, link, st, Y0, _ = pipeline_until_stage3(x)
    r0 = sandbox_execute(Y0, x["db_id"])
    if r0["reward"] < CFG["R_OK"]:
        REPAIR_POOL.append(dict(x=x, plan=plan, link=link, st=st, Y0=Y0, r0=r0))
print(f"Repair pool: {len(REPAIR_POOL)} failing states out of {len(pool_src)} training questions "
      f"({Counter(s['r0']['status'] for s in REPAIR_POOL)}) in {time.time()-t0:.0f}s")

# %% [markdown]
# ### 7.2 PPO training loop

# %%
def unpack_masks(packed, V, device):
    return torch.stack([bitmask_to_bool(p.to(device), V) for p in packed])

_fsig = inspect.signature(POLICY.get_base_model().forward).parameters
def _KEEP(k):
    return {"logits_to_keep": k} if "logits_to_keep" in _fsig else ({"num_logits_to_keep": k} if "num_logits_to_keep" in _fsig else {})
def policy_forward(prompt_ids, action_ids, packed, grad=True):
    """Return per-action-token log π(a|s) (masked, tempered), entropy and V_φ(s) for one step."""
    ids = torch.tensor([prompt_ids + action_ids], device=DEVICE)
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx, torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):
        n = len(action_ids); P = len(prompt_ids)
        out = POLICY(input_ids=ids, output_hidden_states=True, use_cache=False, **_KEEP(n + 1))
        logits = out.logits[0, -(n + 1):-1].float()                     # only the action positions are materialised
        hid = out.hidden_states[-1][0, P - 1: P - 1 + n].float()
    allowed = unpack_masks(packed, logits.shape[-1], logits.device)
    z = logits.masked_fill(~allowed, float("-inf")) / PPO_TEMP
    logp_all = torch.log_softmax(z, -1)
    lp = logp_all.gather(1, torch.tensor(action_ids, device=DEVICE)[:, None]).squeeze(1)
    p_all = logp_all.exp()
    ent = -(p_all * logp_all.masked_fill(~allowed, 0.0)).sum(-1)        # masked entries: p = 0 and log p := 0 (no 0·∞ NaN)
    v = VALUE_HEAD(hid).squeeze(-1)
    return lp, ent, v

def rollout(state):
    x, plan, link, st = state["x"], state["plan"], state["link"], state["st"]
    Y, res = state["Y0"], state["r0"]; steps = []
    for t in range(CFG["PPO_TRAIN_HORIZON"]):
        prompt = chat_prompt(REPAIR_SYSTEM, repair_user_prompt(x, plan, st, Y, res))
        POLICY.eval()
        Y, info = constrained_sql(prompt, x["db_id"], link["tables"], sample=True, temperature=PPO_TEMP, model=POLICY, record=True)
        res = sandbox_execute(Y, x["db_id"])
        if not info["tokens"]: break
        steps.append(dict(prompt_ids=TOK(prompt).input_ids, action=info["tokens"], packed=info["packed_masks"],
                          old_lp=torch.tensor(info["old_logp"], device=DEVICE), reward=res["reward"]))
        if res["reward"] >= CFG["R_OK"]: break
    return steps

PPO_LOG = []
if len(REPAIR_POOL) == 0:
    print("No failing states in the pool: the base model already solves the sampled training questions; PPO skipped.")
else:
    params = [p for p in POLICY.parameters() if p.requires_grad] + list(VALUE_HEAD.parameters())
    opt = torch.optim.AdamW(params, lr=CFG["PPO_LR"])
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))
    try: POLICY.gradient_checkpointing_enable(); POLICY.enable_input_require_grads()
    except Exception: pass
    g, lam, eps, c1, c2 = CFG["PPO_GAMMA"], CFG["PPO_LAMBDA"], CFG["PPO_EPS"], CFG["PPO_C1"], CFG["PPO_C2"]
    t0 = time.time()
    for it in range(CFG["PPO_ITERS"]):
        batch = [REPAIR_POOL[i] for i in np.random.choice(len(REPAIR_POOL), size=min(CFG["PPO_BATCH_EPISODES"], len(REPAIR_POOL)), replace=False)]
        episodes = [rollout(s) for s in batch]
        flat = []
        for ep in episodes:
            if not ep: continue
            with torch.no_grad():
                vals = [policy_forward(s["prompt_ids"], s["action"], s["packed"], grad=False)[2] for s in ep]
            # token-level rewards: the step reward lands on the step's final token
            rew = torch.cat([torch.zeros(len(s["action"]), device=DEVICE).index_fill_(0, torch.tensor([len(s["action"]) - 1], device=DEVICE), s["reward"]) for s in ep])
            V = torch.cat(vals); adv = torch.zeros_like(V); last = 0.0
            for i in reversed(range(len(V))):                           # GAE: δ_t = R_t + γV(s_{t+1}) − V(s_t)
                nv = V[i + 1] if i + 1 < len(V) else 0.0
                delta = rew[i] + g * nv - V[i]; last = delta + g * lam * last; adv[i] = last
            ret = adv + V; o = 0
            for s in ep:
                n = len(s["action"]); flat.append(dict(**s, adv=adv[o:o + n].detach(), ret=ret[o:o + n].detach())); o += n
        if not flat: continue
        all_adv = torch.cat([f["adv"] for f in flat]); mu, sd = all_adv.mean(), all_adv.std() + 1e-8
        POLICY.train(); VALUE_HEAD.train()
        for _ in range(CFG["PPO_EPOCHS"]):
            random.shuffle(flat); opt.zero_grad()
            for f in flat:
                lp, ent, v = policy_forward(f["prompt_ids"], f["action"], f["packed"], grad=True)
                A = (f["adv"] - mu) / sd
                ratio = torch.exp(lp - f["old_lp"])                                            # r_t(θ)
                l_clip = torch.min(ratio * A, torch.clamp(ratio, 1 - eps, 1 + eps) * A).mean()  # L^CLIP
                l_vf = ((v - f["ret"]) ** 2).mean()                                              # L^VF
                loss = -(l_clip - c1 * l_vf + c2 * ent.mean()) / len(flat)                       # −L^TOTAL
                if torch.isfinite(loss): scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if torch.isfinite(gn): scaler.step(opt)
            scaler.update()
        ep_rew = [np.mean([s["reward"] for s in ep]) for ep in episodes if ep]
        succ = [any(s["reward"] >= CFG["R_OK"] for s in ep) for ep in episodes if ep]
        PPO_LOG.append(dict(iter=it, mean_step_reward=float(np.mean(ep_rew)), repair_success=float(np.mean(succ)), l_clip=float(l_clip), l_vf=float(l_vf), entropy=float(ent.mean())))
        print(f"PPO iter {it+1:>3}/{CFG['PPO_ITERS']}: mean step reward {PPO_LOG[-1]['mean_step_reward']:+.3f} | episode repair success {PPO_LOG[-1]['repair_success']:.2f} | {time.time()-t0:.0f}s")
    try: POLICY.gradient_checkpointing_disable()
    except Exception: pass
    POLICY.eval()
    if PPO_LOG:
        L = pd.DataFrame(PPO_LOG)
        fig, ax = plt.subplots(1, 2, figsize=(10, 3))
        ax[0].plot(L["iter"] + 1, L["mean_step_reward"], marker="o"); ax[0].set_title("PPO: mean sandbox reward per repair step"); ax[0].set_xlabel("iteration")
        ax[1].plot(L["iter"] + 1, L["repair_success"], marker="o", c="#16a34a"); ax[1].set_title("PPO: fraction of episodes repaired (R=+1)"); ax[1].set_xlabel("iteration")
        plt.tight_layout(); plt.show()
if DEVICE == "cuda": torch.cuda.empty_cache()
# %% [markdown]
# ## 8. Stage 5: Adaptive visualisation and data storytelling
# ### 8.1 Deterministic data profiling
# Each column of the validated payload $\mathcal{D}_{struct}$ is profiled into
# $\mathcal{S}(C_j)=\langle\tau(C_j),|C_j|,\mathrm{Skew}(C_j),\mathbb{I}_{temp}(C_j)\rangle$, with $\tau\in\{Q,N,O,T\}$, $|C_j|=|\mathrm{Unique}(C_j)|$ and the
# population skewness $\mathrm{Skew}(C_j)=\frac{\frac1N\sum(x-\bar x)^3}{(\frac1N\sum(x-\bar x)^2)^{3/2}}$.
#
# ### 8.2 Grammar-of-Graphics synthesis $\mathrm{Spec}_{VL}=\langle\mathcal{M},\mathcal{E}_x,\mathcal{E}_y,\mathcal{E}_{color},\mathcal{T}_{scale}\rangle$
# The mark is chosen by the paper's deterministic rule $f_{mark}$ (T×Q → line, N×Q with $|C_x|\le20$ → bar, N×Q with $|C_x|>20$ → rect
# heat-strip, Q×Q → point) and the scale by $\mathcal{T}_{scale}=\log$ if $\mathrm{Skew}(C_y)>2.0$ else linear. No LLM writes JSON here.

# %%
import altair as alt, vl_convert as vlc
def column_semantic_type(s, name):
    nonnull = s.dropna()
    if len(nonnull) == 0: return "N"
    if re.search(r"(date|month|year|time|period|day)", str(name), re.I) or (nonnull.astype(str).str.match(r"^\d{4}-\d{2}(-\d{2})?").mean() > 0.9 and not pd.api.types.is_numeric_dtype(nonnull)):
        return "T"
    if pd.api.types.is_numeric_dtype(nonnull):
        if pd.api.types.is_integer_dtype(nonnull) and nonnull.nunique() <= 10 and re.search(r"rank|level|grade|tier", str(name), re.I): return "O"
        return "Q"
    return "N"
def skewness(x):
    x = pd.to_numeric(pd.Series(x), errors="coerce").dropna().astype(float).values
    if len(x) < 3: return 0.0
    m = x.mean(); m2 = ((x - m) ** 2).mean(); m3 = ((x - m) ** 3).mean()
    return float(m3 / m2 ** 1.5) if m2 > 0 else 0.0
def profile(df):
    return {c: dict(tau=column_semantic_type(df[c], c), card=int(df[c].nunique()), skew=skewness(df[c]) if pd.api.types.is_numeric_dtype(df[c]) else None,
                    temp=int(column_semantic_type(df[c], c) == "T")) for c in df.columns}

def f_mark(Sx, Sy):
    tx, ty = Sx["tau"], Sy["tau"]
    if tx == "T" and ty == "Q": return "line"
    if tx in ("N", "O") and ty == "Q": return "bar" if Sx["card"] <= CFG["HIGH_CARD"] else "rect"
    if tx == "Q" and ty == "Q": return "point"
    return "rect"           # combinations the paper's rule does not cover (e.g. N×N): count heat-map
def t_scale(df, cy, Sy):
    if Sy["tau"] == "Q" and (Sy["skew"] or 0) > CFG["SKEW_LOG"]:
        return "log" if (pd.to_numeric(df[cy], errors="coerce") > 0).all() else "symlog"
    return "linear"

def synthesize_vegalite(df, title=""):
    P = profile(df); cols = list(df.columns)
    if len(cols) == 0 or len(df) == 0: return None, P
    q_cols = [c for c in cols if P[c]["tau"] == "Q"]; non_q = [c for c in cols if P[c]["tau"] != "Q"]
    if non_q:
        cx = next((c for c in non_q if P[c]["tau"] == "T"), non_q[0]); cy = q_cols[0] if q_cols else None
    elif len(q_cols) >= 2: cx, cy = q_cols[0], q_cols[1]
    else: cx, cy = None, q_cols[0]
    data = json.loads(df.head(2000).to_json(orient="records", date_format="iso"))
    enc = {}
    if cx is None:                               # a single scalar / single quantitative column: one-bar KPI chart
        data = [dict(r, _label=str(cy)) for r in data]; mark = "bar"
        enc = {"x": {"field": "_label", "type": "nominal", "title": None}, "y": {"field": cy, "type": "quantitative", "scale": {"type": t_scale(df, cy, P[cy])}}}
    elif cy is None:
        mark = "rect"; enc = {"x": {"field": cx, "type": "nominal", "sort": None}, "color": {"aggregate": "count", "type": "quantitative"}}
    else:
        mark = f_mark(P[cx], P[cy]); sc = t_scale(df, cy, P[cy])
        xt = {"T": "temporal" if P[cx]["tau"] == "T" and df[cx].astype(str).str.match(r"^\d{4}-\d{2}-\d{2}").all() else "ordinal", "N": "nominal", "O": "ordinal", "Q": "quantitative"}[P[cx]["tau"]]
        if mark == "line": enc = {"x": {"field": cx, "type": xt, "sort": None}, "y": {"field": cy, "type": "quantitative", "scale": {"type": sc}}}
        elif mark == "bar": enc = {"y": {"field": cx, "type": "nominal", "sort": "-x"}, "x": {"field": cy, "type": "quantitative", "scale": {"type": sc}}}
        elif mark == "rect": enc = {"x": {"field": cx, "type": "nominal", "sort": "-color", "axis": {"labelAngle": -60, "labelFontSize": 7}}, "color": {"field": cy, "type": "quantitative", "scale": {"type": sc}}}
        else: enc = {"x": {"field": cx, "type": "quantitative", "scale": {"type": t_scale(df, cx, P[cx])}}, "y": {"field": cy, "type": "quantitative", "scale": {"type": sc}}}
        extra = [c for c in cols if c not in (cx, cy) and P[c]["tau"] in ("N", "O") and P[c]["card"] <= 10]
        if extra and mark in ("line", "point", "bar"): enc["color"] = {"field": extra[0], "type": "nominal"}
    spec = {"$schema": alt.SCHEMA_URL, "title": title[:80], "data": {"values": data}, "mark": {"type": mark, "tooltip": True},
            "encoding": enc, "width": 520, "height": 240}
    return spec, P

# %% [markdown]
# ### 8.3 The zero-error check used for **every** system (ZEC)
# A chart counts as zero-error when: the JSON is a valid Vega-Lite specification (schema validation), it renders
# without error (`vl-convert`, the headless Vega renderer), every encoded field exists in the data, no
# high-cardinality nominal field (> 20 values) is drawn as bars or a pie (visual clipping), and a highly skewed
# quantitative axis (Skew > 2) is not drawn on a linear scale. The last two are the paper's own wording of
# "handles high-cardinality data without visual clipping" and "accurately represents underlying data distributions".

# %%
def zec_check(spec, df):
    reasons = []
    if not isinstance(spec, dict): return False, ["no JSON object"]
    if df is None or len(df) == 0: return False, ["no data"]
    s2 = {k: v for k, v in spec.items() if k != "$schema"}
    try: alt.Chart.from_dict(s2)
    except Exception as e: reasons.append("schema: " + str(e).split("\n")[0][:100])
    try: vlc.vegalite_to_svg(spec)
    except Exception as e: reasons.append("render: " + str(e).split("\n")[0][:100])
    enc = spec.get("encoding", {}) if isinstance(spec.get("encoding"), dict) else {}
    mark = spec.get("mark"); mark = mark.get("type") if isinstance(mark, dict) else mark
    cols = set(df.columns) | {"_label"}
    for ch, e in enc.items():
        if not isinstance(e, dict): continue
        fld = e.get("field")
        if fld is not None and fld not in cols: reasons.append(f"field '{fld}' not in data")
        if fld in df.columns:
            card = df[fld].nunique()
            if e.get("type") in ("nominal", "ordinal") and card > CFG["HIGH_CARD"] and (mark in ("bar", "arc") and ch in ("x", "y", "theta", "color") or ch == "color"):
                reasons.append(f"high-cardinality '{fld}' ({card}) on {mark}/{ch}")
            if e.get("type") == "quantitative" and ch in ("x", "y") and pd.api.types.is_numeric_dtype(df[fld]) and skewness(df[fld]) > CFG["SKEW_LOG"]:
                st = (e.get("scale") or {}).get("type", "linear")
                if st not in ("log", "symlog"): reasons.append(f"skewed '{fld}' on linear scale")
    return len(reasons) == 0, reasons

# %% [markdown]
# ### 8.4 Grounded storytelling
# Statistical anomalies come from z-scores $Z(x_{i,j})=(x_{i,j}-\mu_j)/\sigma_j$ with $|Z|>2$, and period-over-period change from
# $\Delta_{rel}=(x_{t,j}-x_{t-1,j})/x_{t-1,j}\times100\%$, both computed in Python, never by the LLM. The narrator is conditioned
# only on these facts and the retrieved passages, $P(\mathcal{N}\mid\mathcal{P}_{hybrid})=\prod_k P(w_k\mid w_{<k},A_{stat},\Delta_{rel},\mathcal{D}_{unstruct})$, and the story is
# $\mathcal{N}=\mathrm{Concat}(\mathrm{MetricSummary}(A_{stat},\Delta_{rel}),\ \mathrm{CausalExplanation}(\mathcal{D}_{unstruct}))$, followed by proactive follow-up questions.

# %%
def stat_facts(df):
    if df is None or len(df) == 0: return [], [], {}
    P = profile(df); qc = [c for c in df.columns if P[c]["tau"] == "Q"]; lab = next((c for c in df.columns if P[c]["tau"] != "Q"), None)
    d = df.copy()
    if lab is not None and P[lab]["tau"] == "T": d = d.sort_values(lab)
    anomalies, deltas = [], []
    for c in qc[:3]:
        x = pd.to_numeric(d[c], errors="coerce").astype(float)
        if x.notna().sum() >= 3 and x.std(ddof=0) > 0:
            z = (x - x.mean()) / x.std(ddof=0)
            for i in np.where(np.abs(z) > CFG["Z_ANOM"])[0]:
                anomalies.append(dict(column=c, at=str(d[lab].iloc[i]) if lab else int(i), value=float(x.iloc[i]), z=float(z.iloc[i])))
        if lab is not None and P[lab]["tau"] == "T" and x.notna().sum() >= 2:
            x0, x1 = x.iloc[-2], x.iloc[-1]
            if pd.notna(x0) and pd.notna(x1) and x0 != 0:
                deltas.append(dict(column=c, from_=str(d[lab].iloc[-2]), to=str(d[lab].iloc[-1]), delta_rel=float((x1 - x0) / x0 * 100), abs_change=float(x1 - x0)))
    kpis = {}
    if qc:
        x = pd.to_numeric(d[qc[0]], errors="coerce")
        kpis = {f"Total {qc[0]}": float(x.sum()), "Rows": int(len(d))}
        if deltas: kpis["Δ_rel (last period)"] = deltas[0]["delta_rel"]; kpis["Abs. change"] = deltas[0]["abs_change"]
    return anomalies, deltas, kpis

def fmt_facts(anoms, deltas):
    L = [f"- Anomaly: {a['column']} at {a['at']} = {a['value']:,.2f} (z = {a['z']:+.2f})" for a in anoms[:5]]
    L += [f"- Change: {d['column']} went from period {d['from_']} to {d['to']}: Δ_rel = {d['delta_rel']:+.1f}% (absolute {d['abs_change']:+,.2f})" for d in deltas[:3]]
    return "\n".join(L) or "- No statistically significant anomaly (|z| ≤ 2) and no period-over-period change available."

STORY_SYSTEM = "You are a business data storyteller. Use ONLY the facts and passages provided. Do not invent numbers. Be concise (2-3 sentences)."
def stage5_story(x, df, docs):
    anoms, deltas, kpis = stat_facts(df)
    head = df.head(8).to_string(index=False) if df is not None and len(df) else "(no table)"
    metric = chat(STORY_SYSTEM, f"Question: {x['question']}\nResult table (first rows):\n{head}\nVerified statistics:\n{fmt_facts(anoms, deltas)}\n\nWrite the metric summary.", max_new_tokens=110) if df is not None and len(df) else ""
    cause = ""
    if docs:
        pas = "\n".join(f"[{i+1}] {d['text']}" for i, d in enumerate(docs))
        cause = chat(STORY_SYSTEM, f"Question: {x['question']}\nVerified statistics:\n{fmt_facts(anoms, deltas)}\nRetrieved passages:\n{pas}\n\nExplain the likely cause using the passages and recommend one action.", max_new_tokens=120)
    story = (metric + (" " if metric and cause else "") + cause).strip()
    follow = chat("You suggest follow-up analytics questions.", f"Original question: {x['question']}\nFindings: {story}\nGive 3 short follow-up questions, one per line.", max_new_tokens=70)
    follow = [re.sub(r"^\s*[\d\-\.\)\*]+\s*", "", l).strip() for l in follow.split("\n") if len(l.strip()) > 8][:3]
    return dict(story=story, follow_ups=follow, anomalies=anoms, deltas=deltas, kpis=kpis)

# %% [markdown]
# ## 9. The complete five-stage agentic pipeline
# `agentic_dashboard(x)` runs the stages in order and records each stage's output and latency, exactly the
# information that Fig. 3's status cards display.

# %%
def agentic_dashboard(x, verbose=False):
    T = {}; t_all = time.time()
    plan = react_stage1(x["question"], x["db_id"], verbose=verbose); T["Stage 1"] = plan["latency"]
    out = dict(uid=x["uid"], plan=plan, sql=None, res=None, docs=[], spec=None, profile=None, story=None, repair=[])
    if "SQL" in plan["streams"]:
        link = stage2_link(x, plan); T["Stage 2"] = link["latency"]; out["link"] = link
        t = time.time(); st = sub_schema_text(x, link)
        Y0, info = constrained_sql(chat_prompt(SQL_SYSTEM, sql_user_prompt(x, plan, st)), x["db_id"], link["tables"])
        out["sql0"], out["decode_info"] = Y0, info
        docs = retrieve(retrieval_query(plan), x["db_id"]) if "RAG" in plan["streams"] else []
        T["Stage 3"] = time.time() - t
        t = time.time(); Y, res, traj = stage4_repair(x, plan, link, st, Y0); T["Stage 4"] = time.time() - t
        out.update(sql=Y, res=res, repair=traj, docs=docs)
    else:
        t = time.time(); out["docs"] = retrieve(retrieval_query(plan), x["db_id"]); T["Stage 3"] = time.time() - t
    t = time.time()
    df = result_df(out["res"]) if out["res"] is not None else pd.DataFrame()
    if len(df):
        out["spec"], out["profile"] = synthesize_vegalite(df, x["question"])
    out["story"] = stage5_story(x, df, out["docs"]); T["Stage 5"] = time.time() - t
    out["df"] = df; out["stage_latency"] = T; out["latency"] = time.time() - t_all
    return out

demo_out = agentic_dashboard(_demo_x, verbose=True)
print("\nFinal SQL:", demo_out["sql"]); print("Sandbox:", demo_out["res"]["status"] if demo_out["res"] else "n/a", "| repair trajectory:", [(s["status"]) for s in demo_out["repair"]])
print("Story:", demo_out["story"]["story"]); print("Follow-ups:", demo_out["story"]["follow_ups"])
# %% [markdown]
# ## 10. The four baselines from the paper
# All baselines use the **same backbone LLM, the same databases, documents and sandbox**, so differences come from
# the architecture.
#
# 1. **Vanilla single-pass LLM**: the whole schema DDL and the question go into the context window; one unconstrained
#    generation; no graph retrieval, no grammar, no validation. Charts are raw Vega-Lite JSON written by the LLM.
# 2. **RAT-SQL + fine-tuned CodeLlama**: RAT-SQL's relation-aware *schema linking* (n-gram name and value matching between
#    question and schema) feeding a fine-tuned CodeLlama SQL model (`defog/sqlcoder-7b-2`, a CodeLlama-7B fine-tuned for
#    text-to-SQL, loaded in 4-bit). Training RAT-SQL's own encoder needs a multi-hour Spider run with a 2020-era code
#    base, so its linking stage is re-implemented and the decoder is the fine-tuned CodeLlama. Tabular output only,
#    as in the paper's Table 8 (ZEC and QID = N/A).
# 3. **LangChain text-to-SQL agent**: the LangChain SQL-agent recipe (ReAct with `list_tables`, `schema`, `query_checker`,
#    `query`), plus conventional vector RAG and a Python tool for charts. It is re-implemented in plain Python with the same
#    tool set and loop, because LangChain's agent APIs change between releases and would break a notebook meant to run
#    untouched. No graph pruning, no CFG decoding, no PPO repair.
# 4. **RAG-driven NL2SQL**: retrieve documents first, put them with the full schema into the prompt, generate SQL once;
#    no deterministic visual grammar, no closed-loop validation.

# %%
def extract_sql(text):
    m = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, re.S | re.I)
    s = m.group(1) if m else text
    m2 = re.search(r"\b(SELECT|WITH)\b.*", s, re.S | re.I)
    s = m2.group(0) if m2 else s
    return s.split(";")[0].strip()

def extract_json(text):
    i = text.find("{")
    while i != -1:
        depth = 0
        for j in range(i, len(text)):
            depth += text[j] == "{"; depth -= text[j] == "}"
            if depth == 0:
                try: return json.loads(text[i:j + 1])
                except Exception: break
        i = text.find("{", i + 1)
    return None

def llm_chart_spec(question, df):
    cols = ", ".join(f"{c} ({'number' if pd.api.types.is_numeric_dtype(df[c]) else 'text'})" for c in df.columns)
    out = chat("You create Vega-Lite charts. Reply with a single JSON object only.",
               f"Question: {question}\nData columns: {cols}\nRows: {len(df)}\nFirst rows:\n{df.head(5).to_string(index=False)}\n\n"
               "Write a Vega-Lite specification (mark and encoding, no data block) that best visualises this result.", max_new_tokens=220)
    spec = extract_json(out)
    if isinstance(spec, dict):
        spec["data"] = {"values": json.loads(df.head(2000).to_json(orient="records"))}
    return spec

def llm_story_plain(question, df, docs=None):
    head = df.head(8).to_string(index=False) if df is not None and len(df) else "(no rows)"
    ctx = ("\nDocuments:\n" + "\n".join(f"- {d['text']}" for d in docs)) if docs else ""
    return chat("You are a business analyst. Explain the result to an executive in 2-4 sentences.", f"Question: {question}\nResult:\n{head}{ctx}", max_new_tokens=150)

# ---------------- 1. Vanilla single-pass ----------------
def run_vanilla(x, sql_only=False):
    t0 = time.time(); S = SCHEMAS[x["db_id"]]
    ev = f"Evidence: {x['evidence']}\n" if x.get("evidence") else ""
    raw = chat(SQL_SYSTEM, f"Database schema:\n{ddl(S, with_docs=False)}\n\n{ev}Question: {x['question']}\nSQL:", max_new_tokens=CFG["MAX_SQL_TOKENS"])
    sql = extract_sql(raw); res = sandbox_execute(sql, x["db_id"]); rec = dict(uid=x["uid"], sql=sql, res=res, docs=[])
    if not sql_only:
        df = result_df(res); rec["df"] = df
        rec["spec"] = llm_chart_spec(x["question"], df) if len(df) else None
        rec["story"] = llm_story_plain(x["question"], df)
    rec["latency"] = time.time() - t0; return rec

# ---------------- 2. RAT-SQL schema linking + fine-tuned CodeLlama ----------------
def _name_tokens(n): return [w for w in re.split(r"[_\s\(\)\-/]+|(?<=[a-z])(?=[A-Z])", n.lower()) if w]
def ratsql_link(Q, db_id):
    S = SCHEMAS[db_id]; ql = Q.lower(); qtok = re.findall(r"[a-z0-9]+", ql)
    grams = {" ".join(qtok[i:i + n]) for n in (1, 2, 3) for i in range(len(qtok) - n + 1)}
    linked = set()
    for t, cols in S["tables"].items():
        if " ".join(_name_tokens(t)) in grams or t.lower() in grams: linked.add(t)
        for c in cols:
            nt = " ".join(_name_tokens(c["name"]))
            if nt in grams or (len(nt) > 3 and nt in ql): linked.add(t)
    for (t, c), vals in S["values"].items():
        if any(len(v) > 3 and v.lower() in ql for v in vals): linked.add(t)
    if not linked: linked = set(S["tables"])
    for (a, b, c2, d) in S["fks"]:
        if a in linked or c2 in linked: linked |= {a, c2}
    return sorted(linked)

RATSQL = None
def load_ratsql():
    global RATSQL
    if RATSQL is None and CFG["RATSQL_LLM"] and DEVICE == "cuda":
        try:
            RATSQL = load_causal_lm(CFG["RATSQL_LLM"], four_bit=True); print("Loaded", CFG["RATSQL_LLM"], "(4-bit)")
        except Exception as e:
            print("Could not load the fine-tuned CodeLlama (", type(e).__name__, e, ") → this baseline falls back to the backbone LLM."); RATSQL = False
    return RATSQL
def run_ratsql(x, sql_only=True):
    t0 = time.time(); tabs = ratsql_link(x["question"], x["db_id"]); S = SCHEMAS[x["db_id"]]
    ev = f"\n-- External knowledge: {x['evidence']}" if x.get("evidence") else ""
    m = load_ratsql()
    if m:
        tok, mod = m
        prompt = (f"### Task\nGenerate a SQL query to answer [QUESTION]{x['question']}[/QUESTION]\n\n### Database Schema\n"
                  f"The query will run on a database with the following schema:\n{ddl(S, tables=tabs, with_docs=False)}{ev}\n\n"
                  f"### Answer\nGiven the database schema, here is the SQL query that [QUESTION]{x['question']}[/QUESTION]\n[SQL]\n")
        enc = tok(prompt, return_tensors="pt").to(mod.device)
        with torch.no_grad():
            out = mod.generate(**enc, max_new_tokens=CFG["MAX_SQL_TOKENS"], do_sample=False, pad_token_id=tok.eos_token_id, eos_token_id=tok.eos_token_id)
        raw = tok.decode(out[0, enc.input_ids.shape[1]:], skip_special_tokens=True).split("[/SQL]")[0]
    else:
        raw = chat(SQL_SYSTEM, f"Database schema:\n{ddl(S, tables=tabs, with_docs=False)}{ev}\n\nQuestion: {x['question']}\nSQL:", max_new_tokens=CFG["MAX_SQL_TOKENS"])
    sql = extract_sql(raw); res = sandbox_execute(sql, x["db_id"])
    return dict(uid=x["uid"], sql=sql, res=res, docs=[], spec=None, story=None, df=result_df(res), latency=time.time() - t0, tabular_only=True)

# ---------------- 3. LangChain-style SQL agent ----------------
LC_PREFIX = """You are an agent designed to interact with a SQLite database and a document store.
Given an input question, create a syntactically correct SQLite query to run, then look at the results and return the answer.
Never query for all columns from a table; only ask for the relevant columns. You MUST double check your query before executing it.
If you get an error while executing a query, rewrite the query and try again. Use vector_search for qualitative 'why' context.
Tools:
sql_db_list_tables: input is empty, output is a comma-separated list of tables.
sql_db_schema: input is a comma-separated list of tables, output is the schema and sample rows for those tables.
sql_db_query_checker: input is a SQL query; use this to double check your query before running it.
sql_db_query: input is a SQL query, output is the result or an error message.
vector_search: input is a search phrase, output is the most relevant document passages.
Use this format:
Thought: what to do next
Action: one of [sql_db_list_tables, sql_db_schema, sql_db_query_checker, sql_db_query, vector_search]
Action Input: the input to the action
Observation: the result of the action
... (repeat)
Thought: I now know the final answer
Final Answer: the final answer to the original question"""
def _lc_schema(db_id, arg):
    S = SCHEMAS[db_id]; tabs = [t.strip(" `'\"") for t in arg.split(",") if t.strip(" `'\"") in S["tables"]] or list(S["tables"])[:3]
    out = ddl(S, tables=tabs, with_docs=False)
    con = sqlite3.connect(f"file:{db_path(db_id)}?mode=ro", uri=True)
    for t in tabs:
        try: out += f"\n/* 3 rows from {t}:\n" + pd.read_sql(f'SELECT * FROM "{t}" LIMIT 3', con).to_string(index=False)[:600] + "\n*/"
        except Exception: pass
    con.close(); return out[:3500]
def run_langchain(x, sql_only=False, max_iter=6):
    t0 = time.time(); db = x["db_id"]; ev = f"\nHint: {x['evidence']}" if x.get("evidence") else ""
    scratch = f"Question: {x['question']}{ev}\n"; last_ok, last_sql, docs, final = None, None, [], ""
    for it in range(max_iter):
        out = chat(LC_PREFIX, scratch + "Thought:", max_new_tokens=120, stop=["Observation:"])
        if "Final Answer:" in out:
            final = out.split("Final Answer:", 1)[1].strip(); break
        a = re.search(r"Action\s*:\s*([\w_]+)", out); ai = re.search(r"Action Input\s*:\s*(.*)", out, re.S)
        act = a.group(1).strip() if a else ""; arg = ai.group(1).strip().strip("`").strip() if ai else ""
        if act == "sql_db_list_tables": obs = ", ".join(SCHEMAS[db]["tables"])
        elif act == "sql_db_schema": obs = _lc_schema(db, arg)
        elif act == "sql_db_query_checker":
            obs = extract_sql(chat("Double check the SQLite query for common mistakes and return only the corrected query.", arg, max_new_tokens=CFG["MAX_SQL_TOKENS"]))
        elif act == "sql_db_query":
            q = extract_sql(arg); r = sandbox_execute(q, db); last_sql = q
            if r["ok"]:
                last_ok = r; obs = str(r["rows"][:10])[:800]
            else: obs = f"Error: {r['error']}"
        elif act == "vector_search": docs = retrieve(arg or x["question"], db); obs = "\n".join(d["text"] for d in docs)
        else: obs = "Invalid action; choose one of the listed tools."
        scratch += f"Thought:{out.split('Thought:')[-1] if 'Thought:' in out else out}\nObservation: {obs}\n"
    res = last_ok if last_ok is not None else (sandbox_execute(last_sql, db) if last_sql else None)
    rec = dict(uid=x["uid"], sql=last_sql, res=res, docs=docs)
    if not sql_only:
        df = result_df(res) if res else pd.DataFrame(); rec["df"] = df; rec["spec"] = None
        if len(df):
            code = chat("You write Python Altair code. A pandas DataFrame `df` and the module `alt` already exist. Assign the chart to a variable named chart. Output only code.",
                        f"Question: {x['question']}\nColumns: {list(df.columns)}\nFirst rows:\n{df.head(5).to_string(index=False)}", max_new_tokens=200)
            code = re.sub(r"```(?:python)?", "", code).replace("```", "")
            code = "\n".join(l for l in code.split("\n") if not l.strip().startswith(("import", "from")))
            ns = {"alt": alt, "pd": pd, "df": df.copy(), "__builtins__": {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k) for k in ("len", "range", "min", "max", "list", "dict", "str", "float", "int", "sorted", "round")}}
            try:
                exec(code, ns); rec["spec"] = ns["chart"].to_dict() if "chart" in ns else None
            except Exception as e:
                rec["spec"] = None; rec["chart_error"] = f"{type(e).__name__}: {e}"
        rec["story"] = final or llm_story_plain(x["question"], df, docs)
    rec["latency"] = time.time() - t0; return rec

# ---------------- 4. RAG-driven NL2SQL ----------------
def run_ragnl2sql(x, sql_only=False):
    t0 = time.time(); S = SCHEMAS[x["db_id"]]; docs = retrieve(x["question"], x["db_id"])
    ev = f"Evidence: {x['evidence']}\n" if x.get("evidence") else ""
    ctx = "\n".join(f"- {d['text']}" for d in docs)
    raw = chat(SQL_SYSTEM, f"Retrieved context:\n{ctx}\n\nDatabase schema:\n{ddl(S, with_docs=False)}\n\n{ev}Question: {x['question']}\nSQL:", max_new_tokens=CFG["MAX_SQL_TOKENS"])
    sql = extract_sql(raw); res = sandbox_execute(sql, x["db_id"]); rec = dict(uid=x["uid"], sql=sql, res=res, docs=docs)
    if not sql_only:
        df = result_df(res); rec["df"] = df
        rec["spec"] = llm_chart_spec(x["question"], df) if len(df) else None
        rec["story"] = llm_story_plain(x["question"], df, docs)
    rec["latency"] = time.time() - t0; return rec

# ---------------- 5. The proposed framework ----------------
def run_proposed(x, sql_only=False):
    if sql_only:   # BIRD: Stages 1-4 only (EX needs the validated SQL; charts/stories are scored on the enterprise set)
        t0 = time.time(); plan = react_stage1(x["question"], x["db_id"])
        if "SQL" not in plan["streams"]: plan["streams"] = ["SQL"] + plan["streams"]
        link = stage2_link(x, plan); st = sub_schema_text(x, link)
        Y0, info = constrained_sql(chat_prompt(SQL_SYSTEM, sql_user_prompt(x, plan, st)), x["db_id"], link["tables"])
        Y, res, traj = stage4_repair(x, plan, link, st, Y0)
        return dict(uid=x["uid"], sql=Y, sql0=Y0, res=res, repair=traj, ast_ok=ast_ok(Y0), plan_streams=plan["streams"], latency=time.time() - t0, docs=[])
    o = agentic_dashboard(x)
    return dict(uid=x["uid"], sql=o["sql"], sql0=o.get("sql0"), res=o["res"], repair=o["repair"], ast_ok=ast_ok(o["sql0"]) if o.get("sql0") else None,
                df=o["df"], spec=o["spec"], story=o["story"]["story"], story_obj=o["story"], docs=o["docs"], plan_streams=o["plan"]["streams"],
                stage_latency=o["stage_latency"], latency=o["latency"], full=o)
SYSTEMS = {"Vanilla Single-Pass LLM": run_vanilla, "RAT-SQL + CodeLlama": run_ratsql, "LangChain Text-to-SQL Agent": run_langchain,
           "RAG-Driven NL2SQL Framework": run_ragnl2sql, "Proposed Agentic AI Framework": run_proposed}
# %% [markdown]
# ## 11. Experimental evaluation
# ### 11.1 Evaluation sets
# * **BIRD test sample** (`N_BIRD_EVAL` questions, stratified over the 11 databases): Execution Accuracy.
# * **Enterprise-Hybrid test sample** (`N_ENT_EVAL` prompts, stratified over SQL / RAG / Hybrid, always containing
#   the Fig. 3 walkthrough question): the full dashboard (EX on prompts that have gold SQL, ZEC, QID, latency).
#
# Every system answers the same questions. On BIRD the systems run their SQL path only (EX is the only BIRD
# metric), so the reported **end-to-end latency** comes from the enterprise prompts, where all stages run.

# %%
def stratified(items, n, key, seed=SEED):
    r = random.Random(seed); groups = defaultdict(list)
    for x in items: groups[key(x)].append(x)
    for g in groups.values(): r.shuffle(g)
    out, ks = [], sorted(groups)
    while len(out) < min(n, len(items)):
        for k in ks:
            if groups[k] and len(out) < n: out.append(groups[k].pop())
    return out
BIRD_EVAL = stratified(BIRD_TEST, CFG["N_BIRD_EVAL"], lambda x: x["db_id"])
_demo_item = next(x for x in ENT_TEST if x["question"] == DEMO_Q)
ENT_EVAL = [_demo_item] + stratified([x for x in ENT_TEST if x is not _demo_item], CFG["N_ENT_EVAL"] - 1, lambda x: x["intent"])
for x in BIRD_EVAL + ENT_EVAL:
    if x.get("SQL"): gold_result(x)
print(f"BIRD eval: {len(BIRD_EVAL)} questions | Enterprise eval: {len(ENT_EVAL)} prompts {dict(Counter(x['intent'] for x in ENT_EVAL))}")
print("Gold queries that themselves fail to execute (excluded from EX):", sum(not gold_result(x)["ok"] for x in BIRD_EVAL + ENT_EVAL if x.get("SQL")))

# %% [markdown]
# ### 11.2 Run every system
# Progress is printed per system. On a T4 with the default `quick` scale this cell is the long one (≈ 1 h).

# %%
RESULTS = {name: {"BIRD": [], "ENT": []} for name in SYSTEMS}
def safe_run(fn, x, **kw):
    try: rec = fn(x, **kw)
    except Exception as e:
        rec = dict(uid=x["uid"], sql=None, res=None, df=pd.DataFrame(), spec=None, story=None, docs=[], latency=float("nan"), error=f"{type(e).__name__}: {e}")
    # score EX now, then keep only a trimmed copy of the result (some BIRD queries return 10^5 rows)
    rec["ex"] = exec_match(rec.get("res"), x) if (x.get("SQL") and gold_result(x)["ok"]) else None
    if rec.get("res") and rec["res"].get("rows") and len(rec["res"]["rows"]) > 2000:
        rec["res"] = dict(rec["res"], rows=rec["res"]["rows"][:2000], n_rows_total=len(rec["res"]["rows"]))
    if isinstance(rec.get("df"), pd.DataFrame) and len(rec["df"]) > 5000: rec["df"] = rec["df"].head(5000)
    if rec.get("full"): rec["full"]["df"] = rec["full"]["df"].head(5000)
    return rec
for name, fn in SYSTEMS.items():
    t0 = time.time()
    for x in BIRD_EVAL: RESULTS[name]["BIRD"].append(safe_run(fn, x, sql_only=True))
    tb = time.time() - t0
    for x in ENT_EVAL:
        RESULTS[name]["ENT"].append(safe_run(fn, x, sql_only=(name == "RAT-SQL + CodeLlama")))
    errs = sum("error" in r for r in RESULTS[name]["BIRD"] + RESULTS[name]["ENT"]); gc.collect()
    print(f"{name:<32} BIRD {tb/60:5.1f} min | Enterprise {(time.time()-t0-tb)/60:5.1f} min | pipeline exceptions: {errs}")
    if name == "RAT-SQL + CodeLlama" and RATSQL:
        del RATSQL; RATSQL = None; gc.collect(); torch.cuda.empty_cache() if DEVICE == "cuda" else None
_ex = [r for n in RESULTS for r in RESULTS[n]["BIRD"] + RESULTS[n]["ENT"] if "error" in r]
if _ex: print("Example exception:", _ex[0]["error"][:200])

# %% [markdown]
# ### 11.3 Execution Accuracy (EX) and Zero-Error Chart production (ZEC)
# $EX=\frac{N_{correct\_payloads}}{N_{total\_queries}}\times100\%$, using BIRD's official set-equality of result rows.
# $ZEC=\frac{N_{valid\_renders}}{N_{total\_visualizations}}\times100\%$ over every chart a system attempted (§8.3 check).

# %%
def ex_rate(recs, items):
    by = {r["uid"]: r for r in recs}; ok = [bool(by[x["uid"]]["ex"]) for x in items if x.get("SQL") and gold_result(x)["ok"]]
    return 100 * float(np.mean(ok)) if ok else float("nan")
def zec_rate(recs):
    att = [r for r in recs if isinstance(r.get("df"), pd.DataFrame) and len(r["df"]) > 0]
    if not att or all(r.get("tabular_only") for r in recs): return float("nan"), 0, []
    checks = [zec_check(r.get("spec"), r["df"]) for r in att]
    return 100 * float(np.mean([c[0] for c in checks])), len(att), [c[1] for c in checks if not c[0]]
METRICS = {}
for name in SYSTEMS:
    z, natt, fails = zec_rate(RESULTS[name]["ENT"])
    METRICS[name] = dict(EX_BIRD=ex_rate(RESULTS[name]["BIRD"], BIRD_EVAL), EX_ENT=ex_rate(RESULTS[name]["ENT"], ENT_EVAL), ZEC=z, ZEC_attempts=natt,
                         ZEC_fail_reasons=Counter(re.sub(r"'.*?'|\(.*?\)|\d+", "", f).strip() for fl in fails for f in fl[:1]).most_common(3),
                         latency=float(np.nanmean([r["latency"] for r in RESULTS[name]["ENT"]])))
pd.DataFrame(METRICS).T[["EX_BIRD", "EX_ENT", "ZEC", "ZEC_attempts", "ZEC_fail_reasons", "latency"]]

# %% [markdown]
# ### 11.4 Qualitative Insight Delivery (QID): LLM-as-a-Judge on a 1–5 scale
# The judge is a **different, larger instruction model** than the generator (`CFG["JUDGE_LLM"]`). For each enterprise
# prompt it receives the question, the system's narrative and the **ground truth**: the planted anomaly (entity, month,
# root cause) for hybrid prompts, the absence of an anomaly for control prompts, the gold result rows for SQL prompts and
# the gold passages for RAG prompts. It scores explanatory completeness, contextual relevance and factual grounding.
# A deterministic keyword check (does the narrative name the true cause and entity?) is reported next to it. A CSV for
# blind human grading (the paper's other QID branch) is written to the work folder.

# %%
JTOK, JUDGE = (TOK, LLM) if SMOKE else load_causal_lm(CFG["JUDGE_LLM"])   # (self-test mode reuses the backbone to save RAM)
JUDGE_SYS = ("You are a strict senior data analyst grading an AI dashboard's narrative. Score 1-5: 5 = complete, relevant and fully "
             "consistent with the ground truth including the correct cause; 3 = partially correct or missing the cause; 1 = wrong, "
             "hallucinated or empty. Reply with the score digit first.")
def ground_truth_text(x):
    if x["kind"] == "hybrid_root": f = x["facts"]; return f"A real anomaly: {f['entity']} dropped in {MONTH_NAME[f['month']]}. True root cause: {f['cause']}."
    if x["kind"] == "hybrid_control": return f"No significant anomaly occurred for {x['facts']['entity']} in that month; any dramatic causal story is wrong."
    if x["intent"] == "SQL": g = gold_result(x); return "Correct result rows (first 6): " + str(g["rows"][:6] if g["ok"] else "unavailable")
    gd = [d["text"] for d in ENT_DOCS[x["db_id"]] if d["doc_id"] in set(x["gold_docs"])][:3]
    return "Relevant documents say: " + " | ".join(gd) if gd else "No document covers this topic."
@torch.no_grad()
def judge_score(x, story):
    if not story or not str(story).strip(): return 1.0
    out = chat(JUDGE_SYS, f"Question: {x['question']}\nGround truth: {ground_truth_text(x)}\nNarrative to grade: {str(story)[:1200]}\nScore (1-5):",
               max_new_tokens=6, model=JUDGE, tok=JTOK)
    m = re.search(r"[1-5]", out); return float(m.group(0)) if m else 1.0
def keyword_grounding(x, story):
    s = str(story or "").lower()
    if x["kind"] == "hybrid_root": return float(any(k.lower() in s for k in x["facts"]["kw"]) and x["facts"]["entity"].lower() in s)
    if x["kind"] == "hybrid_control": return float(not any(w in s for w in ("root cause", "defect", "outage", "strike", "breakdown", "misconfiguration")))
    if x["intent"] == "RAG":
        gd = [d["text"].lower() for d in ENT_DOCS[x["db_id"]] if d["doc_id"] in set(x["gold_docs"])]
        return float(any(w in s for t in gd[:3] for w in re.findall(r"[a-z]{6,}", t)[:6])) if gd else float("nan")
    g = gold_result(x); nums = [v for r in (g["rows"][:5] if g["ok"] else []) for v in r if isinstance(v, (int, float))]
    return float(any(f"{v:,.0f}" in s or f"{v:.0f}" in s or f"{v:.2f}" in s for v in nums)) if nums else float("nan")

human_rows = []
for name in SYSTEMS:
    recs = {r["uid"]: r for r in RESULTS[name]["ENT"]}
    if all(r.get("tabular_only") for r in recs.values()):
        METRICS[name].update(QID=float("nan"), QID_keyword=float("nan")); continue
    js, ks = [], []
    for x in ENT_EVAL:
        st = recs[x["uid"]].get("story"); js.append(judge_score(x, st)); ks.append(keyword_grounding(x, st))
        human_rows.append(dict(system_blind_id=f"S{list(SYSTEMS).index(name)}", uid=x["uid"], question=x["question"], narrative=st, ground_truth=ground_truth_text(x), score_1_to_5=""))
    METRICS[name].update(QID=float(np.mean(js)), QID_keyword=100 * float(np.nanmean(ks)))
    print(f"{name:<32} QID (LLM judge) = {np.mean(js):.2f} / 5 | keyword grounding = {100*np.nanmean(ks):.1f}%")
pd.DataFrame(human_rows).sample(frac=1, random_state=SEED).to_csv(WORK / "qid_human_grading_blind.csv", index=False)
print("Blind human-grading sheet written to", WORK / "qid_human_grading_blind.csv")
del JUDGE; gc.collect()
if DEVICE == "cuda": torch.cuda.empty_cache()
# %% [markdown]
# ## 12. Results: the tables and figures of the article
# ### Table 8: Comparative results (measured in this run)
# Every column is computed above from the actual outputs. Enterprise EX counts only the prompts that have an executable gold query.

# %%
def _f(v, suf="%", nd=1): return "N/A (Tabular only)" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{nd}f}{suf}"
def _zec(n):
    if n == "RAT-SQL + CodeLlama": return "N/A (Tabular only)"
    if METRICS[n]["ZEC_attempts"] == 0: return "— (no non-empty result to chart)"
    return f"{METRICS[n]['ZEC']:.1f}% (of {METRICS[n]['ZEC_attempts']} charts)"
T8 = pd.DataFrame([{"Architecture / Model": n,
                    "EX: BIRD (this run)": _f(METRICS[n]["EX_BIRD"]), "EX: Enterprise (this run)": _f(METRICS[n]["EX_ENT"]),
                    "ZEC (this run)": _zec(n), "QID (this run, LLM judge)": _f(METRICS[n].get("QID"), " / 5.0", 2),
                    "Latency (this run)": _f(METRICS[n]["latency"], "s", 1)} for n in SYSTEMS])
print(f"Table 8. Comparative results & analysis | backbone = {CFG['LLM']} | BIRD n = {len(BIRD_EVAL)}, Enterprise n = {len(ENT_EVAL)}")
T8

# %% [markdown]
# ### Figure 4: Graphical results, (a) accuracy, (b) zero-error chart production, (c) QID
# All bars are this run's measurements.

# %%
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300})
EDGE, RED = "#334155", "#b91c1c"
def box(ax, x, y, w, h, title, body="", fc="#eef2f7", tsize=9, bsize=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=EDGE, lw=0.8))
    if body:
        ax.text(x + w/2, y + h - 0.10, title, ha="center", va="top", fontsize=tsize, weight="bold")
        ax.text(x + w/2, y + h - 0.34, body, ha="center", va="top", fontsize=bsize, linespacing=1.35)
    else:
        ax.text(x + w/2, y + h/2, title, ha="center", va="center", fontsize=tsize, weight="bold")
def arrow(ax, p, q, color=EDGE, lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color=color, lw=lw, shrinkA=0, shrinkB=0))
def path_arrow(ax, pts, color=RED, lw=1.0):
    xs, ys = zip(*pts); ax.plot(xs, ys, color=color, lw=lw); arrow(ax, pts[-2], pts[-1], color=color, lw=lw)
def canvas(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); return fig, ax
def layer(ax, x, y, w, h, title, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#64748b", lw=0.8, ls=(0, (4, 2))))
    ax.text(x + 0.12, y + h - 0.10, title, ha="left", va="top", fontsize=8, weight="bold", color="#334155")

def draw_p3_fig1(path="fig1_framework.png"):
    W, H = 6.3, 7.0
    fig, ax = canvas(W, H)
    C = {"in": "#fdf3c4", "s1": "#dbeafe", "s2": "#e0e7ff", "s3": "#dcfce7", "s4": "#fee2e2", "s5": "#f3e8ff", "out": "#fdf3c4"}
    L, LW, R, RW, h = 0.42, 2.10, 2.85, 3.38, 0.80
    rows = [
     ("in",  "User natural-language query Q", "", "Example: “Why did revenue in the South\nregion drop last month?”"),
     ("s1",  "Stage 1  Intent & Preprocessing", "ReAct state machine", "Thought / action / observation loop (Tₘₐₓ = 5)\nplan J_plan = {D, p_route, entities, constraints}\np_route over SQL, RAG and hybrid retrieval"),
     ("s2",  "Stage 2  Schema Traversal", "H-RGCN + Steiner tree", "node scores S(v, Q) on the knowledge graph\nselected nodes with S(v, Q) ≥ τ_node\nconnected sub-schema G_sub (no cartesian joins)"),
     ("s3",  "Stage 3  Hybrid Retrieval", "grammar-masked SQL + vector RAG", "Y_SQL decoded under the grammar mask z′ = z + M\ntop-K passages D_unstruct (FAISS HNSW, cosine)\npayload P_hybrid = ⟨D_struct, D_unstruct⟩"),
     ("s4",  "Stage 4  Sandboxed Execution", "read-only sandbox + PPO repair", "reward R ∈ {+1, −0.2, −0.5, −1}\nerror message E_t returned to the repair policy\nrepeat until R = +1 or the loop limit"),
     ("s5",  "Stage 5  Visualization & Story", "profiling + Vega-Lite synthesis", "column profile ⟨type, cardinality, skew, time⟩\nmark f_mark, log scale when skew > 2\nz-scores and Δ_rel ground the narrative"),
     ("out", "Dashboard output", "", "chart, grounded data story and\nproactive follow-up questions"),
    ]
    top = H - 0.15; gap = (H - 0.3 - len(rows) * h) / (len(rows) - 1); ys = []
    for i, (k, t, sub, detail) in enumerate(rows):
        y = top - h - i * (h + gap); ys.append(y)
        box(ax, L, y, LW, h, t, sub, fc=C[k], tsize=8.5, bsize=8)
        ax.add_patch(FancyBboxPatch((R, y), RW, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc="white", ec=EDGE, lw=0.6, ls=(0, (3, 2))))
        ax.text(R + 0.10, y + h/2, detail, ha="left", va="center", fontsize=7.5, linespacing=1.4)
        arrow(ax, (L + LW + 0.04, y + h/2), (R - 0.04, y + h/2), color="#94a3b8", lw=0.8)
        if i: arrow(ax, (L + LW/2, ys[i-1] - 0.02), (L + LW/2, y + h + 0.02))
    xl = L - 0.20
    path_arrow(ax, [(L - 0.02, ys[4] + h/2), (xl, ys[4] + h/2), (xl, ys[3] + h/2), (L - 0.03, ys[3] + h/2)])
    ax.text(xl - 0.05, (ys[3] + ys[4]) / 2 + h/2, "repair", rotation=90, ha="right", va="center", fontsize=7, color=RED)
    fig.savefig(path); return fig

def draw_p3_fig4(M, path="fig4_results.png"):
    """M[system] = dict(EX_BIRD=%, EX_ENT=%, ZEC=% or nan, QID=score or nan), in the order of the five systems"""
    import numpy as np
    from matplotlib.patches import Patch
    names = list(M); short = ["Vanilla\nLLM", "RAT-SQL +\nCodeLlama", "LangChain\nAgent", "RAG-Driven\nNL2SQL", "Proposed\nAgentic"]
    cols = ["#94a3b8", "#a78bfa", "#f59e0b", "#38bdf8", "#16a34a"]
    g = lambda k: [M[n].get(k, float("nan")) for n in names]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)); x = np.arange(5); w = 0.38
    for off, vals, hatch in ((-w/2, g("EX_BIRD"), None), (w/2, g("EX_ENT"), "///")):
        bars = ax[0].bar(x + off, np.nan_to_num(vals), w, color=cols, edgecolor="k", lw=.6, hatch=hatch)
        for b, v in zip(bars, vals): ax[0].text(b.get_x() + b.get_width()/2, (0 if np.isnan(v) else v) + 1, f"{v:.1f}", ha="center", fontsize=8)
    ax[0].set_ylim(0, 50); ax[0].set_ylabel("Execution accuracy (%)"); ax[0].set_title("(a) Execution Accuracy")
    ax[0].legend(handles=[Patch(fc="white", ec="k", label="BIRD dev"), Patch(fc="white", ec="k", hatch="///", label="Enterprise-Hybrid")], fontsize=8, loc="upper left", frameon=False)
    for a, key, yl, lim, fmt in ((ax[1], "ZEC", "Zero-error charts (%)", 112, "{:.1f}"), (ax[2], "QID", "Judge score (1–5)", 5.3, "{:.2f}")):
        for i, v in enumerate(g(key)):
            if np.isnan(v): a.text(i, lim * 0.02, "N/A", ha="center", fontsize=8)
            else: a.bar(i, v, 0.62, color=cols[i], edgecolor="k", lw=.6); a.text(i, v + lim * 0.015, fmt.format(v), ha="center", fontsize=8)
        a.set_ylim(0, lim); a.set_ylabel(yl)
    ax[1].set_title("(b) Zero-Error Chart Production"); ax[2].set_title("(c) Qualitative Insight Delivery")
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(short, fontsize=8); a.grid(axis="y", alpha=.3); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path); return fig

M = {n: dict(EX_BIRD=METRICS[n]["EX_BIRD"], EX_ENT=METRICS[n]["EX_ENT"],
             ZEC=(float("nan") if METRICS[n]["ZEC_attempts"] == 0 else METRICS[n]["ZEC"]), QID=METRICS[n].get("QID", float("nan"))) for n in SYSTEMS}
draw_p3_fig4(M, str(WORK / "fig4_results.png")); plt.show()

# %% [markdown]
# ### Stage-level diagnostics for the proposed framework
# Numbers that show *why* the pipeline behaves as it does: whether the CFG decoder's first query parses into an AST, how
# Stage-4 repair moved queries between reward tiers, how Stage 1 routed and terminated.

# %%
prop_all = RESULTS["Proposed Agentic AI Framework"]["BIRD"] + RESULTS["Proposed Agentic AI Framework"]["ENT"]
first_status = Counter(r["repair"][0]["status"] for r in prop_all if r.get("repair"))
final_status = Counter(r["res"]["status"] for r in prop_all if r.get("res"))
repaired = sum(1 for r in prop_all if r.get("repair") and r["repair"][0]["reward"] < 1 and r["repair"][-1]["reward"] >= 1)
needing = sum(1 for r in prop_all if r.get("repair") and r["repair"][0]["reward"] < 1)
parse_rate = lambda recs: 100 * np.mean([ast_ok(r["sql"]) for r in recs if r.get("sql")]) if any(r.get("sql") for r in recs) else float("nan")
diag = {"AST-valid first query (CFG decoder)": f"{100*np.mean([r['ast_ok'] for r in prop_all if r.get('ast_ok') is not None]):.1f}%",
        "AST-valid SQL, Vanilla LLM (for contrast)": f"{parse_rate(RESULTS['Vanilla Single-Pass LLM']['BIRD']):.1f}%",
        "Sandbox status before repair": dict(first_status), "Sandbox status after repair": dict(final_status),
        "Queries repaired to R=+1 / queries needing repair": f"{repaired} / {needing}",
        "Routing (enterprise eval)": dict(Counter("+".join(r.get("plan_streams", [])) for r in RESULTS["Proposed Agentic AI Framework"]["ENT"])),
        "ReAct termination reasons": dict(Counter(r["full"]["plan"]["terminated_by"] for r in RESULTS["Proposed Agentic AI Framework"]["ENT"] if r.get("full"))),
        "Mean ReAct loops": f"{np.mean([r['full']['plan']['n_loops'] for r in RESULTS['Proposed Agentic AI Framework']['ENT'] if r.get('full')]):.2f}",
        "Mean stage latency (s)": {k: round(float(np.mean([r['stage_latency'].get(k, 0) for r in RESULTS['Proposed Agentic AI Framework']['ENT'] if r.get('stage_latency')])), 2) for k in ['Stage 1', 'Stage 2', 'Stage 3', 'Stage 4', 'Stage 5']}}
pd.Series(diag, name="value").to_frame()

# %% [markdown]
# ### Figure 3: Output interface of the proposed framework (the walkthrough question)
# Top to bottom: the natural-language query, the five stage status cards, KPI tiles, the adaptive Vega-Lite chart with
# the grounded story, and the proactive follow-ups. A static figure is drawn first, then the interactive HTML version.

# %%
import io
from PIL import Image
demo_rec = next(r for r in RESULTS["Proposed Agentic AI Framework"]["ENT"] if r["uid"] == _demo_item["uid"])
D = demo_rec.get("full") or demo_out
fig = plt.figure(figsize=(15, 11)); fig.patch.set_facecolor("#f8fafc")
ax0 = fig.add_axes([0.03, 0.91, 0.94, 0.06]); ax0.axis("off")
ax0.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01", fc="white", ec="#cbd5e1", transform=ax0.transAxes))
ax0.text(0.01, 0.5, "Query:  " + _demo_item["question"], va="center", fontsize=13, transform=ax0.transAxes)
stage_txt = [("Stage 1 · ReAct", f"route: {'+'.join(D['plan']['streams'])}\nloops: {D['plan']['n_loops']} ({D['plan']['terminated_by'].split(' ')[0]})"),
             ("Stage 2 · H-RGCN", f"G_sub: {', '.join(D.get('link', {}).get('tables', [])) or '—'}\njoins: {len(D.get('link', {}).get('join_fks', []))}"),
             ("Stage 3 · CFG + RAG", f"AST valid: {ast_ok(D.get('sql0') or '')}\npassages: {len(D['docs'])}"),
             ("Stage 4 · PPO sandbox", f"repairs: {max(0, len(D['repair']) - 1)}\n{' → '.join(s['status'].split('_')[0] for s in D['repair'][-3:]) or '—'}"),
             ("Stage 5 · Vega-Lite", f"mark: {(D['spec'] or {}).get('mark', {}).get('type', '—') if D['spec'] else '—'}\nanomalies: {len(D['story']['anomalies'])}")]
for i, (h, b) in enumerate(stage_txt):
    a = fig.add_axes([0.03 + i * 0.19, 0.79, 0.175, 0.1]); a.axis("off")
    ok = not (i == 3 and D["res"] is not None and D["res"]["reward"] < 1)
    a.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02", fc="#dcfce7" if ok else "#fef9c3", ec="#16a34a" if ok else "#ca8a04", transform=a.transAxes))
    a.text(0.05, 0.75, h + f"  ({D['stage_latency'].get('Stage ' + str(i + 1), 0):.1f}s)", fontsize=9.5, weight="bold", transform=a.transAxes)
    a.text(0.05, 0.12, b[:90], fontsize=8.3, transform=a.transAxes, va="bottom")
kp = D["story"]["kpis"] or {"Rows": len(D["df"])}
for i, (k, v) in enumerate(list(kp.items())[:4]):
    a = fig.add_axes([0.03 + i * 0.2375, 0.69, 0.22, 0.08]); a.axis("off")
    a.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02", fc="white", ec="#94a3b8", transform=a.transAxes))
    a.text(0.05, 0.62, k, fontsize=9, color="#475569", transform=a.transAxes)
    a.text(0.05, 0.15, (f"{v:+.1f}%" if "Δ" in k else f"{v:,.0f}") if isinstance(v, (int, float)) else str(v), fontsize=15, weight="bold", transform=a.transAxes)
ax_c = fig.add_axes([0.03, 0.26, 0.55, 0.41]); ax_c.axis("off")
if D["spec"]:
    try:
        ax_c.imshow(Image.open(io.BytesIO(vlc.vegalite_to_png(D["spec"], scale=2))))
    except Exception as e: ax_c.text(0.1, 0.5, f"render error: {e}", fontsize=9)
else: ax_c.text(0.1, 0.5, "(no structured payload for this query)", fontsize=10)
ax_s = fig.add_axes([0.6, 0.26, 0.37, 0.41]); ax_s.axis("off")
ax_s.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.02", fc="white", ec="#94a3b8", transform=ax_s.transAxes))
import textwrap
ax_s.text(0.04, 0.95, "Data story (grounded)", weight="bold", fontsize=10.5, va="top", transform=ax_s.transAxes)
ax_s.text(0.04, 0.86, textwrap.fill(D["story"]["story"] or "—", 62), fontsize=8.6, va="top", transform=ax_s.transAxes)
ax_f = fig.add_axes([0.03, 0.05, 0.94, 0.18]); ax_f.axis("off")
ax_f.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0.01", fc="#eef2ff", ec="#6366f1", transform=ax_f.transAxes))
ax_f.text(0.01, 0.85, "Proactive follow-ups", weight="bold", fontsize=10.5, transform=ax_f.transAxes)
for i, fq in enumerate(D["story"]["follow_ups"][:3]): ax_f.text(0.02, 0.6 - i * 0.22, f"→ {fq[:140]}", fontsize=9, transform=ax_f.transAxes)
fig.suptitle("Fig. 3 Output interface of the proposed Agentic AI-Enabled Intelligent Dashboard (generated by this run)", y=0.995, fontsize=11)
plt.show()
print("Final SQL:", D["sql"]); print("Retrieved passages:", [d["text"][:90] for d in D["docs"]])

# %%
from IPython.display import HTML, display
if D["spec"]:
    display(HTML(f"""<div style="font-family:sans-serif;max-width:900px"><h3>Query: {_demo_item['question']}</h3>
<div id="vis_demo"></div><p style="background:#f1f5f9;padding:10px;border-radius:8px">{D['story']['story']}</p>
<ul>{''.join(f'<li>{q}</li>' for q in D['story']['follow_ups'])}</ul></div>
<script src="https://cdn.jsdelivr.net/npm/vega@5"></script><script src="https://cdn.jsdelivr.net/npm/vega-lite@5"></script><script src="https://cdn.jsdelivr.net/npm/vega-embed@6"></script>
<script>vegaEmbed('#vis_demo', {json.dumps({k: v for k, v in D['spec'].items() if k != '$schema'})});</script>"""))

# %% [markdown]
# ### Figure 1: Schematic diagram of the multi-agent AI dashboard framework

# %%
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": "DejaVu Sans", "savefig.dpi": 300})
EDGE, RED = "#334155", "#b91c1c"
def box(ax, x, y, w, h, title, body="", fc="#eef2f7", tsize=9, bsize=7.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=fc, ec=EDGE, lw=0.8))
    if body:
        ax.text(x + w/2, y + h - 0.10, title, ha="center", va="top", fontsize=tsize, weight="bold")
        ax.text(x + w/2, y + h - 0.34, body, ha="center", va="top", fontsize=bsize, linespacing=1.35)
    else:
        ax.text(x + w/2, y + h/2, title, ha="center", va="center", fontsize=tsize, weight="bold")
def arrow(ax, p, q, color=EDGE, lw=1.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=10, color=color, lw=lw, shrinkA=0, shrinkB=0))
def path_arrow(ax, pts, color=RED, lw=1.0):
    xs, ys = zip(*pts); ax.plot(xs, ys, color=color, lw=lw); arrow(ax, pts[-2], pts[-1], color=color, lw=lw)
def canvas(w, h):
    fig = plt.figure(figsize=(w, h)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); return fig, ax
def layer(ax, x, y, w, h, title, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec="#64748b", lw=0.8, ls=(0, (4, 2))))
    ax.text(x + 0.12, y + h - 0.10, title, ha="left", va="top", fontsize=8, weight="bold", color="#334155")

def draw_p3_fig1(path="fig1_framework.png"):
    W, H = 6.3, 7.0
    fig, ax = canvas(W, H)
    C = {"in": "#fdf3c4", "s1": "#dbeafe", "s2": "#e0e7ff", "s3": "#dcfce7", "s4": "#fee2e2", "s5": "#f3e8ff", "out": "#fdf3c4"}
    L, LW, R, RW, h = 0.42, 2.10, 2.85, 3.38, 0.80
    rows = [
     ("in",  "User natural-language query Q", "", "Example: “Why did revenue in the South\nregion drop last month?”"),
     ("s1",  "Stage 1  Intent & Preprocessing", "ReAct state machine", "Thought / action / observation loop (Tₘₐₓ = 5)\nplan J_plan = {D, p_route, entities, constraints}\np_route over SQL, RAG and hybrid retrieval"),
     ("s2",  "Stage 2  Schema Traversal", "H-RGCN + Steiner tree", "node scores S(v, Q) on the knowledge graph\nselected nodes with S(v, Q) ≥ τ_node\nconnected sub-schema G_sub (no cartesian joins)"),
     ("s3",  "Stage 3  Hybrid Retrieval", "grammar-masked SQL + vector RAG", "Y_SQL decoded under the grammar mask z′ = z + M\ntop-K passages D_unstruct (FAISS HNSW, cosine)\npayload P_hybrid = ⟨D_struct, D_unstruct⟩"),
     ("s4",  "Stage 4  Sandboxed Execution", "read-only sandbox + PPO repair", "reward R ∈ {+1, −0.2, −0.5, −1}\nerror message E_t returned to the repair policy\nrepeat until R = +1 or the loop limit"),
     ("s5",  "Stage 5  Visualization & Story", "profiling + Vega-Lite synthesis", "column profile ⟨type, cardinality, skew, time⟩\nmark f_mark, log scale when skew > 2\nz-scores and Δ_rel ground the narrative"),
     ("out", "Dashboard output", "", "chart, grounded data story and\nproactive follow-up questions"),
    ]
    top = H - 0.15; gap = (H - 0.3 - len(rows) * h) / (len(rows) - 1); ys = []
    for i, (k, t, sub, detail) in enumerate(rows):
        y = top - h - i * (h + gap); ys.append(y)
        box(ax, L, y, LW, h, t, sub, fc=C[k], tsize=8.5, bsize=8)
        ax.add_patch(FancyBboxPatch((R, y), RW, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc="white", ec=EDGE, lw=0.6, ls=(0, (3, 2))))
        ax.text(R + 0.10, y + h/2, detail, ha="left", va="center", fontsize=7.5, linespacing=1.4)
        arrow(ax, (L + LW + 0.04, y + h/2), (R - 0.04, y + h/2), color="#94a3b8", lw=0.8)
        if i: arrow(ax, (L + LW/2, ys[i-1] - 0.02), (L + LW/2, y + h + 0.02))
    xl = L - 0.20
    path_arrow(ax, [(L - 0.02, ys[4] + h/2), (xl, ys[4] + h/2), (xl, ys[3] + h/2), (L - 0.03, ys[3] + h/2)])
    ax.text(xl - 0.05, (ys[3] + ys[4]) / 2 + h/2, "repair", rotation=90, ha="right", va="center", fontsize=7, color=RED)
    fig.savefig(path); return fig

def draw_p3_fig4(M, path="fig4_results.png"):
    """M[system] = dict(EX_BIRD=%, EX_ENT=%, ZEC=% or nan, QID=score or nan), in the order of the five systems"""
    import numpy as np
    from matplotlib.patches import Patch
    names = list(M); short = ["Vanilla\nLLM", "RAT-SQL +\nCodeLlama", "LangChain\nAgent", "RAG-Driven\nNL2SQL", "Proposed\nAgentic"]
    cols = ["#94a3b8", "#a78bfa", "#f59e0b", "#38bdf8", "#16a34a"]
    g = lambda k: [M[n].get(k, float("nan")) for n in names]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.3)); x = np.arange(5); w = 0.38
    for off, vals, hatch in ((-w/2, g("EX_BIRD"), None), (w/2, g("EX_ENT"), "///")):
        bars = ax[0].bar(x + off, np.nan_to_num(vals), w, color=cols, edgecolor="k", lw=.6, hatch=hatch)
        for b, v in zip(bars, vals): ax[0].text(b.get_x() + b.get_width()/2, (0 if np.isnan(v) else v) + 1, f"{v:.1f}", ha="center", fontsize=8)
    ax[0].set_ylim(0, 50); ax[0].set_ylabel("Execution accuracy (%)"); ax[0].set_title("(a) Execution Accuracy")
    ax[0].legend(handles=[Patch(fc="white", ec="k", label="BIRD dev"), Patch(fc="white", ec="k", hatch="///", label="Enterprise-Hybrid")], fontsize=8, loc="upper left", frameon=False)
    for a, key, yl, lim, fmt in ((ax[1], "ZEC", "Zero-error charts (%)", 112, "{:.1f}"), (ax[2], "QID", "Judge score (1–5)", 5.3, "{:.2f}")):
        for i, v in enumerate(g(key)):
            if np.isnan(v): a.text(i, lim * 0.02, "N/A", ha="center", fontsize=8)
            else: a.bar(i, v, 0.62, color=cols[i], edgecolor="k", lw=.6); a.text(i, v + lim * 0.015, fmt.format(v), ha="center", fontsize=8)
        a.set_ylim(0, lim); a.set_ylabel(yl)
    ax[1].set_title("(b) Zero-Error Chart Production"); ax[2].set_title("(c) Qualitative Insight Delivery")
    for a in ax:
        a.set_xticks(x); a.set_xticklabels(short, fontsize=8); a.grid(axis="y", alpha=.3); a.set_axisbelow(True); a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path); return fig

draw_p3_fig1(str(WORK / "fig1_framework.png")); plt.show()

# %% [markdown]
# ### Tables 1–7 (descriptive tables of the paper, with the code that implements each row)

# %%
T1 = pd.DataFrame([
    ["Traditional Rule-Based Parsers", "Single Relational DB", "Hand-crafted rules & context-free grammars", "None (Static parsing)", "None (Returns raw tabular data)", "Highly brittle; fails on complex language and unknown domain schemas."],
    ["Single-Pass Seq2Seq / LLM Parsers", "Relational SQL DBs", "Context-window prompting & schema injection", "None (Open-loop single pass execution)", "Basic static charting via heuristics", "Suffers from hallucinated joins, schema truncation, and syntax errors on complex DBs."],
    ["Graph-Grounded Text-to-SQL (GNNs)", "Relational SQL DBs", "Relational Graph Convolutional Networks (RGCN)", "Limited (Structural AST validation)", "None (Focuses strictly on query accuracy)", "Ignores unstructured text context; requires extensive graph training setup."],
    ["Standard Unstructured RAG Systems", "Unstructured Documents", "Vector embeddings & ANN semantic search", "None (Probabilistic text retrieval)", "None (Returns text snippets or summaries)", "Incapable of performing exact numerical calculations or structured aggregation."],
    ["Sequential Hybrid RAG Pipelines", "SQL DBs + Vector Stores", "Metadata key filtering across modalities", "Basic (Captures top-level execution errors)", "Minimal (Fixed output dashboard templates)", "High end-to-end latency; unidirectional flow prevents joint context optimization."],
    ["Independent Viz Recommenders", "Structured CSV / Tables", "Tabular column feature extraction", "None (Requires pre-cleaned input data)", "Chart recommendation only (No narrative)", "Ignores query intent; generates broken chart specs if input data contains errors."]],
    columns=["Literature Approach / Paradigm", "Primary Data Scope", "Schema Handling Method", "Error Correction Capabilities", "Visual & Storytelling Capabilities", "Key Limitations in Literature"])
print("Table 1. Comparison of existing literature approaches"); display(T1)
T2 = pd.DataFrame([["Current State", "s_t = (Q, τ₁, a₁, o₁, …, o_{t−1})", "Accumulates history, reasoning and tool outputs", "react_stage1 → transcript"],
                   ["Reasoning Step", "τ_t ∼ π_θ(τ | s_t)", "Explicit internal thoughts", "chat(REACT_SYSTEM, …)"],
                   ["Action Execution", "a_t = (f_k, θ_{f_k})", "Extraction, intent, schema lookup tools", "f_entity_extract / f_intent_classify / f_schema_lookup"],
                   ["Observation Feedback", "o_t = ℰ(a_t)", "Captures tool output", "react_stage1 → obs"],
                   ["Routing Vector", "p_route = Softmax(W_r h_{s_T} + b_r)", "SQL, RAG or Hybrid", "RoutingHead, route()"],
                   ["Terminal Plan", "𝒥_plan = ExtractPlan(s_term)", "Task DAG to Stage 2", "plan['D'], plan['p_route']"]], columns=["Component", "Mathematical Notation", "Operational Role", "Implemented in"])
print("Table 2. Flow of operations in Stage 1"); display(T2)
T3 = pd.DataFrame([["Initial Feature Encoding", "h_v⁽⁰⁾ = [Encoder(Name‖Doc) ‖ x_meta]", "Schema metadata & text to vectors", "build_ekg"],
                   ["Heterogeneous Message Passing", "h_v^(l+1) = σ(W₀h_v + Σ_r Σ_u c⁻¹ W_r h_u)", "Topology across edge types", "HRGCNLayer.forward"],
                   ["Basis Decomposition", "W_r = Σ_b a_rb V_b", "Prevents parameter explosion", "HRGCNLayer (V, a)"],
                   ["Relevance Scoring", "S(v,Q) = Sigmoid((W_q q)ᵀ(W_g h_v)/√d)", "Node relevance vs query", "HRGCNLinker.score"],
                   ["Steiner Subgraph Extraction", "G_sub = argmin Σ w(e)", "Minimal connected schema", "stage2_link (Mehlhorn)"]], columns=["Operation", "Mathematical Equation", "Objective / Function", "Implemented in"])
print("Table 3. Sequential flow of Stage 2"); display(T3)
T4 = pd.DataFrame([["Context-Free Grammar", "G_SQL = ⟨V_N, V_T, P_R, S_start⟩", "Valid SQL ASTs", "build_sql_lark"],
                   ["Allowed Token Set", "V_allowed(y_<i)", "Valid next tokens", "llguidance fill_next_token_bitmask"],
                   ["Masked Softmax Distribution", "P = exp(z+M)/Σexp(z+M)", "Removes invalid choices", "constrained_sql"],
                   ["Unstructured Search Score", "Sim(q,d_k) = qᵀd_k/(‖q‖‖d_k‖)", "Dense passage scoring", "retrieve (FAISS HNSW, inner product on unit vectors)"],
                   ["Hybrid Payload Fusion", "P_hybrid = ⟨Execute(Y_SQL), D_unstruct⟩", "Quantitative + qualitative", "agentic_dashboard"]], columns=["Component", "Mathematical Equation", "Functional Role", "Implemented in"])
print("Table 4. Flow of operations in Stage 3"); display(T4)
T5 = pd.DataFrame([["State Vector", "s_t = (Q, G_sub, Y_t, E_t)", "Intent, sub-schema, broken SQL, diagnostics", "repair_user_prompt"],
                   ["Sandbox Reward", "R ∈ {+1.0, −0.2, −0.5, −1.0}", "Execution-health feedback", "sandbox_execute"],
                   ["Probability Ratio", "r_t(θ) = π_θ/π_θold", "Policy shift", "PPO loop: ratio"],
                   ["Clipped Objective", "L^CLIP", "Prevents destructive updates", "PPO loop: l_clip"],
                   ["Combined Loss", "L^TOTAL = L^CLIP − c₁L^VF + c₂S", "Policy, value, entropy", "PPO loop: loss"]], columns=["Component", "Mathematical Equation", "Functional Role", "Implemented in"])
print("Table 5. Flow of operations in Stage 4"); display(T5)
T6 = pd.DataFrame([["Data Profiling Tuple", "S(C_j) = ⟨τ, |C|, Skew, I_temp⟩", "Types, cardinality, skew", "profile"],
                   ["Mark Selection Function", "M = f_mark(S(C_x), S(C_y))", "Cardinality → mark", "f_mark"],
                   ["Log-Scale Mapping", "T_scale = log if Skew > 2.0", "Prevents distortion", "t_scale"],
                   ["Anomaly Scoring", "Z = (x−μ)/σ, Δ_rel", "Outliers & % change", "stat_facts"],
                   ["Narrative Synthesis", "P(N | P_hybrid)", "Grounded executive summary", "stage5_story"]], columns=["Component", "Mathematical Equation", "Functional Role", "Implemented in"])
print("Table 6. Flow of operations in Stage 5"); display(T6)
P = METRICS["Proposed Agentic AI Framework"]; best = lambda k: max((METRICS[n][k] for n in SYSTEMS if n != "Proposed Agentic AI Framework" and not np.isnan(METRICS[n].get(k, np.nan))), default=np.nan)
T7 = pd.DataFrame([["Execution Accuracy (EX)", "Schema hallucination, cartesian joins, open-loop syntax failures.", "Stage 2 H-RGCN KG + Stage 4 PPO sandbox repair.", "Steiner subgraph removes unmapped joins; PPO learns repair.",
                    f"EX {P['EX_BIRD']:.1f}% vs best baseline {best('EX_BIRD'):.1f}%; repaired {repaired}/{needing}"],
                   ["Zero-Error Chart Production (ZEC)", "Broken JSON and unreadable high-cardinality charts.", "Stage 5 profiling + Vega-Lite grammar mapping.", "Off-LLM profiling gives compliant specs.",
                    f"ZEC {P['ZEC']:.1f}% vs best baseline {best('ZEC'):.1f}%" if not np.isnan(P['ZEC']) else "no chart attempts in this run"],
                   ["Qualitative Insight Delivery (QID)", "Numbers without context, hallucinated summaries.", "Stage 3 hybrid fusion + Stage 5 z-score / Δ grounding.", "Dual-stream retrieval couples SQL math with RAG text.",
                    f"QID {P.get('QID', np.nan):.2f}/5 vs best baseline {best('QID'):.2f}/5"]],
                  columns=["Metric", "Primary Failure in Baseline Works", "Key Architectural Innovation", "Mathematical / Algorithmic Advantage", "Evidence measured in this run"])
print("Table 7. Advantages of the proposed framework (last column = this run's evidence)"); display(T7)

# %% [markdown]
# ## 13. Implementation notes: where this implementation departs from the original specification, and why
# Read this together with Table 8. Absolute numbers depend heavily on the backbone size (1.5B here vs 32B in the
# paper), the evaluation sample and the synthetic enterprise benchmark, so the paper's figures should not be expected.

# %%
LEDGER = pd.DataFrame([
 ["Backbone LLM", "Qwen-2.5-Coder-32B-Instruct, A100 80 GB", f"{CFG['LLM']} on a Colab T4", "32B does not fit a 16 GB T4; same model family kept. Change CFG['LLM'] to scale up."],
 ["PPO policy", "Full backbone optimised with PPO", "LoRA adapter (r=16) on the shared backbone (switched off for all other stages and baselines) + value head", "Full fine-tuning of the backbone does not fit a T4."],
 ["Embeddings", "OpenAI text-embedding-3-large, d = 1536", "Local RoBERTa sentence encoder (auto-switches to OpenAI if a key is set)", "No paid API in a hassle-free notebook."],
 ["Database / vector store", "PostgreSQL 16 + pgvector", "Read-only SQLite + FAISS HNSW (cosine)", "BIRD is distributed and scored as SQLite."],
 ["BIRD scope", "12,751 pairs / 95 DBs", "Dev split (1,534 / 11 DBs): 40% train, 10% val, test sample", "Train DBs are 33 GB."],
 ["Enterprise-Hybrid benchmark", "Private: 500 prompts, 10 schemas, 2,500 docs", "Synthetic set with the same counts and domains, planted anomalies", "Not released; regenerated from the description."],
 ["QID", "Human experts (5 analysts) + LLM judge", "LLM judge (separate 3B model) + keyword check; blind CSV exported", "Human grading cannot run inside a notebook."],
 ["RAT-SQL + CodeLlama", "RAT-SQL encoder + fine-tuned CodeLlama", "RAT-SQL-style n-gram/value schema linking + sqlcoder-7b-2 (fine-tuned CodeLlama-7B, 4-bit)", "Original RAT-SQL training stack is not runnable on Colab 2026."],
 ["LangChain agent", "LangChain SQL agent", "Same tools and ReAct loop re-implemented in Python", "LangChain agent APIs change between releases."],
 ["EKG relations", "has_column, foreign_key, computes, same_as", "+ has_domain (ValueDomain nodes) + inverse relations", "Paper defines ValueDomain nodes but no edge reaching them; R-GCN convention for inverses."],
 ["τ_node", "'learned decision threshold'", "Chosen on validation to maximise recall-weighted F2", "Learning procedure not specified."],
 ["Grammar scope", "CFG over SQL", "SQLite subset; identifiers restricted to G_sub tables and their columns; accepts 97.7% of BIRD gold SQL", "Excludes CTEs and references to derived output aliases."],
 ["Unspecified hyper-parameters", "—", "top-K = 3, H-RGCN hidden 256, PPO γ=0.99, λ=0.95, c₁=0.5, c₂=0.01, ε=0.2, LR 5e-5, policy temperature 0.8", "Not given in the paper; standard values."],
 ["f_mark coverage", "4 cases", "Extra fallbacks: single-column → one-bar KPI, N×N → count heat-map; log → symlog when values ≤ 0", "Paper's rule leaves these cases undefined."],
 ["ZEC criteria", "Valid, renders, no clipping, faithful distribution", "Schema validation + headless render + field existence + cardinality/skew rules", "The last two rules are the paper's own design rules, so ZEC partly measures agreement with them."],
 ["Evaluation size", "Full benchmarks", f"BIRD n = {len(BIRD_EVAL)}, Enterprise n = {len(ENT_EVAL)} (RUN_SCALE='{RUN_SCALE}')", "Free-tier GPU time. Set RUN_SCALE='full' for more."]],
 columns=["Item", "Original specification", "This implementation", "Reason"])
LEDGER
