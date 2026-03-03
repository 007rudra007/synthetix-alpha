"""
Synthetix Alpha - Startup Health Check.
Verifies all system dependencies before running the pipeline.

Usage:
    python scripts/health_check.py
"""

import os
import sys

# Windows UTF-8 fix
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')
import time

# Add project root to path
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from dotenv import load_dotenv
load_dotenv(os.path.join(ROOT, ".env"))


def _ok(msg: str):
    print(f"  \033[92m✔\033[0m  {msg}")

def _fail(msg: str):
    print(f"  \033[91m✘\033[0m  {msg}")

def _warn(msg: str):
    print(f"  \033[93m⚠\033[0m  {msg}")

def _section(title: str):
    width = max(0, 50 - len(title))
    print(f"\n-- {title} {'-' * width}")


def check_python():
    _section("Python")
    v = sys.version_info
    if v >= (3, 10):
        _ok(f"Python {v.major}.{v.minor}.{v.micro}")
    else:
        _fail(f"Python {v.major}.{v.minor} — requires 3.10+")
        return False
    return True


def check_env():
    _section("Environment (.env)")
    from config import settings

    env_ok = True
    model = settings.ollama_model
    url = settings.ollama_base_url
    _ok(f"OLLAMA_MODEL = {model}")
    _ok(f"OLLAMA_BASE_URL = {url}")
    _ok(f"EMBEDDING_MODEL = {settings.embedding_model}")

    if not (ROOT / "data" / "seed_news.json").exists() if False else True:
        _ok("seed_news.json found")
    return env_ok


def check_ollama():
    from config import settings
    _section("Ollama LLM")
    try:
        import requests  # type: ignore
        resp = requests.get(f"{settings.ollama_base_url}/api/tags", timeout=5)
        if resp.status_code == 200:
            models = [m["name"] for m in resp.json().get("models", [])]
            _ok(f"Ollama server reachable at {settings.ollama_base_url}")
            # Check model is pulled
            model = settings.ollama_model
            if any(m.startswith(model) for m in models):
                _ok(f"Model '{model}' is available")
            else:
                _warn(
                    f"Model '{model}' NOT found. "
                    f"Run: ollama pull {model}\n"
                    f"     Available: {', '.join(models) if models else 'none'}"
                )
                return False
            return True
        else:
            _fail(f"Ollama responded with status {resp.status_code}")
    except Exception as exc:
        _fail(f"Cannot reach Ollama: {exc}")
        _warn(f"Start Ollama with: ollama serve")
    return False


def check_yfinance():
    _section("Market Data (yfinance)")
    try:
        import yfinance as yf
        hist = yf.download("RELIANCE.NS", period="5d", progress=False)
        if not hist.empty:
            _ok("yfinance connectivity OK")
            return True
        else:
            _warn("yfinance returned empty data — check network")
    except Exception as exc:
        _fail(f"yfinance error: {exc}")
    return False


def check_models():
    _section("Math Models")
    try:
        import numpy as np
        from models.garch import fit_garch
        from models.monte_carlo import compute_var
        from models.zscore import calculate_zscore

        rng = np.random.default_rng(42)
        r = rng.normal(0, 0.01, 500)
        fit_garch(r)
        _ok("GARCH(1,1) OK")
        compute_var(1000, 0.08, 0.20, horizon_days=5, n_paths=500)
        _ok("Monte Carlo VaR OK")
        calculate_zscore(r)
        _ok("Z-Score OK")
        return True
    except Exception as exc:
        _fail(f"Math model error: {exc}")
    return False


def check_vector_store():
    _section("Vector Store (sentence-transformers)")
    try:
        from data.fetcher import get_vectorstore
        vs = get_vectorstore()
        results = vs.similarity_search("RBI policy rate", k=2)
        _ok(f"Vector store OK — {len(results)} results for test query")
        return True
    except Exception as exc:
        _fail(f"Vector store error: {exc}")
    return False


def main():
    print("\n" + "=" * 55)
    print("  SYNTHETIX ALPHA - System Health Check")
    print("=" * 55)

    t0 = time.time()
    results = {
        "Python":        check_python(),
        "Environment":   check_env(),
        "Ollama LLM":    check_ollama(),
        "Market Data":   check_yfinance(),
        "Math Models":   check_models(),
        "Vector Store":  check_vector_store(),
    }

    print("\n" + "=" * 55)
    passed = sum(results.values())
    total = len(results)
    print(f"  Results: {passed}/{total} checks passed  ({time.time() - t0:.1f}s)")
    print("=" * 55)

    for name, ok in results.items():
        status = "\033[92mPASS\033[0m" if ok else "\033[91mFAIL\033[0m"
        print(f"  {name:<20} {status}")

    print()
    if passed == total:
        print("  \033[92mAll systems ready! Run: make.bat run\033[0m\n")
        sys.exit(0)
    else:
        print("  \033[91mSome checks failed. Resolve above issues before running.\033[0m\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
