"""
api.py - رابط برنامه‌نویسی (REST API) با Flask
این فایل سیستم RAG را به صورت یک API استاندارد در می‌آورد
که برنامه‌های دیگر (موبایل، وب‌سایت‌های دیگر، اسکریپت‌ها) می‌توانند
بدون نیاز به Streamlit از آن استفاده کنند.

اجرا: python api.py
آدرس پیش‌فرض: http://localhost:5000

Endpoints:
  GET  /                  -> صفحه‌ی اطلاعات API
  GET  /health             -> بررسی سلامت سیستم (دیتابیس + Ollama)
  POST /search             -> جستجوی معنایی + پاسخ RAG کامل
  GET  /search?q=...       -> همان جستجو ولی با GET (برای تست سریع در مرورگر)
  POST /retrieve            -> فقط بازیابی اسناد (بدون فراخوانی LLM - سریع‌تر)
"""

from flask import Flask, request, jsonify, render_template
from flask_cors import CORS
import os
import time

app = Flask(__name__)
CORS(app)  # اجازه دسترسی از دامنه‌های دیگر (برای استفاده توسط فرانت‌اندهای دیگر)

# ── بارگذاری موتور RAG (یک‌بار، در زمان استارت سرور) ──────
_engine = None


def get_engine():
    global _engine
    if _engine is None:
        from rag_engine import BookRAGEngine
        print("در حال بارگذاری موتور RAG برای API...")
        _engine = BookRAGEngine(use_query_expansion=True)
        print("موتور RAG آماده است.")
    return _engine


def check_faiss_ready():
    return (
        os.path.exists("faiss_index/embeddings.npy") and
        os.path.exists("faiss_index/documents.pkl") and
        os.path.exists("faiss_index/metadatas.pkl")
    )


def check_ollama_ready():
    try:
        import requests
        r = requests.get("http://localhost:11434/api/tags", timeout=2)
        return r.status_code == 200
    except Exception:
        return False


# ════════════════════════════════════════════════════════
# مسیرها (Routes)
# ════════════════════════════════════════════════════════

@app.route("/", methods=["GET"])
def index():
    """رابط وب ساده (HTML) برای استفاده مستقیم در مرورگر"""
    return render_template("index.html")


@app.route("/api", methods=["GET"])
def api_info():
    """صفحه‌ی اطلاعات API به صورت JSON - راهنمای استفاده برنامه‌نویسی"""
    return jsonify({
        "name": "Book RAG API",
        "description": "سیستم بازیابی اطلاعات کتاب فارسی با معماری RAG",
        "version": "1.0",
        "endpoints": {
            "GET /health": "بررسی سلامت سیستم",
            "POST /search": "جستجوی معنایی کامل + پاسخ هوش مصنوعی. بدنه: {\"query\": \"...\", \"n_results\": 5}",
            "GET /search?q=...&n=5": "همان جستجو با GET",
            "POST /retrieve": "فقط بازیابی اسناد بدون LLM (سریع‌تر). بدنه: {\"query\": \"...\", \"n_results\": 5}",
        },
        "example_curl": "curl -X POST http://localhost:5000/search -H \"Content-Type: application/json\" -d \"{\\\"query\\\": \\\"رمان فارسی\\\"}\"",
    }, ensure_ascii=False), 200


@app.route("/health", methods=["GET"])
def health():
    """بررسی سلامت سیستم: دیتابیس برداری و Ollama"""
    faiss_ok = check_faiss_ready()
    ollama_ok = check_ollama_ready()

    status = "healthy" if faiss_ok else "degraded"

    book_count = 0
    if faiss_ok:
        try:
            import pickle
            with open("faiss_index/metadatas.pkl", "rb") as f:
                book_count = len(pickle.load(f))
        except Exception:
            pass

    return jsonify({
        "status": status,
        "vector_db": {"ready": faiss_ok, "book_count": book_count},
        "llm_ollama": {"ready": ollama_ok},
    }, ), 200


@app.route("/search", methods=["POST", "GET"])
def search():
    """
    جستجوی معنایی کامل (RAG pipeline):
    Query Expansion -> Retrieval -> Net Score -> پاسخ LLM

    POST body (JSON): {"query": "متن سوال", "n_results": 5}
    GET params: ?q=متن سوال&n=5
    """
    if not check_faiss_ready():
        return jsonify({"error": "پایگاه داده ایندکس نشده است. ابتدا indexer.py را اجرا کنید."}), 503

    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        user_query = data.get("query", "").strip()
        n_results = int(data.get("n_results", 5))
    else:
        user_query = request.args.get("q", "").strip()
        n_results = int(request.args.get("n", 5))

    if not user_query:
        return jsonify({"error": "پارامتر 'query' الزامی است."}), 400

    n_results = max(1, min(n_results, 20))  # محدودیت منطقی

    engine = get_engine()
    t0 = time.time()
    result = engine.query(user_query, n_results=n_results)
    elapsed = round(time.time() - t0, 3)

    return jsonify({
        "query": result["query"],
        "expanded_query": result["expanded_query"],
        "answer": result["answer"],
        "results": result["retrieved_docs"],
        "result_count": len(result["retrieved_docs"]),
        "weak_match_warning": result.get("weak_match_warning", False),
        "elapsed_seconds": elapsed,
    }, ), 200


@app.route("/retrieve", methods=["POST", "GET"])
def retrieve_only():
    """
    فقط بازیابی اسناد مرتبط (بدون فراخوانی LLM) - سریع‌تر
    مناسب برای زمانی که فقط جدول نتایج لازم است، نه پاسخ متنی.
    """
    if not check_faiss_ready():
        return jsonify({"error": "پایگاه داده ایندکس نشده است."}), 503

    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        user_query = data.get("query", "").strip()
        n_results = int(data.get("n_results", 5))
    else:
        user_query = request.args.get("q", "").strip()
        n_results = int(request.args.get("n", 5))

    if not user_query:
        return jsonify({"error": "پارامتر 'query' الزامی است."}), 400

    n_results = max(1, min(n_results, 20))

    engine = get_engine()
    t0 = time.time()

    expanded = engine.expand_query(user_query) if engine.use_query_expansion else user_query
    docs = engine.retrieve(user_query, n_results, expanded_query=expanded)
    elapsed = round(time.time() - t0, 3)

    return jsonify({
        "query": user_query,
        "expanded_query": expanded,
        "results": docs,
        "result_count": len(docs),
        "elapsed_seconds": elapsed,
    }, ), 200


if __name__ == "__main__":
    print("=" * 60)
    print("📚 Book RAG API Server")
    print("=" * 60)
    print("آدرس: http://localhost:5000")
    print("راهنما: http://localhost:5000/")
    print("سلامت سیستم: http://localhost:5000/health")
    print("=" * 60)
    app.run(host="0.0.0.0", port=5000, debug=False)
