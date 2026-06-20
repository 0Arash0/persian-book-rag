"""
app.py - Streamlit UI for Book RAG System (FAISS version)
"""

import streamlit as st
import html as html_lib
import re
import pandas as pd
import time
import os
import pickle

st.set_page_config(
    page_title="📚 کتاب‌یار هوشمند",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Vazirmatn:wght@300;400;600;700&display=swap');
* { font-family: 'Vazirmatn', sans-serif !important; }
.stApp { background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%); }
.hero-box {
    background: linear-gradient(135deg, #e94560, #0f3460);
    border-radius: 16px; padding: 2rem;
    text-align: center; margin-bottom: 2rem; direction: rtl;
}
.hero-box h1 { color: white; font-size: 2.2rem; margin: 0; }
.hero-box p  { color: rgba(255,255,255,0.85); font-size: 1.1rem; margin-top:.5rem; }
.answer-box {
    background: rgba(255,255,255,0.07);
    border-right: 4px solid #e94560;
    border-radius: 10px; padding: 1.5rem;
    margin: 1rem 0; direction: rtl; line-height: 1.9;
}
.tag-badge {
    display: inline-block;
    background: rgba(233,69,96,0.2); color: #e94560;
    border: 1px solid #e94560; border-radius: 20px;
    padding: 2px 10px; margin: 2px; font-size: 0.8rem;
}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_engine(use_expansion: bool):
    from rag_engine import BookRAGEngine
    return BookRAGEngine(use_query_expansion=use_expansion)


def safe_text(text: str) -> str:
    """پاک‌سازی متن از تگ‌های HTML/CSS باقی‌مانده قبل از نمایش در کارت‌های HTML"""
    if not text:
        return ""
    text = re.sub(r"<[^>]+>", " ", str(text))
    text = re.sub(r"style\s*=\s*[\"'][^\"']*[\"']", " ", text)
    text = html_lib.escape(text, quote=False)
    return " ".join(text.split())


def check_faiss_index():
    return (
        os.path.exists("faiss_index/books.index") and
        os.path.exists("faiss_index/documents.pkl") and
        os.path.exists("faiss_index/metadatas.pkl")
    )


def get_book_count():
    try:
        with open("faiss_index/metadatas.pkl", "rb") as f:
            metas = pickle.load(f)
        return len(metas)
    except:
        return 0


# ── Sidebar ───────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ تنظیمات")
    st.divider()

    n_results = st.slider("تعداد نتایج جستجو", 3, 10, 5)
    use_expansion = st.checkbox(
        "🧠 بهبود سوال با LLM (Query Expansion)",
        value=True,
        help="قبل از جستجو، سوال شما توسط مدل زبانی گسترش داده می‌شود تا نتایج مرتبط‌تری پیدا شود",
    )
    show_context = st.checkbox("نمایش متن ارسالی به LLM", False)
    show_snippet = st.checkbox("نمایش بخشی از متن در جدول", True)

    st.divider()
    st.markdown("### 🔧 وضعیت سیستم")

    # Ollama status
    try:
        import requests as req
        r = req.get("http://localhost:11434/api/tags", timeout=2)
        if r.status_code == 200:
            st.success("✅ Ollama: متصل")
            models = r.json().get("models", [])
            if models:
                st.info(f"مدل: {models[0]['name']}")
        else:
            st.warning("⚠️ Ollama: خطا")
    except:
        st.error("❌ Ollama: غیرفعال")

    # FAISS status
    if check_faiss_index():
        count = get_book_count()
        st.success(f"✅ FAISS DB: {count} کتاب")
    else:
        st.error("❌ FAISS DB: ایندکس نشده")
        st.markdown("در CMD اجرا کنید:\n```\npython indexer.py\n```")

    st.divider()
    st.markdown("### 💡 سوالات نمونه")
    samples = [
        "رمان‌های ادبیات کلاسیک فارسی",
        "کتاب فلسفی خودیاری معرفی کن",
        "داستان جنگ ایران و عراق",
        "کتاب‌های کودک و نوجوان",
        "رمان عاشقانه ایرانی",
    ]
    for s in samples:
        if st.button(s, key=f"s_{s}"):
            st.session_state["prefill"] = s


# ── Main ──────────────────────────────────────────────────
st.markdown("""
<div class="hero-box">
    <h1>📚 کتاب‌یار هوشمند</h1>
    <p>سیستم بازیابی اطلاعات کتاب با هوش مصنوعی | RAG + Vector Search</p>
</div>
""", unsafe_allow_html=True)

prefill = st.session_state.pop("prefill", "")
col_q, col_btn = st.columns([4, 1])
with col_q:
    user_query = st.text_input(
        "سوال:", value=prefill,
        placeholder="مثال: بهترین رمان‌های ایرانی برای مطالعه کدام‌اند؟",
        label_visibility="collapsed",
    )
with col_btn:
    search_clicked = st.button("🔍 جستجو", use_container_width=True)


if search_clicked and user_query.strip():

    if not check_faiss_index():
        st.error("❌ ابتدا باید دیتابیس ساخته شود. در CMD اجرا کنید: python indexer.py")
        st.stop()

    with st.spinner("⏳ بارگذاری موتور جستجو..."):
        try:
            engine = load_engine(use_expansion)
        except Exception as e:
            st.error(f"خطا: {e}")
            st.stop()

    with st.spinner("🧠 در حال جستجو و تولید پاسخ..."):
        t0 = time.time()
        result = engine.query(user_query, n_results=n_results)
        elapsed = round(time.time() - t0, 2)

    # Metrics
    st.markdown("---")
    c1, c2, c3, c4 = st.columns(4)
    docs = result["retrieved_docs"]
    c1.metric("📄 اسناد یافت‌شده", len(docs))
    c2.metric("🏆 بهترین امتیاز", f"{docs[0]['net_score']:.3f}" if docs else "---")
    avg = sum(d["net_score"] for d in docs) / len(docs) if docs else 0
    c3.metric("📊 میانگین امتیاز", f"{avg:.3f}")
    c4.metric("⏱️ زمان", f"{elapsed}s")

    # Query Expansion display
    if use_expansion and result.get("expanded_query") and result["expanded_query"] != user_query:
        with st.expander("🧠 سوال گسترش‌یافته توسط هوش مصنوعی (Query Expansion)", expanded=False):
            st.markdown(f"**سوال اصلی شما:** {safe_text(user_query)}")
            st.markdown(f"**سوال گسترش‌یافته برای جستجو:** {safe_text(result['expanded_query'])}")

    # LLM Answer
    st.markdown("### 🤖 پاسخ هوش مصنوعی")
    st.markdown(f'<div class="answer-box">{result["answer"]}</div>', unsafe_allow_html=True)

    # No results message
    if not docs:
        st.warning("⚠️ هیچ کتاب مرتبطی با این سوال در پایگاه داده یافت نشد. سوال دیگری امتحان کنید.")
        st.stop()

    if result.get("weak_match_warning"):
        st.info("ℹ️ توجه: موضوع دقیق سوال شما در پایگاه داده موجود نیست. نتایج زیر نزدیک‌ترین گزینه‌های موجود هستند (شباهت پایین).")

    # Results table
    st.markdown("### 📋 جدول نتایج")
    has_link_notes = any(d.get("link_note") for d in docs)
    rows = []
    for d in docs:
        row = {
            "رتبه": f"#{d['rank']}",
            "عنوان": d["title"],
            "نویسنده": d["author"],
            "ژانر": d["genre"][:40] if d["genre"] else "",
            "مشابهت": d["similarity_score"],
            "Net Score": d["net_score"],
            "منبع": d["source"],
            "لینک": d["url"],
        }
        if has_link_notes:
            row["نوع لینک"] = "صفحه مرتبط*" if d.get("link_note") else "صفحه دقیق"
        if show_snippet:
            row["خلاصه"] = d["summary"][:120] + "..." if len(d["summary"]) > 120 else d["summary"]
        rows.append(row)

    df = pd.DataFrame(rows)
    st.dataframe(
        df, use_container_width=True, hide_index=True,
        column_config={
            "لینک": st.column_config.LinkColumn("🔗 لینک", display_text="مشاهده"),
            "Net Score": st.column_config.ProgressColumn("Net Score", min_value=0, max_value=1, format="%.4f"),
            "مشابهت": st.column_config.ProgressColumn("مشابهت", min_value=0, max_value=1, format="%.4f"),
        },
    )
    if has_link_notes:
        st.caption("* صفحه مرتبط یعنی لینک دقیق این کتاب تأیید نشده و به صفحه‌ی دسته‌بندی/سایت اشاره می‌کند.")

    # Book cards
    st.markdown("### 📖 کتاب‌های برتر")
    cols = st.columns(min(3, len(docs)))
    for col, doc in zip(cols, docs[:3]):
        with col:
            title = safe_text(doc["title"])
            author = safe_text(doc["author"])
            summary = safe_text(doc["summary"])
            genres = [safe_text(g) for g in doc["genre"].split(",") if g.strip()] if doc["genre"] else []
            badges = "".join(f'<span class="tag-badge">{g}</span>' for g in genres[:3])
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.05);border:1px solid rgba(255,255,255,0.1);
                border-radius:12px;padding:1.2rem;direction:rtl;min-height:260px;">
                <div style="color:#e94560;font-size:1.4rem;">#{doc['rank']}</div>
                <h4 style="color:white;margin:4px 0;">{title}</h4>
                <p style="color:#aaa;font-size:0.85rem;">✍️ {author}</p>
                <div>{badges}</div>
                <p style="color:#ccc;font-size:0.8rem;margin-top:8px;line-height:1.6;">
                    {summary[:150]}{'...' if len(summary)>150 else ''}
                </p>
                <div style="color:#4CAF50;font-size:0.85rem;margin-top:8px;">
                    🎯 Net Score: {doc['net_score']:.4f}
                </div>
            </div>""", unsafe_allow_html=True)


    if show_context:
        with st.expander("🔍 Context ارسالی به LLM"):
            st.text(result["context_used"])

elif search_clicked:
    st.warning("سوال را وارد کنید.")
else:
    st.markdown("""
    <div style="text-align:center;padding:3rem;color:rgba(255,255,255,0.5);direction:rtl;">
        <div style="font-size:4rem;">📚</div>
        <h3 style="color:rgba(255,255,255,0.7);">سوال خود را در بالا تایپ کنید</h3>
        <p>این سیستم با هوش مصنوعی، کتاب‌های مرتبط با سوال شما را پیدا می‌کند</p>
    </div>
    """, unsafe_allow_html=True)
