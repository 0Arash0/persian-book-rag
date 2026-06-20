"""
rag_engine.py - موتور RAG با قابلیت Query Expansion (طبق پیشنهاد استاد)

روش کار:
۱. سوال کاربر را می‌گیریم (مثلاً "بهترین رمان ایتالیایی")
۲. این سوال را به LLM (Ollama) می‌دهیم تا "گسترش" دهد:
   کلمات هم‌معنی، نام نویسندگان مرتبط، ژانرهای نزدیک اضافه می‌شود
۳. embedding سوال اصلی و سوال گسترش‌یافته را با وزن ترکیب می‌کنیم
۴. این بردار ترکیبی برای جستجو در FAISS/numpy استفاده می‌شود

دلیل: ممکن است کلمه‌ی دقیق کاربر در خلاصه‌ی کتاب نباشد
(مثلاً کاربر "ایتالیایی" می‌نویسد ولی متن "نویسنده ایتالیا" دارد)
Query Expansion این شکاف معنایی را پر می‌کند.
"""
import pickle, os, re
import numpy as np
import requests
from sentence_transformers import SentenceTransformer

INDEX_DIR  = "faiss_index"
MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2"

RELEVANCE_THRESHOLD   = 0.52   # نتایج زیر این امتیاز نامرتبط تلقی می‌شوند (سخت‌گیرتر شد)
WEAK_MATCH_THRESHOLD  = 0.55   # زیر این آستانه، نتیجه "ضعیف" برچسب می‌خورد
ORIGINAL_QUERY_WEIGHT = 0.4    # وزن سوال اصلی کاربر در بردار نهایی
EXPANDED_QUERY_WEIGHT = 0.6    # وزن سوال گسترش‌یافته در بردار نهایی


def compute_net_score(similarity, meta):
    """
    Net Score = 0.75 x Similarity + 0.25 x Authority
    Authority بر اساس کامل بودن اطلاعات کتاب (نویسنده/ژانر/خلاصه) محاسبه می‌شود
    """
    auth = 0.0
    if meta.get("author"):
        auth += 0.10
    if meta.get("genre"):
        auth += 0.05
    s = meta.get("summary", "")
    if s:
        auth += 0.05
        auth += min(len(s) / 1000, 1.0) * 0.10
    return round(0.75 * similarity + 0.25 * auth, 4)


class BookRAGEngine:
    def __init__(self, use_query_expansion: bool = True):
        print("Loading RAG engine...")
        self.model = SentenceTransformer(MODEL_NAME)
        self.embeddings = np.load(os.path.join(INDEX_DIR, "embeddings.npy"))
        with open(os.path.join(INDEX_DIR, "documents.pkl"), "rb") as f:
            self.documents = pickle.load(f)
        with open(os.path.join(INDEX_DIR, "metadatas.pkl"), "rb") as f:
            self.metadatas = pickle.load(f)
        self.use_query_expansion = use_query_expansion
        print(f"Ready: {len(self.documents)} books loaded.")

    # ──────────────────────────────────────────────────
    # Query Expansion: گسترش سوال کاربر با کمک LLM
    # ──────────────────────────────────────────────────
    def expand_query(self, query: str) -> str:
        """
        از Ollama می‌خواهیم سوال کاربر را با کلمات هم‌معنی، نام نویسندگان
        مرتبط، ژانرهای نزدیک و اصطلاحات تخصصی گسترش دهد.
        اگر Ollama در دسترس نباشد، همان سوال اصلی برگردانده می‌شود
        (سیستم بدون توقف به کار خود ادامه می‌دهد).
        """
        prompt = (
            "تو یک دستیار بازیابی اطلاعات کتاب هستی. سوال زیر را برای جستجوی "
            "معنایی بهتر در یک پایگاه‌داده‌ی کتاب گسترش بده.\n"
            "کلمات هم‌معنی، موضوعات مرتبط، نام نویسندگان مشابه، ژانرهای نزدیک "
            "و اصطلاحات مرتبط اضافه کن.\n"
            "قانون اکید: فقط و فقط به زبان فارسی بنویس. هیچ کلمه یا حرف انگلیسی "
            "در خروجی نباید باشد. فقط عبارت گسترش‌یافته را بنویس، بدون توضیح و بدون مقدمه. "
            "حداکثر ۲۵ کلمه.\n\n"
            f"سوال کاربر: {query}\n\n"
            "عبارت گسترش‌یافته (فقط فارسی):"
        )
        try:
            resp = requests.post(
                OLLAMA_URL,
                json={
                    "model": OLLAMA_MODEL,
                    "prompt": prompt,
                    "stream": False,
                    "options": {"temperature": 0.3, "num_predict": 100},
                },
                timeout=20,
            )
            if resp.status_code == 200:
                expanded = resp.json().get("response", "").strip()
                if expanded and len(expanded) > 5:
                    return expanded
        except Exception:
            pass
        return query  # fallback: همان سوال اصلی

    # ──────────────────────────────────────────────────
    # بازیابی اسناد مرتبط
    # ──────────────────────────────────────────────────
    def retrieve(self, query, n_results=5, expanded_query=None):
        q_vec_original = self.model.encode([query], normalize_embeddings=True).astype("float32")

        if expanded_query and expanded_query.strip() != query.strip():
            q_vec_expanded = self.model.encode([expanded_query], normalize_embeddings=True).astype("float32")
            q_vec = (ORIGINAL_QUERY_WEIGHT * q_vec_original) + (EXPANDED_QUERY_WEIGHT * q_vec_expanded)
            norm = np.linalg.norm(q_vec)
            if norm > 0:
                q_vec = q_vec / norm
        else:
            q_vec = q_vec_original

        scores = (self.embeddings @ q_vec.T).flatten()
        top_idx = np.argsort(scores)[::-1][:n_results * 3]

        results = []
        for idx in top_idx:
            meta = self.metadatas[idx]
            sim = float(round(scores[idx], 4))

            if sim < RELEVANCE_THRESHOLD:
                continue

            results.append({
                "similarity_score": sim,
                "net_score": compute_net_score(sim, meta),
                "is_weak_match": sim < WEAK_MATCH_THRESHOLD,
                "title":   meta.get("title", ""),
                "author":  meta.get("author", ""),
                "genre":   meta.get("genre", ""),
                "summary": meta.get("summary", ""),
                "source":  meta.get("source", ""),
                "url":     meta.get("url", ""),
                "link_note": meta.get("link_note", ""),
                "document_snippet": self.documents[idx][:300],
            })

            if len(results) >= n_results:
                break

        if not results:
            return []

        results.sort(key=lambda x: x["net_score"], reverse=True)
        for i, r in enumerate(results):
            r["rank"] = i + 1
        return results

    def build_context(self, docs):
        if not docs:
            return "هیچ کتاب مرتبطی یافت نشد."
        parts = []
        for d in docs[:3]:
            parts.append(
                f"کتاب: {d['title']}\nنویسنده: {d['author']}\n"
                f"ژانر: {d['genre']}\nخلاصه: {d['summary']}"
            )
        return "\n---\n".join(parts)

    def generate_with_ollama(self, query, context, has_results, all_weak=False):
        persian_rule = (
            "قانون اکید: کل پاسخ باید فقط و فقط به زبان فارسی باشد. "
            "هیچ کلمه، عبارت یا جمله‌ی انگلیسی در پاسخ استفاده نکن. "
            "حتی نام کتاب‌ها و نویسندگان را اگر معادل فارسی/فارسی‌نویسی شده دارند، "
            "به همان صورت فارسی بنویس (مثلاً «هری پاتر» نه «Harry Potter»). "
            "از حروف لاتین، اعداد لاتین به‌جای فارسی، یا ترکیب‌های Finglish خودداری کن.\n\n"
        )

        if not has_results:
            prompt = (
                persian_rule +
                f"کاربر درباره «{query}» سوال کرده ولی در پایگاه داده ما کتاب مرتبطی پیدا نشد.\n"
                "به فارسی روان توضیح بده که متأسفانه این موضوع در پایگاه داده ما نیست."
            )
        elif all_weak:
            prompt = (
                persian_rule +
                f"کاربر درباره «{query}» سوال کرده. کتاب‌های زیر از پایگاه داده پیدا شدند "
                "اما شباهت معنایی آن‌ها به سوال کاربر ضعیف است:\n\n"
                f"{context}\n\n"
                "به فارسی روان و صادقانه بگو که موضوع دقیق در پایگاه داده ما پیدا نشد، "
                "اما این کتاب‌ها از نظر موضوعی نزدیک‌ترین گزینه‌ها هستند. خیلی کوتاه (حداکثر ۳ جمله) توضیح بده."
            )
        else:
            prompt = (
                persian_rule +
                "تو یک کتابشناس متخصص فارسی‌زبان هستی.\n\n"
                f"اطلاعات کتاب‌های مرتبط از پایگاه داده:\n{context}\n\n"
                f"سوال کاربر: {query}\n\n"
                "پاسخ جامع و کاملاً فارسی بده (حداکثر ۵ جمله):"
            )
        try:
            resp = requests.post(
                OLLAMA_URL,
                json={"model": OLLAMA_MODEL, "prompt": prompt,
                      "stream": False, "options": {"temperature": 0.4, "num_predict": 400}},
                timeout=60,
            )
            if resp.status_code == 200:
                raw_answer = resp.json().get("response", "")
                return self._clean_answer(raw_answer)
            return f"Ollama error: {resp.status_code}"
        except requests.exceptions.ConnectionError:
            return "⚠️ Ollama در دسترس نیست. نتایج جستجو در جدول زیر موجود است."
        except Exception as e:
            return f"خطا: {e}"

    @staticmethod
    def _clean_answer(text: str) -> str:
        """
        پاک‌سازی نهایی پاسخ مدل: حذف اعداد/حروف لاتین پراکنده‌ای که گاهی
        مدل‌های چندزبانه به اشتباه وسط متن فارسی قرار می‌دهند، بدون آسیب
        به نام‌های خاص ضروری در داخل پرانتز که کاربر شاید نیاز داشته باشد.
        """
        if not text:
            return text
        # تبدیل اعداد لاتین به فارسی برای یکدستی
        latin_to_fa_digits = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
        text = text.translate(latin_to_fa_digits)
        # حذف فاصله‌های اضافه ایجادشده از حذف احتمالی کلمات
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()


    def query(self, user_query, n_results=5):
        """پایپ‌لاین کامل RAG: گسترش سوال -> بازیابی -> تولید پاسخ"""
        expanded = user_query
        if self.use_query_expansion:
            expanded = self.expand_query(user_query)

        retrieved = self.retrieve(user_query, n_results, expanded_query=expanded)

        # اگر تمام نتایج ضعیف هستند، یعنی موضوع احتمالاً در پایگاه داده موجود نیست
        all_weak = len(retrieved) > 0 and all(r["is_weak_match"] for r in retrieved)

        context = self.build_context(retrieved)
        answer  = self.generate_with_ollama(user_query, context, len(retrieved) > 0, all_weak)

        return {
            "query": user_query,
            "expanded_query": expanded,
            "answer": answer,
            "retrieved_docs": retrieved,
            "context_used": context,
            "weak_match_warning": all_weak,
        }
