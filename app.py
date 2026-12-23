
import os, re, io, json, math, sqlite3, tempfile, time
from pathlib import Path
from datetime import datetime

import streamlit as st

APP_DIR = Path(__file__).parent
DB_PATH = APP_DIR / "smart_lecture_notes.db"
UPLOAD_DIR = APP_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="Smart Lecture Notes", page_icon="🎓", layout="wide")

# ---------- Database ----------
def db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""CREATE TABLE IF NOT EXISTS ratings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        student_name TEXT NOT NULL,
        rating INTEGER NOT NULL,
        feedback TEXT,
        created_at TEXT NOT NULL
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS sessions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        filename TEXT,
        duration_seconds REAL,
        transcript TEXT,
        summary TEXT,
        key_terms TEXT,
        quiz_json TEXT,
        created_at TEXT
    )""")
    conn.commit()
    return conn

conn = db()

# ---------- Helpers ----------
def split_chunks(audio_path, chunk_minutes=5):
    """Split media into chunks using pydub/ffmpeg. Returns temporary WAV paths."""
    from pydub import AudioSegment
    audio = AudioSegment.from_file(audio_path)
    chunk_ms = chunk_minutes * 60 * 1000
    chunks = []
    for start in range(0, len(audio), chunk_ms):
        piece = audio[start:start + chunk_ms]
        fd, path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        piece.export(path, format="wav")
        chunks.append((path, start / 1000))
    return chunks, len(audio) / 1000

@st.cache_resource(show_spinner=False)
def load_whisper_model(model_size, device):
    from faster_whisper import WhisperModel
    compute_type = "int8" if device == "cpu" else "float16"
    return WhisperModel(model_size, device=device, compute_type=compute_type)

def transcribe_with_whisper(audio_path, model_size="small", language="id", chunk_minutes=5, progress=None):
    chunks, duration = split_chunks(audio_path, chunk_minutes)
    # Model is cached between reruns/uploads to avoid repeated loading.
    device = st.session_state.get("device", "cpu")
    model = load_whisper_model(model_size, device)
    all_segments = []
    for idx, (chunk_path, offset) in enumerate(chunks):
        segments, info = model.transcribe(
            chunk_path, language=None if language == "auto" else language,
            beam_size=5, vad_filter=True
        )
        for seg in segments:
            all_segments.append({
                "start": float(seg.start + offset),
                "end": float(seg.end + offset),
                "text": seg.text.strip()
            })
        os.remove(chunk_path)
        if progress:
            progress((idx + 1) / max(1, len(chunks)))
    return all_segments, duration

def stamp(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds//3600:02d}:{(seconds%3600)//60:02d}:{seconds%60:02d}"

def transcript_text(segments):
    return "\n".join(f"[{stamp(s['start'])}] {s['text']}" for s in segments)

def clean_sentences(text):
    return [x.strip() for x in re.split(r'(?<=[.!?])\s+|\n+', text) if len(x.strip()) > 20]

def extractive_summary(text, max_sentences=6):
    sentences = clean_sentences(text)
    if not sentences:
        return "Belum cukup teks untuk membuat ringkasan. Pastikan transkripsi berhasil."
    words = re.findall(r'\b[\w-]+\b', text.lower())
    stop = set("""yang dan di ke dari untuk dengan pada adalah itu ini dalam atau sebagai juga akan dapat oleh karena agar jika maka saat ketika""".split())
    freq = {}
    for w in words:
        if len(w) > 3 and w not in stop:
            freq[w] = freq.get(w, 0) + 1
    scored = []
    for i, s in enumerate(sentences):
        sw = re.findall(r'\b[\w-]+\b', s.lower())
        score = sum(freq.get(w, 0) for w in sw) / max(1, len(sw))
        scored.append((score, i, s))
    chosen = sorted(sorted(scored, reverse=True)[:max_sentences], key=lambda x: x[1])
    return "\n".join("• " + s for _, _, s in chosen)

def extract_key_terms(text, limit=10):
    stop = set("""yang dan di ke dari untuk dengan pada adalah itu ini dalam atau sebagai juga akan dapat oleh karena agar jika maka saat ketika serta lebih kurang suatu para""".split())
    words = re.findall(r'\b[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9-]{3,}\b', text.lower())
    freq = {}
    for w in words:
        if w not in stop:
            freq[w] = freq.get(w, 0) + 1
    return [w for w, _ in sorted(freq.items(), key=lambda x: (-x[1], x[0]))[:limit]]

def generate_quiz(text, terms, count=5):
    sentences = clean_sentences(text)
    questions = []
    for i, term in enumerate(terms[:count]):
        context = next((s for s in sentences if term.lower() in s.lower()), "")
        if not context:
            context = sentences[i % len(sentences)] if sentences else ""
        if not context:
            questions.append({"q": f"Apa istilah penting nomor {i+1} dalam materi?", "options": [term, "Tidak disebutkan", "Tidak relevan"], "answer": 0, "explanation": f"Istilah penting yang terdeteksi: {term}."})
            continue
        masked = re.sub(re.escape(term), "________", context, flags=re.I, count=1)
        distractors = [x for x in terms if x.lower() != term.lower()][:2]
        while len(distractors) < 2:
            distractors.append("Informasi lain")
        options = [term, distractors[0], distractors[1]]
        # Deterministic shuffle so answer index remains correct.
        rotate = i % 3
        options = options[rotate:] + options[:rotate]
        questions.append({
            "q": f"Lengkapi bagian kosong berdasarkan materi: {masked}",
            "options": options,
            "answer": options.index(term),
            "explanation": f"Jawaban: {term}. Konsep ini muncul dalam transkrip."
        })
    while len(questions) < count:
        questions.append({"q": "Apa langkah terbaik untuk memahami materi kuliah?", "options": ["Membaca dan meninjau catatan", "Mengabaikan materi", "Menghapus rekaman"], "answer": 0, "explanation": "Meninjau catatan membantu pemahaman."})
    return questions[:count]

def levenshtein(a, b):
    # Word-level edit distance
    a, b = a.split(), b.split()
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j-1] + (x != y)))
        prev = cur
    return prev[-1]

def word_edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(cur[-1] + 1, prev[j] + 1, prev[j-1] + (x != y)))
        prev = cur
    return prev[-1]

def wer(reference, hypothesis):
    ref = re.findall(r'\w+', reference.lower())
    hyp = re.findall(r'\w+', hypothesis.lower())
    if not ref:
        return None
    # word-level edit distance
    d = word_edit_distance(ref, hyp)
    return d / len(ref) * 100

def save_session(filename, duration, transcript, summary, terms, quiz):
    conn.execute("INSERT INTO sessions(filename,duration_seconds,transcript,summary,key_terms,quiz_json,created_at) VALUES(?,?,?,?,?,?,?)",
                 (filename, duration, transcript, summary, json.dumps(terms, ensure_ascii=False), json.dumps(quiz, ensure_ascii=False), datetime.now().isoformat(timespec="seconds")))
    conn.commit()


# ---------- FUTURISTIC DASHBOARD UI ----------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Plus+Jakarta+Sans:wght@500;600;700;800&display=swap');
:root{--bg:#070d20;--panel:#111d3b;--panel2:#15264c;--line:rgba(130,160,255,.20);--muted:#a8b7dc;--text:#f4f7ff;--cyan:#31c8ff;--purple:#923dff}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif}
.stApp{background:radial-gradient(ellipse at 82% 4%,rgba(29,93,219,.25),transparent 32%),radial-gradient(ellipse at 75% 75%,rgba(105,37,220,.12),transparent 30%),#070d20;color:var(--text)}
[data-testid="stHeader"]{background:transparent}
.block-container{max-width:1600px;padding:1.1rem 1.7rem 3rem}
h1,h2,h3{font-family:'Plus Jakarta Sans',sans-serif!important;color:#f7f8ff!important;letter-spacing:-.035em}
h2{font-size:1.45rem!important}h3{font-size:1.08rem!important}
p,label,.stMarkdown{color:#d7e1fa}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#0b1530,#080f23);border-right:1px solid rgba(100,140,255,.25)}
[data-testid="stSidebar"]>div{padding-top:1.2rem}
[data-testid="stSidebar"] *{color:#e2eaff}
[data-testid="stSidebar"] [data-testid="stRadio"] label{padding:.55rem .7rem;border-radius:12px;margin:3px 0}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover{background:rgba(98,119,255,.16)}
[data-testid="stFileUploader"]{background:rgba(20,38,79,.72);border:1px dashed rgba(99,142,255,.65);border-radius:18px;padding:12px}
[data-testid="stFileUploader"] section{background:transparent}
[data-testid="stAudio"]{background:#101d3b;border:1px solid var(--line);border-radius:14px;padding:8px}
.stButton>button,.stDownloadButton>button,[data-testid="stFormSubmitButton"] button{border:1px solid rgba(143,160,255,.25);border-radius:13px;color:white;font-weight:800;background:linear-gradient(105deg,#853cf5,#287cff);padding:.7rem 1rem;box-shadow:0 8px 26px rgba(71,75,255,.22);transition:.2s}
.stButton>button:hover,.stDownloadButton>button:hover,[data-testid="stFormSubmitButton"] button:hover{color:white;filter:brightness(1.12);transform:translateY(-1px)}
.stTextArea textarea,.stTextInput input,[data-baseweb="select"]>div{background:#0d1935!important;color:#f1f5ff!important;border:1px solid rgba(140,164,255,.24)!important;border-radius:11px!important}
[data-testid="stMetric"]{background:linear-gradient(145deg,#172b55,#101c3b);border:1px solid var(--line);padding:15px 18px;border-radius:16px}
[data-testid="stMetricLabel"]{color:#aebde0!important}[data-testid="stMetricValue"]{color:#6edcff!important;font-family:'Plus Jakarta Sans',sans-serif}
hr{border-color:rgba(130,160,255,.16);margin:1.2rem 0}
.hero{position:relative;overflow:hidden;padding:32px 34px 29px;border:1px solid rgba(118,145,255,.3);border-radius:25px;background:radial-gradient(circle at 86% 40%,rgba(35,123,255,.32),transparent 24%),radial-gradient(circle at 94% 80%,rgba(151,49,255,.30),transparent 25%),linear-gradient(115deg,#111d43,#101638 55%,#151448);box-shadow:0 22px 55px rgba(0,0,0,.2);margin-bottom:18px;min-height:205px}
.hero:after{content:'🎧';position:absolute;right:6%;top:14%;font-size:100px;filter:drop-shadow(0 0 24px #347dff);opacity:.95}
.hero-kicker{font-size:10px;letter-spacing:2px;text-transform:uppercase;color:#8ddfff;font-weight:800}
.hero-title{font-family:'Plus Jakarta Sans',sans-serif;font-size:clamp(30px,3.5vw,52px);line-height:1.12;font-weight:800;letter-spacing:-2px;margin:12px 0;color:white;max-width:760px}
.hero-title span{background:linear-gradient(90deg,#32baff,#9d5aff);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero-sub{color:#c4d2f0;font-size:14px;line-height:1.75;max-width:680px}
.feature{height:100%;min-height:112px;background:linear-gradient(145deg,rgba(24,43,83,.95),rgba(15,27,56,.96));border:1px solid var(--line);border-radius:16px;padding:15px 14px;transition:.2s}
.feature:hover{transform:translateY(-3px);border-color:rgba(93,194,255,.55)}
.feature-icon{font-size:25px;margin-bottom:8px}.feature-title{font-weight:800;color:#f6f8ff;font-size:13px;margin-bottom:4px}.feature-desc{color:#aebee0;font-size:10px;line-height:1.5}
.upload-panel{background:linear-gradient(110deg,rgba(17,40,91,.95),rgba(34,26,92,.95));border:1px dashed #806cff;border-radius:19px;padding:18px 20px;margin:8px 0 18px}
.kicker{font-size:10px;letter-spacing:1.8px;font-weight:800;color:#6edcff;text-transform:uppercase;margin-bottom:7px}
.panel{background:linear-gradient(145deg,rgba(18,33,67,.95),rgba(13,25,52,.95));border:1px solid var(--line);border-radius:17px;padding:16px 18px}
.small{font-size:12px;color:#aebde0;line-height:1.65}
[data-testid="stTabs"] button{color:#dce7ff!important;font-weight:700}
[data-testid="stTabs"] button[aria-selected="true"]{color:#8bdcff!important}
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("<div style='font-size:38px'>🎓</div><div style='font-family:Plus Jakarta Sans;font-size:20px;font-weight:800;color:#fff'>Smart Lecture<br><span style='color:#5ccaff'>Notes</span></div><div style='font-size:10px;color:#91a9d8;letter-spacing:1.5px;margin-top:4px'>AI STUDY ASSISTANT</div>", unsafe_allow_html=True)
    st.divider()
    page = st.radio("MENU UTAMA", ["🏠  Home", "📝  Transcript", "✨  Summary & Terms", "❓  Quiz", "📊  Evaluation", "⭐  Student Feedback", "📚  History"], label_visibility="visible")
    st.divider()
    st.markdown("**PENGATURAN AI**")
    language = st.selectbox("Bahasa audio", ["id", "en", "auto"], index=0, help="id = Indonesia, en = English, auto = deteksi otomatis")
    model_size = st.selectbox("Model Whisper", ["tiny", "base", "small", "medium"], index=2)
    chunk_minutes = st.selectbox("Panjang potongan audio", [3, 5, 10], index=1, format_func=lambda x:f"{x} menit")
    st.selectbox("Perangkat pemrosesan", ["cpu", "cuda"], index=0, key="device")
    st.markdown("<div class='panel' style='margin-top:18px'><div style='font-size:22px'>👑</div><b>Belajar lebih cerdas</b><div class='small'>Ubah rekaman kuliah menjadi catatan praktis dengan bantuan AI.</div></div>", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
 <div class="hero-kicker">✦ YOUR AI-POWERED STUDY ASSISTANT</div>
 <div class="hero-title">Smart <span>Lecture Notes</span></div>
 <div class="hero-sub">Upload audio perkuliahan, dapatkan transkrip akurat, ringkasan materi, istilah penting, dan kuis latihan — semuanya dalam satu tempat.</div>
</div>
""", unsafe_allow_html=True)

features = st.columns(5)
for col, icon, title, desc in zip(features, ["🎙️","📄","🔑","📝","📊"], ["Audio to Text","Smart Summary","Key Terms","Quiz Generator","Evaluation"], ["Transkrip audio otomatis","Poin penting secara instan","Temukan kata kunci","Latihan 5 soal materi","Ukur kualitas transkrip"]):
    with col:
        st.markdown(f'<div class="feature"><div class="feature-icon">{icon}</div><div class="feature-title">{title}</div><div class="feature-desc">{desc}</div></div>', unsafe_allow_html=True)

st.write("")
if page == "🏠  Home":
    st.markdown('<div class="upload-panel">', unsafe_allow_html=True)
    upload_left, upload_right = st.columns([1.7, 1])
    with upload_left:
        st.markdown('<div class="kicker">UPLOAD YOUR LECTURE AUDIO</div>', unsafe_allow_html=True)
        st.subheader("Unggah Rekaman Perkuliahan")
        st.markdown('<div class="small">Pilih file audio dari perangkat Anda. Format yang didukung: MP3, WAV, M4A, MPEG, WEBM, dan OGG.</div>', unsafe_allow_html=True)
        uploaded = st.file_uploader("Pilih file audio", type=["mp3","wav","m4a","mpeg","mpga","webm","ogg"], label_visibility="collapsed")
    with upload_right:
        st.markdown("<div style='font-size:48px;text-align:center;margin:10px 0'>☁️</div><div style='text-align:center;color:#c9d8ff;font-weight:700'>Audio Processing</div><div class='small' style='text-align:center'>Powered by Whisper AI</div>", unsafe_allow_html=True)
        if uploaded:
            if st.button("▶  Process Audio  →", type="primary", use_container_width=True):
                suffix = Path(uploaded.name).suffix or ".audio"
                audio_path = UPLOAD_DIR / f"current_upload{suffix}"
                audio_path.write_bytes(uploaded.getbuffer())
                bar = st.progress(0, text="Menyiapkan audio dan memuat model Whisper...")
                try:
                    with st.spinner("Model Whisper sedang disiapkan. Pemakaian pertama dapat membutuhkan waktu lebih lama..."):
                        segments, duration = transcribe_with_whisper(str(audio_path), model_size=model_size, language=language, chunk_minutes=chunk_minutes, progress=lambda p: bar.progress(p, text=f"Memproses audio: {int(p*100)}%"))
                    transcript = transcript_text(segments)
                    plain = " ".join(s["text"] for s in segments)
                    summary = extractive_summary(plain)
                    terms = extract_key_terms(plain)
                    quiz = generate_quiz(plain, terms)
                    st.session_state["result"] = {"filename":uploaded.name,"duration":duration,"segments":segments,"transcript":transcript,"plain":plain,"summary":summary,"terms":terms,"quiz":quiz}
                    save_session(uploaded.name,duration,transcript,summary,terms,quiz)
                    bar.progress(100, text="Selesai!")
                    st.success(f"Berhasil diproses · Durasi audio {stamp(duration)}")
                except Exception as e:
                    message = str(e).lower()
                    if "ffmpeg" in message or "ffprobe" in message or "file not found" in message:
                        st.error("FFmpeg/FFprobe belum terdeteksi. Pastikan folder bin FFmpeg sudah masuk PATH, lalu buka ulang VS Code.")
                    else:
                        st.error("Pemrosesan audio belum berhasil. Coba model Whisper yang lebih ringan (tiny/base).")
                    with st.expander("Lihat detail teknis"):
                        st.exception(e)
    st.markdown('</div>', unsafe_allow_html=True)
    if uploaded:
        st.audio(uploaded)
    st.markdown('<div class="kicker">YOUR STUDY WORKSPACE</div>', unsafe_allow_html=True)
    if "result" in st.session_state:
        r = st.session_state["result"]
        tab1, tab2, tab3, tab4 = st.tabs(["📝  Transcript", "📚  Summary", "🔑  Key Terms", "🏆  Quiz"])
        with tab1:
            st.caption(f"{r['filename']} · {stamp(r['duration'])}")
            st.text_area("Transcript Preview", r["transcript"], height=190)
            st.download_button("⬇ Unduh Transkrip", r["transcript"], file_name="transcript.txt")
        with tab2:
            st.markdown(r["summary"])
            st.download_button("⬇ Unduh Ringkasan", r["summary"], file_name="summary.txt")
        with tab3:
            st.write(" · ".join(r["terms"]))
            st.download_button("⬇ Unduh Key Terms", "\n".join(r["terms"]), file_name="key_terms.txt")
        with tab4:
            for i, q in enumerate(r["quiz"], 1):
                st.markdown(f"**{i}. {q['q']}**")
                st.caption("Pilihan: " + " | ".join(q["options"]))
    else:
        a,b,c = st.columns(3)
        a.metric("Audio Processing", "Ready", "Whisper AI")
        b.metric("Study Features", "5", "Transkrip · Ringkasan · Kuis")
        c.metric("Language", "Indonesia", "Multi-language")
        st.info("Hasil transkrip, ringkasan, istilah penting, dan kuis akan muncul di area ini setelah audio selesai diproses.")
elif page == "📝  Transcript":
    st.subheader("📝 Transkrip Audio")
    if "result" not in st.session_state: st.info("Belum ada hasil. Buka Home dan unggah rekaman terlebih dahulu.")
    else:
        r=st.session_state["result"]
        st.caption(f"{r['filename']} · {stamp(r['duration'])}")
        st.text_area("Hasil transkripsi bertimestamp",r["transcript"],height=480)
        st.download_button("⬇ Unduh transkrip",r["transcript"],file_name="transcript.txt")
elif page == "✨  Summary & Terms":
    st.subheader("✨ Ringkasan Materi")
    if "result" not in st.session_state: st.info("Belum ada hasil. Unggah rekaman melalui Home.")
    else:
        r=st.session_state["result"]
        st.markdown(r["summary"])
        st.download_button("⬇ Unduh ringkasan",r["summary"],file_name="summary.txt")
        st.divider(); st.subheader("🔑 Key Terms")
        cols=st.columns(2)
        for i,t in enumerate(r["terms"]): cols[i%2].markdown(f"• **{t}**")
        st.download_button("⬇ Unduh istilah penting","\n".join(r["terms"]),file_name="key_terms.txt")
elif page == "❓  Quiz":
    st.subheader("❓ Uji Pemahaman")
    if "result" not in st.session_state: st.info("Belum ada hasil. Unggah rekaman melalui Home.")
    else:
        r=st.session_state["result"]; submitted={}
        with st.form("quiz_form"):
            for i,q in enumerate(r["quiz"]):
                st.markdown(f"**{i+1}. {q['q']}**")
                submitted[i]=st.radio("Pilih jawaban",q["options"],key=f"quiz_{i}",index=None,label_visibility="collapsed")
            check=st.form_submit_button("Periksa Jawaban")
        if check:
            score=0
            for i,q in enumerate(r["quiz"]):
                if submitted[i] == q["options"][q["answer"]]: score+=1; st.success(f"Soal {i+1}: Benar")
                else: st.error(f"Soal {i+1}: Belum tepat. {q['explanation']}")
            st.metric("Nilai Anda",f"{score}/5")
elif page == "📊  Evaluation":
    st.subheader("📊 Evaluasi Akurasi Transkripsi (WER)")
    st.write("Masukkan transkrip referensi dan hasil model untuk membandingkan Word Error Rate.")
    reference=st.text_area("Transkrip referensi manual",height=140,key="reference")
    h1=st.text_area("Hasil model Whisper pertama",height=110,key="hyp1")
    h2=st.text_area("Hasil model Whisper kedua",height=110,key="hyp2")
    if st.button("Hitung WER"):
        if reference.strip() and h1.strip() and h2.strip():
            st.warning("Pastikan ketiga teks berasal dari potongan audio yang sama.")
            st.metric("WER model 1",f"{wer(reference,h1):.2f}%")
            st.metric("WER model 2",f"{wer(reference,h2):.2f}%")
        else: st.error("Isi ketiga kolom terlebih dahulu.")
elif page == "⭐  Student Feedback":
    st.subheader("⭐ Penilaian Ringkasan oleh Mahasiswa")
    st.write("Berikan penilaian terhadap kualitas ringkasan yang dihasilkan.")
    with st.form("rating_form"):
        student=st.text_input("Nama mahasiswa")
        rating=st.slider("Nilai kualitas ringkasan",1,5,3)
        feedback=st.text_area("Komentar (opsional)")
        send=st.form_submit_button("Kirim Penilaian")
    if send:
        if student.strip():
            conn.execute("INSERT INTO ratings(student_name,rating,feedback,created_at) VALUES(?,?,?,?)",(student.strip(),rating,feedback,datetime.now().isoformat(timespec="seconds"))); conn.commit()
            st.success("Terima kasih, penilaian berhasil disimpan.")
        else: st.error("Masukkan nama terlebih dahulu.")
    rows=conn.execute("SELECT COUNT(*), AVG(rating) FROM ratings").fetchone()
    a,b=st.columns(2); a.metric("Jumlah penilaian",rows[0] or 0); b.metric("Rata-rata nilai",f"{(rows[1] or 0):.1f}/5")
elif page == "📚  History":
    st.subheader("📚 Riwayat Pemrosesan")
    rows=conn.execute("SELECT filename,duration_seconds,created_at FROM sessions ORDER BY id DESC LIMIT 20").fetchall()
    if rows:
        for filename,duration,created in rows: st.markdown(f"**{filename or 'Audio'}** · {stamp(duration or 0)} · {created or '-'}")
    else: st.info("Belum ada rekaman yang diproses.")
st.markdown("<div style='text-align:center;color:#7186a8;font-size:10px;letter-spacing:1.4px;margin-top:48px'>SMART LECTURE NOTES · AI-POWERED STUDY ASSISTANT</div>",unsafe_allow_html=True)
