"""EYE Vision Studio - offline camera app.

Detection, tracking, people recognition, body points and motion - all on this computer.
There is no language model, no model file and no network call anywhere in this program:
the assistant in this app is a rule engine (brain.py) that reads the numbers produced by engine.py.

Start with run.bat (Windows) or ./run.sh (Linux/macOS).  Directly:  py -3.11 main.py
"""
import os, sys, json, time, queue, random, threading, csv
import tkinter as tk
from tkinter import ttk, filedialog
try:
    import cv2, numpy as np
except ImportError:
    print(f"EYE needs OpenCV and NumPy, which are not installed for: {sys.executable}", file=sys.stderr)
    print("Start EYE with run.bat (Windows) or ./run.sh (Linux/macOS), or run: py -3.11 bootstrap.py", file=sys.stderr)
    raise SystemExit(1)
from engine import (Core, AR_MAP, EN_NAMES, PALETTES, SKEL, color_for, draw_cv, beep, palette,
                    apply_cpu_budget)
from identity import clean_name
import eye_config
import phone
import brain
from game import PopGame

BASE = os.path.dirname(os.path.abspath(__file__))
APP_VERSION = "1.0.0"
DEVELOPER = "محمد السيد · M-Eleven"
import eye_log
import logging
LOG = logging.getLogger("eye")
EASY = "--easy" in sys.argv
CFG = os.path.join(BASE, "config.json")
BG, PANEL, FG, ACC, GOOD, GREY = "#0b1220", "#111a2e", "#e6edf7", "#22d3ee", "#22c55e", "#94a3b8"
MODES = ["all", "people", "objects", "motion", "faces", "heat", "game"]

# guide pages: asset file + two text keys, so the pictures in assets/ are part of the app
GUIDE = [("guide_people.png", "g1t", "g1b"), ("guide_objects.png", "g2t", "g2b"),
         ("guide_faces.png", "g3t", "g3b"), ("guide_motion.png", "g4t", "g4b"),
         ("guide_zones.png", "g5t", "g5b"), ("guide_heat.png", "g6t", "g6b"),
         ("guide_game.png", "g7t", "g7b"), ("guide_offline.png", "g8t", "g8b")]

S = {
 "en": dict(title="EYE Vision Studio", ptz="Auto-follow activity (virtual PTZ)", phone_host="Phone camera: address or link",
  phone_connect="Connect phone", phone_usb="Phone over USB (adb)", phone_connecting="Connecting to phone",
  src_live="Live", src_off="Offline", src_recon="Reconnecting…", src_lost="Signal lost",
  timing_line="Source: {src} · delay {lat} ms · inference {inf} ms · PTZ {ptz}",
  p_person="Person", zone_draw="Draw alert zone", zone_clear="Clear zones",
  zone_hint="Drag on the picture to draw a zone; a person entering it is logged as an event.",
  speed="Speed", sp_balanced="Balanced", sp_fast="Fast (half the detections)", sp_accurate="Accurate",
  home="Home", hm_title="EYE Vision Studio", hm_sub="Point the camera. Press a button. Done.",
  hm_look="What should I show?", hm_watch="Watch all", hm_people="People", hm_objects="Objects",
  hm_motion="Movement", hm_game="Play game", hm_snap="📸 Take photo", hm_rec="● Record",
  hm_enroll="Remember my face", hm_save="Save", hm_ask="Ask about the scene", hm_send="Ask",
  hm_cam_on="Camera on", hm_cam_off="No camera", hm_people_n="Saved faces", hm_rules="built-in rules",
  control="Control", assistant="Assistant", people="People", guide="Guide", events="Events",
  mode="Mode", m_all="All", m_people="People", m_objects="Objects", m_motion="Motion", m_faces="Faces",
  m_heat="Heatmap", m_game="Game",
  trails="Trails", line="Count line", radar="Radar", alarm="Alarm", mirror="Mirror", heatov="Heat overlay",
  names="Names above heads", skel="Body points", alarm_unk="Alarm only for unknown", palette="Display palette",
  focus="Focus on", allcls="Everything", conf="Confidence", snap="Snapshot", rec="Record", recstop="Stop rec",
  cam="Next camera", file="Open video", pause="Pause", lang="العربية", credits="Credits", export="Export log CSV",
  describe="Describe scene", send="Send", you="You", brain="Assistant",
  p_name="Person name", p_cap="Enroll face from camera", p_photo="Enroll from photo…", p_del="Delete selected",
  p_thr="Match threshold", p_auto="Automatic", p_list="Enrolled people", p_none="No face in the camera right now",
  p_nofile="Write a name first", p_added="Enrolled", p_deleted="Deleted", p_seen="seen", p_backend="Face engine",
  p_sface="SFace (accurate)", p_lbp="Haar + LBP (built-in, approximate)",
  p_hint="Tip: enroll 3-5 photos in good light, looking at the camera. Unknown faces stay grey.",
  p_warn="Built-in fallback is approximate. Add the SFace models in models/ for reliable names (models/README.txt).",
  p_unknown="Unknown", p_samples="samples", p_last="last seen", p_never="never",
  nocam="No camera found.\nPress V to open a video file.", intruder="PERSON DETECTED",
  g_start="Move your hands to pop bubbles!\nClick or press Space to start", g_over="Time's up! Score",
  g_score="Score", g_best="Best", g_new="NEW BEST", appeared="appeared", left="left", cin="crossed IN",
  cout="crossed OUT", saved="Saved", camfail="Camera not available", s_fps="FPS (cam / detect)",
  s_people="People", s_objects="Objects", s_motion="Motion", s_line="Line (in / out)", s_model="Model",
  basic="built-in (put a YOLO .onnx in models/ for names)", c_dev="Developer",
  c_built="Built with", c_off="100% offline - nothing leaves your device",
  c_engine="Engine: pure OpenCV + NumPy (no model file, no cloud, no network)",
  pal_normal="Normal", pal_infrared="Infrared", pal_uv="UV / Violet", pal_thermal="Thermal", pal_night="Night vision",
  a_intro="This assistant is a rule engine: it reads the live numbers from the engine and answers instantly.\n"
          "No model, no model file, no internet. Try: how many people? · who is there? · what is moving?",
  a_hint="Ask, or give a command", a_ctl="Commands can control the app", a_applied="Applied", failed="Failed",
  g1t="People", g1b="Every person gets a number that stays with them. Names appear above the head when the face is enrolled.",
  g2t="Objects", g2b="80 object types from a local YOLO .onnx model. Without it the app still finds people and faces.",
  g3t="Faces", g3b="Enroll a face from the camera or a photo. Unknown faces stay grey; known faces show a check mark.",
  g4t="Movement", g4b="Motion is computed on every frame at low resolution, so it is fast even on a 2-core laptop.",
  g5t="Zones and counting", g5b="Drag a zone on the picture, or use the counting line: entries and exits are logged and exported to CSV.",
  g6t="Heatmap and palettes", g6b="A decaying heat map shows where activity happened. Infrared, thermal, UV and night are display filters only.",
  g7t="Motion Pop game", g7b="Pop the bubbles with your hands: the motion mask is the controller. Gold +30, bomb -25.",
  g8t="Fully offline", g8b="No model file, no account, no upload. Everything runs on this device; unplug the network and it still works.",
  guide_prev="◀ Back", guide_next="Next ▶", guide_page="{a} / {b}"),
 "ar": dict(title="EYE ستوديو الرؤية", ptz="تتبع النشاط تلقائيًا (PTZ افتراضي)", phone_host="الهاتف كاميرا: العنوان أو الرابط",
  phone_connect="اتصل بالهاتف", phone_usb="الهاتف عن طريق USB (adb)", phone_connecting="بيتصل بالهاتف",
  src_live="شغّال", src_off="مفصول", src_recon="بيعيد الاتصال…", src_lost="الإشارة قطعت",
  timing_line="المصدر: {src} · التأخير {lat} ms · الكشف {inf} ms · PTZ {ptz}",
  p_person="شخص", zone_draw="ارسم منطقة تنبيه", zone_clear="امسح المناطق",
  zone_hint="اسحب على الصورة لترسم منطقة؛ أي شخص يدخلها بيتسجل كحدث.",
  speed="السرعة", sp_balanced="متوازن", sp_fast="سريع (نص الكشف)", sp_accurate="دقيق",
  home="الرئيسية", hm_title="EYE ستوديو الرؤية", hm_sub="وجّه الكاميرا واضغط زرار. خلاص.",
  hm_look="عايز أشوف إيه؟", hm_watch="مراقبة الكل", hm_people="أشخاص", hm_objects="أجسام",
  hm_motion="حركة", hm_game="العب لعبة", hm_snap="📸 صورة", hm_rec="● تسجيل", hm_enroll="سجّل وشي",
  hm_save="احفظ", hm_ask="اسأل عن المشهد", hm_send="اسأل", hm_cam_on="الكاميرا شغالة", hm_cam_off="مفيش كاميرا",
  hm_people_n="وشوش متسجلة", hm_rules="أوامر مدمجة",
  control="التحكم", assistant="المساعد", people="الأشخاص", guide="الدليل", events="الأحداث",
  mode="الوضع", m_all="الكل", m_people="أشخاص", m_objects="أجسام", m_motion="حركة", m_faces="وشوش",
  m_heat="خريطة حرارة", m_game="لعبة",
  trails="مسارات", line="خط العدّ", radar="رادار", alarm="إنذار", mirror="مراية", heatov="طبقة الحرارة",
  names="الأسماء فوق الرؤوس", skel="نقاط الجسم", alarm_unk="الإنذار للغرباء بس", palette="فلتر العرض",
  focus="ركّز على", allcls="كل حاجة", conf="الدقة", snap="لقطة", rec="تسجيل", recstop="إيقاف التسجيل",
  cam="الكاميرا التالية", file="فتح فيديو", pause="إيقاف مؤقت", lang="English", credits="الشكر والحقوق",
  export="تصدير السجل CSV", describe="صف المشهد", send="إرسال", you="أنت", brain="المساعد",
  p_name="اسم الشخص", p_cap="سجّل الوش من الكاميرا", p_photo="سجّل من صورة…", p_del="احذف المختار",
  p_thr="دقة المطابقة", p_auto="تلقائي", p_list="الأشخاص المسجلين", p_none="مفيش وش قدام الكاميرا دلوقتي",
  p_nofile="اكتب الاسم الأول", p_added="اتسجّل", p_deleted="اتحذف", p_seen="ظهر", p_backend="محرك الوجوه",
  p_sface="SFace (دقيق)", p_lbp="Haar + LBP (مدمج، تقريبي)",
  p_hint="نصيحة: سجّل 3 لـ5 صور في إضاءة كويسة وبصّ للكاميرا. الوشوش الغريبة بتفضل رمادي.",
  p_warn="الطريقة المدمجة تقريبية. حط موديلات SFace في models/ علشان الأسماء تبقى مضمونة (شوف models/README.txt).",
  p_unknown="غريب", p_samples="عينة", p_last="آخر ظهور", p_never="ماظهرش",
  nocam="مفيش كاميرا.\nاضغط V لفتح فيديو.", intruder="تم رصد شخص",
  g_start="حرّك إيدك علشان تفرقع الفقاعات!\nاضغط أو Space للبداية", g_over="خلص الوقت! النتيجة",
  g_score="النتيجة", g_best="الأفضل", g_new="رقم قياسي", appeared="ظهر", left="مشي", cin="عدّى للداخل",
  cout="عدّى للخارج", saved="اتحفظ", camfail="الكاميرا مش متاحة", s_fps="الإطارات (كاميرا / كشف)",
  s_people="أشخاص", s_objects="أجسام", s_motion="الحركة", s_line="الخط (دخول / خروج)", s_model="الموديل",
  basic="مدمج (حط ملف YOLO .onnx في models/ علشان أسماء الأجسام)", c_dev="المطوّر",
  c_built="اتعمل بـ", c_off="شغال Offline 100% - مفيش حاجة بتخرج من جهازك",
  c_engine="المحرك: OpenCV + NumPy خالص (مفيش ملف موديل، مفيش سحابة، مفيش نت)",
  pal_normal="عادي", pal_infrared="تحت الحمراء", pal_uv="بنفسجي (UV)", pal_thermal="حراري", pal_night="رؤية ليلية",
  a_intro="المساعد ده محرك قواعد: بيقرا الأرقام الحية من المحرك ويرد فورًا.\nمفيش نموذج، مفيش موديل، مفيش نت. جرّب: كام شخص؟ · مين موجود؟ · إيه اللي بيتحرك؟",
  a_hint="اسأل أو اكتب أمر", a_ctl="الأوامر تتحكم في التطبيق", a_applied="اتطبّق", failed="فشل",
  g1t="الأشخاص", g1b="كل شخص بياخد رقم ثابت معاه، والاسم بيظهر فوق راسه لو الوش متسجل.",
  g2t="الأجسام", g2b="80 نوع جسم من موديل YOLO .onnx محلي. من غيره البرنامج بيلاقي الأشخاص والوشوش.",
  g3t="الوشوش", g3b="سجّل وش من الكاميرا أو من صورة. الوش الغريب بيفضل رمادي، والمعروف بيظهر بعلامة ✓.",
  g4t="الحركة", g4b="الحركة بتتحسب كل إطار بدقة صغيرة، فبتفضل سريعة حتى على لابتوب 2 cores.",
  g5t="المناطق والعدّ", g5b="ارسم منطقة على الصورة أو استخدم خط العدّ: الدخول والخروج بيتسجلوا ويتصدّروا CSV.",
  g6t="خريطة الحرارة والفلاتر", g6b="خريطة حرارة بتوضح مكان النشاط. تحت الحمراء والحراري والبنفسجي والليلي فلاتر عرض بس.",
  g7t="لعبة Motion Pop", g7b="فرقع الفقاعات بإيدك: قناع الحركة هو الكنترولر. الذهبي +30 والقنبلة -25.",
  g8t="Offline بالكامل", g8b="مفيش ملف موديل، مفيش حساب، مفيش رفع. كل حاجة على الجهاز، ولو فصلت النت بيفضل شغال.",
  guide_prev="◀ السابق", guide_next="التالي ▶", guide_page="{a} / {b}"),
}


def load_cfg():
    return eye_config.load(CFG)


class App:
    def __init__(s):
        s.cfg = load_cfg()
        s.lang = s.cfg["lang"] if s.cfg["lang"] in S else "en"
        s.q = queue.Queue(); s.ev_log = []; s.logv = -1
        s.root = tk.Tk(); s.root.geometry("1040x720" if EASY else "1320x780")
        s.root.minsize(900, 600); s.root.configure(bg=BG)
        try:
            s._icon = tk.PhotoImage(file=os.path.join(BASE, "assets", "eye.png"))
            s.root.iconphoto(True, s._icon)
        except Exception:
            pass
        apply_cpu_budget(s.cfg.get("cv_threads", 2))
        s.core = Core(BASE)
        s.core.conf = s.cfg["conf"]; s.core.palette = s.cfg["palette"]
        s.core.set_speed(s.cfg["speed"])
        if s.cfg["face_t"]:
            s.core.face.threshold = s.cfg["face_t"]
        s.cam = s.cfg["camera"]; s.cam_ok = s.core.open(s.cam)
        s.game = PopGame(s.cfg["best"])
        s.img_id = None; s.photo = None; s.geo = None; s.flash = 0; s.last_beep = 0
        s.last_stat = 0; s.last_fid = -1
        s.tw = []
        s.answer = ""
        s.build()
        if EASY:
            s.build_easy()
        s.apply_lang(); s.refresh_people()
        s.root.bind("<Key>", s.on_key); s.root.protocol("WM_DELETE_WINDOW", s.close)
        s.tick()

    def tr(s, k):
        return S[s.lang].get(k, S["en"].get(k, k))

    def name(s, label):
        return AR_MAP.get(label, label) if s.lang == "ar" else label

    def reg(s, w, key):
        s.tw.append((w, key)); return w

    def toggle(s, parent, var, key, cmd=None):
        return s.reg(ttk.Checkbutton(parent, variable=var, command=cmd), key)

    # ------------------------------------------------------------- build
    def build(s):
        st = ttk.Style(); st.theme_use("clam")
        st.configure("TFrame", background=PANEL); st.configure("TLabel", background=PANEL, foreground=FG)
        st.configure("TNotebook", background=BG, borderwidth=0)
        st.configure("TNotebook.Tab", background=PANEL, foreground=FG, padding=(10, 6))
        st.map("TNotebook.Tab", background=[("selected", "#1e293b")], foreground=[("selected", ACC)])
        for w in ("TCheckbutton", "TRadiobutton"):
            st.configure(w, background=PANEL, foreground=FG); st.map(w, background=[("active", "#1e293b")])
        st.configure("TButton", background="#1e293b", foreground=FG, padding=5)
        st.map("TButton", background=[("active", "#0e7490")])
        main = tk.Frame(s.root, bg=BG); main.pack(fill="both", expand=True)
        s.cv = tk.Canvas(main, bg="#000", highlightthickness=0); s.cv.pack(side="left", fill="both", expand=True)
        s.cv.bind("<ButtonPress-1>", s.on_click)
        s.cv.bind("<B1-Motion>", s.on_drag)
        s.cv.bind("<ButtonRelease-1>", s.on_release)
        side = tk.Frame(main, bg=PANEL, width=390); side.pack(side="right", fill="y"); side.pack_propagate(False)
        s.nb = ttk.Notebook(side); s.nb.pack(fill="both", expand=True)
        f1, f2, f3, f4, f5 = (ttk.Frame(s.nb) for _ in range(5))
        for f in (f1, f2, f3, f4, f5):
            s.nb.add(f, text="")
        s.build_control(f1); s.build_assistant(f2); s.build_people(f3); s.build_guide(f4); s.build_events(f5)

    def build_control(s, f):
        s.mode = tk.StringVar(value="all")
        s.reg(ttk.Label(f, font=("Segoe UI", 11, "bold"), foreground=ACC), "mode").pack(anchor="w", padx=10, pady=(8, 2))
        g = ttk.Frame(f); g.pack(fill="x", padx=10)
        for i, m in enumerate(MODES):
            s.reg(ttk.Radiobutton(g, variable=s.mode, value=m, command=s.on_mode), "m_" + m).grid(row=i // 2, column=i % 2, sticky="w", padx=4)
        g2 = ttk.Frame(f); g2.pack(fill="x", padx=10, pady=4)
        s.v_trails, s.v_line, s.v_radar, s.v_alarm = (tk.BooleanVar(value=v) for v in (True, False, True, False))
        s.v_mirror, s.v_heat = tk.BooleanVar(value=True), tk.BooleanVar(value=False)
        s.v_names = tk.BooleanVar(value=bool(s.cfg["names"]))
        s.v_skel, s.v_alarm_unk = tk.BooleanVar(value=bool(s.cfg["skel"])), tk.BooleanVar(value=bool(s.cfg["alarm_unk"]))
        pairs = [(s.v_trails, "trails"), (s.v_line, "line"), (s.v_radar, "radar"), (s.v_alarm, "alarm"),
                 (s.v_mirror, "mirror"), (s.v_heat, "heatov"), (s.v_names, "names"), (s.v_skel, "skel"),
                 (s.v_alarm_unk, "alarm_unk")]
        for i, (v, k) in enumerate(pairs):
            cmd = (lambda: setattr(s.core, "mirror", s.v_mirror.get())) if k == "mirror" else None
            s.toggle(g2, v, k, cmd).grid(row=i // 2, column=i % 2, sticky="w", padx=4, pady=1)
        s.reg(ttk.Label(f), "palette").pack(anchor="w", padx=10, pady=(6, 0))
        s.pal_cb = ttk.Combobox(f, state="readonly", values=[s.tr("pal_" + p) for p in PALETTES])
        s.pal_cb.current(PALETTES.index(s.core.palette) if s.core.palette in PALETTES else 0)
        s.pal_cb.bind("<<ComboboxSelected>>", lambda e: s.set_palette(PALETTES[s.pal_cb.current()]))
        s.pal_cb.pack(fill="x", padx=10)
        s.reg(ttk.Label(f), "speed").pack(anchor="w", padx=10, pady=(6, 0))
        s.speed_cb = ttk.Combobox(f, state="readonly", values=[s.tr("sp_balanced"), s.tr("sp_fast"), s.tr("sp_accurate")])
        s.speed_cb.current(["balanced", "fast", "accurate"].index(s.cfg["speed"]) if s.cfg["speed"] in ("balanced", "fast", "accurate") else 0)
        s.speed_cb.bind("<<ComboboxSelected>>", lambda e: s.set_speed(["balanced", "fast", "accurate"][s.speed_cb.current()]))
        s.speed_cb.pack(fill="x", padx=10)
        zb = ttk.Frame(f); zb.pack(fill="x", padx=10, pady=(6, 0))
        s.zone_mode = tk.BooleanVar(value=False)
        s.toggle(zb, s.zone_mode, "zone_draw").pack(side="left")
        s.reg(ttk.Button(zb, command=s.clear_zones), "zone_clear").pack(side="right")
        s.zone_start = None; s.zone_now = None
        s.reg(ttk.Label(f, wraplength=340, foreground=GREY), "zone_hint").pack(anchor="w", padx=10)
        s.v_ptz = tk.BooleanVar(value=bool(s.cfg["ptz"]))
        s.toggle(f, s.v_ptz, "ptz", s.on_ptz).pack(anchor="w", padx=10, pady=(4, 0))
        s.reg(ttk.Label(f), "phone_host").pack(anchor="w", padx=10, pady=(6, 0))
        ph = ttk.Frame(f); ph.pack(fill="x", padx=10)
        s.phone_v = tk.StringVar(value=s.cfg["phone_url"])
        s.phone_e = tk.Entry(ph, textvariable=s.phone_v, bg="#1e293b", fg=FG, insertbackground=FG, bd=0)
        s.phone_e.pack(side="left", fill="x", expand=True, ipady=3)
        s.reg(ttk.Button(ph, command=s.connect_phone), "phone_connect").pack(side="left", padx=4)
        s.reg(ttk.Button(f, command=s.connect_usb), "phone_usb").pack(anchor="w", padx=10, pady=2)
        s.reg(ttk.Label(f), "focus").pack(anchor="w", padx=10, pady=(6, 0))
        s.cb = ttk.Combobox(f, state="readonly"); s.cb.pack(fill="x", padx=10)
        s.reg(ttk.Label(f), "conf").pack(anchor="w", padx=10, pady=(4, 0))
        s.sc = ttk.Scale(f, from_=.2, to=.9, value=s.cfg["conf"], command=lambda v: setattr(s.core, "conf", float(v)))
        s.sc.pack(fill="x", padx=10)
        s.stats = ttk.Label(f, justify="left", font=("Consolas", 9)); s.stats.pack(anchor="w", padx=10, pady=6)
        g3 = ttk.Frame(f); g3.pack(fill="x", padx=10)
        s.btn_rec = s.reg(ttk.Button(g3, command=s.toggle_rec), "rec")
        btns = (("snap", s.snapshot), ("rec", None), ("cam", s.next_cam), ("file", s.open_file),
                ("pause", s.toggle_pause), ("lang", s.toggle_lang), ("credits", s.credits), ("export", s.export_csv))
        for i, (k, cmd) in enumerate(btns):
            b = s.btn_rec if k == "rec" else s.reg(ttk.Button(g3, command=cmd), k)
            b.grid(row=i // 2, column=i % 2, sticky="ew", padx=2, pady=2)
        g3.columnconfigure(0, weight=1); g3.columnconfigure(1, weight=1)

    def build_assistant(s, f):
        s.reg(ttk.Label(f, wraplength=350, justify="left", foreground=GREY), "a_intro").pack(anchor="w", padx=10, pady=(8, 6))
        s.log = tk.Text(f, height=10, wrap="word", bg="#0a1020", fg=FG, bd=0, state="disabled", font=("Segoe UI", 10))
        s.log.pack(fill="both", expand=True, padx=10, pady=4)
        s.log.tag_config("you", foreground=ACC); s.log.tag_config("ai", foreground="#86efac")
        s.entry = tk.Entry(f, bg="#1e293b", fg=FG, insertbackground=FG, bd=0)
        s.entry.pack(fill="x", padx=10, ipady=5)
        s.entry.bind("<Return>", lambda e: s.ask())
        g4 = ttk.Frame(f); g4.pack(fill="x", padx=10, pady=6)
        s.reg(ttk.Button(g4, command=lambda: s.ask(s.tr("describe"))), "describe").pack(side="left", expand=True, fill="x", padx=2)
        s.reg(ttk.Button(g4, command=s.ask), "send").pack(side="left", expand=True, fill="x", padx=2)
        s.v_ctl = tk.BooleanVar(value=bool(s.cfg["assist_control"]))
        s.toggle(f, s.v_ctl, "a_ctl", s.save_ctl).pack(anchor="w", padx=10, pady=(0, 4))
        s.reg(ttk.Label(f, wraplength=350, justify="left", foreground=GREY), "a_hint").pack(anchor="w", padx=10)

    def build_people(s, f):
        s.reg(ttk.Label(f), "p_name").pack(anchor="w", padx=10, pady=(8, 0))
        s.name_e = tk.Entry(f, bg="#1e293b", fg=FG, insertbackground=FG, bd=0)
        s.name_e.pack(fill="x", padx=10, ipady=4)
        r = ttk.Frame(f); r.pack(fill="x", padx=10, pady=6)
        r.columnconfigure(0, weight=1); r.columnconfigure(1, weight=1)
        s.reg(ttk.Button(r, command=s.enroll_cam), "p_cap").grid(row=0, column=0, sticky="ew", padx=2, pady=2)
        s.reg(ttk.Button(r, command=s.enroll_photo), "p_photo").grid(row=0, column=1, sticky="ew", padx=2, pady=2)
        s.reg(ttk.Label(f, wraplength=360, justify="left"), "p_list").pack(anchor="w", padx=10)
        s.people_lb = tk.Listbox(f, height=8, bg="#0a1020", fg=FG, bd=0, highlightthickness=0,
                                 selectbackground="#0e7490", font=("Segoe UI", 10))
        s.people_lb.pack(fill="both", expand=True, padx=10, pady=4)
        s.reg(ttk.Button(f, command=s.del_person), "p_del").pack(anchor="w", padx=10, pady=2)
        s.face_lbl = ttk.Label(f, wraplength=360, justify="left", font=("Consolas", 9))
        s.face_lbl.pack(anchor="w", padx=10, pady=2)
        s.auto_t = tk.BooleanVar(value=not s.cfg["face_t"])
        s.toggle(f, s.auto_t, "p_auto", s.thr_mode).pack(anchor="w", padx=10)
        s.reg(ttk.Label(f), "p_thr").pack(anchor="w", padx=10)
        s.thr_sc = ttk.Scale(f, from_=.2, to=.95, value=s.cfg["face_t"] or .5, command=s.thr_move)
        s.thr_sc.pack(fill="x", padx=10)
        s.reg(ttk.Label(f, wraplength=360, justify="left", foreground=GREY), "p_hint").pack(anchor="w", padx=10, pady=6)

    def build_guide(s, f):
        """Guide tab: the pictures in assets/ are part of the app (no internet, so they are shipped files)."""
        s.g_idx = 0
        s.g_img = ttk.Label(f)
        s.g_img.pack(padx=10, pady=(10, 4))
        s.g_title = ttk.Label(f, font=("Segoe UI", 12, "bold"), foreground=ACC, wraplength=350, justify="left")
        s.g_title.pack(anchor="w", padx=12)
        s.g_text = ttk.Label(f, wraplength=350, justify="left", foreground=GREY)
        s.g_text.pack(anchor="w", padx=12, pady=(2, 8))
        nav = ttk.Frame(f); nav.pack(fill="x", padx=10)
        s.g_prev = s.reg(ttk.Button(nav, command=lambda: s.guide_step(-1)), "guide_prev")
        s.g_prev.pack(side="left", expand=True, fill="x", padx=2)
        s.g_next = s.reg(ttk.Button(nav, command=lambda: s.guide_step(1)), "guide_next")
        s.g_next.pack(side="left", expand=True, fill="x", padx=2)
        s.g_page = ttk.Label(f, foreground="#64748b"); s.g_page.pack(pady=6)

    def build_easy(s):
        """Easy App: same engine, one home screen with big buttons."""
        h = ttk.Frame(s.nb); s.home = h; s.nb.add(h, text="")
        for i in (0, 1, 2, 4):
            s.nb.hide(i)
        s.nb.select(h)
        wrap = ttk.Frame(h); wrap.pack(fill="both", expand=True, padx=14, pady=8)
        try:
            poster = tk.PhotoImage(file=os.path.join(BASE, "assets", "poster.png"))
            k = max(1, (poster.width() + 359) // 360)
            s._poster_img = poster.subsample(k, k)
            ttk.Label(wrap, image=s._poster_img).pack(anchor="w", pady=(0, 6))
        except Exception:
            pass
        s.reg(ttk.Label(wrap, font=("Segoe UI", 16, "bold"), foreground=ACC), "hm_title").pack(anchor="w")
        s.reg(ttk.Label(wrap, foreground=GREY, wraplength=380, justify="left"), "hm_sub").pack(anchor="w", pady=(0, 6))
        s.hm_status = ttk.Label(wrap, wraplength=380, justify="left", font=("Segoe UI", 10))
        s.hm_status.pack(anchor="w", pady=(0, 8))
        s.reg(ttk.Label(wrap, font=("Segoe UI", 11, "bold")), "hm_look").pack(anchor="w")
        g = ttk.Frame(wrap); g.pack(fill="x", pady=(2, 8))
        for i, (k, m) in enumerate((("hm_watch", "all"), ("hm_people", "people"), ("hm_objects", "objects"),
                                    ("hm_motion", "motion"), ("hm_game", "game"))):
            s.reg(ttk.Button(g, command=lambda m=m: s.set_mode(m)), k).grid(row=i // 2, column=i % 2, sticky="ew", padx=3, pady=3)
        g.columnconfigure(0, weight=1); g.columnconfigure(1, weight=1)
        pg = ttk.Frame(wrap); pg.pack(fill="x", pady=(0, 8))
        for i, p in enumerate(PALETTES):
            s.reg(ttk.Button(pg, command=lambda p=p: s.set_palette_easy(p)), "pal_" + p).grid(row=i // 3, column=i % 3, sticky="ew", padx=2, pady=2)
        for c in range(3):
            pg.columnconfigure(c, weight=1)
        tg = ttk.Frame(wrap); tg.pack(fill="x")
        for i, (v, k) in enumerate(((s.v_names, "names"), (s.v_alarm, "alarm"), (s.v_skel, "skel"), (s.v_trails, "trails"))):
            s.toggle(tg, v, k).grid(row=i // 2, column=i % 2, sticky="w", padx=2)
        s.v_fast = tk.BooleanVar(value=s.cfg["speed"] == "fast")
        s.toggle(tg, s.v_fast, "sp_fast", lambda: s.set_speed("fast" if s.v_fast.get() else "balanced")).grid(row=2, column=0, columnspan=2, sticky="w", padx=2)
        s.toggle(tg, s.v_ptz, "ptz", s.on_ptz).grid(row=3, column=0, columnspan=2, sticky="w", padx=2)
        pr = ttk.Frame(wrap); pr.pack(fill="x", pady=(4, 0))
        s.hm_phone = tk.Entry(pr, textvariable=s.phone_v, bg="#1e293b", fg=FG, insertbackground=FG, bd=0)
        s.hm_phone.pack(side="left", fill="x", expand=True, ipady=3)
        s.reg(ttk.Button(pr, command=s.connect_phone), "phone_connect").pack(side="left", padx=4)
        ag = ttk.Frame(wrap); ag.pack(fill="x", pady=8)
        s.reg(ttk.Button(ag, command=s.snapshot), "hm_snap").pack(side="left", expand=True, fill="x", padx=2)
        s.home_rec = s.reg(ttk.Button(ag, command=s.toggle_rec), "hm_rec")
        s.home_rec.pack(side="left", expand=True, fill="x", padx=2)
        s.reg(ttk.Label(wrap, font=("Segoe UI", 11, "bold")), "hm_enroll").pack(anchor="w", pady=(4, 0))
        er = ttk.Frame(wrap); er.pack(fill="x", pady=2)
        s.hm_name = tk.Entry(er, bg="#1e293b", fg=FG, insertbackground=FG, bd=0)
        s.hm_name.pack(side="left", fill="x", expand=True, ipady=4)
        s.reg(ttk.Button(er, command=s.easy_enroll), "hm_save").pack(side="left", padx=4)
        s.reg(ttk.Label(wrap, font=("Segoe UI", 11, "bold")), "hm_ask").pack(anchor="w", pady=(8, 0))
        ar = ttk.Frame(wrap); ar.pack(fill="x", pady=2)
        s.hm_ask_e = tk.Entry(ar, bg="#1e293b", fg=FG, insertbackground=FG, bd=0)
        s.hm_ask_e.pack(side="left", fill="x", expand=True, ipady=4)
        s.hm_ask_e.bind("<Return>", lambda e: s.easy_ask())
        s.reg(ttk.Button(ar, command=s.easy_ask), "hm_send").pack(side="left", padx=4)
        s.hm_answer = ttk.Label(wrap, wraplength=380, justify="left", foreground="#86efac", font=("Segoe UI", 10))
        s.hm_answer.pack(anchor="w", pady=8)

    def build_events(s, f):
        s.lb = tk.Listbox(f, bg="#0a1020", fg=FG, bd=0, highlightthickness=0, font=("Segoe UI", 10))
        s.lb.pack(fill="both", expand=True, padx=8, pady=8)

    # ------------------------------------------------------------- language
    def apply_lang(s):
        s.root.title(f"{s.tr('title')} {APP_VERSION}")
        for w, k in s.tw:
            w.config(text=s.tr(k))
        for i, k in enumerate(("control", "assistant", "people", "guide", "events")):
            s.nb.tab(i, text=s.tr(k))
        idx = max(0, s.cb.current()); s.cb["values"] = [s.tr("allcls")] + [s.name(l) for l in EN_NAMES]; s.cb.current(idx)
        s.pal_cb["values"] = [s.tr("pal_" + p) for p in PALETTES]
        s.pal_cb.current(PALETTES.index(s.core.palette) if s.core.palette in PALETTES else 0)
        if hasattr(s, "speed_cb"):
            s.speed_cb["values"] = [s.tr("sp_balanced"), s.tr("sp_fast"), s.tr("sp_accurate")]
        s.btn_rec.config(text=s.tr("recstop") if s.core.rec_path else s.tr("rec"))
        if hasattr(s, "home"):
            s.nb.tab(s.home, text=s.tr("home"))
        s.guide_show(); s.thr_mode(); s.refresh_people()

    def toggle_lang(s):
        s.lang = "ar" if s.lang == "en" else "en"; s.cfg["lang"] = s.lang; s.apply_lang()

    def save_ctl(s):
        s.cfg["assist_control"] = bool(s.v_ctl.get())

    def on_ptz(s):
        s.core.set_ptz(s.v_ptz.get()); s.cfg["ptz"] = bool(s.v_ptz.get())

    # --------------------------------------------------------------- camera
    def connect_phone(s):
        raw = s.phone_v.get().strip()
        try:
            url = raw if "://" in raw else phone.stream_url(raw, s.cfg["phone_preset"])
        except ValueError as e:
            s.event(str(e)); return
        ok, msg = phone.validate(url)
        if not ok:
            s.event(msg); return
        s.cfg["phone_url"] = phone.redact(raw) if "://" in raw else raw
        s.event(f"{s.tr('phone_connecting')}: {phone.redact(url)}")

        def w():
            good = s.core.open(url, "stream")
            s.q.put(lambda: s.event(s.tr("src_live") if good else s.tr("src_off")))
        threading.Thread(target=w, daemon=True).start()

    def connect_usb(s):
        def w():
            try:
                url = phone.adb_forward(4747)
            except Exception as ex:
                LOG.warning("USB phone: %s", ex)
                s.q.put(lambda: s.event(f"USB: {ex}")); return
            good = s.core.open(url, "stream")
            s.q.put(lambda: s.event(s.tr("src_live") if good else s.tr("src_off")))
        threading.Thread(target=w, daemon=True).start()

    def set_speed(s, name):
        s.cfg["speed"] = name
        s.core.set_speed(name)
        if hasattr(s, "v_fast"):
            s.v_fast.set(name == "fast")

    def set_palette(s, p):
        s.core.palette = p; s.cfg["palette"] = p

    def set_palette_easy(s, p):
        s.set_palette(p); s.pal_cb.current(PALETTES.index(p))

    def set_mode(s, m):
        s.mode.set(m); s.on_mode()

    def on_mode(s):
        s.core.mode = s.mode.get()
        if s.core.mode == "game":
            s.game.reset()

    # -------------------------------------------------------------- guide
    def guide_step(s, d):
        s.g_idx = (s.g_idx + d) % len(GUIDE)
        s.guide_show()

    def guide_show(s):
        if not hasattr(s, "g_img"):
            return
        path, tk_, bk = GUIDE[s.g_idx]
        s.g_title.config(text=s.tr(tk_))
        s.g_text.config(text=s.tr(bk))
        s.g_page.config(text=s.tr("guide_page").format(a=s.g_idx + 1, b=len(GUIDE)))
        try:
            img = tk.PhotoImage(file=os.path.join(BASE, "assets", path))
            w = max(1, (img.width() + 339) // 340)
            s._gphoto = img.subsample(w, w)
            s.g_img.config(image=s._gphoto)
        except Exception:
            s.g_img.config(image="", text="")

    # ------------------------------------------------------------- actions
    def on_key(s, e):
        if isinstance(s.root.focus_get(), (tk.Entry, ttk.Combobox, tk.Text)):
            return
        k = e.keysym.lower()
        if len(k) == 1 and k in "1234567":
            s.mode.set(MODES[int(k) - 1]); s.on_mode()
        elif k == "s": s.snapshot()
        elif k == "r": s.toggle_rec()
        elif k == "p": s.toggle_pause()
        elif k == "c": s.credits()
        elif k == "l": s.toggle_lang()
        elif k == "v": s.open_file()
        elif k == "e": s.enroll_cam()
        elif k == "g": s.guide_step(1)
        elif k == "space" and s.mode.get() == "game": s.game.start(time.time())
        elif k in ("escape", "q"): s.close()

    def _norm(s, x, y):
        v = getattr(s, "view", None)
        if not v:
            return None
        ox, oy, sc, X0, Y0, fw, fh = v
        return (min(1., max(0., (X0 + (x - ox) / sc) / fw)), min(1., max(0., (Y0 + (y - oy) / sc) / fh)))

    def on_drag(s, e):
        if s.zone_mode.get() and s.zone_start:
            s.zone_now = (e.x, e.y)

    def on_release(s, e):
        if not (s.zone_mode.get() and s.zone_start):
            return
        a, b = s._norm(*s.zone_start), s._norm(e.x, e.y)
        s.zone_start = None; s.zone_now = None
        if a and b:
            x0, x1 = sorted((a[0], b[0])); y0, y1 = sorted((a[1], b[1]))
            if (x1 - x0) > .03 and (y1 - y0) > .03:
                nm = f"Zone {len(s.core.zones) + 1}"
                s.core.zones.append({"name": nm, "rect": (round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3))})
                s.event(f"+ {nm}")

    def clear_zones(s):
        s.core.zones = []; s.event(s.tr("zone_clear"))

    def on_click(s, e):
        if s.zone_mode.get():
            s.zone_start = (e.x, e.y); s.zone_now = (e.x, e.y); return
        if s.mode.get() == "game":
            if s.game.state != "play":
                s.game.start(time.time())
        elif s.v_line.get() and getattr(s, "view", None):
            p = s._norm(e.x, e.y)
            s.core.trk.line = min(.95, max(.05, p[1]))

    def snapshot(s):
        f = s.core.get_frame()
        if f is None:
            return
        d = os.path.join(BASE, "snapshots"); os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "eye_" + time.strftime("%Y%m%d_%H%M%S") + ".png")
        ok, buf = cv2.imencode(".png", draw_cv(f, list(s.core.trk.tracks.values()), None, s.core.faces))
        if ok:
            with open(p, "wb") as fh:
                fh.write(buf.tobytes())
        s.flash = 4; s.event(f"{s.tr('saved')}: {os.path.basename(p)}")

    def toggle_rec(s):
        if s.core.rec_path:
            s.core.stop_rec()
        else:
            s.core.start_rec(os.path.join(BASE, "recordings", "eye_" + time.strftime("%Y%m%d_%H%M%S") + ".mp4"))
        s.btn_rec.config(text=s.tr("recstop") if s.core.rec_path else s.tr("rec"))
        if hasattr(s, "home_rec"):
            s.home_rec.config(text=s.tr("recstop") if s.core.rec_path else s.tr("hm_rec"))

    def toggle_pause(s):
        s.core.paused = not s.core.paused

    def next_cam(s):
        for i in range(1, 5):
            c = (s.cam + i) % 5
            if s.core.open(c):
                s.cam = c; s.cam_ok = True; s.cfg["camera"] = c; return
        s.event(s.tr("camfail"))

    def open_file(s):
        p = filedialog.askopenfilename(filetypes=[("Video", "*.mp4 *.avi *.mkv *.mov *.webm"), ("All", "*.*")])
        if p:
            s.cam_ok = s.core.open(p)

    def export_csv(s):
        d = os.path.join(BASE, "exports"); os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "events_" + time.strftime("%Y%m%d_%H%M%S") + ".csv")
        with open(p, "w", newline="", encoding="utf-8-sig") as fh:
            w = csv.writer(fh); w.writerow(["time", "event"]); w.writerows(s.ev_log)
        s.event(f"{s.tr('saved')}: {os.path.basename(p)}")

    def event(s, txt):
        stamp = time.strftime("%H:%M:%S"); s.ev_log.append((stamp, txt))
        s.lb.insert(0, stamp + "  " + txt)
        if s.lb.size() > 300:
            s.lb.delete(300, "end")

    def log_event(s, ev):
        k, label, tid = ev
        if k == "seen":
            s.event(f"✓ {label} {s.tr('p_seen')}"); return
        if k == "zone":
            s.event(f"⚠ {s.tr('p_person')} #{tid} → {label}"); return
        n = f"{s.name(label)} #{tid}"
        s.event({"new": "+ ", "lost": "- ", "in": "↓ ", "out": "↑ "}[k] + n + " " +
                s.tr({"new": "appeared", "lost": "left", "in": "cin", "out": "cout"}[k]))

    # --------------------------------------------------------------- people
    def refresh_people(s):
        face = s.core.face; s.people_lb.delete(0, "end")
        for n, cnt, backend in face.people_list():
            seen = face.last_seen.get(n)
            when = time.strftime("%H:%M", time.localtime(seen)) if seen else s.tr("p_never")
            s.people_lb.insert("end", f"{n}   · {cnt} {s.tr('p_samples')}   · {s.tr('p_last')}: {when}")
        eng = s.tr("p_sface") if face.backend == "sface" else s.tr("p_lbp")
        s.face_warn = face.backend != "sface"
        t = face.thr()
        warn = "\n" + s.tr("p_warn") if s.face_warn else ""
        s.face_lbl.config(text=f"{s.tr('p_backend')}: {eng}\nthreshold {t:.2f}" + warn +
                               (f"\n{face.error}" if face.error else ""))

    def thr_mode(s):
        if s.auto_t.get():
            s.core.face.threshold = None; s.cfg["face_t"] = 0
        else:
            s.core.face.threshold = float(s.thr_sc.get()); s.cfg["face_t"] = round(float(s.thr_sc.get()), 2)
        s.refresh_people()

    def thr_move(s, v):
        if not s.auto_t.get():
            s.core.face.threshold = float(v); s.cfg["face_t"] = round(float(v), 2)

    def _name_or_warn(s, raw):
        name = clean_name(raw)
        if not name:
            s.event(s.tr("p_nofile"))
        return name

    def enroll_cam(s):
        name = s._name_or_warn(s.name_e.get())
        if name:
            s.enroll_frame(name, s.core.get_frame())

    def enroll_frame(s, name, frame):
        if frame is None:
            s.event(s.tr("nocam")); return
        try:
            n = s.core.face.enroll(name, frame)
            s.event(f"{s.tr('p_added')}: {name} ({n} {s.tr('p_samples')})")
            s.refresh_people()
        except ValueError as e:
            s.event(str(e))

    def enroll_photo(s):
        name = s._name_or_warn(s.name_e.get())
        if not name:
            return
        p = filedialog.askopenfilename(filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp"), ("All", "*.*")])
        if not p:
            return
        img = cv2.imdecode(np.fromfile(p, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            s.event(s.tr("failed")); return
        s.enroll_frame(name, img)

    def del_person(s):
        sel = s.people_lb.curselection()
        if not sel:
            return
        name = s.people_lb.get(sel[0]).split("   ·")[0]
        s.core.face.delete(name); s.event(f"{s.tr('p_deleted')}: {name}"); s.refresh_people()

    def easy_enroll(s):
        name = clean_name(s.hm_name.get())
        if not name:
            s.hm_answer.config(text=s.tr("p_nofile")); return
        s.enroll_frame(name, s.core.get_frame())
        s.hm_answer.config(text=(f"{s.tr('p_added')}: {name}" if name in s.core.face.people else s.tr("p_none")))

    # ------------------------------------------------------------ assistant
    def say(s, who, text):
        if who == "ai" and hasattr(s, "hm_answer"):
            s.hm_answer.config(text=text)
        s.log.config(state="normal")
        s.log.insert("end", (s.tr("you") if who == "you" else s.tr("brain")) + ": ", who)
        s.log.insert("end", text + "\n\n"); s.log.see("end"); s.log.config(state="disabled")

    def ask(s, q=None):
        q = q or s.entry.get().strip() or s.tr("describe")
        s.entry.delete(0, "end")
        s.say("you", q)
        sc = s.core.scene()
        t0 = time.perf_counter()
        try:
            text, act = brain.answer(q, sc, s.lang, s.v_ctl.get())
        except Exception as ex:                     # the rule engine must never take the app down
            LOG.warning("assistant failed: %s", ex)
            text, act = brain.narrate(sc, s.lang), {}
        s.answer = text
        s.last_think_ms = round((time.perf_counter() - t0) * 1000, 2)
        s.say("ai", text)
        s.act(act)

    def easy_ask(s):
        q = s.hm_ask_e.get().strip() or s.tr("describe")
        s.hm_ask_e.delete(0, "end"); s.ask(q)

    def act(s, a):
        """Applies a validated action from the rule parser."""
        if not a:
            return
        done = []
        if "enroll" in a:
            s.name_e.delete(0, "end"); s.name_e.insert(0, a["enroll"])
            s.enroll_frame(a["enroll"], s.core.get_frame())
            return
        if "mode" in a:
            s.mode.set(a["mode"]); s.on_mode(); done.append("mode=" + a["mode"])
        if "palette" in a:
            s.set_palette(a["palette"])
            s.pal_cb.current(PALETTES.index(a["palette"])); done.append("palette=" + a["palette"])
        if "focus" in a:
            f = a["focus"]
            idx = 0 if f in ("all", "everything", "") else next((i + 1 for i, l in enumerate(EN_NAMES) if f == l), None)
            if idx is not None:
                s.cb.current(idx); done.append("focus=" + f)
        for k, v in (("alarm", s.v_alarm), ("line", s.v_line), ("radar", s.v_radar), ("trails", s.v_trails),
                     ("names", s.v_names), ("skel", s.v_skel)):
            if k in a:
                v.set(bool(a[k])); done.append(f"{k}={bool(a[k])}")
        if "ptz" in a:
            s.v_ptz.set(bool(a["ptz"])); s.on_ptz(); done.append(f"ptz={bool(a['ptz'])}")
        if "zone_mode" in a:
            s.zone_mode.set(bool(a["zone_mode"])); done.append("zone_draw")
        if a.get("clear_zones"):
            s.clear_zones(); done.append("zones cleared")
        if "speed" in a:
            s.set_speed(a["speed"]); done.append("speed=" + a["speed"])
        if "record" in a and bool(a["record"]) != bool(s.core.rec_path):
            s.toggle_rec(); done.append(f"record={bool(a['record'])}")
        if a.get("snapshot"):
            s.snapshot(); done.append("snapshot")
        if "lang" in a and a["lang"] != s.lang:
            s.toggle_lang(); done.append("lang=" + a["lang"])
        if done:
            s.event(f"{s.tr('a_applied')}: " + ", ".join(done))

    # ------------------------------------------------------------ render loop
    def tick(s):
        try:
            while True:
                s.q.get_nowait()()
        except queue.Empty:
            pass
        st = s.core.state(); f = st["frame"]; now = time.time()
        for ev in st["events"]:
            s.log_event(ev)
        if f is None:
            if s.last_fid != -2:
                s.cv.delete("all"); s.img_id = None; s.last_fid = -2
                s.cv.create_text(s.cv.winfo_width() / 2, s.cv.winfo_height() / 2, text=s.tr("nocam"),
                                 fill=GREY, font=("Segoe UI", 16), justify="center")
        elif st["fid"] != s.last_fid or s.mode.get() == "game":
            s.last_fid = st["fid"]; s.render(f, st, now)
        if now - s.last_stat > .5:
            s.last_stat = now; s.update_stats()
        s.root.after(15, s.tick)

    def update_stats(s):
        c = s.core; sc = None
        if hasattr(s, "hm_status"):
            ppl = len(c.trk.tracks); on = s.cam_ok and c.source_status == "live"
            s.hm_status.config(text=f"{s.tr('hm_cam_on') if on else s.tr('hm_cam_off')}   ·   "
                                    f"{s.tr('hm_people_n')}: {len(c.face.people)}   ·   "
                                    f"{s.tr('hm_rules')}")
        sc = c.scene(); ppl = sc["counts"].get("person", 0)
        obj = sum(sc["counts"].values()) - ppl
        h = c.health()
        src = s.tr({"live": "src_live", "reconnecting": "src_recon", "lost": "src_lost"}.get(h["source"], "src_off"))
        s.stats.config(text=f"{s.tr('s_fps')}: {c.fps:.0f} / {c.dfps:.0f}\n{s.tr('s_people')}: {ppl}    {s.tr('s_objects')}: {obj}\n"
                            f"{s.tr('s_motion')}: {c.mot.level:.1f}%    faces: {sc['faces']}\n{s.tr('s_line')}: {c.trk.cin} / {c.trk.cout}\n"
                            f"{s.tr('s_model')}: {c.det.model_name or s.tr('basic')} ({c.det.accel})\n"
                            f"{s.tr('timing_line').format(src=src, lat=h['latency_ms'], inf=h['infer_ms'], ptz=h['ptz'])}")

    def render(s, f, st, now):
        cv, core = s.cv, s.core; cw, ch = cv.winfo_width(), cv.winfo_height()
        if cw < 20 or ch < 20:
            return
        fh, fw = f.shape[:2]
        if core.ptz is not None and core.ptz.enabled:
            x0, y0, x1, y1 = core.ptz.view()
        else:
            x0, y0, x1, y1 = 0.0, 0.0, 1.0, 1.0
        X0, Y0 = x0 * fw, y0 * fh; CW, CH = (x1 - x0) * fw, (y1 - y0) * fh
        sc = min(cw / max(CW, 1), ch / max(CH, 1))
        dw, dh = max(1, int(CW * sc)), max(1, int(CH * sc)); ox, oy = (cw - dw) // 2, (ch - dh) // 2
        s.view = (ox, oy, sc, X0, Y0, fw, fh); mode = s.mode.get()
        img = palette(f, core.palette)
        if mode == "heat" or s.v_heat.get():
            img = core.mot.heat_overlay(img)
        ix0, iy0 = int(X0), int(Y0)
        crop = img[iy0:max(iy0 + 1, int(round(Y0 + CH))), ix0:max(ix0 + 1, int(round(X0 + CW)))]
        rgb = cv2.cvtColor(cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        s.photo = tk.PhotoImage(data=b"P6 %d %d 255\n" % (dw, dh) + rgb.tobytes())
        if s.img_id is None:
            cv.delete("all"); s.img_id = cv.create_image(ox, oy, anchor="nw", image=s.photo)
        else:
            cv.itemconfig(s.img_id, image=s.photo); cv.coords(s.img_id, ox, oy)
        cv.delete("ov")
        P = lambda x, y: (ox + (x - X0) * sc, oy + (y - Y0) * sc)
        live = [t for t in st["tracks"] if now - t.seen < .8]
        if mode not in ("motion", "game", "faces"):
            idx = s.cb.current(); fl = EN_NAMES[idx - 1] if idx > 0 else None
            for t in live:
                if (mode == "people" and t.label != "person") or (mode == "objects" and t.label == "person") or (fl and t.label != fl):
                    continue
                s.draw_track(t, P, sc)
                if s.v_skel.get():
                    s.draw_skel(t, P)
        if mode in ("all", "people", "faces"):
            s.draw_faces(st["faces"], live, P)
        if mode in ("all", "motion"):
            for (x, y, w, h) in core.mot.boxes:
                a, b = P(x, y); c2, d = P(x + w, y + h)
                cv.create_rectangle(a, b, c2, d, outline="#fb923c", width=1, tags="ov")
        for z in core.zones:
            zx0, zy0, zx1, zy1 = z["rect"]
            a, b = P(zx0 * fw, zy0 * fh), P(zx1 * fw, zy1 * fh)
            cv.create_rectangle(a[0], a[1], b[0], b[1], outline="#f59e0b", width=2, dash=(6, 4), tags="ov")
            cv.create_text(a[0] + 4, a[1] + 4, anchor="nw", fill="#f59e0b", font=("Segoe UI", 9, "bold"),
                           text=z["name"], tags="ov")
        if s.zone_start and s.zone_now:
            a, b = s.zone_start, s.zone_now
            cv.create_rectangle(a[0], a[1], b[0], b[1], outline="#f59e0b", width=1, dash=(3, 3), tags="ov")
        if s.v_line.get() and mode != "game":
            ly = P(0, core.trk.line * fh)[1]
            cv.create_line(ox, ly, ox + dw, ly, fill=ACC, width=2, dash=(8, 5), tags="ov")
            cv.create_text(ox + 10, ly - 4, anchor="sw", fill=ACC, font=("Segoe UI", 11, "bold"),
                           text=f"↓ IN {core.trk.cin}    ↑ OUT {core.trk.cout}", tags="ov")
        if s.v_radar.get() and mode != "game":
            s.draw_radar(live, now, fw, fh, ox, oy, dw, dh)
        if s.v_alarm.get() and mode != "game":
            trig = [t for t in live if t.label == "person" and (t.who is None or not s.v_alarm_unk.get())]
            if trig:
                if int(now * 3) % 2 == 0:
                    cv.create_rectangle(ox + 3, oy + 3, ox + dw - 3, oy + dh - 3, outline="#ef4444", width=6, tags="ov")
                cv.create_text(ox + dw / 2, oy + 34, text=s.tr("intruder"), fill="#fecaca",
                               font=("Segoe UI", 22, "bold"), tags="ov")
                if now - s.last_beep > 2.5:
                    beep(1000, 150); s.last_beep = now
        if mode == "game":
            s.game.update(now, core.mot.mask); s.game.draw(cv, ox, oy, dw, dh, now, s.tr)
            for e in s.game.sfx:
                beep(1200 if e == "pop" else 300, 40 if e == "pop" else 160)
            s.game.sfx = []
            s.cfg["best"] = max(s.cfg["best"], s.game.best)
        hud = f"{core.fps:.0f} FPS · {s.tr('m_' + mode)} · {s.tr('pal_' + core.palette)}" + \
              ("  ● REC" if core.rec_path else "") + ("  ❚❚" if core.paused else "")
        cv.create_text(ox + 11, oy + dh - 9, anchor="sw", text=hud, fill="#000", font=("Consolas", 11, "bold"), tags="ov")
        cv.create_text(ox + 10, oy + dh - 10, anchor="sw", text=hud, fill="#e2e8f0", font=("Consolas", 11, "bold"), tags="ov")
        if s.flash > 0:
            cv.create_rectangle(ox, oy, ox + dw, oy + dh, fill="#ffffff", stipple="gray50", outline="", tags="ov")
            s.flash -= 1

    def draw_track(s, t, P, sc):
        cv = s.cv; x, y, w, h = t.box; x0, y0 = P(x, y); x1, y1 = P(x + w, y + h)
        known = bool(t.who) and s.v_names.get()
        c = GOOD if known else color_for(t.label)
        if s.v_trails.get() and len(t.trail) > 2:
            cv.create_line(*[v for p in t.trail for v in P(*p)], fill=c, width=2, smooth=True, tags="ov")
        cv.create_rectangle(x0, y0, x1, y1, outline=c, width=2, tags="ov")
        L = max(4, min(18, (x1 - x0) / 3, (y1 - y0) / 3))
        for px, py, dx, dy in ((x0, y0, 1, 1), (x1, y0, -1, 1), (x0, y1, 1, -1), (x1, y1, -1, -1)):
            cv.create_line(px, py + dy * L, px, py, px + dx * L, py, fill=c, width=4, tags="ov")
        if known:
            mark = "✓" if s.core.face.backend == "sface" else "≈"
            txt = f"{mark} {t.who}  ·  ID {t.id}"
        else:
            txt = f"{s.name(t.label)} #{t.id}  {int(t.conf * 100)}%"
        txt += "  ▶" if t.speed > .25 else ""
        top = y0 > 22
        ty = y0 - 4 if top else y0 + 4
        tid = cv.create_text(x0 + 6, ty, text=txt, anchor="sw" if top else "nw", fill="#06111f",
                             font=("Segoe UI", 11 if known else 10, "bold"), tags="ov")
        b = cv.bbox(tid)
        r = cv.create_rectangle(b[0] - 5, b[1] - 2, b[2] + 5, b[3] + 2, fill=c, outline=c, tags="ov")
        cv.tag_lower(r, tid)

    def draw_skel(s, t, P):
        if not t.kps:
            return
        cv = s.cv
        for a, b in SKEL:
            ka, kb = t.kps[a], t.kps[b]
            if ka[2] >= .35 and kb[2] >= .35:
                p1, p2 = P(ka[0], ka[1]), P(kb[0], kb[1])
                cv.create_line(p1[0], p1[1], p2[0], p2[1], fill="#fde047", width=2, tags="ov")
        for kp in t.kps:
            if kp[2] >= .35:
                px, py = P(kp[0], kp[1])
                cv.create_oval(px - 3, py - 3, px + 3, py + 3, fill="#fde047", outline="", tags="ov")

    def draw_faces(s, faces, live, P):
        cv = s.cv
        for fc in faces:
            x, y, w, h = fc["box"]; a, b = P(x, y); c2, d = P(x + w, y + h)
            covered = any(t.who and t.box[0] <= x + w / 2 <= t.box[0] + t.box[2] and
                          t.box[1] <= y + h / 2 <= t.box[1] + t.box[3] for t in live)
            if fc["name"]:
                col = GOOD; mark = "✓" if s.core.face.backend == "sface" else "≈"
                label = f"{mark} {fc['name']}  {fc['score']:.2f}"
            else:
                col = GREY
                label = f"{s.tr('p_unknown')}  {fc['score']:.2f}" if fc["score"] else s.tr("p_unknown")
            cv.create_rectangle(a, b, c2, d, outline=col, width=2, dash=(4, 3) if not fc["name"] else None, tags="ov")
            if not covered:
                cv.create_text(a + 2, b - 4, anchor="sw", text=label, fill=col,
                               font=("Segoe UI", 10, "bold"), tags="ov")

    def draw_radar(s, live, now, fw, fh, ox, oy, dw, dh):
        cv = s.cv; w, h = 150, 100; x0, y0 = ox + dw - w - 12, oy + dh - h - 12
        cv.create_rectangle(x0, y0, x0 + w, y0 + h, fill="#03140a", outline="#22c55e", tags="ov")
        for i in (1, 2, 3):
            cv.create_line(x0, y0 + h * i / 4, x0 + w, y0 + h * i / 4, fill="#0f3d1f", tags="ov")
            cv.create_line(x0 + w * i / 4, y0, x0 + w * i / 4, y0 + h, fill="#0f3d1f", tags="ov")
        sx = x0 + (now * .5 % 1) * w
        cv.create_line(sx, y0, sx, y0 + h, fill="#22c55e", tags="ov")
        for t in live:
            cx, cy = x0 + t.cx / fw * w, y0 + t.cy / fh * h
            cv.create_oval(cx - 3, cy - 3, cx + 3, cy + 3, fill=GOOD if t.who else color_for(t.label),
                           outline="", tags="ov")

    # -------------------------------------------------------------- credits
    def credits(s):
        w = tk.Toplevel(s.root); w.title(s.tr("credits")); w.geometry("470x580"); w.configure(bg="#050816")
        c = tk.Canvas(w, bg="#050816", highlightthickness=0); c.pack(fill="both", expand=True)
        stars = [[c.create_oval(x, y, x + 2, y + 2, fill=GREY, outline=""), random.uniform(.2, 1.2)]
                 for x, y in ((random.randint(0, 468), random.randint(0, 578)) for _ in range(70))]
        dev = s.cfg.get("developer") or DEVELOPER
        if dev.strip() in ("", "Your Name"):
            dev = DEVELOPER
        lines = [(s.tr("title"), 24, ACC), (f"v{APP_VERSION}", 11, "#64748b"), ("", 10, FG), (s.tr("c_dev"), 12, GREY),
                 (dev, 20, "#fbbf24"), ("", 10, FG), (s.tr("c_built"), 12, GREY),
                 ("Python · OpenCV · NumPy · Tkinter", 13, FG),
                 ("YOLO / YOLO-pose (ONNX) · YuNet · SFace (optional, local)", 11, FG), ("", 10, FG),
                 (s.tr("c_engine"), 11, "#86efac"), ("", 10, FG), (s.tr("c_off"), 13, "#86efac")]
        items, y = [], 600
        for text, size, col in lines:
            items.append(c.create_text(235, y, text=text, fill=col, font=("Segoe UI", size, "bold"),
                                       width=430, justify="center"))
            y += size * 2.6
        total = y - 600

        def step():
            if not w.winfo_exists():
                return
            for i in items:
                c.move(i, 0, -1)
            if c.coords(items[-1])[1] < -30:
                for i in items:
                    c.move(i, 0, total)
            for st in stars:
                c.move(st[0], 0, st[1])
                if c.coords(st[0])[1] > 580:
                    c.move(st[0], 0, -585)
            w.after(30, step)
        step()

    def close(s):
        s.core.set_ptz(False); s.core.close()
        s.cfg["conf"] = round(float(s.sc.get()), 2); s.cfg["palette"] = s.core.palette
        s.cfg["names"] = bool(s.v_names.get()); s.cfg["skel"] = bool(s.v_skel.get())
        s.cfg["alarm_unk"] = bool(s.v_alarm_unk.get()); s.cfg["speed"] = s.cfg.get("speed", "balanced")
        try:
            eye_config.save(CFG, s.cfg)
        except OSError as e:
            LOG.warning("could not save settings: %s", e)
        time.sleep(.2); s.root.destroy()


if __name__ == "__main__":
    eye_log.setup(BASE)
    App().root.mainloop()
