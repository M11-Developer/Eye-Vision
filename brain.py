"""Built-in scene assistant - rules, not a neural network.

There is no model file here and nothing is downloaded: the app reads the numbers the vision engine
already produced (counts, boxes, zones, directions, names, events) and answers with fixed rules and
templates. Everything runs in well under a millisecond, works with the network cable unplugged, and the
same question always gives the same answer.

Supported questions (Arabic and English, short or long):
    كام شخص؟ / how many people          مين في الصورة؟ / who is there
    فين الشخص؟ / where is ...            إيه اللي بيتحرك؟ / what is moving
    صف المشهد / describe                 إيه اللي حصل؟ / what happened
    في حد غريب؟ / any unknown            كام واحد عدى؟ / how many crossed
    فين الحركة؟ / where is the motion    إيه الأجسام؟ / what objects
Commands (applied by the UI when control is enabled):
    اعرض الأشخاص بس | اعرض الأجسام | حركة | وشوش | خريطة حرارة | الكل
    شغّل الإنذار / اقفل الإنذار     الخط / المسارات / الرادار / الأسماء / النقاط
    تحت الحمراء | بنفسجي | حراري | ليلي | عادي
    ركّز على كوب / focus on cup      سجّل الفيديو / وقف التسجيل      خد لقطة / snapshot
    سجّل الوش ده باسم أحمد / remember this face as Ahmed
    إنجليزي / عربي                   سرعة سريع / دقيق / متوازن
"""
import re, time

AR_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")


def normalise(text):
    """Lower case, no Arabic diacritics, unified alef/ya/ta-marbuta, single spaces.
    Both the question and every keyword go through this, so 'أشخاص' matches 'اشخاص'."""
    t = AR_DIACRITICS.sub("", str(text or "")).strip().lower()
    t = (t.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه"))
    return re.sub(r"\s+", " ", t)


def _kw(words):
    return tuple(normalise(w) for w in words)

PALETTE_WORDS = {
    "infrared": ("تحت الحمراء", "انفراريد", "infrared", "ir"),
    "uv": ("بنفسجي", "uv", "violet", "ultraviolet"),
    "thermal": ("حراري", "حرارة", "thermal", "heat camera"),
    "night": ("ليلي", "ليل", "night", "nightvision", "night vision"),
    "normal": ("عادي", "طبيعي", "normal", "plain"),
}
MODE_WORDS = {
    "people": ("أشخاص", "الناس", "people", "person only", "human"),
    "objects": ("أجسام", "حاجات", "objects", "object", "things"),
    "motion": ("حركة", "motion", "movement", "moving"),
    "faces": ("وشوش", "وجوه", "faces", "face"),
    "heat": ("خريطة حرارة", "حرارة الحركة", "heatmap", "heat map"),
    "game": ("لعبة", "العب", "game", "play"),
    "all": ("الكل", "كل حاجة", "everything", "all"),
}
SPEED_WORDS = {"fast": _kw(("سريع", "fast")), "accurate": _kw(("دقيق", "accurate", "slow")),
               "balanced": _kw(("متوازن", "balanced"))}
for _d in (PALETTE_WORDS, MODE_WORDS):
    for _k in list(_d):
        _d[_k] = _kw(_d[_k])

ON = _kw(("شغّل", "شغل", "فعّل", "فعل", "اعرض", "on", "enable", "turn on", "show"))
OFF = _kw(("اقفل", "قفل", "اطفي", "اطفئ", "أوقف", "اوقف", "وقف", "off", "disable", "turn off", "hide", "stop"))

TOGGLES_RAW = {
    "alarm": ("الإنذار", "انذار", "alarm", "alerts"),
    "line": ("الخط", "خط العد", "line", "counting line"),
    "radar": ("الرادار", "radar"),
    "trails": ("المسارات", "مسارات", "trails", "path"),
    "names": ("الأسماء", "اسماء", "names", "name tags"),
    "skel": ("النقاط", "الهيكل", "نقاط الجسم", "skeleton", "body points"),
    "ptz": ("تتبع النشاط", "ptz", "auto follow", "auto-follow"),
    "zone_mode": ("منطقة", "مناطق", "zone", "zones"),
}
TOGGLES = {_k: _kw(_v) for _k, _v in TOGGLES_RAW.items()}

HELP_AR = ("أقدر أجاوب على: كام شخص؟ · مين موجود؟ · فين الشخص؟ · إيه اللي بيتحرك؟ · إيه اللي حصل؟ · "
           "في حد غريب؟ · كام واحد عدى؟ · صف المشهد.\nوأوامر: اعرض الأشخاص بس · حركة · وشوش · خريطة حرارة · "
           "شغّل الإنذار · الخط · المسارات · تحت الحمراء · ركّز على كوب · سجّل الفيديو · خد لقطة · "
           "سجّل الوش ده باسم أحمد · سريع · دقيق.")
HELP_EN = ("I can answer: how many people? · who is there? · where is the person? · what is moving? · "
           "what happened? · is anyone unknown? · how many crossed? · describe the scene.\n"
           "Commands: show people only · motion · faces · heatmap · turn the alarm on · line · trails · "
           "infrared · focus on cup · record · snapshot · remember this face as Ahmed · fast · accurate.")

ZONE_AR = {"top-left": "فوق شمال", "top-center": "فوق في النص", "top-right": "فوق يمين",
           "middle-left": "شمال", "center": "في النص", "middle-right": "يمين",
           "bottom-left": "تحت شمال", "bottom-center": "تحت في النص", "bottom-right": "تحت يمين"}
ZONE_EN = {"top-left": "top left", "top-center": "top centre", "top-right": "top right",
           "middle-left": "left", "center": "centre", "middle-right": "right",
           "bottom-left": "bottom left", "bottom-center": "bottom centre", "bottom-right": "bottom right"}
DIR_AR = {"still": "ثابت", "moving-left": "بيتحرك شمال", "moving-right": "بيتحرك يمين", "moving-up": "بيتحرك لفوق",
          "moving-down": "بيتحرك لتحت", "moving-up-left": "بيتحرك فوق شمال", "moving-up-right": "بيتحرك فوق يمين",
          "moving-down-left": "بيتحرك تحت شمال", "moving-down-right": "بيتحرك تحت يمين"}
DIR_EN = {"still": "still", "moving-left": "moving left", "moving-right": "moving right", "moving-up": "moving up",
          "moving-down": "moving down", "moving-up-left": "moving up-left", "moving-up-right": "moving up-right",
          "moving-down-left": "moving down-left", "moving-down-right": "moving down-right"}


def _has(t, words):
    return any(w in t for w in words)


def name_ar(label):
    from engine import AR_MAP
    return AR_MAP.get(label, label)


def _count(sc, label):
    return sc.get("counts", {}).get(label, 0)


def _people_line(sc, lang):
    n = _count(sc, "person")
    if lang == "ar":
        if n == 0:
            return "مفيش حد قدام الكاميرا."
        known = sc.get("names") or []
        s = f"فيه {n} " + ("شخص" if n == 1 else "أشخاص") + " في الكادر"
        if known:
            s += "، منهم " + " و".join(known)
        if sc.get("unknown"):
            s += f"، و{sc['unknown']} وش مش معروف"
        moving = [o for o in sc.get("objects", []) if o["label"] == "person" and o["moving"]]
        if moving:
            s += "، و" + ("واحد" if len(moving) == 1 else f"{len(moving)}") + " بيتحرك"
        return s + "."
    if n == 0:
        return "Nobody is in front of the camera."
    known = sc.get("names") or []
    s = f"{n} " + ("person" if n == 1 else "people") + " in frame"
    if known:
        s += ", including " + " and ".join(known)
    if sc.get("unknown"):
        s += f", and {sc['unknown']} unrecognised face" + ("" if sc["unknown"] == 1 else "s")
    moving = [o for o in sc.get("objects", []) if o["label"] == "person" and o["moving"]]
    if moving:
        s += f", {len(moving)} of them moving"
    return s + "."


def _describe(sc, lang):
    objs = [o for o in sc.get("objects", []) if o["label"] != "person"]
    n = _count(sc, "person")
    parts = []
    if lang == "ar":
        parts.append(_people_line(sc, "ar"))
        if objs:
            cl = {}
            for o in objs:
                cl[name_ar(o["label"])] = cl.get(name_ar(o["label"]), 0) + 1
            parts.append("أجسام: " + "، ".join(f"{v} {k}" for k, v in cl.items()) + ".")
        for o in sc.get("objects", []):
            if o.get("who"):
                parts.append(f"{o['who']} في {ZONE_AR.get(o['zone'], o['zone'])} ({o['dir'].replace('-', ' ') if o['dir'] != 'still' else 'ثابت'}).")
        if sc.get("motion", 0) > 2:
            parts.append(f"الحركة {sc['motion']:.1f}% من الصورة" + (f"، أهمها في {ZONE_AR.get(sc['motion_zone'], sc['motion_zone'])}" if sc.get("motion_zone") else "") + ".")
        if sc.get("recent"):
            parts.append("آخر حاجة حصلت: " + sc["recent"][-1] + ".")
        if not objs and not n:
            parts.append("المشهد فاضي.")
        return " ".join(parts)
    parts.append(_people_line(sc, "en"))
    if objs:
        cl = {}
        for o in objs:
            cl[o["label"]] = cl.get(o["label"], 0) + 1
        parts.append("Objects: " + ", ".join(f"{v} {k}" for k, v in cl.items()) + ".")
    for o in sc.get("objects", []):
        if o.get("who"):
            parts.append(f"{o['who']} is {ZONE_EN.get(o['zone'], o['zone'])}, {DIR_EN.get(o['dir'], o['dir'])}.")
    if sc.get("motion", 0) > 2:
        parts.append(f"Motion covers {sc['motion']:.1f}% of the frame"
                     + (f", most of it {ZONE_EN.get(sc['motion_zone'], sc['motion_zone'])}" if sc.get("motion_zone") else "") + ".")
    if sc.get("recent"):
        parts.append("Last event: " + sc["recent"][-1] + ".")
    if not objs and not n:
        parts.append("The scene is empty.")
    return " ".join(parts)


def _where(sc, target, lang):
    objs = [o for o in sc.get("objects", []) if target in (o["label"], o.get("who") or "")]
    if not objs:
        if lang == "ar":
            return f"مش شايف {name_ar(target) if target in ('person','cup','phone','bottle','chair') else target} دلوقتي."
        return f"I do not see {target} right now."
    out = []
    for o in objs[:4]:
        z = (ZONE_AR if lang == "ar" else ZONE_EN).get(o["zone"], o["zone"])
        d = (DIR_AR if lang == "ar" else DIR_EN).get(o["dir"], o["dir"])
        if lang == "ar":
            out.append(f"{o.get('who') or name_ar(o['label'])} #{o['id']} في {z}، حجمه {o['size']} ({o['pw']}%×{o['ph']}%)، {d}.")
        else:
            out.append(f"{o.get('who') or o['label']} #{o['id']} is {z}, {o['size']} "
                       f"({o['pw']}%×{o['ph']}% of frame), {d}.")
    return " ".join(out)


def _wants(text):
    """Which object name the question mentions (English label or Arabic name)."""
    from engine import EN_NAMES, AR2EN
    t = normalise(text)
    for a, e in sorted(AR2EN.items(), key=lambda kv: -len(kv[0])):
        if a and normalise(a) in t:
            return e
    for e in sorted(EN_NAMES, key=len, reverse=True):
        if re.search(r"\b" + re.escape(e) + r"s?\b", t):
            return e
    return None


def parse(text, lang="en"):
    """Turns one sentence into {'action': {...}} or {}. Pure rules, no model, deterministic."""
    t = normalise(text)
    act = {}
    if not t:
        return act
    # language
    if _has(t, ("english", "انجليزي", "انجلش")):
        act["lang"] = "en"
    elif _has(t, ("عربي", "عربى", "arabic", "بالعربي")):
        act["lang"] = "ar"
    # mode
    for mode, words in MODE_WORDS.items():
        if _has(t, words):
            if mode == "all" or _has(t, ("بس", "لوحده", "only", "just")) or any(w in t for w in ("اعرض", "show", "شوف")):
                act["mode"] = mode
                break
    # palette
    for pal, words in PALETTE_WORDS.items():
        if _has(t, words):
            act["palette"] = pal
            break
    # speed
    for sp, words in SPEED_WORDS.items():
        if _has(t, words) and ("سرع" in t or "speed" in t or sp != "balanced"):
            act["speed"] = sp
            break
    # focus on X
    m = re.search(r"(?:ركّز علي|ركز علي|فوكس علي|focus on|only show|show only|اعرض)\s+(.+)", t)
    if m:
        want = _wants(m.group(1))
        if want:
            act["focus"] = want
    # toggles
    for key, words in TOGGLES.items():
        if _has(t, words):
            if _has(t, OFF) and not _has(t, ON[:1]):
                act[key] = False
            elif _has(t, ON) or _has(t, ("اعرض", "show")):
                act[key] = True
    if "zone" in t and _has(t, ("امسح", "شيل", "clear", "delete")):
        act["clear_zones"] = True
    # record / snapshot
    if _has(t, ("سجل", "سجّل", "record")) and _has(t, ("فيديو", "video", "rec")):
        act["record"] = True
    if _has(t, ("وقف التسجيل", "ايقاف التسجيل", "stop record", "stop rec")):
        act["record"] = False
    if _has(t, ("لقطه", "لقطة", "صوره", "صورة", "snapshot", "photo", "screenshot")):
        act["snapshot"] = True
    # enroll: "سجّل الوش ده باسم أحمد" / "remember this face as Ahmed"
    m = re.search(r"(?:باسم|اسمه|as|name it|named)\s+([^,.!?]+)", text)
    if m and _has(t, ("سجل", "سجّل", "remember", "enroll", "احفظ", "add")):
        act["enroll"] = m.group(1).strip()
    return act


def answer(question, scene, lang="en", control=True):
    """Returns (text, action). Never raises, never blocks, never touches the network."""
    q = normalise(question)
    act = parse(question, lang) if control else {}
    sc = scene or {}
    ar = lang == "ar"

    if not q:
        return (_describe(sc, lang), act)
    if _has(q, ("مساعده", "مساعدة", "help", "help me", "بتعرف تعمل ايه", "what can you do")):
        return (HELP_AR if ar else HELP_EN), act
    if _has(q, ("صف", "وصف", "describe", "ايه اللي شايفه", "what do you see", "الشهد", "المشهد")):
        return _describe(sc, lang), act

    # counts
    if _has(q, ("كام", "كم ", "how many", "عدد", "count")):
        if _has(q, ("عدي", "عدّي", "cross", "passed", "line")):
            return ((f"عدّى للداخل {sc.get('in', 0)} وللخارج {sc.get('out', 0)}." if ar
                     else f"{sc.get('in', 0)} crossed in, {sc.get('out', 0)} crossed out."), act)
        if _has(q, ("وش", "وجه", "face")):
            return ((f"فيه {sc.get('faces', 0)} وش، منهم {sc.get('unknown', 0)} مش معروف." if ar
                     else f"{sc.get('faces', 0)} faces, {sc.get('unknown', 0)} unrecognised."), act)
        if _has(q, ("جسم", "اجسام", "حاجات", "object", "thing", "item")):
            n = sum(v for k, v in sc.get("counts", {}).items() if k != "person")
            return ((f"فيه {n} جسم غير الأشخاص." if ar else f"{n} non-person objects."), act)
        return _people_line(sc, lang), act

    # who
    if _has(q, ("مين", "who", "الاسماء", "names", "مين موجود")):
        known = sc.get("names") or []
        if known:
            return ((("الموجود: " + " و".join(known)) if ar else ("Present: " + " and ".join(known))), act)
        n = _count(sc, "person")
        if n:
            return (("فيه ناس بس مفيش وش معروف مسجل." if ar else "People are there, but none of them is enrolled."), act)
        return (("مفيش حد." if ar else "Nobody."), act)

    # where
    if _has(q, ("فين", "وين", "where")):
        target = _wants(question) or ("person" if _has(q, ("الشخص", "person", "الناس", "people")) else None)
        if target:
            return _where(sc, target, lang), act
        return _describe(sc, lang), act

    # motion / events
    if _has(q, ("بيتحرك", "حركه", "حركة", "moving", "motion", "movement")):
        if _has(q, ("فين", "where")):
            z = sc.get("motion_zone")
            if z:
                return ((f"الحركة أهمها في {ZONE_AR.get(z, z)} ({sc.get('motion', 0):.1f}% من الصورة)." if ar
                         else f"Most motion is {ZONE_EN.get(z, z)} ({sc.get('motion', 0):.1f}% of the frame)."), act)
            return (("مفيش حركة ملحوظة." if ar else "No noticeable motion."), act)
        mv = sc.get("moving") or []
        if mv:
            return ((("بيتحرك: " + "، ".join(mv)) if ar else ("Moving: " + ", ".join(mv))), act)
        return (("مفيش حاجة بتتحرك دلوقتي." if ar else "Nothing is moving right now."), act)

    if _has(q, ("حصل", "حدث", "الاحداث", "events", "happened", "recent")):
        rec = sc.get("recent") or []
        if rec:
            return (("\n".join(rec[-6:]) if not ar else "\n".join(rec[-6:])), act)
        return (("مفيش أحداث جديدة." if ar else "No events yet."), act)

    if _has(q, ("غريب", "مجهول", "مش معروف", "unknown", "stranger", "intruder")):
        u = sc.get("unknown", 0)
        if u:
            return ((f"أيوه، فيه {u} وش مش معروف." if ar else f"Yes, {u} unrecognised face" + ("" if u == 1 else "s") + "."), act)
        return (("لأ، كل الوشوش معروفة أو مفيش وشوش." if ar else "No: every visible face is enrolled, or there are no faces."), act)

    # anything else: a description, plus a note when a command was recognised
    text = _describe(sc, lang)
    if act and not _wants(question):
        done = ", ".join(sorted(act))
        text += ("\n(تم فهم أمر: " + done + " - نفّذه اتوماتيك.)" if ar else f"\n(Command understood: {done} - applied automatically.)")
    return text, act


def narrate(scene, lang="en"):
    """A one-line live caption, cheap enough to refresh twice a second."""
    sc = scene or {}
    n = _count(sc, "person")
    objs = [o for o in sc.get("objects", []) if o["label"] != "person"]
    if lang == "ar":
        if not n and not objs:
            return "المشهد فاضي"
        bits = []
        if n:
            bits.append(f"{n} " + ("شخص" if n == 1 else "أشخاص"))
        if objs:
            bits.append("، ".join(f"{name_ar(o['label'])}" for o in objs[:3]))
        if sc.get("names"):
            bits.append("(" + "، ".join(sc["names"]) + ")")
        if sc.get("motion", 0) > 4 and sc.get("motion_zone"):
            bits.append("حركة " + ZONE_AR.get(sc["motion_zone"], sc["motion_zone"]))
        return " · ".join(bits)
    if not n and not objs:
        return "empty scene"
    bits = []
    if n:
        bits.append(f"{n} " + ("person" if n == 1 else "people"))
    if objs:
        bits.append(", ".join(o["label"] for o in objs[:3]))
    if sc.get("names"):
        bits.append("(" + ", ".join(sc["names"]) + ")")
    if sc.get("motion", 0) > 4 and sc.get("motion_zone"):
        bits.append("motion " + ZONE_EN.get(sc["motion_zone"], sc["motion_zone"]))
    return " · ".join(bits)
