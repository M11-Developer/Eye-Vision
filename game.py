"""Motion Pop - pop the bubbles by moving your hands in front of the camera. Gold = +30, red bomb = -25."""
import random, math

COL = {"norm": "#38bdf8", "gold": "#fbbf24", "bomb": "#ef4444"}


class PopGame:
    DUR = 45

    def __init__(s, best=0):
        s.best = best; s.reset()

    def reset(s):
        s.state = "idle"; s.score = 0; s.combo = 0; s.balls = []; s.rings = []; s.texts = []
        s.t0 = 0; s.next = 0; s.sfx = []; s.new_best = False

    def start(s, now):
        s.reset(); s.state = "play"; s.t0 = now; s.next = now

    def update(s, now, mask):
        if s.state != "play":
            return
        if now - s.t0 >= s.DUR:
            s.state = "over"
            if s.score > s.best:
                s.best = s.score; s.new_best = True
            return
        if now >= s.next:
            s.next = now + max(.35, 1. - (now - s.t0) / s.DUR * .6)
            k = random.random(); kind = "gold" if k < .12 else "bomb" if k < .27 else "norm"
            s.balls.append({"x": random.uniform(.08, .92), "y": random.uniform(.18, .85), "r": .07,
                            "born": now, "ttl": 4., "kind": kind, "ph": random.random() * 6.28})
        for b in s.balls[:]:
            age = now - b["born"]
            if age > b["ttl"]:
                s.balls.remove(b)
                if b["kind"] != "bomb":
                    s.combo = 0
                continue
            if mask is None or age < .25:
                continue
            mh, mw = mask.shape; cx, cy, r = int(b["x"] * mw), int(b["y"] * mh), max(3, int(b["r"] * mh))
            reg = mask[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
            if reg.size and (reg > 0).mean() > .22:
                s.balls.remove(b); s._pop(b, now)

    def _pop(s, b, now):
        if b["kind"] == "bomb":
            s.combo = 0; pts = -25; s.sfx.append("bomb")
        else:
            s.combo += 1; pts = (30 if b["kind"] == "gold" else 10) * (1 + s.combo // 5); s.sfx.append("pop")
        s.score = max(0, s.score + pts)
        s.rings.append((b["x"], b["y"], now, COL[b["kind"]]))
        s.texts.append((b["x"], b["y"], now, ("+%d" % pts) if pts > 0 else str(pts), COL[b["kind"]]))

    def draw(s, cv, ox, oy, w, h, now, tr):
        T = "ov"; f = ("Segoe UI", 16, "bold")
        for b in s.balls:
            age = now - b["born"]; sc = min(1., age / .25)
            px = ox + b["x"] * w; py = oy + b["y"] * h + math.sin(now * 3 + b["ph"]) * 6
            r = b["r"] * h * sc * (1 + .05 * math.sin(now * 8 + b["ph"])); c = COL[b["kind"]]
            cv.create_oval(px - r * 1.25, py - r * 1.25, px + r * 1.25, py + r * 1.25, outline=c, width=1, tags=T)
            cv.create_oval(px - r, py - r, px + r, py + r, fill=c, outline="#ffffff", width=2, tags=T)
            cv.create_oval(px - r * .55, py - r * .65, px - r * .1, py - r * .25, fill="#ffffff", outline="", tags=T)
            if b["kind"] == "bomb":
                cv.create_text(px, py, text="✕", fill="#450a0a", font=("Segoe UI", int(r * .9), "bold"), tags=T)
            cv.create_arc(px - r * 1.4, py - r * 1.4, px + r * 1.4, py + r * 1.4, start=90,
                          extent=360 * (1 - age / b["ttl"]), style="arc", outline="#ffffff", width=2, tags=T)
        s.rings = [q for q in s.rings if now - q[2] < .5]; s.texts = [q for q in s.texts if now - q[2] < .9]
        for x, y, t0, c in s.rings:
            a = (now - t0) / .5; r = h * (.07 + .18 * a)
            cv.create_oval(ox + x * w - r, oy + y * h - r, ox + x * w + r, oy + y * h + r, outline=c, width=max(1, int(5 * (1 - a))), tags=T)
        for x, y, t0, txt, c in s.texts:
            cv.create_text(ox + x * w, oy + y * h - (now - t0) * 60, text=txt, fill=c, font=("Segoe UI", 20, "bold"), tags=T)
        left = max(0, s.DUR - (now - s.t0)) if s.state == "play" else s.DUR
        cv.create_text(ox + 16, oy + 14, anchor="nw", fill="#ffffff", font=f, tags=T,
                       text=f"{tr('g_score')} {s.score}   x{1 + s.combo // 5}   {tr('g_best')} {s.best}")
        cv.create_text(ox + w - 16, oy + 14, anchor="ne", fill="#fbbf24", font=f, text=f"{left:0.0f}s", tags=T)
        if s.state != "play":
            cv.create_rectangle(ox + w * .15, oy + h * .36, ox + w * .85, oy + h * .64, fill="#020617", outline="#22d3ee", width=2, tags=T)
            msg = tr("g_start") if s.state == "idle" else f"{tr('g_over')}  {s.score}" + ("  ★ " + tr("g_new") if s.new_best else "") + "\n" + tr("g_start")
            cv.create_text(ox + w / 2, oy + h / 2, text=msg, fill="#e2e8f0", font=("Segoe UI", 16, "bold"), justify="center", tags=T)
