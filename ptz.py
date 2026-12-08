"""Virtual PTZ: a digital pan/zoom window that follows where activity happens.

It never touches hardware. A real motorised camera needs an ONVIF-capable camera (not implemented here).

Rules that keep it steady (the 'Safe Zone'):
  * activity must be in one place for `dwell` seconds before the window moves;
  * a target inside the dead band (`deadband`, fraction of the frame) never moves the window;
  * the window eases towards its goal and never moves faster than `max_speed` frame-widths per second;
  * the window always stays inside the frame and never zooms beyond `MAX_ZOOM`;
  * after `idle_return` seconds without activity it returns to the full view.
"""
import math

MAX_ZOOM = 3.0


class ActivityHeat:
    """Activity on a coarse grid. Old activity fades, so the window follows what happens now."""
    def __init__(self, cols=8, rows=6, decay=.97):
        self.cols, self.rows, self.decay = cols, rows, decay
        self.grid = [[0.0] * cols for _ in range(rows)]
        self.pending = 0.0                  # fresh activity since the last update (fading heat does not count)

    def add(self, nx, ny, w=1.0):
        c = min(self.cols - 1, max(0, int(nx * self.cols)))
        r = min(self.rows - 1, max(0, int(ny * self.rows)))
        self.grid[r][c] += w
        self.pending += w

    def tick(self):
        for row in self.grid:
            for i in range(len(row)):
                row[i] *= self.decay

    def peak(self, min_heat):
        """Centre (nx, ny) of the busiest 3x3 neighbourhood, or None. A neighbourhood is more stable than one cell."""
        best, best_v = None, min_heat
        for r in range(self.rows):
            for c in range(self.cols):
                v = 0.0
                for dr in (-1, 0, 1):
                    for dc in (-1, 0, 1):
                        rr, cc = r + dr, c + dc
                        if 0 <= rr < self.rows and 0 <= cc < self.cols:
                            v += self.grid[rr][cc]
                if v > best_v:
                    best, best_v = (c, r), v
        if best is None:
            return None
        c, r = best
        return ((c + .5) / self.cols, (r + .5) / self.rows, best_v)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


class VirtualPTZ:
    def __init__(self, zoom=2.0, dwell=1.0, deadband=.12, idle_return=6.0, max_speed=.45, tau=.5, min_heat=1.2):
        self.zoom = _clamp(float(zoom), 1.0, MAX_ZOOM)
        self.dwell, self.deadband, self.idle_return = dwell, deadband, idle_return
        self.max_speed, self.tau, self.min_heat = max_speed, tau, min_heat
        self.heat = ActivityHeat()
        self.cx = self.cy = .5
        self.target = None; self.target_since = 0.0; self.goal = (.5, .5)
        self.last_active = None; self.state = "full"; self.enabled = False

    def reset(self):
        self.cx = self.cy = .5; self.target = None; self.goal = (.5, .5); self.last_active = None; self.state = "full"

    def _half(self):
        return min(.5, .5 / self.zoom)

    def view(self):
        """Normalised crop (x0, y0, x1, y1) of the frame that is shown."""
        h = self._half()
        x0 = _clamp(self.cx - h, 0.0, 1 - 2 * h); y0 = _clamp(self.cy - h, 0.0, 1 - 2 * h)
        return (x0, y0, x0 + 2 * h, y0 + 2 * h)

    def update(self, now, dt):
        """Advances the window by dt seconds. Returns the state: 'full', 'holding' or 'moving'."""
        if not self.enabled:
            self.reset(); return "full"
        dt = _clamp(dt, 0.0, .2)
        self.heat.tick()
        peak = self.heat.peak(self.min_heat)
        if self.heat.pending > 0:
            self.last_active = now
        self.heat.pending = 0.0
        if peak is None:
            self.target = None                   # the activity faded before the dwell time: do not chase it
        else:
            tx, ty, _ = peak
            if self.target is None or math.hypot(tx - self.target[0], ty - self.target[1]) > self.deadband:
                self.target = (tx, ty); self.target_since = now            # a new place: restart the dwell timer
        idle = self.last_active is None or now - self.last_active > self.idle_return
        if idle:
            self.target = None; self.goal = (.5, .5)
        elif self.target is not None and now - self.target_since >= self.dwell:
            h = self._half()
            gx = _clamp(self.target[0], h, 1 - h); gy = _clamp(self.target[1], h, 1 - h)
            if math.hypot(gx - self.cx, gy - self.cy) > self.deadband:   # Safe Zone: small offsets do not move the window
                self.goal = (gx, gy)
        a = 1 - math.exp(-dt / self.tau)
        ox, oy = self.cx, self.cy
        nx = self.cx + (self.goal[0] - self.cx) * a
        ny = self.cy + (self.goal[1] - self.cy) * a
        dx, dy = nx - ox, ny - oy
        dist = math.hypot(dx, dy); limit = self.max_speed * dt
        if dist > limit > 0:
            nx = ox + dx * limit / dist; ny = oy + dy * limit / dist
        h = self._half()
        self.cx = _clamp(nx, h, 1 - h); self.cy = _clamp(ny, h, 1 - h)
        moved = math.hypot(self.cx - ox, self.cy - oy) > 1e-5
        self.state = "moving" if moved else ("holding" if self.zoom > 1.0 else "full")
        return self.state
