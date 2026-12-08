"""A stand-in for tkinter so the UI code can run headless. It checks Python-level behaviour only
(attribute names, callbacks, state flow); it does not check how widgets look on screen."""
import sys, types

SPECIAL = {"winfo_width": 800, "winfo_height": 600, "winfo_exists": True, "bbox": (0, 0, 60, 16),
           "curselection": (), "size": 0, "coords": [0, 0, 0, 0], "cget": "", "tabs": [], "focus_get": None}


class Widget:
    def __init__(self, *a, **k):
        self._cur = 0; self._val = 0.5 if type(self).__name__ == "Scale" else ""
        self.kw = k
        if a and isinstance(a[0], str) and False:
            pass

    def __setitem__(self, key, value):
        self.kw[key] = value

    def __getitem__(self, key):
        return self.kw.get(key, "")

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        if name in SPECIAL:
            v = SPECIAL[name]
            return lambda *a, **k: v
        if name == "current":
            def cur(*a):
                if a:
                    self._cur = a[0]
                return self._cur
            return cur
        if name == "get":
            return lambda *a: self._val
        if name == "insert":
            def ins(*a):
                if len(a) >= 2:
                    self._val = str(a[1]) if self._val == "" else self._val
            return ins
        if name.startswith("create_"):
            return lambda *a, **k: 1
        return lambda *a, **k: None


class Var:
    def __init__(self, master=None, value=None, **k):
        self._v = value

    def get(self):
        return self._v

    def set(self, v):
        self._v = v


def make_module():
    tk = types.ModuleType("tkinter")
    for name in ("Tk", "Canvas", "Frame", "Entry", "Listbox", "Text", "Toplevel", "PhotoImage"):
        setattr(tk, name, type(name, (Widget,), {}))
    tk.StringVar = type("StringVar", (Var,), {})
    tk.BooleanVar = type("BooleanVar", (Var,), {})
    ttk = types.ModuleType("tkinter.ttk")
    for name in ("Style", "Frame", "Label", "Notebook", "Combobox", "Checkbutton", "Radiobutton", "Button", "Scale"):
        setattr(ttk, name, type(name, (Widget,), {}))
    fd = types.ModuleType("tkinter.filedialog")
    fd.askopenfilename = lambda **k: ""
    fd.askdirectory = lambda **k: ""
    tk.ttk, tk.filedialog = ttk, fd
    return tk, ttk, fd


def install():
    tk, ttk, fd = make_module()
    sys.modules["tkinter"] = tk
    sys.modules["tkinter.ttk"] = ttk
    sys.modules["tkinter.filedialog"] = fd
    tk.Tk = type("Tk", (Widget,), {"focus_get": lambda self: None})
    return tk
