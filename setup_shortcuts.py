"""Creates two desktop icons: "EYE Easy" (--easy) and "EYE Full" (--full). Run once: py -3.11 setup_shortcuts.py   (Linux/macOS: python3 setup_shortcuts.py)
Windows: .lnk shortcuts with eye.ico. Linux: .desktop launchers (app menu + Desktop). macOS: .command files on Desktop."""
import os, sys, subprocess, stat

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(HERE, "main.py")
ICO = os.path.join(HERE, "assets", "eye.ico")
PNG = os.path.join(HERE, "assets", "eye.png")
EDITIONS = (("EYE Easy", "--easy", "Easy App - one simple screen"), ("EYE Full", "--full", "Full App - every tool"))


def desktop_dir():
    for d in (os.path.join(os.path.expanduser("~"), "Desktop"), os.path.join(os.path.expanduser("~"), "سطح المكتب")):
        if os.path.isdir(d):
            return d
    return os.path.expanduser("~")


def windows():
    py = sys.executable
    if os.path.basename(py).lower() == "python.exe":
        candidate = os.path.join(os.path.dirname(py), "pythonw.exe")
        if os.path.exists(candidate):
            py = candidate
    ps1 = os.path.join(HERE, "assets", "_make_shortcuts.ps1")
    with open(ps1, "w", encoding="utf-8") as fh:
        fh.write(
            "param([string]$Py,[string]$Main,[string]$Dir,[string]$Ico,[string]$Desk)\n"
            "$W = New-Object -ComObject WScript.Shell\n"
            "foreach ($pair in @(@('EYE Easy','--easy'), @('EYE Full','--full'))) {\n"
            "  $s = $W.CreateShortcut((Join-Path $Desk ($pair[0] + '.lnk')))\n"
            "  $s.TargetPath = $Py\n"
            "  $s.Arguments = '\"' + $Main + '\" ' + $pair[1]\n"
            "  $s.WorkingDirectory = $Dir\n"
            "  $s.IconLocation = $Ico + ',0'\n"
            "  $s.Description = 'EYE Vision Studio 1.0.0'\n"
            "  $s.Save()\n}\n")
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", ps1,
                    "-Py", py, "-Main", MAIN, "-Dir", HERE, "-Ico", ICO, "-Desk", desktop_dir()], check=False)
    print("Desktop shortcuts created: EYE Easy, EYE Full")


def linux():
    apps = os.path.join(os.path.expanduser("~"), ".local", "share", "applications"); os.makedirs(apps, exist_ok=True)
    for name, flag, comment in EDITIONS:
        body = (f"[Desktop Entry]\nType=Application\nName={name}\nComment={comment}\n"
                f"Exec={sys.executable} \"{MAIN}\" {flag}\nPath={HERE}\nIcon={PNG}\nTerminal=false\n"
                "Categories=Utility;Video;\n")
        for target in (os.path.join(apps, name.replace(" ", "-").lower() + ".desktop"),
                       os.path.join(desktop_dir(), name.replace(" ", "-") + ".desktop")):
            with open(target, "w", encoding="utf-8") as fh:
                fh.write(body)
            os.chmod(target, os.stat(target).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    print("Launchers created in the app menu and on the Desktop. If the Desktop icon is blocked, right-click it and choose 'Allow Launching'.")


def mac():
    for name, flag, _ in EDITIONS:
        p = os.path.join(desktop_dir(), name + ".command")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(f"#!/bin/sh\ncd \"{HERE}\"\n\"{sys.executable}\" \"{MAIN}\" {flag}\n")
        os.chmod(p, 0o755)
    print("Desktop files created: EYE Easy.command and EYE Full.command")


def _has_opencv():
    import importlib.util
    return all(importlib.util.find_spec(m) is not None for m in ("cv2", "numpy"))


if __name__ == "__main__":
    if not _has_opencv():
        # a shortcut made with a Python that lacks OpenCV would open a window that cannot start
        print("This Python has no OpenCV/NumPy, so the shortcuts would not start EYE.")
        print("Run: py -3.11 bootstrap.py --install-only   (it installs the packages and creates the shortcuts)")
        sys.exit(1)
    if sys.platform.startswith("win"):
        windows()
    elif sys.platform == "darwin":
        mac()
    else:
        linux()
