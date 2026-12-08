"""Use a phone as the camera.

Wi-Fi: the phone runs an IP-camera app on the same network (IP Webcam, DroidCam, ...). The app gives a
       video address such as http://192.168.1.20:8080/video. Only addresses on your own network are accepted.
USB:   Android with USB debugging: `adb forward` maps the phone's stream to this computer (127.0.0.1).
       Needs Android platform-tools (adb) installed. Some phones also appear as a normal USB webcam; those
       use the camera list in the app.
"""
import ipaddress, shutil, subprocess
from urllib.parse import urlparse, quote

PRESETS = {"ip_webcam": ("IP Webcam (Android)", 8080, "/video"), "droidcam": ("DroidCam", 4747, "/video")}
ALLOWED_SCHEMES = ("http", "https", "rtsp")


def is_own_network(host):
    if not host:
        return False
    if host == "localhost" or host.endswith(".local"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback


def stream_url(host, preset="ip_webcam", port=None, user="", password=""):
    """Builds the address of the phone's video stream. Raises ValueError for anything outside your network."""
    host = (host or "").strip()
    if not is_own_network(host):
        raise ValueError("Use the phone's address on your own network, for example 192.168.1.20")
    _, default_port, path = PRESETS.get(preset, PRESETS["ip_webcam"])
    auth = f"{quote(user, safe='')}:{quote(password, safe='')}@" if user else ""
    return f"http://{auth}{host}:{port or default_port}{path}"


def validate(url):
    """(ok, message). Accepts only stream addresses on your own network."""
    try:
        p = urlparse(url)
    except ValueError:
        return False, "Bad address"
    if p.scheme not in ALLOWED_SCHEMES:
        return False, "The address must start with http:// or rtsp://"
    if not is_own_network(p.hostname or ""):
        return False, "Only addresses on your own network are allowed"
    return True, "ok"


def redact(url):
    """The address without the password, for logs and the screen."""
    p = urlparse(url)
    if not p.password:
        return url
    return url.replace(f"{p.username}:{p.password}@", "***@", 1)


def adb_forward(port=4747):
    """USB: maps the phone's port to this computer and returns the local stream address."""
    exe = shutil.which("adb")
    if not exe:
        raise RuntimeError("adb was not found. Install Android platform-tools, or connect with a Wi-Fi address.")
    r = subprocess.run([exe, "forward", f"tcp:{port}", f"tcp:{port}"], capture_output=True, text=True, timeout=10)
    if r.returncode != 0:
        raise RuntimeError((r.stderr or r.stdout or "adb forward failed").strip())
    return f"http://127.0.0.1:{port}/video"
