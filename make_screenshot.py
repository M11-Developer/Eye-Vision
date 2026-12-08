"""Saves a real screenshot of the running app (Windows / macOS). Start the app, then run:
   py -3.11 -m pip install pillow   and   py -3.11 make_screenshot.py   (you have 5 s to bring the app to front)."""
import os, time
from PIL import ImageGrab
time.sleep(5)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "screenshots")
os.makedirs(out, exist_ok=True)
ImageGrab.grab().save(os.path.join(out, "eye_screenshot.png"))
print("saved to", out)
