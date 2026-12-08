import http.server, threading, time, unittest, cv2, numpy as np
from unittest import mock
import phone
from tests.helpers import tmpdir, cleanup


class Addresses(unittest.TestCase):
    def test_builds_wifi_address_with_preset_port(self):
        self.assertEqual(phone.stream_url("192.168.1.20"), "http://192.168.1.20:8080/video")
        self.assertEqual(phone.stream_url("10.0.0.5", "droidcam"), "http://10.0.0.5:4747/video")

    def test_refuses_public_addresses(self):
        for host in ("8.8.8.8", "example.com", "", "1.1.1.1"):
            with self.subTest(host=host), self.assertRaises(ValueError):
                phone.stream_url(host)

    def test_password_is_escaped_and_redacted(self):
        url = phone.stream_url("192.168.1.20", user="me", password="p@ss/w")
        self.assertIn("p%40ss%2Fw", url)
        self.assertNotIn("p@ss/w", phone.redact(url))

    def test_validate(self):
        self.assertTrue(phone.validate("http://192.168.1.20:8080/video")[0])
        self.assertFalse(phone.validate("https://api.example.com/video")[0])
        self.assertFalse(phone.validate("ftp://192.168.1.2/x")[0])
        self.assertFalse(phone.validate("http://8.8.8.8/video")[0])

    def test_usb_needs_adb(self):
        with mock.patch("shutil.which", return_value=None):
            with self.assertRaises(RuntimeError):
                phone.adb_forward()

    def test_usb_forward_returns_local_address(self):
        fake = mock.Mock(returncode=0, stdout="", stderr="")
        with mock.patch("shutil.which", return_value="/usr/bin/adb"), mock.patch("subprocess.run", return_value=fake):
            self.assertEqual(phone.adb_forward(4747), "http://127.0.0.1:4747/video")


class MJPEGPhone(http.server.BaseHTTPRequestHandler):
    """Behaves like IP Webcam: a multipart/x-mixed-replace stream of JPEG frames."""
    protocol_version = "HTTP/1.0"

    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            for i in range(200):
                if self.server.stop_flag:
                    break
                f = np.zeros((240, 320, 3), np.uint8)
                cv2.rectangle(f, (10 + i, 60), (90 + i, 180), (255, 255, 255), -1)
                ok, buf = cv2.imencode(".jpg", f)
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + buf.tobytes() + b"\r\n")
                self.wfile.flush(); time.sleep(.03)
        except (BrokenPipeError, ConnectionResetError):
            pass


class LivePhoneStream(unittest.TestCase):
    PORT = 18553

    def setUp(self):
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", self.PORT), MJPEGPhone)
        self.srv.stop_flag = False
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.base = tmpdir()

    def tearDown(self):
        self.srv.stop_flag = True
        self.srv.shutdown(); self.srv.server_close()
        cleanup(self.base)

    def test_phone_stream_delivers_frames_to_the_app(self):
        import engine
        core = engine.Core(self.base)
        try:
            ok = core.open(f"http://127.0.0.1:{self.PORT}/video", "stream")
            self.assertTrue(ok)
            deadline = time.time() + 6
            while time.time() < deadline and core.fid < 15:
                time.sleep(.05)
            self.assertGreaterEqual(core.fid, 15)
            self.assertEqual(core.source_status, "live")
        finally:
            core.alive = False; time.sleep(.1)

    def test_unreachable_phone_reports_offline(self):
        import engine
        core = engine.Core(self.base)
        try:
            self.assertFalse(core.open("http://127.0.0.1:1/video", "stream"))
            self.assertEqual(core.source_status, "offline")
        finally:
            core.alive = False; time.sleep(.1)


if __name__ == "__main__":
    unittest.main()
