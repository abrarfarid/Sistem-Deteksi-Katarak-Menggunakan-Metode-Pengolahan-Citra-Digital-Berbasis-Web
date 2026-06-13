"""
SiKatarak — HTTPS Local Server with Patient Database API
Jalankan: python server.py
Lalu buka: https://<IP-laptop>:8080
"""

import http.server
import ssl
import os
import socket
import json
import re
from datetime import datetime
from urllib.parse import urlparse

PORT = 8080
CERT = 'cert.pem'
KEY  = 'key.pem'
DB_FILE = 'patients_db.json'

# ── Load / init database JSON ──
def load_db():
    if os.path.exists(DB_FILE):
        try:
            with open(DB_FILE, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception:
            pass
    return []

def save_db(patients):
    # Tulis ke file sementara dulu, baru rename — cegah korupsi data saat server tiba-tiba mati
    tmp = DB_FILE + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(patients, f, ensure_ascii=False, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, DB_FILE)

# ── Auto-buat self-signed certificate jika belum ada ──
if not os.path.exists(CERT) or not os.path.exists(KEY):
    print("📋 Certificate belum ada, membuat self-signed certificate...")
    try:
        from OpenSSL import crypto
        k = crypto.PKey()
        k.generate_key(crypto.TYPE_RSA, 2048)
        cert = crypto.X509()
        cert.get_subject().CN = 'sikatarak-local'
        cert.set_serial_number(1)
        cert.gmtime_adj_notBefore(0)
        cert.gmtime_adj_notAfter(365 * 24 * 60 * 60)
        cert.set_issuer(cert.get_subject())
        cert.set_pubkey(k)
        cert.sign(k, 'sha256')
        with open(CERT, 'wb') as f:
            f.write(crypto.dump_certificate(crypto.FILETYPE_PEM, cert))
        with open(KEY, 'wb') as f:
            f.write(crypto.dump_privatekey(crypto.FILETYPE_PEM, k))
        print("✓ Certificate berhasil dibuat (cert.pem + key.pem)")
    except ImportError:
        print("✗ pyopenssl tidak terinstall.")
        print("  Jalankan: pip install pyopenssl")
        print("  Lalu jalankan ulang: python server.py")
        exit(1)

# ── Deteksi IP lokal otomatis ──
def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(('8.8.8.8', 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except:
        return '127.0.0.1'

# ── Custom Request Handler ──
class SiKatarakHandler(http.server.SimpleHTTPRequestHandler):

    def log_message(self, format, *args):
        # Custom log: tampilkan API calls saja
        msg = format % args
        if '/api/' in self.path:
            print(f"  [API] {self.address_string()} — {msg}")
        else:
            super().log_message(format, *args)

    def send_cors_headers(self):
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, DELETE, OPTIONS')
        self.send_header('Access-Control-Allow-Headers', 'Content-Type')

    def do_OPTIONS(self):
        self.send_response(200)
        self.send_cors_headers()
        self.end_headers()

    def do_GET(self):
        parsed = urlparse(self.path)

        # GET /api/patients — ambil semua data pasien
        if parsed.path == '/api/patients':
            patients = load_db()
            body = json.dumps(patients, ensure_ascii=False).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_cors_headers()
            self.send_header('Content-Length', len(body))
            self.end_headers()
            self.wfile.write(body)
            return

        # GET /api/patients/<id> — ambil satu pasien
        m = re.match(r'^/api/patients/(.+)$', parsed.path)
        if m:
            pid = m.group(1)
            patients = load_db()
            rec = next((p for p in patients if p.get('id') == pid), None)
            if rec:
                body = json.dumps(rec, ensure_ascii=False).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json; charset=utf-8')
                self.send_cors_headers()
                self.send_header('Content-Length', len(body))
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.send_cors_headers()
                self.end_headers()
            return

        # Fallback: serve file statis
        super().do_GET()

    def do_POST(self):
        parsed = urlparse(self.path)

        # POST /api/patients — simpan data pasien baru
        if parsed.path == '/api/patients':
            length = int(self.headers.get('Content-Length', 0))
            raw = self.rfile.read(length)
            try:
                record = json.loads(raw.decode('utf-8'))
            except Exception as e:
                self.send_response(400)
                self.send_cors_headers()
                self.end_headers()
                self.wfile.write(b'Bad JSON')
                return

            patients = load_db()

            # Cegah duplikat ID — update jika sudah ada
            existing_idx = next((i for i, p in enumerate(patients) if p.get('id') == record.get('id')), None)
            if existing_idx is not None:
                patients[existing_idx] = record
                action = 'updated'
            else:
                patients.insert(0, record)
                action = 'inserted'

            save_db(patients)
            print(f"  [DB] {action.upper()}: {record.get('id')} — {record.get('name')} ({record.get('diagnosis')})")

            resp = json.dumps({'ok': True, 'action': action, 'id': record.get('id')}).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_cors_headers()
            self.send_header('Content-Length', len(resp))
            self.end_headers()
            self.wfile.write(resp)
            return

        super().do_POST()

    def do_DELETE(self):
        parsed = urlparse(self.path)

        # DELETE /api/patients/<id>
        m = re.match(r'^/api/patients/(.+)$', parsed.path)
        if m:
            pid = m.group(1)
            patients = load_db()
            before = len(patients)
            patients = [p for p in patients if p.get('id') != pid]
            save_db(patients)
            deleted = before - len(patients)
            resp = json.dumps({'ok': True, 'deleted': deleted}).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_cors_headers()
            self.send_header('Content-Length', len(resp))
            self.end_headers()
            self.wfile.write(resp)
            return

        super().do_DELETE()


# ── Jalankan HTTPS server ──
local_ip = get_local_ip()

with http.server.HTTPServer(('0.0.0.0', PORT), SiKatarakHandler) as httpd:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(CERT, KEY)
    httpd.socket = context.wrap_socket(httpd.socket, server_side=True)

    print("=" * 55)
    print("  🔒 SiKatarak HTTPS Server  (+ REST API)")
    print("=" * 55)
    print(f"  Laptop   : https://localhost:{PORT}")
    print(f"  HP/Tablet: https://{local_ip}:{PORT}  ← pakai ini")
    print("=" * 55)
    print("  API Endpoints:")
    print(f"    GET    /api/patients        — ambil semua data")
    print(f"    POST   /api/patients        — simpan data baru")
    print(f"    DELETE /api/patients/<id>   — hapus data")
    print("=" * 55)
    print(f"  Database: {DB_FILE} (tersimpan permanen di disk)")
    print("=" * 55)
    print("  ⚠️  Saat buka di HP, klik 'Advanced' → 'Proceed'")
    print("      untuk melewati peringatan self-signed cert.")
    print("=" * 55)
    print("  Tekan Ctrl+C untuk menghentikan server")
    print()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n  Server dihentikan.")
