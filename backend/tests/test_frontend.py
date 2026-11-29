"""Test the frontend + backend integration."""
import urllib.request
import urllib.error
import json

print("=" * 60)
print("FRONTEND FILES SERVED")
print("=" * 60)

for path in ["/", "/style.css", "/script.js"]:
    try:
        req = urllib.request.Request(f"http://127.0.0.1:8000{path}")
        with urllib.request.urlopen(req, timeout=10) as resp:
            content = resp.read().decode("utf-8")
            print(f"{path}: {resp.status} OK, {len(content)} bytes")
    except Exception as e:
        print(f"{path}: FAILED - {e}")

print()
print("=" * 60)
print("API ENDPOINT TESTS")
print("=" * 60)


def post(url, data):
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8")
    except Exception as e:
        return "ERR", str(e)


print()
print("--- Test 1: Valid question ---")
code, body = post("http://127.0.0.1:8000/api/ask", {"question": "What is the recommended coolant concentration?"})
print(f"Status: {code}")
print(f"Body: {body[:300]}")

print()
print("--- Test 2: Empty question ---")
code, body = post("http://127.0.0.1:8000/api/ask", {"question": ""})
print(f"Status: {code}")
print(f"Body: {body[:300]}")

print()
print("--- Test 3: Whitespace-only question ---")
code, body = post("http://127.0.0.1:8000/api/ask", {"question": "   "})
print(f"Status: {code}")
print(f"Body: {body[:300]}")

print()
print("--- Test 4: Missing question field ---")
code, body = post("http://127.0.0.1:8000/api/ask", {})
print(f"Status: {code}")
print(f"Body: {body[:300]}")

print()
print("--- Test 5: Health check ---")
req = urllib.request.Request("http://127.0.0.1:8000/api/health")
with urllib.request.urlopen(req, timeout=10) as resp:
    print(f"Status: {resp.status}")
    print(f"Body: {resp.read().decode('utf-8')}")