"""Quick test of the Flask app API."""
import re
import requests

s = requests.Session()
BASE = "http://127.0.0.1:5005"

# Register first
r = s.get(f"{BASE}/register")
csrf = re.search(r'value="([^"]+)"[^>]*name="csrf_token"', r.text) or re.search(r'name="csrf_token"[^>]*value="([^"]+)"', r.text)
token = csrf.group(1) if csrf else ""
r = s.post(f"{BASE}/register", data={
    "csrf_token": token, "username": "tester", "email": "tester@test.com",
    "password": "test1234", "confirm_password": "test1234"
}, allow_redirects=True)
print(f"Register: {r.status_code}, URL: {r.url}")

# Login
r = s.get(f"{BASE}/login")
csrf = re.search(r'value="([^"]+)"[^>]*name="csrf_token"', r.text) or re.search(r'name="csrf_token"[^>]*value="([^"]+)"', r.text)
token = csrf.group(1) if csrf else ""
r = s.post(f"{BASE}/login", data={"csrf_token": token, "email": "tester@test.com", "password": "test1234"}, allow_redirects=True)
print(f"Login: {r.status_code}, URL: {r.url}")
if "/login" in r.url:
    print("  Login FAILED - still on login page")
    print(f"  Response snippet: {r.text[r.text.find('flash'):r.text.find('flash')+200] if 'flash' in r.text else r.text[:200]}")

# Test metrics
r = s.get(f"{BASE}/api/metrics")
print(f"Metrics: {r.status_code}, content-type: {r.headers.get('content-type','')}")
print(f"  Body[:200]: {r.text[:200]}")
if r.status_code == 200 and "application/json" in r.headers.get("content-type", ""):
    m = r.json()
    print(f"  Dataset size: {m.get('dataset_size')}")
    print(f"  Best ML: {m.get('best_ml_model')}")
    print(f"  Models: {len(m.get('model_details', []))}")
    for d in m.get('model_details', []):
        met = d.get('metrics', {})
        print(f"    {d['display_name']}: Acc={met.get('accuracy',0)*100:.1f}% F1={met.get('f1_score',0)*100:.1f}%")
else:
    print(f"  Response: {r.text[:200]}")

# Test analyze
print("\nTesting analyze...")
r2 = s.get(f"{BASE}/dashboard")
csrf2 = re.search(r'name="csrf_token"[^>]*value="([^"]+)"', r2.text)
if not csrf2:
    csrf2 = re.search(r'value="([^"]+)"[^>]*name="csrf_token"', r2.text)

test_article = "Breaking news: Scientists have discovered a new species of dinosaur in the Amazon rainforest. The creature, estimated to be millions of years old, was found perfectly preserved in volcanic ash. Researchers from Harvard University confirmed the finding after extensive DNA analysis."
r = s.post(f"{BASE}/api/analyze", json={"title": "Test Article", "article_text": test_article}, headers={"Content-Type": "application/json"})
print(f"Analyze: {r.status_code}")
if r.status_code in (200, 201):
    a = r.json()
    print(f"  Prediction: {a['predicted_label']}")
    print(f"  Confidence: {a['confidence_score']}%")
    print(f"  Credibility: {a['credibility_score']}%")
    print(f"  Strategy: {a['model_breakdown']['selected_strategy']}")
    for p in a['model_breakdown'].get('individual_predictions', []):
        print(f"    {p['model_name']}: {p['probability_fake']:.1f}% fake, weight={p.get('ensemble_weight', 0):.3f}")
    print(f"  Fake terms: {a['explanation'].get('fake_supporting_terms', [])}")
    print(f"  Real terms: {a['explanation'].get('real_supporting_terms', [])}")
else:
    print(f"  Error: {r.text[:300]}")
