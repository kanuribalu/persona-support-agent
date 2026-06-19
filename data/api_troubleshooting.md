# API Troubleshooting Guide

## Authentication Errors

### 401 Unauthorized Error
A 401 error means your API key is either missing, expired, or invalid.

**How to fix:**
1. Go to your Dashboard → Settings → API Keys
2. Check if your key is marked as Active
3. If expired, click "Regenerate Key" to create a new one
4. Update your application with the new key immediately
5. Always store keys in environment variables, never hardcode them

**Correct Header Format:**
```
Authorization: Bearer YOUR_API_KEY_HERE
Content-Type: application/json
```

### 403 Forbidden Error
A 403 error means your key is valid but lacks permission for this specific endpoint.

**How to fix:**
1. Check your subscription plan — some endpoints require Pro or Enterprise tier
2. Go to Dashboard → API Permissions to review your access level
3. Contact sales if you need elevated permissions

### 429 Too Many Requests
You have exceeded the API rate limit.

**Rate Limits by Plan:**
- Free Tier: 60 requests per minute
- Pro Tier: 500 requests per minute
- Enterprise: Unlimited (with fair-use policy)

**How to fix:**
1. Implement exponential backoff in your retry logic
2. Cache responses where possible to reduce API calls
3. Upgrade your plan if you consistently hit limits

---

## Connection Errors

### Timeout Errors
If API calls time out after 30 seconds, try:
1. Check your internet connection stability
2. Reduce payload size — keep request bodies under 1MB
3. Use our async endpoints for large batch operations

### SSL Certificate Errors
If you see SSL handshake failures:
1. Ensure your system date and time are correct
2. Update your SSL certificate bundle: `pip install --upgrade certifi`
3. Do not disable SSL verification in production

---

## SDK Configuration

### Python SDK Setup
```python
import os
from google import genai

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))

response = client.models.generate_content(
    model="gemini-2.5-flash-preview-05-20",
    contents="Your prompt here"
)
print(response.text)
```

### Required Headers for REST API
```
POST https://api.example.com/v1/messages
Authorization: Bearer YOUR_API_KEY
Content-Type: application/json
X-Request-ID: unique-request-id-here
```

---

## Webhook Configuration

### Setting Up Webhooks
1. Navigate to Dashboard → Integrations → Webhooks
2. Click "Add Endpoint" and enter your server URL
3. Select the event types you want to receive
4. Copy the Webhook Secret and store it securely
5. Verify the signature on every incoming request

### Webhook Signature Verification
```python
import hmac, hashlib

def verify_webhook(payload, signature, secret):
    expected = hmac.new(secret.encode(), payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature)
```

---

## Database Integration Errors

### Connection Pool Exhausted
If you see "too many connections" errors:
1. Implement connection pooling with a max pool size of 10-20
2. Ensure connections are closed after each transaction
3. Use context managers: `with db.connect() as conn:`

### Internal Server Errors (500)
If our API returns 500 errors:
1. Check our Status Page at status.example.com for known incidents
2. Retry with exponential backoff (wait 1s, 2s, 4s, 8s between retries)
3. Capture the X-Request-ID from the response header and include it when contacting support
