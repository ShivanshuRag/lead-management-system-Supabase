# GTM Pipeline Error & Fix Log

## 1. `ModuleNotFoundError: No module named 'requests'`

### Error Details
Running `python3 gtm_pipeline.py` failed at line 5:

```text
Traceback (most recent call last):
  File "/Users/shivanshusingh/code File/Revise/first-contributions/Claude_code_gtm/gtm_pipeline.py", line 5, in <module>
    import requests
ModuleNotFoundError: No module named 'requests'
```

### Root Cause
`gtm_pipeline.py` imported the third-party `requests` package (`import requests` and `from requests.exceptions import RequestException, Timeout`), which was not installed in the available Python environments (`Python 3.12.11` at `/opt/homebrew/opt/python@3.12/libexec/bin/python3` and `/usr/bin/python3` only had `pip` and `wheel`).

### Fix Applied
Replaced the `requests` dependency in `gtm_pipeline.py` with Python's built-in standard library modules (`socket`, `urllib.error.HTTPError`, `urllib.error.URLError`, `urllib.request.Request`, and `urllib.request.urlopen`):

1. **Updated imports**: Removed `requests` and `requests.exceptions`, and imported `socket`, `HTTPError`, `URLError`, `Request`, and `urlopen`.
2. **Updated HTTP request handling in `make_api_request_with_retry`**:
   - Serialized the JSON payload with `json.dumps(payload).encode("utf-8")`.
   - Built a `POST` request via `Request(url, data=data, headers=headers, method="POST")` and executed it with `urlopen(request, timeout=10)`.
   - Decoded the response body as UTF-8 and parsed it with `json.loads(body)`.
3. **Preserved retry and error-handling behavior**:
   - **Timeouts**: Caught `(TimeoutError, socket.timeout)` as well as `URLError` when `e.reason` is `(TimeoutError, socket.timeout)`, logging a warning and retrying.
   - **HTTP 4xx/5xx errors**: Caught `HTTPError`, read `e.code`, closed the error response (`e.close()`), and aborted retries on `4xx` client errors except `429` (rate limit).
   - **Connection / URL errors**: Caught `URLError` and retried with exponential backoff (`backoff_factor ** attempt`).
   - **Invalid JSON responses**: Caught `json.JSONDecodeError` when parsing the response body and logged the failure before retrying.

---

## Verification

- **Direct execution**: `python3 gtm_pipeline.py` exited with code `0` without errors (note: `gtm_pipeline.py` defines `make_api_request_with_retry` and `process_webhook_payload` with no `__main__` entrypoint, so direct execution performs no HTTP calls).
- **Behavior checks (mocked HTTP)**: Tested `process_webhook_payload` (valid JSON, invalid JSON, `None` input) and `make_api_request_with_retry` (200 JSON response, `400` abort without retry, `429` retry then success, `socket.timeout` retry, and `URLError` retry) using `unittest.mock.patch` on `urlopen` and `time.sleep`; all assertions passed.
