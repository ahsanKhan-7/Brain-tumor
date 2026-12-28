# Security policy

Report a vulnerability privately through GitHub (Security tab, "Report a vulnerability"),
not in a public issue. I aim to reply within 7 days.

## Controls

| Risk | Control |
|---|---|
| Large or malicious uploads | Up to 3 files, 6 MB each (never read beyond that), JPEG, PNG, WebP or BMP only, pixel count checked from the header before decoding (40 megapixels), minimum 32 px side |
| Prompt injection through the chat | Request body validated with Pydantic; roles limited to user and assistant; at most 40 messages, last 12 sent, 1,500 characters each. The scan context is rebuilt on the server: the finding must be a known class, doctors and meanings come from the server's table, unknown warnings and areas are dropped |
| Medicine advice | System prompts forbid it and a regex filter replaces any reply that mentions a medicine, dose or prescription |
| Abuse and cost | Per-client limit on POST routes (20 a minute by default, `429` with `Retry-After`) and one retry at most on LLM errors |
| Secrets | `GROQ_API_KEY` only from the environment; `.env` is ignored; gitleaks scans the full history in CI |
| Dependencies | Pinned runtime versions, `pip-audit` in CI, Dependabot weekly |

## Known gaps

- The rate limit lives in memory per serverless instance, so it slows one client on one
  instance but is not a real quota. Use the hosting provider's firewall for that.
- Uploaded images are processed in memory and not stored, but the LLM provider receives the
  classifier's output (not the image). Check the provider's data policy before real use.
- No authentication: the demo is public by design.
