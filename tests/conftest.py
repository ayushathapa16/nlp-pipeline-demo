import os

# Settings reads OPENAI_API_KEY at import time; provide a dummy value so
# importing src.config.settings never fails in the test environment.
os.environ.setdefault("OPENAI_API_KEY", "test-key")
os.environ.setdefault("SYSTEM_PROMPT", "test-prompt")
