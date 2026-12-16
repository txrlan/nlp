curl.exe -fsS http://127.0.0.1:8000/v1/chat/completions `
    -H 'Content-Type: application/json' `
    -d '{"model":"qwen","messages":[{"role":"user","content":"What is 17 + 25? Answer with the number only."}],"temperature":0,"max_tokens":20}'
