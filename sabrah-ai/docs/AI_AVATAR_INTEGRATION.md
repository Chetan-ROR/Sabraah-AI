# AI avatar integration

1. Upload the original photo through `PUT /api/v1/users/user-account` as `profile_pic`.
2. Call `POST /api/v1/users/ai-avatar/generate` with the user's bearer JWT; no request body is needed.
3. Poll `GET /api/v1/users/ai-avatar/status` every few seconds until `ready` or `failed`.
4. Display `ai_avatar` when present; otherwise use `profile_pic`, then the preset `avatar` image.
5. `user-account` returns `profile_pic_original` and `ai_avatar` separately, plus `profile_image_preference`. Let the user choose `profile_pic` (original) or `ai_avatar` as primary with `PUT /users/user-account`; render the selected URL from `profile_pic`.

The API queues work in Redis; run `python manage.py process_ai_avatar_jobs` as a separate worker. Configure `SABRAH_AI_BASE_URL` and the same high-entropy `AI_AVATAR_SERVICE_TOKEN` in the private environments of api-repository and Sabraah AI. Configure `OPENAI_API_KEY` and optionally `OPENAI_IMAGE_MODEL=gpt-image-1` only in Sabraah AI. The token and OpenAI key must never be placed in the web client.
