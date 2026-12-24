# API (all under /api, JSON)
| Method | Path | Purpose |
|---|---|---|
| GET | /health | status, counts, active embedder/store/captioner |
| POST | /images | multipart `file` (one or many), optional `caption` |
| GET | /images, /images/{id} | list / detail with versions |
| GET | /images/{id}/file?v=N, /thumb?v=N | image bytes |
| PATCH | /images/{id} | `{"caption": "..."}` and re-index |
| DELETE | /images/{id} | delete image + versions |
| POST | /images/{id}/edit | `{"operations":[{"op":"brightness","params":{"factor":1.3}}]}` |
| POST | /images/{id}/edit-text | `{"instruction":"make it warmer"}` |
| POST | /images/{id}/restore | `{"version": 1}` |
| GET | /search?q=sunset&k=12 | ranked results, `score` 0-1 |
| POST | /reindex | rebuild vector index |

Errors: `{"error":{"code","message","details","request_id"}}` with 404 / 413 / 415 / 422 / 503 / 500.
