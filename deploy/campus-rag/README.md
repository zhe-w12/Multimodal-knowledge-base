# Campus student RAG runtime

`campus_rag` is a project-owned copy of the RAG package from `manufacturing_rag`, based on GitHub `main` at `1af4b9776d6dd18c77d3fcd1c5e908341f11e09a`. The student service imports only `campus_rag`; it does not import or mount the original package. Keep both packages separate when updating either project.

The Compose service builds its own Python image and persists only campus RAG state under `/xiaoxiaozhi/agent-rag`. It reads the existing server-only `/etc/campus-agent-rag.env`; that file and its credentials must never be copied into Git.

The image installs PaddleX's OCR extra and the PaddleOCR package without its unrelated optional IE/multimodal extras. This keeps OCR available without downgrading the LangChain 1.x version used by campus query rewriting.

The API listens on `127.0.0.1:8012` and uses the campus Milvus endpoint `127.0.0.1:19532`, the campus model proxy at `127.0.0.1:8011`, the campus gateway at `127.0.0.1:8010`, and the existing OCR service at `127.0.0.1:5100`. Host networking is required because those internal services bind to loopback. The API itself remains loopback-only and Compose publishes no public port.

The server unit is `campus-agent-rag-api.service`. Deploy code with `git pull --ff-only origin main`, run `docker compose -f /Multimodal-knowledge-base/deploy/campus-rag/compose.yml build`, then restart the unit. Keep the runtime knowledge file, attachment directory, auth state, and logs in their server data paths.
