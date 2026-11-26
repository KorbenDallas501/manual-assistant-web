# Manual Assistant (web)

Offline manual search that runs in the browser and can be added to an iPhone/iPad home screen.
Manuals are added on the device from `.mkpkg` packages and stay on the device; none are included here.

Test version: same model, tokenizer and database as the Windows app; search is a simplified hybrid
(keywords + meaning + prepared tasks, fused by rank).

Third-party parts (all free to use and share):
- SQLite WASM (public domain) - `lib/sqlite3.*`
- ONNX Runtime Web (MIT, Microsoft) - `lib/ort*`
- fflate (MIT) - `lib/fflate.mjs`
- bge-small-en-v1.5 embedding model (MIT, BAAI) - `model/`
