# Retrieval notes

Public dataset cards and API metadata were retrieved on 2026-11-24; data downloads are pinned by revision and verified by SHA256. Dataset metadata are saved as `*_api.json` and `*_README.md`.

The GitHub REST tree endpoint returned HTTP 403, and git transport failed due to a local proxy configuration. The public source was instead retrieved via GitHub codeload archive. `exgentic-main/` is a read-only reference snapshot for task/label semantics, not an installed runtime dependency. The raw AgentRx README endpoint returned HTTP 401; its saved response is an error response, while the dataset card and official project README were examined through web retrieval. No AgentRx trajectories are claimed as downloaded or evaluated.

No scholarly PDF was claimed as fully read. Source records distinguish primary abstract/documentation inspection from source-code inspection and implemented replication.
