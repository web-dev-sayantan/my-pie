# Local session daemon

```sh
pnpm start serve --db ~/.my-pie/sessions.db --port 8747
```

The daemon binds to `127.0.0.1` and prints one JSON readiness line with its URL. Use `--port 0` to select a free port or `--config` to select a model catalog. The daemon uses the same provider selection and optional `--sandbox` policy as the other CLI modes.

Use the daemon from clients on the same machine. It accepts the loopback host and same-origin browser requests. One daemon owns each SQLite database at a time. The ownership check uses a transaction inside the database, including when two launch paths resolve to the same file. A subsequent launch can recover an owner whose process has exited.

## HTTP routes

- `GET /sessions` lists saved sessions.
- `POST /sessions` creates a session. Send `{}` or a JSON object with `cwd` to choose a workspace. The response is `201` with the session record.
- `POST /sessions/<id>/messages` takes `{"content":"..."}` and returns `202` with `sessionId` and `turnId`. The daemon refreshes cached checkpoints changed by another process and recovers an interrupted turn whose owner has exited. A competing turn in the same session or an overlapping workspace returns `409`, as does a write that races with the refresh. Retry after the competing turn settles.
- `GET /sessions/<id>/events?afterSeq=0` streams SSE. Each frame contains a JSON session event. Persisted events have an SSE `id` equal to their sequence, and text deltas have no ID. The `Last-Event-ID` header takes precedence over the initial query parameter when reconnecting.
- `POST /sessions/<id>/cancel` takes `{"turnId":"..."}` and returns `202` if the active turn accepts cancellation. A stale turn ID returns `409`.

Each write request uses `Content-Type: application/json`. A stream replays saved events after the requested sequence before delivering this daemon's live events. A cached checkpoint refresh keeps existing streams attached. Any intervening stored events are replayed before the next daemon event. Disconnects release subscriptions and leave work running. The daemon cuts off a stream when pending live output exceeds 1 MiB. Reconnect from the last received event ID to catch up. A saved event can exceed the live output limit and is replayed in chunks that respect socket backpressure.

`SIGINT` and `SIGTERM` stop new requests and cancel active daemon turns. SSE streams that still need replay close during shutdown. They can resume from their last event ID after restart. The daemon waits for the session manager to settle before closing the remaining connections and releasing its database lease. If shutdown cannot persist an interruption, the CLI reports the error and exits with status `1`. A subsequent daemon can recover the interrupted session once SQLite is writable.
