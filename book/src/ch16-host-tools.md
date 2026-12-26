# Host tools: RCEdb, HTTP, media, redacted replay and chat

This chapter covers five tools of the RCE host runtime, the program
that runs an RCE program against the outside world and keeps its log D
of admitted events. Codes such as HC-3 (host contract rule 3), HS-9 (host
storage rule 9) and T8 (theorem 8), and section numbers such as 6.7 or
E.8, name rules of [the RCE specification](https://github.com/openIE-dev/rce/blob/main/spec/RCE-SPEC.md).

These commands ship in the `rce` binary. The program of this chapter,
`hello_http.rce`, is checked with `rce test` like the listings of the
other chapters; serving it needs a network, so the exchange shown with it
is an example, not checked output.

## `rce db D CMD [ARGS]`: RCEdb from the command line

RCEdb is the database of an RCE system: its tables, rows, edges, schemas
and indexes are state of an RCE module (`rcedb/rcedb.rce`), and its only
storage is a durable log D of the host runtime. Appendix E.8 gives the
normative rules; this section describes the command. `rce db` is
serverless and in-process: the directory D is the database, and each
command opens it, admits at most one event and closes it. There is no
daemon, no network listener and no query engine outside RCE.

Write commands admit one event to D and print `ok seq N`, where N is the
sequence number of the entry they appended, or `KEPT E` with the
error E the module raised; a kept write changes no state (T8).

| Command | Effect |
|---|---|
| `insert T K ROW` | add row ROW under key K of table T (the state is kept, with `Exists`, when K is present) |
| `delete T K` | remove row K (the state is kept, with `Missing`, when absent) |
| `link S L D2` / `unlink S L D2` | add or remove the edge from S to D2 with label L |
| `schema T COLS` | give table T a typed schema, COLS as `name:text`, `name:i64` or `name:bool`, comma-separated; allowed only while T has no rows |
| `index T COL` | keep a secondary index on column COL of T, a fold of D (HS-7) |

Under a schema a row is its cells in column order, separated by the
horizontal tab U+0009; a row whose cells do not parse as their column
types keeps the state, with `BadRow`. Read commands append nothing (HS-8):

| Command | Output |
|---|---|
| `scan T [START]` | `KEY<TAB>ROW` per row of T from key START, in canonical key order |
| `lookup T COL VALUE` | the rows whose column COL equals VALUE, through the index when one exists |
| `edges S` | `LABEL<TAB>DST` per edge from S |
| `describe` | per table: row count, schema and indexes |
| `dump` | every row and edge, one line each |
| `emit sqlite\|postgres\|duckdb\|cypher` | the state as Structured Query Language (SQL) statements for SQLite, PostgreSQL or DuckDB, or openCypher `MERGE` statements, headed by the entry count and state hash of D they project |
| `as-of N scan T [START]` | the scan of T over the fold of the first N entries of D (time travel, HS-9) |

An emitted store is a projection of D and never feeds back into it: the
foreign engine's durability and ordering do not reach δ. A runnable example is `run.sh rcedb` in the examples of the host runtime.

## Serving HTTP: `rce host serve http HOST:PORT FILE D`

`rce host serve` is the host loop. It admits each input into D as it
arrives, performs the effects the step emits, and admits each effect's
result as another input. A line on standard input is an input written in
event syntax, a declared `Tick(n)` arrives every frame, and `Display(data)`
is written to standard output. When the loop ends, D is replayed with
every adapter disconnected, and the run counts only if replay gives the
state hash the live run had.

With `http HOST:PORT` the host listens on that address itself and turns
each request of the Hypertext Transfer Protocol (HTTP/1.1) into one
input. The listing declares the request, the malformed request, the
response and its result with the host's own shapes, so each is delivered
exactly. A program may declare them with other fields, or not at all:
the host then delivers each value as the declaration takes it, matching
fields by name, and records in D what it did not deliver and why
(Appendix E, E.4c, HD-2).

```rce
{{#include ../listings/ch16/hello_http.rce}}
```

Each request arrives as `HttpRequest(id, method, target, version, names,
values, body)`. The `id` is the sequence number of the request's own entry
in D, and the step answers by emitting `HttpRespond` with the same `req`. Run
`rce host serve http 127.0.0.1:8080 hello_http.rce D` and, in
another terminal, `curl -i http://127.0.0.1:8080/hello` prints:

```text
HTTP/1.1 200 OK
Content-Type: text/plain
Content-Length: 6

hello
```

The host wrote the status line and `Content-Length`; every other byte
came from the program. Whether the host also writes `Connection: close`
and closes the connection depends on the request's version and its
Connection field, which D records, so every response is a function of D
(HC-26). A
response the host cannot write correctly, for example one with a status
outside 200 to 599 or a `Content-Length` written by the program, fails
the effect, with the reason in `HttpRespondDone`, and leaves the request
open, so the step that receives that result can answer again. A `delivered` result means the host
handed the response to the connection; a client that has gone by the
time it is written is not reported.

The host reads requests from many connections at once, so a client that
sends nothing holds up no other. It applies its limits before a byte
enters D: a request line over 8,192 bytes, a head over 64 KiB or 100
fields, a body over 1,000,000 bytes, a head not complete within 10
seconds of its first byte, and any error of syntax arrive as
`HttpMalformed(id, status, why)`, with 414, 431, 413, 408 or 400 as the
status, and the program answers them like any other request (HC-25). A
connection that closes before its request is complete adds nothing. An
idle host appends nothing to D. The termination signal (SIGTERM) stops
the loop: the host stops accepting connections, gives the open requests
up to 5 seconds, makes D durable and validates it.

`programs/network/notes_http.rce` is a complete JSON notes service
written this way. Its examples test every answer without a network.

## Bytes, kept steps and restarts

Three inputs reach a program on the host that it never asks for.

- **Bytes.** Bytes from outside arrive exactly as they were received, as
  a `List[i64]` of values from 0 to 255: the body of `HttpRequest`, and
  the data of `NetRecvDone` below (HC-10a). A body that is not valid UTF-8
  is therefore a value, not a trap; `utf8.utf8_valid(&b)` from `use
  text.utf8` tells the step whether it may call `b.utf8()`.
- **Kept steps.** When a step keeps the state, by a declared error, a trap
  or a limit such as fuel, D records the input with the state unchanged
  (chapter 6), then `host.StepKept`, and then, if the program declares
  `event StepKept(seq: u64, cause: text)`, the input `StepKept` with the
  kept entry's seq and a cause: `fail`, `trap`, `fuel`,
  `size`, `value` or `depth` (HC-21). On the HTTP event host the seq is
  the id of the request, so the `StepKept` step of `hello_http.rce` answers
  that request with 500 instead of leaving its client waiting.
- **Restarts.** Sockets and terminals belong to one host process. A host
  started on an existing D appends `host.Restarted` with its own seq, and
  admits `Restarted(below: u64)` if the program declares it, before it
  reports every request the earlier process left unanswered as `failed`
  with `interrupted` (HC-22). New ids start at `below`, so an id the
  program kept from before the restart names no new socket.

## A log belongs to its program

A log D replays to the state its program derived only with that same
program. So the host binds the two (HC-27): beside D it keeps the file
`D.program`, which holds the *module hash* of the program, the SHA-256 of
its text in canonical layout (so layout and comments are not part of it).
`rce host run` and `rce host serve` write `D.program` when it is absent.
A program whose hash differs from it requires change on that log: the host
names both hashes and opens nothing, so D is unchanged. `rce host replay`
checks it too. Here the log `counter.log` was written by the counter of the
tour, and the version that stops at zero without saying so is offered to
it:

```text
$ rce host replay ../tour/sloppy.rce counter.log
{{#include ../listings/ch16/bound_log.out}}
```

A changed program starts a new log. For a change that `rce change`
(chapter 18) classifies as an erratum, the operator may instead write the
new hash into `D.program`, and that write is the record of the decision.
The module hash covers the program's own text, not the library modules it
uses, which the `rce` build pins.

## Running a program as a service

`docs/DEPLOY.md` in the repository runs `programs/network/notes_http.rce`
as a service, with the released binary (chapter 1) or the container image
`ghcr.io/openie-dev/rce`. The image runs `rce` as an unprivileged user, with
the working directory `/srv` and the volume `/data` for logs:

```sh
docker run -d --name notes -p 8080:8080 \
  -v rce-data:/data -v "$PWD/programs/network:/srv:ro" \
  ghcr.io/openie-dev/rce:latest \
  host serve http 0.0.0.0:8080 /srv/notes_http.rce /data/notes
```

The state is always the replay of D, so D is the only thing to keep.
Stopping the container sends the termination signal, which ends the loop
after the entry in progress; a new process on the same log continues where
the last one stopped. To back up, stop the service, copy the log directory
and check the copy with `rce host replay`.

## Serving a program as a RAP tool: `rce host serve rap HOST:PORT`

RAP, the Reactive Agent Protocol of the Infinity project
(github.com/hydro-project/infinity), connects agent runtimes to tools over
HTTP without holding a connection open: the runtime POSTs an invocation,
the tool answers 200 at once, and later POSTs the result to a callback URL
the invocation named. `rce host serve rap HOST:PORT` serves any program as
such a tool, unchanged (Appendix E, HC-34 to HC-36):

- The toolset, at `GET /.well-known/rap-toolset`, has one operation per
  event the program accepts from outside, and the JSON Schema of the
  event's fields as its `inputSchema`. Events the host delivers itself,
  such as `Tick` or `StepKept`, are not operations.
- Each invocation, POSTed to `/invoke`, is appended to D and made durable
  before the host answers 200, and is stepped after. One whose operation
  or arguments do not conform is answered 200 too, and its result is an
  error. A second invocation with the same `group_id` and `id` is answered
  from D and not stepped again.
- The result's text is the step's outputs as JSON, or an error that starts
  with `Error: ` and names the cause of a kept step. Its digest is in D, so
  `rce host replay rap` prints every result byte for byte. The host POSTs it
  to the callback URL until the runtime answers, and a host started on the
  same D sends again a result whose delivery did not complete.

A result goes only to an address granted with `callback HOST:PORT`, since
the host opens no connection it was not granted. The bank account of
`spec/examples/04_bank_account.rce` serves as a tool with two operations,
`Deposit` and `Withdraw`. To try it by hand, start a receiver for the
results on port 3002 in one terminal:

```sh
python3 -c 'import http.server as h
class R(h.BaseHTTPRequestHandler):
    def do_POST(s):
        print(s.rfile.read(int(s.headers["Content-Length"])).decode(), flush=True)
        s.send_response(200); s.end_headers()
h.HTTPServer(("127.0.0.1", 3002), R).serve_forever()'
```

serve the program in a second one:

```sh
rce host serve rap 127.0.0.1:3001 callback 127.0.0.1:3002 spec/examples/04_bank_account.rce bank.log
```

and in a third, read the toolset and invoke `Withdraw` before any deposit:

```sh
curl -s http://127.0.0.1:3001/.well-known/rap-toolset
curl -s -w '%{http_code}\n' -H 'Content-Type: application/json' \
  -d '{"operation":"Withdraw","arguments":{"amount":5},"id":"call_1","group_id":"thread_1","callback_url":"http://127.0.0.1:3002/cb"}' \
  http://127.0.0.1:3001/invoke
```

The second `curl` prints `200`, and the receiver prints the result, an
error since the step was kept:

```text
{"call_id":null,"group_id":"thread_1","id":"call_1","text":"Error: the step of Withdraw at seq 8 was kept (cause fail): Insufficient; the state is unchanged","type":"tool_result"}
```

After the host is stopped (Ctrl-C), `rce host replay rap
spec/examples/04_bank_account.rce bank.log` prints the same bytes on a
line that starts with `rap`.

An agent runtime of the Infinity project reads the tool servers it uses
from `~/.infinity/rap.json` (or `.infinity/rap.json` in a project). To
point it at the program, add:

```json
{
  "tool_sets": [
    { "type": "toolset_server", "server_url": "http://127.0.0.1:3001" }
  ]
}
```

The runtime chooses its own callback address. Start the host without a
`callback` word once: it refuses the first invocation with 400 and says on
its standard error which address the callback URL named, for example
`callback_url http://127.0.0.1:41234/... names 127.0.0.1:41234, which is
not granted`. Start it again on the same log with `callback
127.0.0.1:41234`. The Infinity side of this section was not run for this
book; the RCE side is checked by `spec/checker/tests/host_rap.rs`.

## Compacting a long log: `rce host compact FILE D N`

A host folds D from its first entry every time it opens it, and so does
`rce host replay`, so a program that runs for months opens more slowly as
its log grows. `rce host compact FILE D N` replaces the first N entries of
D by one entry, `host.Checkpoint`, that carries the state after them and
everything else the host needs to continue from there: requests still
waiting for their results, the inputs already admitted from each source,
the RAP invocations and their results, and the rest listed in Appendix E,
HC-37. The entries after N stay as they were, with the same seq numbers.

The checkpoint is written only when it is exact. The command replays the
whole log, replays the compacted log from the checkpoint, and keeps the
new log only when both give the same state after every entry, the same
outputs, the same kept steps and the same RAP results. Otherwise it
refuses with exit status 2 and says why, for example when N falls between
a kept step's entry and the `host.StepKept` that follows it, or when the
log ends in a torn line (open it with the host first, which cuts it).

Stop the host first, then compact, here at entry 1000:

```sh
rce host compact counter.rce counter.log 1000
```

The replaced lines are not deleted. They are kept beside the log as
`counter.log.archive.` followed by their SHA-256, and the checkpoint names
that hash. `rce host replay counter.rce counter.log` then replays from the
checkpoint and also proves it again from the archive:

```text
replay ok: 1240 entries, 0 kept, state_hash 5b3c...
  checkpoint at seq 999: proven from archive counter.log.archive.8edc...
```

An archive may be moved to other storage: replay then says that it is not
beside the log, and checks the checkpoint by the entries after it.
`archive none`, which would delete the replaced lines, is refused, since
the log is the record every past state is read from. The new log and the
archive are written beside the old log and made durable before the new
log replaces it in one rename, so a crash during compaction leaves either
the old log or the new one, never a mix.

## The net adapter: `net HOST:PORT`

`net HOST:PORT` grants connections of the Transmission Control
Protocol (TCP) as effects, at that exact address:
`NetConnect`, `NetListen`, `NetAccept`, `NetSend`, `NetRecv` and
`NetClose`, each with one result event (HC-23). `NetRecv` returns the
bytes that have arrived so far, possibly none, and never waits; `NetSend`
hands its bytes to a writer of the connection and returns at once. A
program on this adapter frames its own protocol and asks for more bytes
on each `Tick`, so it serves one connection per frame. For HTTP the
event host above does the framing, serves connections concurrently and
needs no `Tick`.

## Media capture and playback: `media DIR`

`rce host run` and `rce host serve` take `media DIR` to connect the
media adapters. A program requests them with three output kinds, each
with one result event (HC-3):

- `MediaOpen(req, source)` opens a track. The source is `dir:NAME`, the
  files of `DIR/capture/NAME` in name order, one per frame, or
  `pattern:N`, N generated test frames (at most 100000). The result
  carries the track id.
- `MediaRead(req, id)` reads the next frame of a track. Its bytes are
  stored as a blob under DIR addressed by their Secure Hash Algorithm 256
  (SHA-256) digest, and the result carries only the digest.
- `MediaPlay(req, track, digest)` plays a frame to the sink by digest;
  the sink does not play a frame whose stored bytes do not hash to the
  digest.

D therefore holds the track, the sequence number and the digest of each
frame, and the `Tick` that read it, never the frame bytes. Replay with
every adapter disconnected (HC-8) reaches the same state without
capturing again. In a call, frames travel between peers through a
selective forwarding unit (SFU), a relay that forwards each frame to the
other subscribers of its track without reading it; chapter 17 describes it.

## Redacted replay: `rce host replay redact F,... FILE D`

`rce host replay` re-derives every state hash of D with every adapter
disconnected and prints the final state. With `redact F,G` the fields
named F and G are printed as `<redacted sha256:H>`, where H is the first
six bytes of the SHA-256 digest of the field's value in canonical form.
Redaction changes only what is printed: D, the replay and every state
hash are unchanged, and two replays of the same field print the same H,
so a reviewer can compare runs without seeing a secret. Private keys,
ratchet state and frame digests are the fields to redact. D itself still
holds the secrets and stays on the device that wrote it.

## Views on screen: `frames FILE` and `rce host replay frames`

A program with a user interface emits `Frame(view)` after a step, where
`view` is a `ui.view` tree (a struct `Frame` with a field `view: View`, as
`Display` has `data`). These are view frames, not the media frames above.
The grant `frames FILE` makes `rce host run` and `rce host serve` append
one JSON line per frame to FILE, for a renderer to read: the frame's seq
and digests, the tree, and the `ui.view.diff` operations from the previous
frame. D holds no frame: each is computed from the entry that emitted it,
so `rce host replay frames FILE D` prints the same lines from D alone,
with the `ui.rules` findings of each frame and the accessibility report of
the whole session (Appendix E, HC-29). Under `rce host serve`,
`presented ACKS` reads the lines `SEQ FRAME_DIGEST` that a renderer
appends once it has shown a frame, and records each in D as
`host.Presented`, so a program can count what a person was actually shown.

`rce check` holds a program that emits frames to the same rules before it
runs (rule W-UI-1, Appendix E.4f). It derives the frames of each `example`
as the host would, judges them with `ui.rules` as one session, and reports
each unmet WCAG 2.2 criterion as one line on the example's line, such as a
button with no `tabindex` (2.1.1). No `example` or `check` line has to call
`ui.rules`, and a program none of whose examples emits a frame requires
change until one does, since its frames would otherwise go unjudged.

## Energy of a run: `energy`

The grant `energy` makes `rce host run` and `rce host serve` read the
machine's package energy counter while they run: RAPL on Linux, IOReport
on macOS, the same counters `rce test measure` reads. When the run ends,
the host appends one entry `host.Energy` to D with the joules, the basis
`reported` (an on-chip counter, not a meter on the supply), the provenance
that Appendix D.11 requires (which counter, over what interval and when,
on which machine, inside which boundary, with how many wraparounds), and
the seqs of the entries it covers:

```
rce host run energy counter.rce counter.d "Inc, Inc, Dec"
```

The figure is the package's, so everything else the machine did in the
interval is in it. A reading changes no state, and `rce host replay`
checks it against D.11 like any record it reads. On a machine with no
counter it can read (no RAPL zone, or RAPL readable only by root), the host
prints why and writes no reading, never 0 J (Appendix E, HC-38).

## The chat user interface

`apps/chat.rce` is a complete chat program: workspaces, channels and
topic threads, direct messages and groups, reactions, presence, file
shares and call rooms, as one replicated RCE state. Every change is an
operation applied locally and sent to peers over remote channels (P4,
the host's channel adapter, enabled with `chan HOST:PORT` and
`peer HOST:PORT`, with Transport Layer Security (TLS) under `tls`).
Replicas order messages by (Lamport clock, author) and so converge.
Direct messages are end-to-end encrypted (E2EE) as chapter 17 describes.
`apps/chat.rce` is generated from `apps/chat-app.rce` and
`stdlib/lib/crypto.rce` by `scripts/build-chat.sh`.

What a peer sends is checked before it is used. A line that is not an
operation, a clock out of reach, a key of the wrong shape, an author's
name used from a second address and a second key bundle for one name are
dropped and counted in the state field `rejected`; none of them stops the
replica. A direct message holds at most 8,192 bytes.

The front end `scripts/chat-ui.py` runs `rce host serve apps/chat.rce`
as a child process and holds no chat state of its own. Each command it
accepts becomes an event in D, so a session replays:

| Command | Event |
|---|---|
| `/open CONV TOPIC` | switch to a thread and mark it read |
| TEXT | post TEXT to the current thread |
| `/edit N TEXT`, `/del N` | edit or delete your message N |
| `/react N EMOJI` | toggle a reaction |
| `/dm PEER TEXT`, `/dms PEER` | send or show an encrypted direct message thread |
| `/unread`, `/read` | unread counts per thread; mark the thread read |

It renders two queries of the program that change no state: `View(conv,
topic)`, one tab-separated line per message (`view`, the message key,
the author, the flags `new`, `edited`, `deleted` and `e2e`, the text with
its backslashes, tabs, newlines and carriage returns written `\\`, `\t`,
`\n` and `\r`) ending with `view-end`, and `Unread`, one line per thread with messages
from others after the read marker. Run it with
`python3 scripts/chat-ui.py [chan ADDR] [peer ADDR]... ann /tmp/ann.log`.
