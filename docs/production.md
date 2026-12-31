# Running it in production

`bie serve` is one process that keeps a second one, the server, alive. This page says what it does when something goes wrong, what to put
around it, and how to run it under systemd or in a container.

## What happens when it fails

| Event | What clients see | What you see |
|---|---|---|
| The server crashes: a bug, a model file that was cut short in place, the kernel's out-of-memory killer | Open requests end. New ones are refused for a moment, then wait until the models are loaded | `bie: the server ended: CAUSE. Starting it again, restart 1.` and `bie_restarts_total` in `/metrics` |
| It keeps crashing | The same, with pauses of 1, 2, 4 … 30 seconds in between. After a minute without a crash the next pause is short again | The same line, with the pause |
| It hangs: clients wait, and for a minute it does nothing, or for 15 minutes nothing comes of its work | The same as a crash | `bie: the server hangs: …` first |
| It can't start: a file is missing or damaged, the port is taken | | One line, and `bie` ends with status 1 or 2 |
| `SIGTERM` or `SIGINT` | New connections are refused. Open requests get 30 seconds, live transcriptions end at once | `bie` ends with status 0. A second signal ends it at once, and so does the first while the models load |
| `bie` itself is killed with `SIGKILL` | The server ends too | Whoever started `bie` has to start it again |

`--no-restart` runs the server without the first process, so any crash ends it with a status that isn't 0. The watch for hangs stays.

A slow model, a long prompt, an overloaded machine or one that was asleep is not a hang: threads that compute, wait for a CPU or read from the disk
count as alive.

**Replace model files by renaming, never in place.** The server reads some models from the file while it runs. `cp new.gguf model.gguf` over a file in
use crashes it, and it can only start again when the file is whole. `cp new.gguf tmp && mv tmp model.gguf` is safe, and takes effect at the next start.

## Health

| Path | 200 while | Use it for |
|---|---|---|
| `/health/live` | the server answers at all | Restarting: a liveness probe. `bie` restarts itself, so it is rarely needed |
| `/health/ready` | its models are loaded and it isn't stopping. Then it is a 503 with `Retry-After` | Sending traffic: a readiness probe, a load balancer |
| `/health` | like `/health/live`, as before | |

While the models load, connections are accepted by the system but not answered yet, so a probe needs a timeout. During a stop the listener is closed: a
new connection is refused, and only connections that are open already get the 503. None of the three needs the API key, and a full queue changes none of them.

For Kubernetes:

```yaml
startupProbe:   { httpGet: { path: /health/ready, port: 8080 }, periodSeconds: 2, failureThreshold: 150 }
readinessProbe: { httpGet: { path: /health/ready, port: 8080 }, periodSeconds: 5, timeoutSeconds: 3 }
livenessProbe:  { httpGet: { path: /health/live, port: 8080 }, periodSeconds: 30, timeoutSeconds: 10, failureThreshold: 5 }
terminationGracePeriodSeconds: 60
```

## Overload

- Requests over `--slots` and `--queue` get a 429 with `Retry-After` before their body is read.
- One address gets at most half of all connections: 128 with the default options. Others get a 429. **Behind a reverse proxy every client has the proxy's address.** The
  default still lets a proxy fill every slot and the queue. Set `--per-address 0` if it needs more connections than that, and limit clients in the proxy. Nothing is
  exempt: neither this machine nor a proxy that sends `X-Forwarded-For`, which `bie` doesn't read.
- For IPv6 an address is a /64 network, and IPv4 clients of `--host ::` count by their IPv4 address.
- Unfinished uploads may announce 8 of the largest bodies in all, or 256 MiB if that is more, and one address half of that. An upload in chunks counts as the largest body.
- A client has 10 seconds to send a request, or 60 on a server that transcribes, and must send something every 10 seconds. One that doesn't read its reply loses it after 30 seconds
  and what the reply's size allows at 16 kB/s.
- Limits on addresses need `/proc`. Without it the server says so when it starts, and any address may take every connection.

`bie_connections`, `bie_connections_refused_total` and `bie_restarts_total` in `/metrics` show how close it is.

## What it uses

- **Threads** follow the CPUs that the process may use: its affinity, and the quota of its control groups (v1 and v2, the tightest of nested ones). `--threads` more than that is
  lowered, with a note. A server also has a dozen threads that mostly wait. If the system allows too few (`ulimit -u`, `--pids-limit`, `TasksMax`), it uses fewer for the models, and
  below about 60 it refuses to start and says why. 200 or more is best.
- **Memory** that is free is compared with what a model's cache needs before it starts, under the limits of the control groups, `ulimit -v` and the machine.
- **Files**: `ulimit -n` lowers the number of connections, so that a server with 1024 open files still works, and one with 256 takes fewer.
- It writes no files. The file system may be read-only.

## Behind a reverse proxy

`bie` has no TLS. Give it a key (`--api-key-file`), and let the proxy do TLS, rates and slow clients. For nginx:

```nginx
location / {
    proxy_pass http://127.0.0.1:8080;
    proxy_http_version 1.1;
    proxy_set_header Host localhost;             # or use a key: without one, other names are refused on 127.0.0.1
    proxy_set_header Upgrade $http_upgrade;      # live transcription
    proxy_set_header Connection $connection_upgrade;
    proxy_buffering off;                         # streams reach the client as they are made
    proxy_read_timeout 600s;
    client_max_body_size 25m;                    # --max-audio
}
```

with `map $http_upgrade $connection_upgrade { default upgrade; '' ''; }` outside of `server`.

## systemd

The unit in [`deploy/`](../deploy), which is also in the release, runs it as a user of its own that can read its models and listen, and nothing else.

```bash
sudo bie-0.5.0-linux/install.sh /usr/local
sudo mkdir -p /etc/bie /var/lib/bie-models        # put your models there, then let everyone read them:
sudo chmod -R a+rX /var/lib/bie-models
sudo cp bie-0.5.0-linux/deploy/bie.conf /etc/bie/                 # and name them in it
sudo cp bie-0.5.0-linux/deploy/bie.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now bie
journalctl -u bie -f
```

To have no connection refused even while it starts, crashes or is replaced, let systemd listen in its place:

```bash
sudo cp bie-0.5.0-linux/deploy/bie.socket /etc/systemd/system/    # the address is in this file
sudo systemctl daemon-reload
sudo systemctl stop bie                                           # it has the address now
sudo systemctl enable --now bie.socket
sudo systemctl start bie
```

Clients then wait for `systemctl restart bie` instead of failing. `bie` takes a socket from anything that passes one the way systemd does (`LISTEN_FDS`).

Limit memory with `MemoryMax=`. The unit has `OOMPolicy=continue`, so if the kernel ends the server for it, `bie` starts it again.

## Containers

There is no published image. This makes one of about 50 MB from a release that you have downloaded and unpacked:

```bash
chmod -R a+rX models                               # curl makes folders that only you can read
docker build -t bie -f bie-0.5.0-linux/deploy/Dockerfile bie-0.5.0-linux
docker run --rm --read-only --cap-drop ALL --security-opt no-new-privileges --cpus 4 --memory 4g \
  -p 127.0.0.1:8080:8080 -v "$PWD/models:/models:ro" \
  bie serve --host 0.0.0.0 --tts /models/kitten-tts-2-pico
```

It runs as user 65532, needs no writable file system, and its health check asks `/health/ready`. Give it `--stop-timeout 60` if requests may take longer than Docker's 10 seconds to finish.
Clients that come through a published port may all have the address of Docker's bridge: see [Overload](#overload).
