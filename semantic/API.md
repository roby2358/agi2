# Local model API

Start from semantic with a trusted local checkpoint. Set AGI2_TOKEN to a private random value in the server and client environments. Run `python serve.py trained/names_merged.pt` after the adapter example. Optional flags include `--port 8123`, `--rwkv` and `--train-config resources/small_model.toml`. Training is disabled unless a local config is selected at launch. Pick a separate output name for new training. Only load trusted checkpoints because they contain Python objects.

Send JSON via POST to 127.0.0.1 with a bearer token.

```sh
curl -H "Authorization: Bearer $AGI2_TOKEN" -H "Content-Type: application/json" \
  -d '{"prompt":"call me ada. name? ","max_tokens":4}' http://127.0.0.1:8123/generate
```

POST an empty object to /training/start, /training/status or /training/stop to control one subprocess. Start uses the launch-time config. Stop terminates the job and can lose unsaved progress. Restart the server to load a new checkpoint. The server handles one request at a time, performs greedy CPU inference and stays on loopback.

### MCP clients

Launch the HTTP service first. Configure a stdio client with command
`uv`, arguments `run` and the absolute path to `semantic/mcp_server.py`,
and the same AGI2_TOKEN. Set AGI2_PORT if needed. By default the client
can call generate and training_status. Set AGI2_ALLOW_TRAINING=1 in the
bridge environment to expose start_training and stop_training as well.
Run `uv run check_mcp.py` for an isolated transport check.
