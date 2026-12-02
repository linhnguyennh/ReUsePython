# src/communication

Everything that talks to another process or machine.

## opcua/ — PLC and robot controller

`opcua_client.py`:

| Name | Use |
|---|---|
| `OPCUAClient(url)` | Connection on its own thread loop (asyncua sync API). Use it as a context manager so the session always closes. |
| `PLCVarInterface` + `PLCVar` | Declare PLC variables as class attributes. Reading or writing the attribute reads or writes the PLC node. Node ids come from `config/plc_opcua_nodes.yaml`, and a name missing from it fails at start-up. |
| `s7_node_id(path)` | `"DB.Member[2]"` → `ns=3;s="DB"."Member"[2]` |
| `Yaskawa_YRC1000(url)` | Robot controller: servo on/off, list and start jobs |
| `PLCClient(url)` | Older client with hard-coded node ids, still used by the HC10DTP pipeline |

New pipelines use `PLCVarInterface`:

```python
class MyPLC(PLCVarInterface):
    target_tcp = PLCVar(ua.VariantType.Float)   # key in plc_opcua_nodes.yaml
    state      = PLCVar()

with OPCUAClient(PLC_URL) as client:
    plc = MyPLC(client, NODE_MAP_PATH)
    if plc.state == 0:
        plc.target_tcp = [x, y, z, 0, 0, 0, 0, 0]
```

The PLC side must expose the data blocks through the OPC UA interface in TIA Portal, or writes
fail. `opcua_server.py` is empty.

## http/ — experiment

`server_test.py` (FastAPI) and `client_test.py` send a base64 JPEG over HTTP. This was a latency
test.

```bash
uvicorn src.communication.http.server_test:app --host localhost --port 8000
```
