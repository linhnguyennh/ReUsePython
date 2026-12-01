# src/robot_panel

A [Panel](https://panel.holoviz.org/) web UI for a Yaskawa YRC1000: servo on/off, list jobs, start a
job. Nothing else in the repo imports it. It came from the BIGMAP project.

| File | Contents |
|---|---|
| `robot/robot_panel.py` | `RobotPanel`: buttons wired to the robot client |
| `robot/Yaskawa_YRC1000_OPCUA_client.py` | An older copy of the robot client. The maintained one is `Yaskawa_YRC1000` in `src/communication/opcua/opcua_client.py`. |

```bash
python -m src.robot_panel.robot.robot_panel     # then open http://localhost:22223
```

The robot URL is hard-coded in the `__main__` block (`opc.tcp://192.168.1.20:16448`).
