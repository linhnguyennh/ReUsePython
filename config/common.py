from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]

CAM_WIDTH = 640
CAM_HEIGHT = 480
CAM_FPS = 30

ROBOT_URL = "opc.tcp://192.168.0.56:16448"
PLC_URL = "opc.tcp://192.168.0.1:4840"

NODE_MAP_PATH = ROOT_DIR / "config" / "plc_opcua_nodes.yaml"
MODEL_PATH = ROOT_DIR / "models" / "focus1" / "retrain" / "train3" / "weights" / "best_morrow_251020.pt"
