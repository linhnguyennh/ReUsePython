from asyncua.sync import Client, ThreadLoop
from asyncua import ua
import time
import logging
import re
import yaml
from pathlib import Path
# ────────────────────────────────────────────────────────────────
# 🧠 Base class for all OPC UA devices
# ────────────────────────────────────────────────────────────────


class OPCUAClient:
    def __init__(self, url, auto_start=True):
        self.url = url
        self.client : Client
        self.tloop = None
        self.client_logger = logging.getLogger(__name__)
        if auto_start:
            self.start_communication()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop_communication()
        return False

    def start_communication(self):
        """Initialize ThreadLoop and connect to OPC UA server."""
        self.tloop = ThreadLoop()
        self.tloop.daemon = True
        self.client = Client(self.url, tloop=self.tloop)
        self.tloop.start()
        #Remove some verbose
        logging.getLogger("asyncua.client.client").setLevel(logging.WARNING)
        self.client.connect()
        self.client_logger.info(f"✅ Connected to OPC UA server: {self.url}")

    def node(self, nodeid: str):
        """Shortcut for get_node."""
        return self.client.get_node(nodeid)

    get_node = node  # older name, still used by PLCClient.init_nodes

    def set_node_value(self, node, value, variant_type=None):
        try:
            if variant_type:
                dv = ua.DataValue(ua.Variant(value, variant_type))
                node.set_value(dv)
            else:
                node.set_value(value)
        except Exception as e:
            self.client_logger.exception("Set node '%s' failed: %s", node, e)

    def get_node_value(self, node, default=None):
        try:
            return node.get_value()
        except Exception as e:
            self.client_logger.exception("OPC UA read failed: %s", node)
            return default

    def get_node_values(self, nodes, default=None):
        """Read several nodes in ONE request, so the values come from the same moment."""
        try:
            return self.client.read_values(list(nodes))
        except Exception:
            self.client_logger.exception("OPC UA batch read failed: %s", nodes)
            return [default] * len(nodes)

    def stop_communication(self):
        """Gracefully disconnect and stop loop."""
        if self.client:
            self.client.disconnect()
        if self.tloop:
            self.tloop.stop()
        self.client_logger.info(f"🔌 Disconnected from {self.url}")

        


# ────────────────────────────────────────────────────────────────
# ⚙️ PLC Client (inherits base)
# ────────────────────────────────────────────────────────────────

class PLCClient(OPCUAClient):
    def __init__(self, url, auto_start=True):
        super().__init__(url, auto_start)
        if auto_start:
            self.init_nodes()

    def init_nodes(self):
    

        self.node_trigger = self.get_node('ns=4;i=5')
        self.node_break_loop = self.get_node('ns=3;s="MotoMotion_Instance"."BreakLoop"')
        self.node_step_z = self.get_node('ns=3;s="MotoMotion_Instance"."Step_Z"')
        self.node_closegripper = self.get_node('ns=3;s="MotoMotion_Instance"."CloseGrip"')
        self.node_opengripper = self.get_node('ns=3;s="MotoMotion_Instance"."OpenGrip"')

        """Movement Nodes"""
        self.node_x0 = self.get_node('ns=3;s="MotoLocal"."PosTCP"."TCPPosition"[0]')
        self.node_y0 = self.get_node('ns=3;s="MotoLocal"."PosTCP"."TCPPosition"[1]')
        self.node_z0 = self.get_node('ns=3;s="MotoLocal"."PosTCP"."TCPPosition"[2]')

        self.node_x1 = self.get_node('ns=3;s="MotoLocal"."PosTCP1"."TCPPosition"[0]')
        self.node_y1 = self.get_node('ns=3;s="MotoLocal"."PosTCP1"."TCPPosition"[1]')
        self.node_z1 = self.get_node('ns=3;s="MotoLocal"."PosTCP1"."TCPPosition"[2]')

        self.node_x2 = self.get_node('ns=3;s="MotoLocal"."PosTCP2"."TCPPosition"[0]')
        self.node_y2 = self.get_node('ns=3;s="MotoLocal"."PosTCP2"."TCPPosition"[1]')
        self.node_z2 = self.get_node('ns=3;s="MotoLocal"."PosTCP2"."TCPPosition"[2]')
        
        self.node_x3 = self.get_node('ns=3;s="MotoLocal"."PosTCP3"."TCPPosition"[0]')
        self.node_y3 = self.get_node('ns=3;s="MotoLocal"."PosTCP3"."TCPPosition"[1]')
        self.node_z3 = self.get_node('ns=3;s="MotoLocal"."PosTCP3"."TCPPosition"[2]')
        self.node_ry3 = self.get_node('ns=3;s="MotoLocal"."PosTCP3"."TCPPosition"[4]')
        self.state_job = self.get_node('ns=3;s="MotoMotion_Instance"."stateJob"')

    def send_coordinates0(self, x, y, z):
        for node, val in zip((self.node_x0, self.node_y0, self.node_z0), (x, y, z)):

            #node.set_value(ua.Variant(val, ua.VariantType.Float))

            #TEST

            dv = ua.DataValue(ua.Variant(val,ua.VariantType.Float))
            node.set_value(dv)
        
        print(f"📤 Sent coordinates to PosTCP0 PLC: ({x:.3f}, {y:.3f}, {z:.3f})")

    def send_coordinates1(self, x, y, z):
        for node, val in zip((self.node_x1, self.node_y1, self.node_z1), (x, y, z)):
            dv = ua.DataValue(ua.Variant(val,ua.VariantType.Float))
            node.set_value(dv)
        print(f"📤 Sent coordinates to PosTCP1 PLC: ({x:.3f}, {y:.3f}, {z:.3f})")
    
    def send_coordinates2(self, x, y, z):
        for node, val in zip((self.node_x2, self.node_y2, self.node_z2), (x, y, z)):
            dv = ua.DataValue(ua.Variant(val,ua.VariantType.Float))
            node.set_value(dv)
        print(f"📤 Sent coordinates to PosTCP2 PLC: ({x:.3f}, {y:.3f}, {z:.3f})")

    def send_coordinates3(self, x, y, z, ry = 0):
        for node, val in zip((self.node_x3, self.node_y3, self.node_z3, self.node_ry3), (x, y, z, ry)):
            dv = ua.DataValue(ua.Variant(val,ua.VariantType.Float))
            node.set_value(dv)
        print(f"📤 Sent coordinates to PosTCP3 PLC: ({x:.3f}, {y:.3f}, {z:.3f})")

    def set_trigger(self, value: bool):
        self.node_trigger.set_value(ua.Variant(value, ua.VariantType.Boolean))
        print("Sent Step")

    def set_breakloop(self, value: bool):
        self.node_break_loop.set_value(ua.DataValue(ua.Variant(value, ua.VariantType.Boolean)))

    def set_stepz(self, value: bool):
        self.node_step_z.set_value(ua.DataValue(ua.Variant(value, ua.VariantType.Boolean)))

    def set_closegripper(self, value: bool):
        self.node_closegripper.set_value(ua.DataValue(ua.Variant(value, ua.VariantType.Boolean)))
    
    def set_opengripper(self, value: bool):
        self.node_opengripper.set_value(ua.DataValue(ua.Variant(value, ua.VariantType.Boolean)))

    def get_state_job(self):
        return self.state_job.get_value()


# ────────────────────────────────────────────────────────────────
# 🤖 Yaskawa Robot Client (inherits base)
# ────────────────────────────────────────────────────────────────

class Yaskawa_YRC1000(OPCUAClient):
    def __init__(self, url, auto_start=True):
        super().__init__(url, auto_start)
        if auto_start:
            self.init_nodes()

    def init_nodes(self):
        """Initialize Yaskawa-specific nodes."""
        self.running_var = self.node(
            "ns=5;s=MotionDeviceSystem.Controllers.Controller_1.ParameterSet.IsRunning")
        self.controller_obj = self.client.nodes.root.get_child([
            "0:Objects",
            "2:DeviceSet",
            "4:MotionDeviceSystem",
            "4:Controllers",
            "4:Controller_1",
            "5:Methods"
        ])
        print("✅ Robot nodes initialized")

    def get_available_jobs(self):
        return self.controller_obj.call_method("5:GetAvailableJobs")

    def set_servo(self, enable: bool):
        return self.controller_obj.call_method("5:SetServo", enable)

    def start_job(self, job_name, block=True):
        print(f"▶️ Starting job: {job_name}")
        self.controller_obj.call_method("5:StartJob", job_name)
        time.sleep(0.1)
        if block:
            running = self.running_var.get_value()
            print("running job: ",job_name)
            while running == True:
                running = self.running_var.get_value()
            print("finished job: ", job_name)


_S7_PATH_PART = re.compile(r"^([^\[\]\"]+)((?:\[\d+\])*)$")  # name + optional [i][j]

def s7_node_id(path: str, ns: int = 3) -> str:
    """S7 symbolic path -> OPC UA node id.

    'GP7_Local.PreGrasp.TCPPosition[0]' -> 'ns=3;s="GP7_Local"."PreGrasp"."TCPPosition"[0]'
    Ids that already start with 'ns=' (e.g. 'ns=4;i=5') are returned unchanged.
    """
    if path.startswith("ns="):
        return path
    parts = []
    for part in path.split("."):
        match = _S7_PATH_PART.match(part)
        if not match:
            raise ValueError(f"Bad S7 path segment {part!r} in {path!r}")
        name, indices = match.groups()
        parts.append(f'"{name}"{indices}')
    return f"ns={ns};s=" + ".".join(parts)

def load_node_ids(yaml_path: str | Path) -> dict[str, str]:
    """Read a node map YAML ({namespace: 3, nodes: {name: S7 path}}) into {name: node id}."""
    with open(yaml_path, "r") as f:
        config = yaml.safe_load(f)
    ns = config.get("namespace", 3)
    return {name: s7_node_id(path, ns) for name, path in config["nodes"].items()}

class PLCVar:
    """One PLC variable as an attribute of a PLCVarInterface subclass.

    `plc.state_motion` reads it, `plc.pregrasp_tcp = [...]` writes it. The attribute name
    is the key in the node map YAML. Reads return None when they fail, like get_node_value.
    """
    def __init__(self, variant_type: ua.VariantType | None = None):
        self.variant_type = variant_type
        self.name = ""

    def __set_name__(self, owner, name):
        self.name = name

    def __get__(self, plc, owner=None):
        if plc is None:
            return self
        return plc.client.get_node_value(plc.nodes[self.name])

    def __set__(self, plc, value):
        plc.client.set_node_value(plc.nodes[self.name], value, self.variant_type)

class PLCVarInterface:
    """Base for a PLC program's interface: subclasses list their variables as PLCVar attributes.

        plc_io = GP7PosePLC(plc_client, "config/plc_opcua_nodes.yaml")
    """

    def __init__(self, plc_opcua_client : OPCUAClient, node_map_path : str | Path):
        self.client = plc_opcua_client
        #node ids are plain strings, independent of the connection
        self.node_ids = load_node_ids(node_map_path)
        missing = [name for name in self.variable_names() if name not in self.node_ids]
        if missing:
            raise KeyError(f"{type(self).__name__}: not in node map {node_map_path}: {missing}")
        self.rebuild_nodes()

    def rebuild_nodes(self):
        """Create node objects from the current connection. Call again after a reconnect,
        because nodes belong to the asyncua Client that created them."""
        self.nodes = {name: self.client.node(self.node_ids[name]) for name in self.variable_names()}

    @classmethod
    def variable_names(cls) -> list[str]:
        return [name for name in dir(cls) if isinstance(getattr(cls, name), PLCVar)]

    def read_many(self, *names: str) -> list:
        """Read several variables in one request: values = plc.read_many("state_motion", "bUp")"""
        return self.client.get_node_values([self.nodes[name] for name in names])
# ────────────────────────────────────────────────────────────────
# 🚀 Main program
# ────────────────────────────────────────────────────────────────
def test_robot_comm():
        try:
            robot_url = "opc.tcp://192.168.0.56:16448"
            robot = Yaskawa_YRC1000(robot_url)
            robot.set_servo(True)
            time.sleep(1)
            robot.start_job('MARKER_SHORT_UP', block=True)
            time.sleep(1)
            robot.set_servo(False)
        finally:
            robot.stop_communication()
            print("🔚 Program ended.")

def test_plc_comm():
    from config.common import NODE_MAP_PATH
    try:
        plc_url = "opc.tcp://192.168.0.1:4840"
        plc_client = OPCUAClient(plc_url)

        class TestPLC(PLCVarInterface):
            right_to_left = PLCVar(ua.VariantType.Float)
            state_motion  = PLCVar()

        plc_io = TestPLC(plc_client, NODE_MAP_PATH)

        print(plc_io.node_ids)
        print(plc_io.right_to_left)
        plc_io.right_to_left = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        print(plc_io.right_to_left)

        print("STATE_MOTION: ", plc_io.state_motion)
    finally:
        # plc_io.right_to_left = [0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        plc_client.stop_communication()


    


def main():
    #test_plc_comm()
    test_robot_comm()



if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()