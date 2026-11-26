"""Node id generation and PLC interface classes, tested without a PLC."""
import pytest
from asyncua import ua

from config.common import NODE_MAP_PATH
from pipelines.GP7_6D_battery_vacuum_pnp import GP7PosePLC
from pipelines.GP7_cut_battery import GP7CutPLC
from src.communication.opcua.opcua_client import (
    PLCVar, PLCVarInterface, load_node_ids, s7_node_id,
)


@pytest.mark.parametrize("path, expected", [
    ("GP7_get_6D_pose_data",            'ns=3;s="GP7_get_6D_pose_data"'),
    ("GP7_DynamicMotion_DB.state_motion", 'ns=3;s="GP7_DynamicMotion_DB"."state_motion"'),
    ("GP7_Local.PreGrasp.TCPPosition",  'ns=3;s="GP7_Local"."PreGrasp"."TCPPosition"'),
    ("MotoLocal.PosTCP.TCPPosition[0]", 'ns=3;s="MotoLocal"."PosTCP"."TCPPosition"[0]'),
    ("DB.Matrix[1][2]",                 'ns=3;s="DB"."Matrix"[1][2]'),
    ("ns=4;i=5",                        "ns=4;i=5"),  # full ids pass through
])
def test_s7_node_id(path, expected):
    assert s7_node_id(path) == expected


def test_s7_node_id_namespace():
    assert s7_node_id("DB.x", ns=4) == 'ns=4;s="DB"."x"'


@pytest.mark.parametrize("bad", ["DB..x", "DB.x[", 'DB."x"', "DB.x[a]", ""])
def test_s7_node_id_rejects_bad_paths(bad):
    with pytest.raises(ValueError):
        s7_node_id(bad)


def test_project_node_map_loads():
    ids = load_node_ids(NODE_MAP_PATH)
    assert ids["pregrasp_tcp"] == 'ns=3;s="GP7_Local"."PreGrasp"."TCPPosition"'
    assert ids["bFindEdge"] == 'ns=3;s="RE_button_mapping_DB"."bFindEdge"'


class FakeClient:
    """Stands in for OPCUAClient: node() returns (connection, id), values live in a dict."""
    def __init__(self):
        self.values, self.writes, self.batch_reads = {}, [], 0
        self.connection = 1  # bumped to simulate a reconnect
    def node(self, node_id):
        return node_id if self.connection == 1 else (self.connection, node_id)
    def get_node_value(self, node, default=None):
        return self.values.get(node, default)
    def set_node_value(self, node, value, variant_type=None):
        self.writes.append((node, value, variant_type))
    def get_node_values(self, nodes, default=None):
        self.batch_reads += 1
        return [self.values.get(n, default) for n in nodes]


@pytest.fixture
def client():
    return FakeClient()


@pytest.mark.parametrize("interface", [GP7PosePLC, GP7CutPLC])
def test_pipeline_interfaces_match_project_node_map(client, interface):
    interface(client, NODE_MAP_PATH)  # raises if a variable is missing


def test_read_and_write_through_attributes(client):
    plc = GP7PosePLC(client, NODE_MAP_PATH)
    client.values['ns=3;s="GP7_DynamicMotion_DB"."state_motion"'] = 2

    assert plc.state_motion == 2
    plc.pregrasp_tcp = [1.0] * 8
    assert client.writes == [('ns=3;s="GP7_Local"."PreGrasp"."TCPPosition"', [1.0] * 8, ua.VariantType.Float)]


def test_read_many_is_one_request(client):
    plc = GP7CutPLC(client, NODE_MAP_PATH)
    client.values['ns=3;s="RE_button_mapping_DB"."bUp"'] = True

    assert plc.read_many("bUp", "bDown") == [True, None]
    assert client.batch_reads == 1


def test_missing_variable_fails_at_startup(client, tmp_path):
    node_map_file = tmp_path / "nodes.yaml"
    node_map_file.write_text("nodes:\n  bUp: RE_button_mapping_DB.bUp\n")

    class NeedsMore(PLCVarInterface):
        bUp = PLCVar()
        bDown = PLCVar()

    with pytest.raises(KeyError, match="bDown"):
        NeedsMore(client, node_map_file)


def test_only_declared_variables_get_nodes(client):
    plc = GP7CutPLC(client, NODE_MAP_PATH)

    assert set(plc.nodes) == set(GP7CutPLC.variable_names())
    assert "pregrasp_tcp" in plc.node_ids and "pregrasp_tcp" not in plc.nodes


def test_rebuild_nodes_uses_current_connection(client):
    plc = GP7PosePLC(client, NODE_MAP_PATH)
    client.connection = 2  # new asyncua Client after a reconnect

    plc.rebuild_nodes()

    assert plc.nodes["state_motion"] == (2, 'ns=3;s="GP7_DynamicMotion_DB"."state_motion"')