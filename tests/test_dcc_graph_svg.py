"""The paper renderer must account for disconnected states and parallel actions."""
import importlib.util
import json
from pathlib import Path
from xml.etree import ElementTree as ET


def test_svg_members_conserve_observations_and_parallel_actions():
    path = Path(__file__).parents[1] / 'scripts/dcc_graph_to_svg.py'
    spec = importlib.util.spec_from_file_location('dcc_svg_conservation', path)
    svg = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(svg)
    state = dict(phase='ongoing', facts=[], verification=[], unknown=False)
    occurrences = [dict(occurrence=i, node=node, rollout=lane, episode_id=lane, step=step, state=state)
                   for i, (node, lane, step) in enumerate([(0, 'a', 0), (1, 'a', 1),
                                                         (0, 'b', 0), (1, 'b', 1),
                                                         (1, 'b', 2), (2, 'isolated', 0)])]
    graph = dict(schema=14, merge='exact', nodes=[dict(id=i) for i in range(3)], occurrences=occurrences,
                 trajectories=[dict(id=lane, episode_id=lane, role='central', posterior_reference=False)
                               for lane in ('a', 'b', 'isolated')],
                 edges=[dict(source=a, target=b, episode_id=ep, decision_id=decision,
                             posterior_reference=False, terminal_delivery=False)
                        for a, b, ep, decision in [(0, 1, 'a', 'a1'), (0, 1, 'b', 'b1'), (1, 1, 'b', 'b2')]],
                 statistics=dict(intermediate_shared_nodes=0, intermediate_nodes=0, observations=6,
                                 within_episode_compression=1, cross_episode_compression=2))
    root = ET.fromstring(svg.render(graph, 'Conservation'))
    nodes = [e for e in root.iter() if 'data-node' in e.attrib]
    assert {int(e.attrib['data-node']) for e in nodes} == {0, 1, 2}
    assert sorted(i for e in nodes for i in json.loads(e.attrib['data-occurrences'])) == list(range(6))
    bundles = [e for e in root.iter() if 'data-edge-indices' in e.attrib]
    assert sorted(i for e in bundles for i in json.loads(e.attrib['data-edge-indices'])) == [0, 1, 2]
    parallel = next(e for e in bundles if e.attrib['data-source'] == '0')
    assert parallel.attrib['data-count'] == '2'
    assert json.loads(parallel.attrib['data-edge-indices']) == [0, 1]
    assert all(decision in ''.join(parallel.itertext()) for decision in ('a1', 'b1'))
