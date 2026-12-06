"""Az LLM-es vezerles ROS es Ollama nelkuli tesztjei: python3 -m pytest test/"""

import json

from dvrk_interactive_marker.llm_tools import (TOOLS, CommandAgent,
                                               validate_call)


# ------------------------------------------------------- ellenorzo reteg
def test_unknown_tool_rejected():
    ok, msg = validate_call('self_destruct', {})
    assert not ok and 'ismeretlen' in msg


def test_move_target_inside_workspace():
    ok, args = validate_call('move_target', {'x_mm': 10, 'y_mm': '50'})
    assert ok and args == {'x_mm': 10.0, 'y_mm': 50.0}


def test_move_target_outside_workspace_rejected():
    ok, msg = validate_call('move_target', {'x_mm': 500, 'y_mm': 0})
    assert not ok and 'munkateren kivul' in msg


def test_move_target_missing_or_bad_args():
    assert not validate_call('move_target', {'x_mm': 10})[0]
    assert not validate_call('move_target', {'x_mm': 'bal', 'y_mm': 3})[0]


def test_arguments_as_json_string():
    ok, args = validate_call('move_target', '{"x_mm": 1, "y_mm": 2}')
    assert ok and args == {'x_mm': 1.0, 'y_mm': 2.0}


def test_grasp_mode_enum():
    assert validate_call('set_grasp_mode', {'mode': 'Learned'}) == (True, {'mode': 'learned'})
    assert not validate_call('set_grasp_mode', {'mode': 'magic'})[0]


def test_every_tool_has_schema():
    for t in TOOLS:
        f = t['function']
        assert f['name'] and f['description'] and f['parameters']['type'] == 'object'


# ------------------------------------------------- agens hamis LLM-mel
class ScriptedLLM:
    """Hamis LLM: elore megirt valaszokat ad vissza sorban, es eltarolja, mit kapott."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.seen = []

    def chat(self, messages, tools=None):
        self.seen.append(json.loads(json.dumps(messages)))
        return self.replies.pop(0)


def call(name, **args):
    return {'function': {'name': name, 'arguments': args}}


def test_agent_executes_tools_in_order_and_returns_text():
    llm = ScriptedLLM([
        {'content': '', 'tool_calls': [call('set_grasp_mode', mode='learned'),
                                       call('pick_and_place')]},
        {'content': 'Tanult modra valtottam, es athelyeztem a gombot.'},
    ])
    done = []
    agent = CommandAgent(llm, lambda n, a: done.append((n, a)) or 'OK', lambda: '{}')
    reply, log = agent.run('valts tanult modra es vidd at a gombot')
    assert done == [('set_grasp_mode', {'mode': 'learned'}), ('pick_and_place', {})]
    assert reply.startswith('Tanult')
    # a masodik korben az LLM megkapta mindket eszkoz eredmenyet
    tool_msgs = [m for m in llm.seen[1] if m['role'] == 'tool']
    assert [m['tool_name'] for m in tool_msgs] == ['set_grasp_mode', 'pick_and_place']


def test_agent_blocks_invalid_call_and_reports_it():
    llm = ScriptedLLM([
        {'content': '', 'tool_calls': [call('move_target', x_mm=900, y_mm=0)]},
        {'content': 'Ez a pont a munkateren kivul van.'},
    ])
    done = []
    agent = CommandAgent(llm, lambda n, a: done.append(n) or 'OK', lambda: '{}')
    reply, log = agent.run('tedd a celt 90 cm-rel jobbra')
    assert done == []                                   # a robothoz nem jutott el
    assert 'ELUTASITVA' in log[0][2]
    assert 'ELUTASITVA' in llm.seen[1][-1]['content']   # az LLM is megtudta


def test_agent_status_is_in_system_prompt():
    llm = ScriptedLLM([{'content': 'A targy szabad.'}])
    agent = CommandAgent(llm, lambda n, a: 'OK', lambda: '{"object_state": "FREE"}')
    agent.run('mi a helyzet?')
    assert '"object_state": "FREE"' in llm.seen[0][0]['content']


def test_agent_stops_after_max_rounds():
    llm = ScriptedLLM([{'content': '', 'tool_calls': [call('get_status')]}] * 10)
    agent = CommandAgent(llm, lambda n, a: 'OK', lambda: '{}', max_rounds=3)
    reply, log = agent.run('vegtelen ciklus')
    assert len(log) == 3 and 'Tul sok lepes' in reply


# ------------------------------------------- Ollama kliens hamis szerverrel
def _fake_ollama(reject_think=False):
    """Egy helyi HTTP szerver, ami ugy valaszol, mint az Ollama."""
    import http.server
    import threading
    received = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"models": []}')

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            received.append(body)
            if reject_think and 'think' in body:
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b'{"error": "model does not support thinking"}')
                return
            self.send_response(200)
            self.end_headers()
            msg = {'role': 'assistant', 'content': '',
                   'tool_calls': [{'function': {'name': 'release', 'arguments': {}}}]}
            self.wfile.write(json.dumps({'message': msg}).encode())

    srv = http.server.HTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f'http://127.0.0.1:{srv.server_port}', received


def test_ollama_client_request_and_response():
    from dvrk_interactive_marker.llm_tools import OllamaClient, find_ollama_url
    srv, url, received = _fake_ollama()
    try:
        assert find_ollama_url([url]) == url
        msg = OllamaClient(url, 'qwen3.5:9b').chat([{'role': 'user', 'content': 'x'}], TOOLS)
        assert msg['tool_calls'][0]['function']['name'] == 'release'
        body = received[0]
        assert body['model'] == 'qwen3.5:9b' and body['stream'] is False
        assert body['think'] is False and len(body['tools']) == len(TOOLS)
    finally:
        srv.shutdown()


def test_ollama_client_retries_without_think():
    from dvrk_interactive_marker.llm_tools import OllamaClient
    srv, url, received = _fake_ollama(reject_think=True)
    try:
        msg = OllamaClient(url, 'm').chat([{'role': 'user', 'content': 'x'}])
        assert msg['tool_calls'] and 'think' not in received[-1]
    finally:
        srv.shutdown()


def test_find_ollama_url_none_when_nothing_runs():
    from dvrk_interactive_marker.llm_tools import find_ollama_url
    assert find_ollama_url(['http://127.0.0.1:9'], timeout=0.3) is None
