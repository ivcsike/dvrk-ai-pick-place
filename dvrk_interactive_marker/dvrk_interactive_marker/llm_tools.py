"""Termeszetes nyelvu vezerles LLM-mel: a ROS nelkuli resz.

Harom dolog van itt:

* ``TOOLS``: az LLM ezeket az "eszkozoket" (fuggvenyeket) hivhatja. Ez a tool
  calling: a modell nem szabad szoveget ad vissza, hanem azt, hogy melyik
  fuggvenyt milyen parameterekkel kell meghivni.
* ``validate_call``: ellenorzo reteg. Az LLM tevedhet (nem letezo eszkoz,
  rossz tipus, munkateren kivuli koordinata), ezert minden hivas atmegy rajta,
  mielott a robothoz erne.
* ``OllamaClient`` es ``CommandAgent``: beszelgetes a helyi LLM-mel, es a
  "hiv eszkozt -> megkapja az eredmenyt -> dont a kovetkezorol" ciklus.

Csak a Python standard konyvtarat hasznalja (urllib, json), plusz semmit.
"""

import json
import socket
import struct
import urllib.error
import urllib.request

# ------------------------------------------------------------------ eszkozok
TOOLS = [
    {'type': 'function', 'function': {
        'name': 'get_status',
        'description': 'Lekeri az aktualis allapotot: hol van a targy, hol a lerakasi cel '
                       '(mm), meg van-e fogva, fut-e mozgas, melyik megfogas mod aktiv.',
        'parameters': {'type': 'object', 'properties': {}, 'required': []}}},
    {'type': 'function', 'function': {
        'name': 'pick_and_place',
        'description': 'Felveszi a targyat es leteszi a lerakasi celra. Megvarja, '
                       'amig a mozgas befejezodik, es visszaadja az eredmenyt.',
        'parameters': {'type': 'object', 'properties': {}, 'required': []}}},
    {'type': 'function', 'function': {
        'name': 'rl_pick_and_place',
        'description': 'Ugyanaz a feladat, mint a pick_and_place, de a robotot a megerositeses '
                       'tanulassal (RL) betanitott neuralis halo vezeti, nem a kezzel irt '
                       'fazislista. Akkor hasznald, ha a felhasznalo az AI/RL pilotat kéri.',
        'parameters': {'type': 'object', 'properties': {}, 'required': []}}},
    {'type': 'function', 'function': {
        'name': 'move_target',
        'description': 'Athelyezi a lerakasi celt (kek korong) a megadott x, y pontra, mm-ben, '
                       'a robot bazis koordinata-rendszereben. A targyat nem mozgatja.',
        'parameters': {'type': 'object', 'properties': {
            'x_mm': {'type': 'number', 'description': 'x koordinata, mm'},
            'y_mm': {'type': 'number', 'description': 'y koordinata, mm'}},
            'required': ['x_mm', 'y_mm']}}},
    {'type': 'function', 'function': {
        'name': 'release',
        'description': 'Kinyitja a csipeszt: ha a targy meg van fogva, elengedi (leesik).',
        'parameters': {'type': 'object', 'properties': {}, 'required': []}}},
    {'type': 'function', 'function': {
        'name': 'cancel',
        'description': 'Megszakitja a futo pick & place mozgast.',
        'parameters': {'type': 'object', 'properties': {}, 'required': []}}},
    {'type': 'function', 'function': {
        'name': 'reset_object',
        'description': 'Visszarakja a targyat a kezdohelyere.',
        'parameters': {'type': 'object', 'properties': {}, 'required': []}}},
    {'type': 'function', 'function': {
        'name': 'set_grasp_mode',
        'description': 'Beallitja, ki donti el a megfogast: "rule" = kezzel irt szabaly, '
                       '"learned" = betanitott neuralis halo.',
        'parameters': {'type': 'object', 'properties': {
            'mode': {'type': 'string', 'enum': ['rule', 'learned']}},
            'required': ['mode']}}},
]
TOOL_NAMES = {t['function']['name'] for t in TOOLS}

# a munkater (a talca) hatarai mm-ben, a bazis koordinata-rendszerben
DEFAULT_LIMITS = {'x_min': -100.0, 'x_max': 80.0, 'y_min': -25.0, 'y_max': 155.0}


def validate_call(name, args, limits=None):
    """Ellenorzi az LLM altal kert hivast.

    :return: (True, megtisztitott argumentumok) vagy (False, hibauzenet)
    """
    limits = limits or DEFAULT_LIMITS
    if name not in TOOL_NAMES:
        return False, f'ismeretlen eszkoz: {name!r}'
    if isinstance(args, str):                 # nehany modell JSON szovegkent kuldi
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            return False, f'hibas argumentum (nem JSON): {args!r}'
    args = dict(args or {})

    if name == 'move_target':
        try:
            x, y = float(args['x_mm']), float(args['y_mm'])
        except (KeyError, TypeError, ValueError):
            return False, 'move_target: x_mm es y_mm szam kell legyen'
        if not (limits['x_min'] <= x <= limits['x_max']
                and limits['y_min'] <= y <= limits['y_max']):
            return False, (f'a ({x:.0f}, {y:.0f}) mm pont a munkateren kivul van '
                           f'(x: {limits["x_min"]:.0f}..{limits["x_max"]:.0f}, '
                           f'y: {limits["y_min"]:.0f}..{limits["y_max"]:.0f} mm)')
        return True, {'x_mm': x, 'y_mm': y}

    if name == 'set_grasp_mode':
        mode = str(args.get('mode', '')).strip().lower()
        if mode not in ('rule', 'learned'):
            return False, "set_grasp_mode: a mode 'rule' vagy 'learned' lehet"
        return True, {'mode': mode}

    return True, {}                           # a tobbinek nincs parametere


SYSTEM_PROMPT = """Egy dVRK sebeszrobot-szimulatort vezerelsz. A felhasznalo magyarul ad utasitast.
A jelenetben van egy kis gomb (a targy) es egy kek korong (a lerakasi cel) egy talcan.
A koordinatak mm-ben ertendok, a robot bazis koordinata-rendszereben. Iranyok:
jobbra = +x, balra = -x, elore = +y, hatra = -y. 1 cm = 10 mm.

Szabalyok:
- Csak a megadott eszkozokkel cselekedj. Ha valamit nem tudsz megtenni, mondd meg.
- Ha relativ mozgatast kernek (pl. "tedd a celt 2 cm-rel jobbra"), a mostani
  allapotbol szamolj (lasd lent, vagy hivd a get_status-t).
- Tobb lepest a kert sorrendben hajts vegre.
- Ha egy eszkoz hibat ad, ne probald vakon ujra; mondd el a felhasznalonak.
- A vegen roviden, magyarul foglald ossze, mi tortent (1-2 mondat).

A jelenlegi allapot:
{status}"""


# --------------------------------------------------------------- Ollama
def _default_gateway():
    """A WSL-bol a Windows gep IP-je (az alapertelmezett atjaro), ha van."""
    try:
        with open('/proc/net/route') as f:
            for line in f.readlines()[1:]:
                fields = line.split()
                if fields[1] == '00000000' and int(fields[3], 16) & 2:
                    return socket.inet_ntoa(struct.pack('<L', int(fields[2], 16)))
    except (OSError, IndexError, ValueError):
        pass
    return None


def find_ollama_url(candidates=None, timeout=1.0):
    """Megkeresi a futo Ollama szervert (eloszor localhost, aztan a Windows gep)."""
    if candidates is None:
        candidates = ['http://localhost:11434']
        gw = _default_gateway()
        if gw:
            candidates.append(f'http://{gw}:11434')
    for url in candidates:
        try:
            with urllib.request.urlopen(url + '/api/tags', timeout=timeout):
                return url
        except (urllib.error.URLError, OSError):
            continue
    return None


class OllamaClient:
    """Minimalis kliens az Ollama /api/chat vegpontjahoz."""

    def __init__(self, url, model, timeout=120.0, think=False):
        self.url = url.rstrip('/')
        self.model = model
        self.timeout = timeout
        self.think = think      # a qwen3.5 alapbol "gondolkodik"; egy parancshoz nem kell

    def chat(self, messages, tools=None):
        body = {'model': self.model, 'messages': messages, 'stream': False,
                'options': {'temperature': 0}}
        if tools:
            body['tools'] = tools
        if self.think is not None:
            body['think'] = self.think
        try:
            return self._post(body)['message']
        except urllib.error.HTTPError as exc:
            # ha a modell nem ismeri a "think" kapcsolot, nelkule probaljuk
            if 'think' in body and exc.code == 400:
                body.pop('think')
                return self._post(body)['message']
            raise

    def _post(self, body):
        req = urllib.request.Request(self.url + '/api/chat',
                                     data=json.dumps(body).encode(),
                                     headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode())


# ----------------------------------------------------------------- agens
class CommandAgent:
    """Egy utasitas vegrehajtasa: LLM -> eszkozhivasok -> eredmenyek -> LLM -> valasz.

    :param client: barmi, aminek van chat(messages, tools) metodusa (pl. OllamaClient)
    :param execute: fuggveny(nev, argumentumok) -> eredmeny szoveg; ez eri el a robotot
    :param get_status: fuggveny() -> az allapot JSON szovegkent
    """

    def __init__(self, client, execute, get_status, limits=None, max_rounds=5):
        self.client = client
        self.execute = execute
        self.get_status = get_status
        self.limits = limits or DEFAULT_LIMITS
        self.max_rounds = max_rounds

    def run(self, text):
        """:return: (valasz szoveg, naplo: lista (nev, argumentumok, eredmeny) harmasokbol)"""
        messages = [{'role': 'system', 'content': SYSTEM_PROMPT.format(status=self.get_status())},
                    {'role': 'user', 'content': text}]
        log = []
        for _ in range(self.max_rounds):
            msg = self.client.chat(messages, TOOLS)
            calls = msg.get('tool_calls') or []
            messages.append({'role': 'assistant', 'content': msg.get('content', ''),
                             'tool_calls': calls})
            if not calls:
                return (msg.get('content') or '').strip() or 'Kesz.', log
            for call in calls:
                fn = call.get('function', {})
                name, raw_args = fn.get('name', ''), fn.get('arguments', {})
                ok, checked = validate_call(name, raw_args, self.limits)
                if ok:
                    result = (self.get_status() if name == 'get_status'
                              else self.execute(name, checked))
                else:
                    result = f'ELUTASITVA az ellenorzo retegben: {checked}'
                log.append((name, checked if ok else raw_args, result))
                messages.append({'role': 'tool', 'tool_name': name, 'content': str(result)})
        return 'Tul sok lepes, leallitottam. ' + '; '.join(r for _, _, r in log[-3:]), log
