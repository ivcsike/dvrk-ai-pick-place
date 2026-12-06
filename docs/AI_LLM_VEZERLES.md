# AI bővítés 2: természetes nyelvű vezérlés helyi LLM-mel

## Mit tud

Egy terminálba magyarul írsz utasítást, és a robot végrehajtja:

```
   te> válts tanult módra, aztán vidd át a gömböt a célra
 robot> Tanult módra váltottam, és a gömböt áttettem a célra.

   te> tedd a célt 2 cm-rel balra, és vidd oda újra
   te> tedd a célt 1 méterrel jobbra
 robot> Ezt nem tudom megtenni: a pont a munkaterületen kívül van.
```

Az LLM (Qwen 3.5 9B) **a saját gépeden fut** az Ollamával, a videokártyán. Felhő és API-kulcs nem kell hozzá.

## Hogyan működik

```
nl_chat (terminál)  ──/nl_command──►  nl_command_node
                                          │
                     ┌────────────────────┘
                     ▼
              CommandAgent (llm_tools.py)
                     │  1. üzenet az LLM-nek: rendszerprompt + állapot + utasítás + eszközlista
                     ▼
              Ollama (qwen3.5:9b, GPU)
                     │  2. válasz: eszközhívások, pl. set_grasp_mode(mode="learned"), pick_and_place()
                     ▼
              validate_call()      ◄── ELLENŐRZŐ RÉTEG: létező eszköz? jó típus? munkatéren belül?
                     │  3. végrehajtás ROS-on
                     ▼
   marker_server service-ei: pick_place, cancel, release, reset, set_grasp_mode
   + topic: set_place_position          (ugyanazt csinálják, mint a jobb klikkes menü)
                     │  4. az eredmények visszamennek az LLM-nek
                     ▼
              Ollama  ──►  5. rövid magyar összefoglaló  ──/nl_command/reply──►  nl_chat
```

### A kulcsfogalmak

- **Tool calling:** az LLM nem szabad szöveget ír arról, mit csinálna, hanem strukturáltan (JSON-ban) megmondja, **melyik függvényt milyen paraméterrel** kell hívni. A függvények listáját és leírását mi adjuk meg (`TOOLS` a `llm_tools.py`-ban).
- **Ágens-ciklus:** a hívások eredményét visszaküldjük az LLM-nek, és az ez alapján dönt a következő lépésről, vagy összefoglal. Legfeljebb 5 kör, utána leállítjuk, hogy ne kerülhessen végtelen ciklusba.
- **Ellenőrző réteg:** az LLM tévedhet vagy kitalálhat dolgokat. Ezért **semmi nem jut el a robothoz**, ami nem ment át a `validate_call()`-on: ismeretlen eszköz, rossz típus vagy munkatéren kívüli koordináta esetén elutasítja, és ezt az LLM is megtudja, így el tudja mondani a felhasználónak.
- **Állapot:** a `marker_server` 5 Hz-cel publikálja a teljes állapotot JSON-ban (`~/status`). Ez bekerül a rendszerpromptba, így az LLM tudja, hol van a tárgy, és relatív utasításokat is ki tud számolni („2 cm-rel balra”).
- **Várakozás a mozgásra:** a `pick_and_place` eszköz megvárja, amíg a mozgás befejeződik, így több lépés is jó sorrendben fut le („vidd át, aztán engedd el”).

## Futtatás

1. Az Ollama fusson a Windows oldalon, a `qwen3.5:9b` modell legyen letöltve (`ollama list`).
2. A WSL-ből érhető el? `curl http://localhost:11434/api/tags`. Ha nem, a node megpróbálja a Windows gép IP-jét is. Ehhez Windowson az `OLLAMA_HOST=0.0.0.0` környezeti változó kell.
3. Indítás:
   ```bash
   ros2 launch dvrk_interactive_marker dvrk_marker.launch.py sim:=fake llm:=true
   ```
4. Egy **második** Ubuntu terminálban:
   ```bash
   ros2 run dvrk_interactive_marker nl_chat
   ```

A launch terminálban látszik, melyik eszközt hívta az LLM, milyen paraméterekkel, és mi lett az eredmény. Ez jól mutatja, hogyan „gondolkodik”.

Paraméterek (`config/params.yaml`, `nl_command_node`): `model`, `ollama_url`, `workspace_mm`.

## Tesztek

A `test/test_llm_tools.py` ROS és valódi LLM nélkül fut: egy **előre megírt válaszokat adó hamis LLM-mel** teszteli az ágens-ciklust és az ellenőrző réteget, egy **hamis HTTP szerverrel** pedig az Ollama-klienst.

## Fájlok

| Fájl | Mi van benne |
|---|---|
| `llm_tools.py` | eszközök, ellenőrzés, Ollama-kliens, ágens-ciklus (ROS nélkül) |
| `nl_command_node.py` | a ROS node: összeköti az ágenst a `marker_server`-rel |
| `nl_chat.py` | terminálos „chat” |
| `marker_server.py` | új service-ek, `~/status` és `~/set_place_position` |
