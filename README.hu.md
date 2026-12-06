# dVRK pick & place három AI-réteggel (ROS 2)

[English](README.md) | **Magyar**

ROS 2 (Jazzy) projekt a **da Vinci Research Kit (dVRK)** sebészrobot-szimulátorhoz. Egy RViz-ben megjelenő tárgyat a robot műszere (PSM) meg tud fogni, át tud vinni és el tud engedni. A klasszikus, kézzel írt pick & place folyamatra három AI-komponens épül, mindegyik a rendszer más szintjén:

| | AI-komponens | Mit vált ki | Módszer | Eredmény |
|---|---|---|---|---|
| **1** | **Tanult megfogás-felismerő** *(érzékelés)* | egy kézzel beállított 8 mm-es gömbszabályt | MLP osztályozó (scikit-learn), numpy-val fut | **98,1%** a 79,1%-kal szemben (elméleti maximum: 98,2%) |
| **2** | **Természetes nyelvű vezérlés** *(felület)* | a menüben kattintgatást | helyi LLM (Qwen 3.5 9B, Ollama) + tool calling + ellenőrző réteg | magyar mondatokból ellenőrzött robotműveletek, teljesen offline |
| **3** | **RL pilóta** *(vezérlés)* | egy kézzel írt, 9 fázisú mozgásszkriptet | PPO (stable-baselines3), numpy-val fut | **100%-os** siker 200 új helyzetben, kb. 30%-kal kevesebb lépés, mint egy kézzel írt szakértőnél |

A három rész egymásra épül: az RL ágens olyan szimulációban tanul, ahol **a tanult megfogás-felismerő dönti el**, hogy sikerült-e a megfogás, az LLM pedig kérésre **elindítja az RL pilótát** („vidd át a gömböt az RL pilótával”).

---

## 1. Tanult megfogás-felismerő

A szimulátorban nincs fizika, ezért azt, hogy „meg van-e fogva a tárgy”, kódnak kell eldöntenie. Az eredeti szabály szerint *„meg van fogva, ha a csipesz zárásakor a tárgy legfeljebb 8 mm-re van a hegytől”*. A valódi pofák viszont nem gömb alakban fognak: a nyílás irányában toleránsak, keresztben szigorúak, és ha a tárgy *fölött* záródnak, nem fognak meg semmit.

Egy kis neurális háló ezt **60 000 szimulált megfogási kísérletből** tanulja meg, zajos pozíciómérés mellett (0,5 mm szórás). A címkéket egy csipesz-geometriai modell adja, amit a futó rendszer nem lát; ez helyettesíti egy valódi kísérlet kimenetelét.

| 15 000 új teszt-kísérlet | pontosság | hamis megfogás | elszalasztott |
|---|---|---|---|
| kézzel írt szabály (8 mm-es gömb) | 79,1% | 22,3% | 0,3% |
| **tanult modell (MLP 32-32)** | **98,1%** | **0,8%** | 18,4% |
| elméleti maximum (pontos geometria a zajos adaton) | 98,2% | 1,0% | 14,0% |

![A tanult modell döntési határa a valósághoz és a szabályhoz képest](dvrk_interactive_marker/models/grasp_model.png)
*Zöld: a tanult modell (árnyalat = valószínűség). Fekete szaggatott: a valóság. Piros: a kézzel írt szabály.*

**Kísérlet:** `pick_offset: [0, 0, 0.006]` beállítással a robot 6 mm-rel a gömb *fölött* zár. Szabály módban a gömb „megfogottnak” számít, és a robot elviszi; ez hibás. Tanult módban helyesen a helyén marad. A mód futás közben, az RViz menüből váltható.

Részletek: [docs/AI_MEGFOGAS.md](docs/AI_MEGFOGAS.md)

## 2. Természetes nyelvű vezérlés helyi LLM-mel

```
   te> válts tanult módra, aztán vidd át a gömböt a célra
 robot> Tanult módra váltottam, és a gömböt áttettem a célra.
   te> tedd a célt 1 méterrel jobbra
 robot> Ezt nem tudom megtenni: a pont a munkaterületen kívül van.
```

- **Tool calling:** az LLM nem szabad szöveget ír arról, mit csinálna, hanem strukturált hívásokat ad vissza 8 eszközre (`pick_and_place`, `rl_pick_and_place`, `move_target(x_mm, y_mm)`, `set_grasp_mode`, `release`, `cancel`, `reset_object`, `get_status`).
- **Ellenőrző réteg:** minden hívás átmegy a `validate_call()` függvényen, mielőtt a robothoz érne: az eszköznek léteznie kell, a típusoknak stimmelniük kell, a koordinátáknak a munkatéren belül kell lenniük. Az elutasítást az LLM is megkapja, így el tudja magyarázni a felhasználónak.
- **Ágens-ciklus:** az eszközök eredményét visszaküldjük a modellnek (legfeljebb 5 körben), így a többlépéses és a relatív utasítások is működnek („tedd a célt 2 cm-rel balra, aztán csináld újra”).
- **Teljesen helyi:** a Qwen 3.5 9B (Q4, 5,6 GB) Ollamával egy AMD RX 9070 XT videokártyán fut. Nincs felhő és API-kulcs.

Részletek: [docs/AI_LLM_VEZERLES.md](docs/AI_LLM_VEZERLES.md)

## 3. RL pilóta: a robot magától tanulja meg a pick & place-t

A klasszikus folyamat 9 kézzel írt fázist követ (nyit, odamegy, lesüllyed, zár, felemel…). Az RL pilóta **egyetlen fázist sem kap**. Egy neurális háló másodpercenként 20-szor ránéz a helyzetre, és csak a jutalom alapján dönti el, merre mozduljon, illetve nyisson vagy zárjon.

- **Megfigyelés (11 szám):** a hegy pozíciója, a pofaszög, a tárgy a hegyhez képest, a cél a tárgyhoz képest, és hogy meg van-e fogva.
- **Cselekvés (4 szám):** dx, dy, dz (lépésenként legfeljebb 2 mm), és a csipesz nyitása vagy zárása.
- **Jutalom:** potenciál-alapú formálás a haladásra (hegy → tárgy, tárgy → cél), +2 az első megfogásért, −1, ha nem a célnál engedi el, +10 a sikerért, −0,01 lépésenként.
- **Tanítás:** PPO, 8 párhuzamos környezet, 2 millió lépés, **12,5 perc egy Ryzen 7 9800X3D-n**.

![Az RL tanulási görbéje](docs/rl_learning_curve.png)

Jól látszik a tipikus RL-minta: amíg az első sikeres megfogás véletlenül meg nem történik (kb. 500 ezer lépés), semmi nem változik, utána 100 ezer lépésen belül megtanulja a feladatot. A mentett policy **200/200** új, véletlen helyzetet oldott meg, átlagosan **68 lépésben**. Egy kézzel írt szakértőnek ugyanazzal a sebességkorláttal 96 lépés kell.

A tanítás előtt két ellenőrzés futott le: egy kézzel írt szakértő 100/100 epizódban megoldja a feladatot (tehát megoldható), és egy ugyanakkora háló, amely a szakértőt utánozta, 100%-ot ér el (tehát a 11 számos megfigyelés elég).

Részletek: [docs/AI_RL.md](docs/AI_RL.md)

---

## Felépítés

```mermaid
flowchart LR
    subgraph Felhasznalo
        RViz[RViz<br/>interaktiv markerek + menu]
        Chat[nl_chat<br/>terminal]
    end
    subgraph AI
        NL[nl_command_node<br/>LLM agens + ellenorzes]
        RL[rl_pilot<br/>PPO policy, 20 Hz]
        Ollama[(Ollama<br/>Qwen 3.5 9B, GPU)]
    end
    MS[marker_server<br/>targy, megfogas-allapotgep<br/>szabaly / tanult MLP]
    PP[psm_pick_place<br/>action szerver, 9 fazis]
    PSM[dVRK szimulator<br/>vagy fake_psm]

    RViz <--> MS
    Chat -- /nl_command --> NL
    NL <--> Ollama
    NL -- service-ek --> MS
    NL -- /rl_pilot/run --> RL
    MS -- /pick_place action --> PP
    MS -- /rl_pilot/run --> RL
    PP -- servo_cp / jaw --> PSM
    RL -- servo_cp / jaw --> PSM
    PSM -- measured_cp / jaw --> MS & PP & RL
```

Mindhárom részen végigvonuló tervezési döntések:

- **ROS-tól független magok.** A `grasp_logic`, a `sim_core`, az `llm_tools` és az `rl_env` nem tartalmaz ROS-kódot, ezért unit-tesztelhetők, és gyors tanításra is használhatók. A ROS node-ok csak vékony burkok körülöttük.
- **Egy szimuláció mindenhez.** A ROS-os `fake_psm`, a tesztek, a megfogási adatok generátora és az RL környezet ugyanazt a `sim_core`-t használja, így a tanítás és a futás ugyanúgy viselkedik.
- **Futás közben nincs nehéz függőség.** Mindkét betanított hálót `.npz`-be exportáljuk, és néhány sor numpy-val futtatjuk. A ROS node-oknak sem scikit-learn, sem PyTorch nem kell.

## Gyors indítás

**Követelmények:** Ubuntu 24.04 (natívan vagy WSL2-ben), ROS 2 Jazzy. Opcionális: a dVRK szimulátor, Ollama (a 2. részhez), PyTorch (csak a 3. rész újratanításához).

```bash
sudo apt install -y ros-jazzy-desktop ros-dev-tools python3-sklearn python3-matplotlib python3-pytest
mkdir -p ~/ros2_ws/src && cd ~/ros2_ws/src
git clone https://github.com/ivcsike/dvrk-ai-pick-place.git dvrk_marker_project
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash

# futtatás dVRK nélkül (beépített fake PSM); llm:=true a természetes nyelvű vezérléshez
ros2 launch dvrk_interactive_marker dvrk_marker.launch.py sim:=fake
```

Az RViz-ben jobb klikk a zöld gömbön:

| Menüpont | Mi történik |
|---|---|
| *Felvesz es lerak a celra* | klasszikus pick & place (9 fázis) |
| *AI pilota: felvesz es lerak (RL)* | ugyanezt az RL pilóta csinálja meg |
| *Megfogas mod valtasa (szabaly / tanult)* | a megfogás-felismerés váltása: szabály ↔ tanult MLP |
| *Megszakitas / Elengedes / Visszaallitas* | megszakítás / elengedés / alaphelyzet |

**Természetes nyelvű vezérlés:** telepítsd az [Ollamát](https://ollama.com), futtasd az `ollama pull qwen3.5:9b` parancsot, indítsd a launch fájlt `llm:=true` kapcsolóval, majd egy második terminálban: `ros2 run dvrk_interactive_marker nl_chat`. WSL2 alatt a `%USERPROFILE%\.wslconfig` fájlba írd be a `networkingMode=mirrored` sort, hogy a `localhost:11434` elérje a Windowson futó Ollamát.

**A valódi dVRK szimulátorral:** `sim:=dvrk`, majd a dVRK konzolon a HOME gomb.

**Újratanítás:**
```bash
python3 -m dvrk_interactive_marker.train_grasp_model      # kb. 30 s, scikit-learn
python3 -m dvrk_interactive_marker.train_rl               # kb. 12 perc, torch + gymnasium + stable-baselines3 kell
```

**Tesztek** (ROS nélkül is futnak): `cd dvrk_interactive_marker && python3 -m pytest test/ -v`, összesen 49 teszt. Lefedik a trajektóriákat, a megfogás állapotgépét, a tanult modellt, az LLM-ágenst (előre megírt válaszokat adó hamis LLM-mel és hamis HTTP szerverrel), az RL környezetet és a betanított policyt.

## A repó felépítése

```
dvrk_marker_interfaces/          egyedi action: PickPlace.action
dvrk_interactive_marker/
├── dvrk_interactive_marker/
│   ├── marker_server.py         NODE  interaktív markerek, megfogás-szimuláció, menü, service-ek
│   ├── psm_pick_place.py        NODE  PickPlace action szerver (klasszikus, 9 fázisú mozgás)
│   ├── fake_psm.py              NODE  egyszerű PSM-szimulátor
│   ├── nl_command_node.py       NODE  természetes nyelvű vezérlés (LLM)
│   ├── nl_chat.py               NODE  terminálos chat
│   ├── rl_pilot.py              NODE  RL policy 20 Hz-en (~/run service)
│   ├── grasp_logic.py           megfogás állapotgép (szabály vagy tanult)
│   ├── sim_core.py              közös, ROS nélküli szimuláció
│   ├── grasp_oracle.py          csipesz-geometria a tanító adatok címkézéséhez
│   ├── train_grasp_model.py     MLP tanítás + kiértékelés + ábra
│   ├── learned_grasp.py         az MLP futtatása numpy-val
│   ├── llm_tools.py             eszközök, ellenőrző réteg, Ollama kliens, ágens-ciklus
│   ├── rl_env.py                RL feladat: megfigyelés, cselekvés, jutalom
│   ├── train_rl.py              PPO tanítás + exportálás
│   └── rl_policy.py             a policy futtatása numpy-val
├── models/                      grasp_model.npz, rl_policy.npz (betanított súlyok)
├── launch/  config/  rviz/
└── test/                        49 pytest teszt
docs/                            részletes leírások
```

## ROS interfészek

| Név | Típus | Ki → ki |
|---|---|---|
| `/PSM1/measured_cp`, `/PSM1/jaw/measured_js` | topic | dVRK / fake → mindenki |
| `/PSM1/servo_cp`, `/PSM1/jaw/servo_jp` | topic | psm_pick_place, rl_pilot → dVRK / fake |
| `/pick_place` | action `PickPlace` | marker_server → psm_pick_place |
| `/dvrk_marker_server/{pick_place, cancel, release, reset}` | service `Trigger` | bárki (LLM) → marker_server |
| `/dvrk_marker_server/set_grasp_mode` | service `SetBool` | bárki → marker_server |
| `/dvrk_marker_server/status` | topic `String` (JSON) | marker_server → LLM, rl_pilot |
| `/dvrk_marker_server/object_pose`, `object_state` | topic | marker_server → bárki |
| `/rl_pilot/run` | service `Trigger` | marker_server, LLM → rl_pilot |
| `/nl_command` → `/nl_command/reply` | topic `String` | nl_chat ↔ nl_command_node |

Minden paraméter a `config/params.yaml`-ban van.

## Korlátok

- **Csak szimuláció.** Nincs kontakt-fizika: a megfogásról kód dönt, és a megfogás-felismerő „valósága” egy egyszerűsített csipesz-geometriai modell.
- **Rögzített műszer-orientáció.** A megfogási modell a bázis koordináta-rendszerben dolgozik. Forgó műszernél a relatív vektort előbb a műszer koordináta-rendszerébe kellene átforgatni.
- **Az RL pilóta a legrövidebb utat választja.** A tálca alján kívül nincs mivel ütköznie, ezért átlósan közelít. Valódi robotnál az akadályokat és a közelítés irányát is bele kellene venni a jutalomba.
- **LLM-késleltetés.** Az első parancs kb. 10 s, amíg a modell betöltődik, utána döntésenként néhány másodperc.

## Hogyan készült

A projekt jelentős részben **Claude** (az Anthropic AI-asszisztense) segítségével készült; a kód nagy részét ő írta. Én választottam az irányt és az AI-funkciókat, a saját gépeimen állítottam be és futtattam mindent (WSL2, ROS 2, Ollama a GPU-n, RL-tanítás), és végigteszteltem a rendszert. A `docs/` mappa minden részt részletesen elmagyaráz.

## Licenc

MIT
