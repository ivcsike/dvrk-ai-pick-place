# AI bővítés 3: a robot magától tanulja meg a pick & place-t (RL)

## A különbség

| | Hagyományos (`psm_pick_place`) | RL pilóta (`rl_pilot`) |
|---|---|---|
| Ki találta ki a mozdulatokat? | mi írtuk le 9 fázisban (`pick_place_plan.py`) | a neurális háló **próbálkozással tanulta meg** |
| Mit tud a programozó? | minden lépést | csak a célt (a jutalmat) |
| Hogyan dönt? | előre megírt sorrend | 20-szor másodpercenként ránéz a helyzetre, és eldönti, merre mozduljon |

## Hogyan tanul (megerősítéses tanulás)

Az **ágens** (egy kis neurális háló) minden lépésben **megfigyel**, **cselekszik**, és **jutalmat** kap:

```
        ┌──────────── megfigyelés (11 szám) ◄────────────┐
        ▼                                                 │
   policy-háló  ──► cselekvés (4 szám) ──►  szimuláció (rl_env.py)
   (128-128)        dx, dy, dz, csipesz        sim_core + grasp_logic
        ▲                                     + a TANULT megfogás-felismerő
        └──────────── jutalom (1 szám) ◄─────────────────┘
```

- **Megfigyelés:** a TCP helye, a pofaszög, a tárgy a TCP-hez képest, a cél a tárgyhoz képest, és hogy meg van-e fogva.
- **Cselekvés:** merre mozduljon (tengelyenként legfeljebb 2 mm lépésenként), és nyisson vagy zárjon.
- **Jutalom** (`PickPlaceTask.step`):
  - **haladás:** + pont, ha a csipesz közelebb kerül a tárgyhoz, illetve a tárgy a célhoz. Ez potenciál-alapú jutalomformálás, ezért körbe-körbe mozgással nem lehet pontot gyűjteni.
  - **+2** az első sikeres megfogásért,
  - **−1**, ha nem a célnál engedi el,
  - **+10** a sikerért (a tárgy a célon, elengedve),
  - **−0,01** minden lépésért, hogy siessen.

A tanító algoritmus a **PPO** (Proximal Policy Optimization, stable-baselines3). Sok ezer epizódot játszik le véletlenszerű tárgy- és célpozíciókkal, majd növeli a több jutalmat hozó döntések valószínűségét. Egy lépésben mindig csak kicsit változtat a hálón, ezért a tanulás stabil.

**A két AI-rész összekapcsolódik:** a szimulációban a megfogásról a korábban betanított megfogás-felismerő (MLP) dönt. Az RL ágensnek tehát azt kell megtanulnia, hogyan fogja meg úgy a tárgyat, hogy a megfogás-felismerő is elfogadja.

## Ellenőrzések a tanítás előtt

- **Megoldható-e a feladat?** Egy kézzel írt „szakértő” (`expert_action`, csak teszthez) 100/100 epizódban sikeres, átlagosan 96 lépésben. A véletlen mozgás negatív jutalmat kap.
- **Elég-e a megfigyelés?** Egy ugyanilyen felépítésű háló, amely a szakértő utánzására tanult, 100%-ban megoldja a feladatot. A 11 szám tehát elég információt ad a döntéshez.

## Futtatás

### Telepítés (egyszer)

A PyTorch-ot egy külön Python-környezetbe (venv) telepítjük, hogy a rendszer Pythonját ne zavarja:

```bash
sudo apt install -y python3-venv python3-pip
python3 -m venv ~/rl_venv --system-site-packages
source ~/rl_venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install gymnasium stable-baselines3
```

### Tanítás

```bash
source ~/rl_venv/bin/activate
cd ~/ros2_ws/src/dvrk_marker_project/dvrk_interactive_marker
python3 -m dvrk_interactive_marker.train_rl          # 2 millió lépés
deactivate
```

Közben kiírja a haladást:

```
  100,000 lepes |     35 s | siker:   0% | ...
  ...
1,500,000 lepes |    520 s | siker:  96% | atlag   110 lepes/epizod  <- uj legjobb, mentve
```

Az eredmény a `models/rl_policy.npz`. Utána egyszer újra kell buildelni, hogy a fájl bekerüljön a telepített csomagba:

```bash
cd ~/ros2_ws && colcon build --symlink-install && source install/setup.bash
```

### Kipróbálás

```bash
ros2 launch dvrk_interactive_marker dvrk_marker.launch.py sim:=fake llm:=true
```

- **Menüből:** jobb klikk a gömbön → *AI pilota: felvesz es lerak (RL)*
- **Szóban** (`nl_chat`): *„vidd át a gömböt az RL pilótával”*
- **Parancssorból:** `ros2 service call /rl_pilot/run std_srvs/srv/Trigger`

A ROS-os `rl_pilot` ugyanazokkal a függvényekkel (`make_observation`, `action_to_command`) rakja össze a megfigyelést és értelmezi a cselekvést, mint a tanítás, így a betanított háló ugyanazt a „világot” látja.

## Fájlok

| Fájl | Mi van benne |
|---|---|
| `rl_env.py` | a feladat: megfigyelés, cselekvés, jutalom (gymnasium és PyTorch nélkül) |
| `train_rl.py` | PPO tanítás, kiértékelés, export numpy-ba |
| `rl_policy.py` | a betanított háló futtatása numpy-val |
| `rl_pilot.py` | NODE: `~/run` service, 20 Hz-es szabályozási hurok |
| `test/test_rl_env.py` | a környezet tesztjei, valamint a betanított policy tesztje, ha már létezik |
