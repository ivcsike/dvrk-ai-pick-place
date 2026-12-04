# Tanulási útmutató a projekthez

Ez a jegyzet abban segít, hogy a bemutatón **magabiztosan el tudd magyarázni** a kódot. A követelmények között szerepel, hogy „bizonyíthatóan saját munka” legyen, ezért a bemutatón valószínűleg rákérdeznek a részletekre. Ha az alábbi kérdésekre tudsz válaszolni, rendben leszel.

## 1. Az alapötlet

- Egy **interaktív marker** egy olyan RViz objektum, amit egérrel lehet fogni és mozgatni. Egy szerver node (nálunk a `marker_server`) definiálja, az RViz pedig kirajzolja. Ha a felhasználó elhúzza, az RViz **feedback** üzenetet küld vissza a szervernek.
- A dVRK szimulátorban **nincs fizika**: a csipesz nem tud „igazából” megfogni semmit. Ezért a megfogást **mi szimuláljuk**. Figyeljük a TCP pozícióját és a pofaszöget, és ebből egy egyszerű **állapotgép** dönti el, hogy a tárgy meg van-e fogva.
- A pick & place egy **action**, mert hosszú ideig tart, közben visszajelzést (feedback) ad, és megszakítható. (Az összehasonlítás a 7. órából: a topic folyamatos adatfolyam, a service rövid kérés-válasz, az action hosszú feladat feedbackkel és cancellel.)

## 2. Ajánlott olvasási sorrend

1. `trajectory.py`: ugyanaz, mint a 4. gyakorlat `move_tcp_to` függvénye, csak külön függvényben, ezért tesztelhető. *Kérdés: hány lépésből áll egy 5 cm-es mozgás v=0.01 m/s és dt=0.01 s mellett?* (500)
2. `grasp_logic.py`: a megfogás állapotgépe. Rajzold le magadnak a három állapotot és az átmeneteket.
3. `test/test_logic.py`: a tesztekből látszik, mit vár a kód. Futtasd: `python3 -m pytest test/ -v`.
4. `pick_place_plan.py`: a 9 fázis listája.
5. `psm_interface.py`: hogyan iratkozunk fel és hogyan publikálunk a PSM topicokra.
6. `psm_pick_place.py`: az action szerver.
7. `marker_server.py`: az interaktív markerek, a menü és az action kliens.
8. `launch/dvrk_marker.launch.py` és `config/params.yaml`.
9. `fake_psm.py`: csak a teszteléshez kell.

## 3. Valószínű kérdések a bemutatón, és rövid válaszok

**Hogyan dönti el a program, hogy megfogta a tárgyat?**
Három feltételnek kell egyszerre teljesülnie: a TCP a gömb középpontjától `grasp_radius` (8 mm) távolságon belül van, a pofaszög a `jaw_closed_threshold` (0.3 rad) alá esik, és előtte a csipesz nyitva volt (0.5 rad fölött). Az utolsó feltétel nélkül egy zárt csipesszel „bele lehetne szúrni” a tárgyba.

**Miért van két küszöb (0.3 és 0.5)?**
Ez **hiszterézis**: a két érték közötti sávban az állapot nem változik, így a mérési zaj nem kapcsolgatja ide-oda a megfogást.

**Hogyan követi a tárgy a csipeszt?**
A megfogás pillanatában eltároljuk az `offset = tárgy − TCP` vektort. Utána minden lépésben `tárgy = TCP + offset`, így a tárgy nem „ugrik” a TCP közepére.

**Miért action és nem service a pick & place?**
Mert több másodpercig tart, a kliensnek közben látnia kell, hol tart (feedback: fázis és százalék), és meg kell tudni szakítani (cancel). Egy service ezt nem tudja.

**Miért kell MultiThreadedExecutor a `psm_pick_place`-ben?**
Az `execute_cb` egy hosszú ciklus. Egyszálú executorral amíg ez fut, a `measured_cp` és `measured_js` callbackek nem futnának le, így a node „megvakulna”. A `ReentrantCallbackGroup` engedi, hogy több callback párhuzamosan fusson.

**Miért van külön interfész csomag (`dvrk_marker_interfaces`)?**
Egyedi msg/srv/action típust csak `ament_cmake` csomag tud generálni (a `rosidl_generate_interfaces` miatt). A Python node-ok egy `ament_python` csomagban vannak, ami ettől függ.

**Mi a `psm_interface.py` „auto” módja?**
A dVRK régebbi 2.x verziói `PoseStamped`-et, az újabbak `TransformStamped`-et használnak a `measured_cp`/`servo_cp` topicokon. Induláskor a `get_topic_names_and_types()` hívással megnézzük, melyik fut, és ahhoz igazodunk.

**Hogyan esik le a tárgy?**
Egyszerű explicit Euler-integrálással: `v -= g·dt`, `z += v·dt`, amíg el nem éri a `floor_z` szintet.

**Mi a `camera` frame szerepe?**
Ez a 4. gyakorlat transzformációja. A tárgy kezdőpozíciója (−0.05, 0.08, −0.14) pontosan a gyakorlat `dummy_target`-je, a `camera` frame-ből a `PSM1_base_link`-be átszámolva: `p_base = R · p_cam + t`.

**Miért van fake PSM?**
A dVRK fordítása hosszú, és nem fut mindenhol. A fake ugyanazokat a topicokat adja, így a teljes rendszer kipróbálható nélküle is. A tesztelhetőség is része az implementáció minőségének.

## 4. Bemutató forgatókönyv (kb. 5 perc)

1. `ros2 launch dvrk_interactive_marker dvrk_marker.launch.py sim:=dvrk`, majd HOME a konzolon.
2. Húzd el a gömböt, aztán a kék célt. Közben mutasd: `ros2 topic echo /dvrk_marker_server/object_pose`.
3. Jobb klikk, majd *Felvesz és lerak*. Mutasd a terminálban a feedbacket és a gömb színváltását.
4. Indíts egy újat, és félúton nyomd meg a *Megszakítás* pontot (cancel). Utána *Elengedés*: a gömb leesik.
5. `rqt_graph`: node-ok, topicok, action.
6. `python3 -m pytest test/ -v`: 16 zöld teszt.
7. Röviden mutasd a git logot.

## 5. Git és beadás

A követelmény szerint **privát repó kell az OE-FRP GitHub szervezetben**.

```bash
cd ~/ros2_ws/src/dvrk_marker_project
git remote add origin https://github.com/OE-FRP/<repo-neved>.git
git push -u origin main
```

A csomagban már van git előzmény (logikus lépésekre bontott commitokkal). A `package.xml` és a `setup.py` `maintainer` mezőiben a TODO-t írd át a saját nevedre és e-mail címedre. A Neptun kódodat ne írd bele.

## 6. Ha bővíteni szeretnéd (és ezzel jobban a magadénak érezni)

Ezek jó saját kis feladatok, amelyekkel a kódot is megérted:
- Írd át a menüt úgy, hogy a tárgyat *körbe is járja* (`arc_trajectory`).
- Adj hozzá egy második tárgyat.
- Publikáld a tárgy pozícióját a `camera` frame-ben is (`tf2_ros.Buffer` + `lookup_transform`).
